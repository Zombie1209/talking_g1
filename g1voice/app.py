"""Mic -> VAD -> STT -> LLM (streaming) -> TTS -> speaker."""
import queue
import threading
import time

import numpy as np
import sounddevice as sd

from . import config as C
from .llm import sentences, stream_chat
from .stt import STT
from .tts import TTS
from .vad import Endpointer


def find_device(name, kind):
    if not name:
        return None
    for i, d in enumerate(sd.query_devices()):
        if name.lower() in d["name"].lower() and d[f"max_{kind}_channels"] > 0:
            return i
    raise SystemExit(f"audio device '{name}' not found; run: python -m g1voice.devices")


class Player:
    """Plays chunks of float audio sequentially; `busy` is True until the queue drains."""

    def __init__(self):
        self.q = queue.Queue()
        self.pending = 0
        self.lock = threading.Lock()
        self.dev = find_device(C.SPK_DEVICE, "output")
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            audio, sr = self.q.get()
            sd.play(audio, sr, device=self.dev, blocking=True)
            with self.lock:
                self.pending -= 1

    def put(self, audio, sr):
        with self.lock:
            self.pending += 1
        self.q.put((audio.astype(np.float32), sr))

    @property
    def busy(self):
        return self.pending > 0


def main():
    print("[init] loading models...", flush=True)
    stt, tts, player, ep = STT(), TTS(), Player(), Endpointer()
    stt.warmup(); tts.warmup()
    history = []
    frames = queue.Queue()

    def cb(indata, n, t, status):
        frames.put(indata[:, 0].copy())

    mic = find_device(C.MIC_DEVICE, "input")
    print("[ready] speak (Ctrl+C to quit)", flush=True)
    with sd.InputStream(samplerate=C.SAMPLE_RATE, channels=1, blocksize=C.FRAME,
                        dtype="float32", device=mic, callback=cb):
        while True:
            f = frames.get()
            if C.HALF_DUPLEX and player.busy:
                ep.reset()
                continue
            audio = ep.push(f)
            if audio is None:
                continue
            t0 = time.time()
            lang, text = stt.transcribe(audio)
            if not text:
                continue
            t1 = time.time()
            print(f"\n[you/{lang}] {text}   (stt {t1 - t0:.2f}s)", flush=True)
            history.append({"role": "user", "content": text})
            msgs = [{"role": "system", "content": C.SYSTEM_PROMPT}] + history[-2 * C.HISTORY_TURNS:]
            reply, first = [], True
            for sent in sentences(stream_chat(msgs)):
                reply.append(sent)
                sl = tts.guess_lang(sent, lang)
                for a, sr in tts.synth(sent, sl):
                    if first:
                        print(f"[latency] first audio {time.time() - t0:.2f}s after speech end", flush=True)
                        first = False
                    player.put(a, sr)
                print(f"[bot/{sl}] {sent}", flush=True)
            history.append({"role": "assistant", "content": " ".join(reply)})
            del history[:-2 * C.HISTORY_TURNS]
            while player.busy:
                time.sleep(0.05)
            while not frames.empty():       # drop audio captured while speaking
                frames.get_nowait()
            ep.reset()


if __name__ == "__main__":
    main()
