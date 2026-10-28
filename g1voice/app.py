"""Mic -> VAD -> STT -> LLM (streaming) -> TTS -> speaker."""
import queue
import subprocess
import time

import numpy as np
import sounddevice as sd
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi

from . import config as C
from .llm import sentences, stream_chat
from .stt import STT
from .tts import TTS
from .vad import Endpointer
from .web import bus


def find_device(name, kind):
    if not name:
        return None
    for i, d in enumerate(sd.query_devices()):
        if name.lower() in d["name"].lower() and d[f"max_{kind}_channels"] > 0:
            return i
    raise SystemExit(f"audio device '{name}' not found; run: python -m g1voice.devices")


class Player:
    """Plays through PulseAudio via a persistent `pacat` (PortAudio cannot see the USB headset output).
    `busy` stays True until everything queued has had time to play."""

    def __init__(self):
        cmd = ["pacat", "--playback", "--raw", "--format=s16le", f"--rate={C.HW_RATE}",
               "--channels=2", "--latency-msec=60", "--client-name=g1voice"]
        if C.SPK_DEVICE:
            cmd.append(f"--device={C.SPK_DEVICE}")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.end = 0.0

    def put(self, audio, sr):
        out = resample_poly(audio, C.HW_RATE, sr)
        pcm = (np.clip(out, -1, 1) * 32767).astype(np.int16)
        pcm = np.repeat(pcm[:, None], 2, axis=1)
        self.end = max(self.end, time.time()) + len(pcm) / C.HW_RATE
        self.proc.stdin.write(pcm.tobytes())
        self.proc.stdin.flush()

    @property
    def busy(self):
        return time.time() < self.end + 0.3


def main():
    print("[init] loading models...", flush=True)
    stt, tts, player, ep = STT(), TTS(), Player(), Endpointer()
    stt.warmup(); tts.warmup()
    history = []
    frames = queue.Queue()

    # The ALSA default device garbles 16 kHz mono, so capture at the native rate and decimate.
    k = C.HW_RATE // C.SAMPLE_RATE
    sos = butter(8, 0.45 * C.SAMPLE_RATE, fs=C.HW_RATE, output="sos")
    zi = [sosfilt_zi(sos) * 0.0]

    def cb(indata, n, t, status):
        y, zi[0] = sosfilt(sos, indata[:, 0].astype(np.float64), zi=zi[0])
        frames.put(y[::k].astype(np.float32))

    mic = find_device(C.MIC_DEVICE, "input")
    bus.serve(port=C.WEB_PORT)
    print(f"[ready] dashboard: http://127.0.0.1:{C.WEB_PORT}  -  speak (Ctrl+C to quit)", flush=True)
    bus.emit("state", state="listening")
    hearing = False
    with sd.InputStream(samplerate=C.HW_RATE, channels=2, blocksize=C.FRAME * k,
                        dtype="float32", device=mic, callback=cb):
        while True:
            f = frames.get()
            if C.HALF_DUPLEX and player.busy:
                ep.reset()
                continue
            audio = ep.push(f)
            if ep.active != hearing:
                hearing = ep.active
                bus.emit("state", state="hearing" if hearing else "listening")
            if audio is None:
                continue
            hearing = False
            bus.emit("state", state="transcribing")
            t0 = time.time()
            lang, text = stt.transcribe(audio)
            if not text:
                bus.emit("state", state="listening")
                continue
            t1 = time.time()
            print(f"\n[you/{lang}] {text}   (stt {t1 - t0:.2f}s)", flush=True)
            bus.emit("user", lang=lang, text=text, stt=t1 - t0)
            history.append({"role": "user", "content": text})
            msgs = [{"role": "system", "content": C.SYSTEM_PROMPT}] + history[-2 * C.HISTORY_TURNS:]
            bus.emit("state", state="thinking")
            bus.emit("bot_start")
            reply, first, ttft, ntok, tstart = [], True, None, 0, None

            def tokens():
                nonlocal ttft, ntok, tstart
                for tok in stream_chat(msgs):
                    if ttft is None:
                        ttft, tstart = time.time() - t1, time.time()
                    ntok += 1
                    bus.emit("token", t=tok)
                    yield tok

            for sent in sentences(tokens()):
                reply.append(sent)
                sl = tts.guess_lang(sent, lang)
                for a, sr in tts.synth(sent, sl):
                    if first:
                        lat = time.time() - t0
                        print(f"[latency] first audio {lat:.2f}s after speech end", flush=True)
                        bus.emit("latency", s=lat)
                        bus.emit("state", state="speaking")
                        first = False
                    player.put(a, sr)
                print(f"[bot/{sl}] {sent}", flush=True)
                bus.emit("sentence", lang=sl, text=sent)
            dt = (time.time() - tstart) if tstart else 0
            bus.emit("bot_end", ttft=ttft, tps=(ntok - 1) / dt if dt > 0 and ntok > 1 else None)
            history.append({"role": "assistant", "content": " ".join(reply)})
            del history[:-2 * C.HISTORY_TURNS]
            while player.busy:
                time.sleep(0.05)
            while not frames.empty():       # drop audio captured while speaking
                frames.get_nowait()
            ep.reset()
            bus.emit("state", state="listening")


if __name__ == "__main__":
    main()
