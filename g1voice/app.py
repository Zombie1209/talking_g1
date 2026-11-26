"""Mic -> VAD -> STT -> LLM (streaming) -> TTS -> speaker."""
import queue
import subprocess
import time

import numpy as np
import sounddevice as sd
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi

from . import config as C
from .llm import build_messages, sentences, stream_chat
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
        self.end = max(self.end, time.monotonic()) + len(pcm) / C.HW_RATE
        self.proc.stdin.write(pcm.tobytes())
        self.proc.stdin.flush()

    @property
    def busy(self):
        return time.monotonic() < self.end + 0.3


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
    channels = min(2, sd.query_devices(mic, "input")["max_input_channels"])    # mono mics have 1
    bus.serve(port=C.WEB_PORT)
    print(f"[ready] dashboard: http://127.0.0.1:{C.WEB_PORT}  -  speak (Ctrl+C to quit)", flush=True)
    bus.emit("state", state="listening")
    hearing = False
    with sd.InputStream(samplerate=C.HW_RATE, channels=channels, blocksize=C.FRAME * k,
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
            t0 = time.monotonic()
            lang, text = stt.transcribe(audio)
            if not text:
                bus.emit("state", state="listening")
                continue
            t1 = time.monotonic()
            print(f"\n[you/{lang}] {text}   (stt {t1 - t0:.2f}s)", flush=True)
            bus.emit("user", lang=lang, text=text, stt=t1 - t0)
            history.append({"role": "user", "content": text})
            msgs = build_messages(history, lang)
            bus.emit("state", state="thinking")
            bus.emit("bot_start")
            reply, first, ttft, ntok, tstart, tlast = [], True, None, 0, None, None

            def tokens():
                nonlocal ttft, ntok, tstart, tlast
                for tok in stream_chat(msgs):
                    if ttft is None:
                        ttft, tstart = time.monotonic() - t1, time.monotonic()
                    ntok += 1
                    tlast = time.monotonic()
                    bus.emit("token", t=tok)
                    yield tok

            try:
                for sent in sentences(tokens()):
                    sl = tts.guess_lang(sent, lang)
                    for audio_chunk, sr in tts.synth(sent, sl):
                        if first:
                            lat = time.monotonic() - t0
                            print(f"[latency] first audio {lat:.2f}s after speech end", flush=True)
                            bus.emit("latency", s=lat)
                            bus.emit("state", state="speaking")
                            first = False
                        player.put(audio_chunk, sr)
                    reply.append(sent)
                    print(f"[bot/{sl}] {sent}", flush=True)
                    bus.emit("sentence", lang=sl, text=sent)
            except OSError as e:        # LLM server down or timed out: stay alive
                print(f"[error] reply failed: {e}", flush=True)
                bus.emit("log", text=f"reply failed: {e}")
                if isinstance(e, BrokenPipeError):
                    player = Player()   # pacat died (PulseAudio restart, device unplugged)
            dt = tlast - tstart if tlast else 0       # LLM time only, not TTS after the last token
            bus.emit("bot_end", ttft=ttft, tps=(ntok - 1) / dt if dt > 0 and ntok > 1 else None)
            if reply:
                history.append({"role": "assistant", "content": " ".join(reply)})
            else:
                history.pop()
            del history[:-2 * C.HISTORY_TURNS]
            while player.busy:
                time.sleep(0.05)
            while not frames.empty():       # drop audio captured while speaking
                frames.get_nowait()
            ep.reset()
            bus.emit("state", state="listening")


if __name__ == "__main__":
    main()
