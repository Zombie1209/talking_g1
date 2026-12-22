"""Mic -> VAD -> STT -> LLM (streaming) -> TTS -> speaker."""
import json
import queue
import time

import numpy as np

from . import config as C
from .arithmetic import answer as arithmetic_answer
from .audio import Mic, Player, choose_devices, list_devices
from .llm import build_messages, sentences, stream_chat
from .stt import STT
from .tts import TTS
from .vad import Endpointer
from .web import bus


def switch(mic, player, want: dict):
    """Apply a device choice from the dashboard or startup; falls back to the browser if it fails."""
    for key, dev in (("input", mic), ("output", player)):
        new = want.get(key)
        if new and new != dev.id:
            try:
                dev.open(new)
            except Exception as e:          # PortAudio and OS errors: stay running
                print(f"[audio] cannot open {new}: {e}", flush=True)
                bus.emit("log", text=f"cannot open {new}: {e}")
                dev.open("browser")
    bus.emit("devices", input=mic.id, output=player.id, mic_auto_gain=C.MIC_MIN_DBFS is None)
    print(f"[audio] input={mic.id} output={player.id}", flush=True)


def main():
    print("[init] loading models...", flush=True)
    stt, tts, ep = STT(), TTS(), Endpointer()
    stt.warmup(); tts.warmup()
    history = []
    mic, player = Mic(), Player()
    want_mic, want_spk = choose_devices()

    bus.list_devices = list_devices
    bus.on_audio = mic.feed_browser
    bus.serve(port=C.WEB_PORT)
    switch(mic, player, {"input": want_mic, "output": want_spk})
    print(f"[ready] dashboard: http://127.0.0.1:{C.WEB_PORT}  -  speak (Ctrl+C to quit)", flush=True)
    bus.emit("state", state="listening")
    hearing, level, last_level = False, 0.0, 0.0
    try:
        while True:
            if not bus.requests.empty():
                want = bus.requests.get()
                switch(mic, player, want)
                try:
                    C.DEVICE_FILE.write_text(json.dumps({"input": mic.id, "output": player.id}))
                except OSError as e:
                    print(f"[audio] choice not saved: {e}", flush=True)
                ep.reset()
                hearing = False
                bus.emit("state", state="listening")
            try:
                f = mic.frames.get(timeout=0.2)
            except queue.Empty:
                continue
            level = max(level, float(np.abs(f).max()))
            if time.monotonic() - last_level > 0.2:
                bus.emit("level", v=level)
                level, last_level = 0.0, time.monotonic()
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
            calculation = arithmetic_answer(text, lang)
            bus.emit("state", state="thinking")
            bus.emit("bot_start")
            reply, first, ttft, ntok, tstart, tlast = [], True, None, 0, None, None

            def tokens():
                nonlocal ttft, ntok, tstart, tlast
                for tok in (calculation,) if calculation is not None else stream_chat(msgs):
                    if ttft is None:
                        ttft, tstart = time.monotonic() - t1, time.monotonic()
                    ntok += 1
                    tlast = time.monotonic()
                    bus.emit("token", t=tok)
                    yield tok

            try:
                for sent in sentences(tokens()):
                    for spoken, sl in tts.speech_chunks(sent, lang):
                        for audio_chunk, sr in tts.synth(spoken, sl):
                            if first:
                                lat = time.monotonic() - t0
                                print(f"[latency] first audio {lat:.2f}s after speech end", flush=True)
                                bus.emit("latency", s=lat)
                                bus.emit("state", state="speaking")
                                first = False
                            player.put(audio_chunk, sr)
                        print(f"[bot/{sl}] {spoken}", flush=True)
                        bus.emit("sentence", lang=sl, text=spoken)
                    reply.append(sent)
            except OSError as e:        # LLM server down or timed out: stay alive
                print(f"[error] reply failed: {e}", flush=True)
                bus.emit("log", text=f"reply failed: {e}")
            dt = tlast - tstart if tlast else 0       # LLM time only, not TTS after the last token
            bus.emit("bot_end", ttft=ttft, tps=(ntok - 1) / dt if dt > 0 and ntok > 1 else None)
            if reply:
                history.append({"role": "assistant", "content": " ".join(reply)})
            else:
                history.pop()
            del history[:-2 * C.HISTORY_TURNS]
            while player.busy:
                time.sleep(0.05)
            mic.drain()                     # drop audio captured while speaking
            ep.reset()
            bus.emit("state", state="listening")
    finally:
        mic.close()
        player.close()


if __name__ == "__main__":
    main()
