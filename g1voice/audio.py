"""Microphone and speaker selection. Device ids:

    browser           the mic/speakers of whoever has the dashboard open
    pulse:<name>      a PulseAudio source or sink ("pulse:" = default sink)
    alsa:<name>       a capture device opened directly through PortAudio (needed for some USB headsets)
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time

import numpy as np
import sounddevice as sd
from scipy.signal import butter, resample_poly, sosfilt

from . import config as C
from .web import bus

_K = C.HW_RATE // C.SAMPLE_RATE      # capture at 48 kHz and decimate; direct 16 kHz capture gave noise


def _pactl(kind):
    """[(name, label)] of PulseAudio sources or sinks."""
    try:
        out = subprocess.run(["pactl", "list", kind], capture_output=True, text=True, timeout=5,
                             env={"LANG": "C", "PATH": "/usr/bin:/bin", **_pulse_env()}).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    found, name = [], None
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("Name:"):
            name = line.split(None, 1)[1]
        elif line.startswith("Description:") and name:
            if not name.endswith(".monitor"):
                found.append((name, line.split(None, 1)[1]))
            name = None
    return found


def _pulse_env():
    return {k: os.environ[k] for k in ("HOME", "XDG_RUNTIME_DIR", "PULSE_SERVER") if k in os.environ}


def _alsa_inputs():
    """USB and other add-on capture devices. Listed in a child process so hot-plugged ones show up
    without disturbing an open stream. The Jetson's internal routing devices are left out."""
    code = ("import sounddevice as sd, json; print(json.dumps([d['name'] for d in sd.query_devices() "
            "if d['max_input_channels'] > 0 and '(hw:' in d['name'] and 'Jetson' not in d['name']]))")
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
        return [n.split(" (hw:")[0].rstrip(": -") for n in json.loads(out.stdout)]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []


def list_devices():
    browser = [{"id": "browser", "label": "This browser"}]
    inputs = [{"id": f"alsa:{n}", "label": f"{n} (direct)"} for n in _alsa_inputs()]
    inputs += [{"id": f"pulse:{n}", "label": d} for n, d in _pactl("sources")]
    outputs = [{"id": "pulse:", "label": "Jetson default output"}]
    outputs += [{"id": f"pulse:{n}", "label": d} for n, d in _pactl("sinks")]
    return {"inputs": browser + inputs, "outputs": browser + outputs}


def _match(devices, wanted):
    """Exact id, else the first device whose id or label contains `wanted`."""
    for d in devices:
        if d["id"] == wanted:
            return d["id"]
    for d in devices:
        if wanted and wanted.lower() in (d["id"] + " " + d["label"]).lower():
            return d["id"]
    return None


def choose_devices():
    """Startup choice: saved from the dashboard, then G1_MIC / G1_SPK, then a fallback."""
    try:
        saved = json.loads(C.DEVICE_FILE.read_text())
    except (OSError, ValueError):
        saved = {}
    devs = list_devices()
    mic = (_match(devs["inputs"], C.MIC_DEVICE) if C.MIC_DEVICE else None) \
        or _match(devs["inputs"], saved.get("input")) \
        or _match(devs["inputs"], C.PREFERRED_MIC) or "browser"
    spk = (_match(devs["outputs"], C.SPK_DEVICE) if C.SPK_DEVICE else None) \
        or _match(devs["outputs"], saved.get("output")) \
        or ("browser" if mic == "browser" else "pulse:")
    return mic, spk


class Mic:
    """Puts 16 kHz float32 frames of C.FRAME samples on `self.frames`."""

    def __init__(self):
        self.frames = queue.Queue()
        self.id, self.stream, self.proc = None, None, None
        self.lock = threading.Lock()
        self.rest = np.zeros(0, np.float32)
        self.sos = butter(8, 0.45 * C.SAMPLE_RATE, fs=C.HW_RATE, output="sos")

    def open(self, dev: str):
        self.close()
        self.zi = np.zeros((len(self.sos), 2))
        if dev.startswith("alsa:"):
            sd._terminate(); sd._initialize()          # rescan: the device may be newly plugged in
            name = dev[5:]
            index, info = next(((i, d) for i, d in enumerate(sd.query_devices())
                                if name in d["name"] and d["max_input_channels"] > 0), (None, None))
            if info is None:
                raise OSError(f"microphone '{name}' not found")
            self.stream = sd.InputStream(
                samplerate=C.HW_RATE, channels=min(2, info["max_input_channels"]),
                blocksize=C.FRAME * _K, dtype="float32", device=index,
                callback=lambda data, n, t, status: self._hw(data[:, 0]))
            self.stream.start()
        elif dev.startswith("pulse:"):
            self.proc = subprocess.Popen(
                ["parec", "--raw", "--format=s16le", f"--rate={C.HW_RATE}", "--channels=2",
                 "--latency-msec=30", "--client-name=g1voice", f"--device={dev[6:]}"],
                stdout=subprocess.PIPE)
            threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
        elif dev != "browser":
            raise OSError(f"unknown microphone '{dev}'")
        self.id = dev

    def _read(self, proc):
        while True:
            raw = proc.stdout.read(C.FRAME * _K * 4)
            if len(raw) < C.FRAME * _K * 4:
                break
            self._hw(np.frombuffer(raw, np.int16)[::2] / 32768.0)
        if proc is self.proc:
            bus.emit("log", text="microphone stopped; pick another one")

    def _hw(self, x48):
        y, self.zi = sosfilt(self.sos, x48.astype(np.float64), zi=self.zi)
        self.frames.put(y[::_K].astype(np.float32))

    def feed_browser(self, pcm: bytes):
        """16 kHz mono int16 from the dashboard page."""
        if self.id != "browser":
            return
        with self.lock:
            x = np.concatenate([self.rest, np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0])
            n = len(x) // C.FRAME
            for i in range(n):
                self.frames.put(x[i * C.FRAME:(i + 1) * C.FRAME])
            self.rest = x[n * C.FRAME:]

    def drain(self):
        while not self.frames.empty():
            self.frames.get_nowait()

    def close(self):
        self.id = None
        if self.stream:
            self.stream.close()
            self.stream = None
        if self.proc:
            proc, self.proc = self.proc, None
            proc.kill()
            proc.wait()
        self.rest = np.zeros(0, np.float32)
        self.drain()


class Player:
    """Plays on a PulseAudio sink through a persistent `pacat`, or sends the audio to the browser.
    `busy` stays True until everything queued has had time to play."""

    def __init__(self):
        self.id, self.proc, self.end = None, None, 0.0

    def open(self, dev: str):
        self.close()
        if dev.startswith("pulse:"):
            cmd = ["pacat", "--playback", "--raw", "--format=s16le", f"--rate={C.HW_RATE}",
                   "--channels=2", "--latency-msec=60", "--client-name=g1voice"]
            if dev[6:]:
                cmd.append(f"--device={dev[6:]}")
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        elif dev != "browser":
            raise OSError(f"unknown speaker '{dev}'")
        self.id = dev

    def put(self, audio, sr):
        self.end = max(self.end, time.monotonic()) + len(audio) / sr
        if self.id == "browser":
            bus.send_audio((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes(), sr)
            return
        out = resample_poly(audio, C.HW_RATE, sr)
        pcm = (np.clip(out, -1, 1) * 32767).astype(np.int16)
        try:
            self.proc.stdin.write(np.repeat(pcm[:, None], 2, axis=1).tobytes())
            self.proc.stdin.flush()
        except BrokenPipeError:       # pacat died (PulseAudio restart, device unplugged)
            bus.emit("log", text="speaker output failed; reopening")
            self.open(self.id)

    @property
    def busy(self):
        tail = 0.8 if self.id == "browser" else 0.3      # the browser adds network and buffer delay
        return time.monotonic() < self.end + tail

    def close(self):
        if self.proc:
            self.proc.kill()
            self.proc.wait()
            self.proc = None
        self.end = 0.0
