"""Streaming Silero VAD (ONNX, CPU) with utterance endpointing."""
from collections import deque

import numpy as np
import onnxruntime as ort
import faster_whisper
from pathlib import Path

from . import config as C

_MODEL = Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx"


class StreamingVAD:
    def __init__(self):
        o = ort.SessionOptions()
        o.intra_op_num_threads = o.inter_op_num_threads = 1
        self.s = ort.InferenceSession(str(_MODEL), sess_options=o, providers=["CPUExecutionProvider"])
        self.reset_state()

    def reset_state(self):
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros((1, 1, 128), np.float32)
        self.ctx = np.zeros(64, np.float32)

    def prob(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.ctx, frame])[None].astype(np.float32)
        out, self.h, self.c = self.s.run(None, {"input": x, "h": self.h, "c": self.c})
        self.ctx = frame[-64:]
        return float(out.reshape(-1)[0])


class Endpointer:
    """Feed 32 ms frames; returns a float32 utterance array when speech ends, else None."""

    def __init__(self):
        self.vad = StreamingVAD()
        ms = 1000 * C.FRAME / C.SAMPLE_RATE
        self.end_frames = int(C.END_SILENCE_MS / ms)
        self.min_frames = int(C.MIN_SPEECH_MS / ms)
        self.max_frames = int(C.MAX_UTTERANCE_S * 1000 / ms)
        self.pre = deque(maxlen=int(C.PRE_ROLL_MS / ms))
        if C.MIC_MIN_DBFS is not None and not -100 <= C.MIC_MIN_DBFS < 0:
            raise ValueError("G1_MIC_MIN_DBFS must be between -100 and 0 (exclusive of 0)")
        self.min_rms = 10 ** (C.MIC_MIN_DBFS / 20) if C.MIC_MIN_DBFS is not None else None
        self.keep_tail = round(160 / ms)
        self.reset()

    def reset(self):
        self.vad.reset_state()
        self.buf, self.active, self.silence, self.speech = [], False, 0, 0
        self.pre.clear()

    def push(self, frame: np.ndarray):
        p = self.vad.prob(frame)
        speech = p >= C.VAD_THRESHOLD
        if speech and self.min_rms is not None:
            speech = np.sqrt(np.mean(frame * frame)) >= self.min_rms
        if not self.active:
            self.pre.append(frame)
            if speech:
                self.active, self.silence, self.speech = True, 0, 1
                self.buf = list(self.pre)
            return None
        self.buf.append(frame)
        if speech:
            self.speech += 1
            self.silence = 0
        else:
            self.silence += 1
        if self.silence >= self.end_frames or len(self.buf) >= self.max_frames:
            audio = np.concatenate(self.buf)
            if self.min_rms is not None and self.silence > self.keep_tail:
                # Keep soft syllables within the turn and a short tail after
                # the last loud speech frame. Silence distant speech after it.
                audio[-(self.silence - self.keep_tail) * C.FRAME:] = 0
            ok = self.speech >= self.min_frames
            self.reset()
            return audio if ok else None
        return None
