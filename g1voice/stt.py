"""Two Whisper models: stock turbo (language ID + ru/en) and Kazakh fine-tune."""
import numpy as np
from faster_whisper import WhisperModel
import ctranslate2

from . import config as C


def _device():
    return ("cuda", "float16") if ctranslate2.get_cuda_device_count() > 0 else ("cpu", "int8")


class STT:
    def __init__(self):
        dev, ct = _device()
        print(f"[stt] device={dev} compute={ct}", flush=True)
        self.generic = WhisperModel(str(C.STT_GENERIC), device=dev, compute_type=ct)
        self.kk = WhisperModel(str(C.STT_KK), device=dev, compute_type=ct)

    def detect(self, audio: np.ndarray) -> str:
        _, _, probs = self.generic.detect_language(audio)
        best = {l: p for l, p in probs if l in C.LANGS}
        return max(best, key=best.get) if best else "en"

    def transcribe(self, audio: np.ndarray, lang: str = None):
        """`lang` skips detection (used by the benchmark)."""
        lang = lang or self.detect(audio)
        model = self.kk if lang == "kk" else self.generic
        segs, _ = model.transcribe(
            audio, language=lang, beam_size=1, vad_filter=False,
            condition_on_previous_text=False, without_timestamps=True,
        )
        return lang, " ".join(s.text.strip() for s in segs).strip()

    def warmup(self):
        z = np.zeros(C.SAMPLE_RATE, np.float32)
        self.transcribe(z)
        list(self.kk.transcribe(z, language="kk", beam_size=1)[0])
