"""Whisper language detection and ru/en, GigaAM for Kazakh with a Whisper fallback.

One encoder pass costs about 0.6 s on the Orin, so the encoding used for language ID is reused
for ru/en decoding. Utterances are under 30 s (one Whisper window), which keeps this simple.
"""
import re
import zlib

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer
import ctranslate2

from . import config as C

# Stock Whisper often hears short Kazakh as a related language.
_TURKIC = ("tr", "tt", "uz", "az", "ba", "tk")
_KAZAKH = re.compile("[әғқңөұүһі]", re.I)
_CYRILLIC = re.compile("[а-яёәғқңөұүһі]", re.I)
_MIXED_WORD = re.compile(r"[a-z][а-яёәғқңөұүһі]|[а-яёәғқңөұүһі][a-z]", re.I)


def _load_gigaam():
    if C.KK_STT not in ("auto", "gigaam", "whisper"):
        raise ValueError("G1_KK_STT must be auto, gigaam or whisper")
    if C.KK_STT == "whisper":
        return None
    model, tokens = C.GIGAAM_DIR / "model.int8.onnx", C.GIGAAM_DIR / "tokens.txt"
    try:
        import sherpa_onnx
        if not (model.is_file() and tokens.is_file()):
            raise FileNotFoundError(C.GIGAAM_DIR)
    except (ImportError, FileNotFoundError) as e:
        if C.KK_STT == "gigaam":
            raise
        print(f"[stt] using Whisper only: {e}", flush=True)
        return None
    print("[stt] Kazakh GigaAM multilingual (int8, CPU)", flush=True)
    return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(model), tokens=str(tokens), num_threads=4, provider="cpu")


def _device():
    return ("cuda", "float16") if ctranslate2.get_cuda_device_count() > 0 else ("cpu", "int8")


class STT:
    def __init__(self):
        dev, ct = _device()
        print(f"[stt] device={dev} compute={ct}", flush=True)
        self.generic = WhisperModel(str(C.STT_GENERIC), device=dev, compute_type=ct)
        self.kk = WhisperModel(str(C.STT_KK), device=dev, compute_type=ct)
        self.gigaam = _load_gigaam()

    @staticmethod
    def _encode(model, audio):
        return model.encode(pad_or_trim(model.feature_extractor(audio)[..., :-1]))

    def _probs(self, enc) -> dict:
        """Probability of each supported language, related Turkic ones counted as Kazakh."""
        raw = {tok[2:-2]: p for tok, p in self.generic.model.detect_language(enc)[0]}
        p = {lang: raw.get(lang, 0.0) for lang in C.LANGS}
        p["kk"] += sum(raw.get(lang, 0.0) for lang in _TURKIC)
        total = sum(p.values()) or 1.0
        return {lang: v / total for lang, v in p.items()}

    @staticmethod
    def _decode(model, enc, audio, lang):
        """Returns (text, average log probability)."""
        tok = Tokenizer(model.hf_tokenizer, True, task="transcribe", language=lang)
        prompt = list(tok.sot_sequence) + [tok.no_timestamps]
        r = model.model.generate(enc, [prompt], beam_size=C.STT_BEAM, max_length=448,
                                 return_scores=True, return_no_speech_prob=True)[0]
        ids = r.sequences_ids[0]
        text = tok.decode(ids).strip()
        score = r.scores[0] * len(ids) / (len(ids) + 1)
        # same silence test faster-whisper applies; an empty result must not win a comparison
        if not text or (r.no_speech_prob > 0.6 and score < -1.0):
            return "", float("-inf")
        raw = text.encode()
        if len(raw) > 100 and len(raw) / len(zlib.compress(raw)) > 2.4:
            # stuck repeating: faster-whisper's own loop retries at higher temperatures
            segs, _ = model.transcribe(audio, language=lang, beam_size=C.STT_BEAM,
                                       condition_on_previous_text=False, without_timestamps=True)
            text = " ".join(s.text.strip() for s in segs).strip()
        return text, score

    def transcribe(self, audio: np.ndarray, lang: str = None):
        """Returns (language, text). `lang` skips detection (used by the benchmark)."""
        enc = self._encode(self.generic, audio)
        probs = {} if lang else self._probs(enc)
        lang = lang or max(probs, key=probs.get)

        uncertain = bool(probs) and probs[lang] < C.LID_SURE
        short = len(audio) <= C.SHORT_LID_S * C.SAMPLE_RATE
        if self.gigaam and (lang == "kk" or (probs and (uncertain or short))):
            stream = self.gigaam.create_stream()
            stream.accept_waveform(C.SAMPLE_RATE, audio)
            self.gigaam.decode_streams([stream])
            text = stream.result.text.strip()
            # Code-switching between complete words is valid. Script changes inside a
            # word indicate unreliable spelling from the multilingual character decoder.
            mixed = _MIXED_WORD.search(text)
            if not mixed and _CYRILLIC.search(text) and (lang == "kk" or _KAZAKH.search(text)):
                return "kk", text
            if mixed and uncertain:
                return "kk", self._decode(self.kk, self._encode(self.kk, audio), audio, "kk")[0]

        if uncertain and probs["kk"] >= C.LID_KK_PLAUSIBLE:
            # unsure: let both models try and keep the more confident transcript
            other = max(("ru", "en"), key=probs.get)
            kk_text, kk_score = self._decode(self.kk, self._encode(self.kk, audio), audio, "kk")
            text, score = self._decode(self.generic, enc, audio, other)
            return ("kk", kk_text) if kk_score > score - C.LID_KK_BONUS else (other, text)

        if lang == "kk":
            return lang, self._decode(self.kk, self._encode(self.kk, audio), audio, lang)[0]
        return lang, self._decode(self.generic, enc, audio, lang)[0]

    def warmup(self):
        z = np.zeros(C.SAMPLE_RATE, np.float32)
        self._probs(self._encode(self.generic, z))
        self.transcribe(z, "en")
        self.transcribe(z, "kk")
