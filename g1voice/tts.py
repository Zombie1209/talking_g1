"""Piper TTS, one voice per language, plus text language routing."""
from lingua import Language, LanguageDetectorBuilder
from piper import PiperVoice

from . import config as C

_LANGS = {"kk": Language.KAZAKH, "ru": Language.RUSSIAN, "en": Language.ENGLISH}
_REV = {v: k for k, v in _LANGS.items()}


class TTS:
    def __init__(self):
        self.voices = {k: PiperVoice.load(str(p)) for k, p in C.VOICES.items()}
        self.det = LanguageDetectorBuilder.from_languages(*_LANGS.values()).build()

    def guess_lang(self, text: str, default: str) -> str:
        l = self.det.detect_language_of(text)
        return _REV.get(l, default)

    def synth(self, text: str, lang: str):
        """Yields (float32 mono audio, sample_rate)."""
        v = self.voices[lang]
        for ch in v.synthesize(text):
            yield ch.audio_float_array, ch.sample_rate

    def warmup(self):
        for l in self.voices:
            for _ in self.synth("Сәлем" if l == "kk" else "Привет" if l == "ru" else "Hello", l):
                pass
