"""TTS (Piper or Supertonic), one voice per language, plus text language routing."""
import re

from lingua import Language, LanguageDetectorBuilder
from piper import PiperVoice, SynthesisConfig

from . import config as C

_LANGS = {"kk": Language.KAZAKH, "ru": Language.RUSSIAN, "en": Language.ENGLISH}
_REV = {v: k for k, v in _LANGS.items()}
_KK_ONLY = re.compile("[әғқңөұүһі]", re.IGNORECASE)     # letters Russian does not have
_CYRILLIC = re.compile("[а-яёәғқңөұүһі]", re.IGNORECASE)
_UNSPOKEN = re.compile("[*_#`~|<>\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")


def clean(text: str) -> str:
    """Drop markdown marks and emoji the voices would read out or stumble on."""
    return " ".join(_UNSPOKEN.sub(" ", text).split())


class TTS:
    def __init__(self):
        self.supertonic = None
        self.voices = {lang: self._load(spec, lang) for lang, spec in C.VOICES.items()}
        self.det = LanguageDetectorBuilder.from_languages(*_LANGS.values()).build()

    def _load(self, spec: str, lang: str):
        """Returns a function text -> iterable of (float32 mono audio, sample_rate)."""
        if spec.startswith("supertonic:"):
            if self.supertonic is None:
                from supertonic import TTS as Supertonic
                self.supertonic = Supertonic(model_dir=C.TTS_DIR / "supertonic-3")
            engine, style = self.supertonic, self.supertonic.get_voice_style(spec.split(":", 1)[1])
            if lang == "kk":
                raise SystemExit("Supertonic has no Kazakh; use a Piper voice for kk")

            def run(text):
                audio, _ = engine.synthesize(text, style, lang=lang, total_steps=C.SUPERTONIC_STEPS)
                yield audio.reshape(-1), engine.sample_rate
        else:
            path, _, speaker = spec.partition("#")
            voice = PiperVoice.load(str(C.TTS_DIR / path))
            cfg = SynthesisConfig(speaker_id=int(speaker)) if speaker else None

            def run(text):
                for ch in voice.synthesize(text, cfg):
                    yield ch.audio_float_array, ch.sample_rate
        return run

    def guess_lang(self, text: str, default: str) -> str:
        """Script decides first; short sentences are too little for the statistical detector."""
        cyr = len(_CYRILLIC.findall(text))
        if not cyr:
            return "en" if re.search("[a-z]", text, re.IGNORECASE) else default
        if len(_KK_ONLY.findall(text)) > 0.04 * cyr:    # a lone Kazakh name stays Russian
            return "kk"
        if default in ("kk", "ru"):
            return default
        return _REV.get(self.det.detect_language_of(text), "ru")

    def synth(self, text: str, lang: str):
        """Yields (float32 mono audio, sample_rate)."""
        text = clean(text)
        if any(c.isalnum() for c in text):
            yield from self.voices[lang](text)

    def warmup(self):
        for l in self.voices:
            for _ in self.synth("Сәлем" if l == "kk" else "Привет" if l == "ru" else "Hello", l):
                pass
