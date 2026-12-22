"""TTS (Piper or Supertonic), one voice per language, plus text language routing."""
import re

import numpy as np
from lingua import Language, LanguageDetectorBuilder
from piper import PiperVoice, SynthesisConfig

from . import config as C
from .kk_numbers import spell_numbers

_LANGS = {"kk": Language.KAZAKH, "ru": Language.RUSSIAN, "en": Language.ENGLISH}
_REV = {v: k for k, v in _LANGS.items()}
_KK_ONLY = re.compile("[әғқңөұүһі]", re.IGNORECASE)     # letters Russian does not have
_CYRILLIC = re.compile("[а-яёәғқңөұүһі]", re.IGNORECASE)
_UNSPOKEN = re.compile("[*_#`~|<>\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")
_COMMA_BREAK = re.compile(r"(?<=,)\s+")
_KK_PRONUNCIATIONS = {
    "unitree": "Юнитри",
    "g1": "джи бір",
    "jetson": "Джетсон",
    "orin": "Орин",
    "qwen": "Куэн",
    "kazllm": "каз эл эл эм",
    "gigaam": "гигаэм",
    "whisper": "уиспер",
    "piper": "пайпер",
    "tts": "ти ти эс",
    "stt": "эс ти ти",
    "llm": "эл эл эм",
    "gpt": "джи пи ти",
    "api": "эй пи ай",
    "cpu": "си пи ю",
    "gpu": "джи пи ю",
    "cuda": "куда",
    "usb": "ю эс би",
    "ssh": "эс эс эйч",
    "ai": "эй ай",
    "wi-fi": "вай фай",
    "wifi": "вай фай",
    "bluetooth": "блютуз",
    "python": "пайтон",
    "linux": "линукс",
    "google": "гугл",
    "youtube": "ютуб",
}
_KK_LATIN_TERMS = re.compile(r"\b(?:" + "|".join(map(re.escape, _KK_PRONUNCIATIONS)) + r")\b", re.I)
_LATIN_WORD = re.compile(r"[A-Za-z]+")
_CYRILLIC_PHRASE = re.compile(r"([а-яёәғқңөұүһі]+(?:[\s'-]+[а-яёәғқңөұүһі]+)*)", re.I)
_LATIN_DIGRAPHS = (
    ("sh", "ш"), ("ch", "ч"), ("zh", "ж"), ("kh", "х"), ("ph", "ф"),
    ("th", "з"), ("ts", "ц"), ("qu", "ку"), ("ck", "к"), ("oo", "у"), ("ee", "и"),
)
_LATIN_SINGLE = str.maketrans({
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г",
    "h": "х", "i": "и", "j": "дж", "k": "к", "l": "л", "m": "м", "n": "н",
    "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "w": "у", "x": "кс", "y": "й", "z": "з",
})


def kazakh_pronunciation(text: str) -> str:
    return _KK_LATIN_TERMS.sub(lambda m: _KK_PRONUNCIATIONS[m[0].lower()], text)


def _transliterate_latin(text: str) -> str:
    """Fallback phonetic transliteration so Piper kk does not silently drop unknown Latin words."""
    def conv(match: re.Match) -> str:
        w = match[0].lower()
        for src, dst in _LATIN_DIGRAPHS:
            w = w.replace(src, dst)
        return w.translate(_LATIN_SINGLE)
    return _LATIN_WORD.sub(conv, text)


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
            cfg = SynthesisConfig(speaker_id=int(speaker)) if speaker else SynthesisConfig()

            def run(text):
                for ch in voice.synthesize(text, cfg):
                    yield ch.audio_float_array, ch.sample_rate

            pacing = C.PIPER_PACING.get(spec)
            if pacing:
                length_scale, comma_pause_ms = pacing
                cfg.length_scale = length_scale
                if comma_pause_ms > 0:
                    rate = voice.config.sample_rate
                    pause = np.zeros(round(rate * comma_pause_ms / 1000), dtype=np.float32)

                    def run_with_pauses(text):
                        for phrase in _COMMA_BREAK.split(text):
                            yield from run(phrase)
                            if phrase.endswith(","):
                                yield pause, rate

                    return run_with_pauses
        return run

    def guess_lang(self, text: str, default: str) -> str:
        """Script decides first; short sentences are too little for the statistical detector."""
        if default == "kk":
            # Keep Kazakh replies on the Kazakh voice so Latin/foreign chunks don't switch speakers.
            return "kk"
        cyr = len(_CYRILLIC.findall(text))
        if not cyr:
            return "en" if re.search("[a-z]", text, re.IGNORECASE) else default
        if len(_KK_ONLY.findall(text)) > 0.04 * cyr:    # a lone Kazakh name stays Russian
            return "kk"
        if default == "ru":
            return default
        return _REV.get(self.det.detect_language_of(text), "ru")

    def synth(self, text: str, lang: str):
        """Yields (float32 mono audio, sample_rate)."""
        text = clean(text)
        if lang == "kk":
            text = _transliterate_latin(spell_numbers(kazakh_pronunciation(text)))
        if any(c.isalnum() for c in text):
            yield from self.voices[lang](text)

    def speech_chunks(self, text: str, default: str):
        """Keep Cyrillic quotes out of Piper's English voice."""
        if default == "en" and _LATIN_WORD.search(text) and _CYRILLIC.search(text):
            for part in _CYRILLIC_PHRASE.split(text):
                if any(c.isalnum() for c in part):
                    yield part.strip(), self.guess_lang(part, default)
        else:
            yield text, self.guess_lang(text, default)

    def warmup(self):
        for l in self.voices:
            for _ in self.synth("Сәлем" if l == "kk" else "Привет" if l == "ru" else "Hello", l):
                pass
