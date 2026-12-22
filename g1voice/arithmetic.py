"""Answer explicit integer multiplication and square questions locally."""
import re

from .kk_numbers import _ONES, _SCALES, _TENS, _integer

_INT = r"-?[0-9]{1,12}"
_SYMBOLIC = re.compile(rf"({_INT})\s*[*×]\s*({_INT})\s*(?:=\s*)?[?.]?")
_KK_MULTIPLY = re.compile(
    r"(.+?) көбейтілген (.+?)(?: неше болады| қанша болады| қанша)?"
)
_KK_SQUARE = re.compile(r"(.+?)(?:дің|дың|тің|тың|нің|ның)(?: санының)? квадраты(?: қанша| неше болады)?")
_KK_VALUES = {word: i for i, word in enumerate(_ONES)}
_KK_VALUES.update({word: 10 * i for i, word in enumerate(_TENS) if word})


def _kk_integer(text: str) -> int | None:
    if re.fullmatch(_INT, text):
        return int(text)
    total = group = 0
    for word in text.split():
        if word in _KK_VALUES:
            group += _KK_VALUES[word]
        elif word == "жүз":
            group = (group or 1) * 100
        elif word in _SCALES[1:]:
            total += (group or 1) * 1000 ** _SCALES.index(word)
            group = 0
        else:
            return None
    value = total + group
    if len(str(value)) > 12:
        return None
    canonical = _integer(str(value))
    if text in (canonical, re.sub(r"\bбір (?=жүз\b|мың\b)", "", canonical)):
        return value
    return None


def answer(text: str, lang: str) -> str | None:
    text = " ".join(text.lower().split())
    if match := _SYMBOLIC.fullmatch(text):
        left, right = map(int, match.groups())
    elif lang == "kk":
        question = text.removeprefix("ал ").removeprefix("енді ").rstrip("?.!")
        if match := _KK_SQUARE.fullmatch(question):
            left = right = _kk_integer(match[1])
        elif match := _KK_MULTIPLY.fullmatch(question):
            left, right = map(_kk_integer, match.groups())
        else:
            return None
        if left is None or right is None:
            return None
    else:
        return None
    prefix = {"kk": "Жауабы", "ru": "Ответ", "en": "The answer is"}
    separator = " " if lang == "en" else ": "
    return f"{prefix[lang]}{separator}{left * right}."
