"""Write numbers as Kazakh words for speech synthesis."""
import re

_ONES = ("нөл", "бір", "екі", "үш", "төрт", "бес", "алты", "жеті", "сегіз", "тоғыз")
_TENS = ("", "он", "жиырма", "отыз", "қырық", "елу", "алпыс", "жетпіс", "сексен", "тоқсан")
_SCALES = ("", "мың", "миллион", "миллиард", "триллион")
# Keep model names and dotted version strings intact. A single period or comma
# between digits is a decimal separator, while trailing punctuation stays outside.
_NUMBER = re.compile(r"(?<!\w)(?<![0-9][.,])([−-]?)([0-9]+)(?:[.,]([0-9]+))?(%|\s*°[CcСс]?)?(?!\w|[.,][0-9])")


def _digits(text: str) -> str:
    return " ".join(_ONES[int(digit)] for digit in text)


def _integer(text: str) -> str:
    if len(text) > 3 * len(_SCALES) or (len(text) > 1 and text.startswith("0")):
        return _digits(text)
    number = int(text)
    groups = []
    for scale in _SCALES:
        number, group = divmod(number, 1000)
        if group:
            hundreds, rest = divmod(group, 100)
            tens, ones = divmod(rest, 10)
            words = []
            if hundreds:
                words.extend((_ONES[hundreds], "жүз"))
            if tens:
                words.append(_TENS[tens])
            if ones:
                words.append(_ONES[ones])
            if scale:
                words.append(scale)
            groups.append(" ".join(words))
        if not number:
            break
    return " ".join(reversed(groups)) or _ONES[0]


def _speak(match: re.Match) -> str:
    sign, whole, fraction, unit = match.groups()
    words = _integer(whole)
    if fraction is not None:
        words += " үтір " + _digits(fraction)
    if sign:
        words = "минус " + words
    if unit == "%":
        words += " пайыз"
    elif unit and "°" in unit:
        words += " градус"
    return words


def spell_numbers(text: str) -> str:
    return _NUMBER.sub(_speak, text)
