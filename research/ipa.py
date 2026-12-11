"""Structural IPA parsing for the E0 corpus. Engine acceptance is separate."""

from dataclasses import dataclass
import unicodedata


# Base letters and diacritics from the IPA chart, plus common affricate ligatures.
BASES = set(
    "abcdefghijklmnopqrstuvwxyzɑɐɒæɓβɔɕçɗɖðʤəɚɛɜɝɞɟʄɡɢʛɣɤɥɦɧħɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɶœ"
    "ɸθɹɺɻɽɾʀʁʂʃʈʧʊʋⱱʌɘʍχʎʏʐʑʒʔʕʡʢʜʦʣʨʥǀǁǂǃ"
)
MARKS = set("̥̬ʰ̹̜̟̠̩̯̈̽˞̤̰̼ʷʲˠˤ̴̝̞̘̙̪̺̻̃ⁿˡ̚ʼˀːˑ̆˥˦˧˨˩̋́̄̀̏̂̌")
TIES = {"͡", "͜"}
STRESS = {"ˈ", "ˌ"}
PUNCTUATION = set(".,;:!?…—|‖‿-()«»\"")


@dataclass(frozen=True)
class Element:
    text: str
    kind: str
    start: int
    stop: int
    bases: tuple[str, ...] = ()
    marks: tuple[str, ...] = ()
    stress: str = ""


def parse_ipa(source):
    text = unicodedata.normalize("NFD", source)
    notation = None
    for left, right, name in (("/", "/", "broad"), ("[", "]", "narrow")):
        if text.startswith(left) and text.endswith(right) and len(text) > 2:
            notation = name
            text = text[1:-1]
            break

    elements = []
    cursor = 0
    while cursor < len(text):
        char = text[cursor]
        start = cursor
        if char == " " or char in PUNCTUATION:
            kind = "space" if char == " " else "punctuation"
            elements.append(Element(char, kind, cursor, cursor + 1))
            cursor += 1
            continue

        stress = char if char in STRESS else ""
        cursor += bool(stress)
        bases, marks = [], []
        while True:
            if cursor == len(text) or text[cursor] not in BASES:
                found = repr(text[cursor]) if cursor < len(text) else "конец строки"
                raise ValueError(f"МФА, позиция {cursor}: ожидался базовый знак, получен {found}")
            bases.append(text[cursor])
            cursor += 1
            while cursor < len(text) and text[cursor] in MARKS:
                marks.append(text[cursor])
                cursor += 1
            if cursor == len(text) or text[cursor] not in TIES:
                break
            cursor += 1
        elements.append(Element(text[start:cursor], "segment", start, cursor,
                                tuple(bases), tuple(marks), stress))
    if not any(element.kind == "segment" for element in elements):
        raise ValueError("В последовательности МФА нет звуковых элементов")
    return text, notation, elements
