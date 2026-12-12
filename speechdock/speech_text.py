"""Compare what a clip was meant to say with what a speech-to-text model heard.

Both sides go through the same ``normalize`` first, so differences that are only spelling are not errors:
case and punctuation, numbers written as digits or as words ("2024" and "twenty twenty four"), units
("10 GB" and "ten gigabytes"), contractions, a short list of spellings the speech-to-text model is known to
choose, and words written joined or apart ("healthcare" and "health care"). The result is the share of
words in the intended text that were not heard (0 is a perfect match).
"""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal

UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine".split())}
TEENS = {w: 10 + i for i, w in enumerate("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 20 + 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
SCALES = {"thousand": 1000, "million": 10**6, "billion": 10**9, "trillion": 10**12}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
            "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
            "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "thirtieth": 30, "fortieth": 40,
            "fiftieth": 50, "sixtieth": 60, "seventieth": 70, "eightieth": 80, "ninetieth": 90}

UNIT_WORDS = {
    "gb": "gigabyte", "gigabyte": "gigabyte", "gigabytes": "gigabyte", "mb": "megabyte", "megabyte": "megabyte", "megabytes": "megabyte",
    "kb": "kilobyte", "kilobyte": "kilobyte", "kilobytes": "kilobyte", "tb": "terabyte", "terabyte": "terabyte", "terabytes": "terabyte",
    "gib": "gibibyte", "mib": "mebibyte", "ghz": "gigahertz", "gigahertz": "gigahertz", "mhz": "megahertz", "megahertz": "megahertz",
    "khz": "kilohertz", "kilohertz": "kilohertz", "hz": "hertz", "hertz": "hertz", "km": "kilometer", "kilometer": "kilometer",
    "kilometers": "kilometer", "kilometre": "kilometer", "kilometres": "kilometer", "cm": "centimeter", "centimeter": "centimeter",
    "centimeters": "centimeter", "centimetre": "centimeter", "centimetres": "centimeter", "mm": "millimeter", "millimeter": "millimeter",
    "millimeters": "millimeter", "millimetre": "millimeter", "millimetres": "millimeter", "kg": "kilogram", "kilogram": "kilogram",
    "kilograms": "kilogram", "ms": "millisecond", "millisecond": "millisecond", "milliseconds": "millisecond",
    "percent": "percent", "percentage": "percentage", "watt": "watt", "watts": "watt", "kw": "kilowatt",
    "kilowatt": "kilowatt", "kilowatts": "kilowatt", "volt": "volt", "volts": "volt", "mph": "mph",
    "gbps": "gigabit per second", "mbps": "megabit per second", "dollars": "dollar", "dollar": "dollar",
    "euros": "euro", "euro": "euro", "pounds": "pound", "pound": "pound", "hours": "hour", "hour": "hour", "minutes": "minute",
    "minute": "minute", "seconds": "second", "second": "second", "years": "year", "year": "year", "days": "day", "day": "day",
}
# Spellings that mean the same thing; one is chosen for both sides. Kept short on purpose: a list that grows without
# limit would start to hide real mistakes.
SPELLINGS = {
    "ok": "okay", "alright": "all right", "mr": "mister", "mrs": "missus", "dr": "doctor", "vs": "versus", "etc": "et cetera",
    "colour": "color", "colours": "colors", "behaviour": "behavior", "centre": "center", "centres": "centers", "grey": "gray",
    "organise": "organize", "organised": "organized", "organisation": "organization", "recognise": "recognize",
    "realise": "realize", "analyse": "analyze", "favourite": "favorite", "neighbour": "neighbor", "metre": "meter",
    "litre": "liter", "judgement": "judgment", "whilst": "while", "gonna": "going to", "wanna": "want to", "gotta": "got to",
    "kinda": "kind of", "sorta": "sort of", "cannot": "can not", "tv": "television",
    "dont": "do not", "cant": "can not", "wont": "will not", "isnt": "is not", "doesnt": "does not",
    "neighbours": "neighbors", "behaviours": "behaviors", "favourites": "favorites", "organisations": "organizations",
}
IS_CONTRACTIONS = {"it", "that", "what", "there", "here", "he", "she", "who", "where", "how", "when", "why"}
IRREGULAR = {"won't": "will not", "can't": "can not", "shan't": "shall not", "ain't": "is not", "let's": "let us",
             "y'all": "you all", "o'clock": "oclock", "ma'am": "madam"}
SUFFIXES = (("n't", " not"), ("'re", " are"), ("'ve", " have"), ("'ll", " will"), ("'m", " am"), ("'d", " would"))

_TOKEN = re.compile(r"\d+(?:\.\d+)?(?:st|nd|rd|th)?|[a-z]+(?:'[a-z]+)*")


def _tokens(text: str) -> list[str]:
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u00a0", " ")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,000 -> 1000
    text = re.sub(r"\$\s?(\d+(?:\.\d+)?)", r"\1 dollars", text)
    text = re.sub(r"(\d)\s*%", r"\1 percent", text)
    text = text.replace("%", " percent ").replace("&", " and ").replace("+", " plus ")
    text = re.sub(r"\b(?:[a-z]\.){2,}", lambda m: m.group().replace(".", ""), text)  # u.s. -> us
    return _TOKEN.findall(text)  # "10gb" is the two tokens "10" and "gb"


def _expand(token: str) -> list[str]:
    if token in IRREGULAR:
        return IRREGULAR[token].split()
    if "'" in token:
        for suffix, replacement in SUFFIXES:
            if token.endswith(suffix):
                stem = token[: -len(suffix)]
                return (stem + replacement).split() if stem else replacement.split()
        stem, _, tail = token.partition("'")
        if tail == "s":
            return [stem, "is"] if stem in IS_CONTRACTIONS else [stem]  # possessive: the 's adds no word
        return [stem + tail]
    return [token]


def _read_number(tokens: list[str], start: int) -> tuple[int, int, bool] | None:
    """A number written in words at ``start``: (value, next index, is_ordinal)."""
    total = current = 0
    index = start
    last = None  # unit teen tens hundred scale
    previous_scale = None
    ordinal = False
    seen = False
    while index < len(tokens):
        word = tokens[index]
        if word == "and" and last in ("hundred", "scale") and index + 1 < len(tokens) and (
                tokens[index + 1] in UNITS or tokens[index + 1] in TEENS or tokens[index + 1] in TENS or tokens[index + 1] in ORDINALS):
            index += 1
            continue
        if word in UNITS and last in (None, "tens", "hundred", "scale") and not (word == "zero" and seen):
            if last == "tens" and current % 10:
                break
            current += UNITS[word]
            last = "unit"
        elif word in TEENS and last in (None, "hundred", "scale"):
            current += TEENS[word]
            last = "teen"
        elif word in TENS and last in (None, "hundred", "scale"):
            current += TENS[word]
            last = "tens"
        elif word in ORDINALS:
            value = ORDINALS[word]
            allowed = (None, "tens", "hundred", "scale") if value < 10 else (None, "hundred", "scale")
            if last not in allowed or (last == "tens" and current % 10):
                break
            current += value
            ordinal = True
            last = "unit"
            seen = True
            index += 1
            break
        elif word == "hundred" and last in ("unit",) and current < 10 and current > 0:
            current *= 100
            last = "hundred"
        elif word in SCALES and last in ("unit", "teen", "tens", "hundred") and (previous_scale is None or SCALES[word] < previous_scale):
            total += current * SCALES[word]
            current = 0
            previous_scale = SCALES[word]
            last = "scale"
        else:
            break
        seen = True
        index += 1
    if not seen:
        return None
    return total + current, index, ordinal


def _merge_years(items: list[tuple[str, bool]]) -> list[str]:
    """Two spoken numbers in a row that are each 10 to 99 are one year: "twenty twenty four" is 2024."""
    out: list[str] = []
    i = 0
    while i < len(items):
        token, spoken = items[i]
        if spoken and token.isdigit() and 10 <= int(token) <= 99 and i + 1 < len(items):
            nxt, nxt_spoken = items[i + 1]
            if nxt_spoken and nxt.isdigit() and 10 <= int(nxt) <= 99:
                out.append(str(int(token) * 100 + int(nxt)))
                i += 2
                continue
        out.append(token)
        i += 1
    return out


def normalize(text: str) -> list[str]:
    """The words of ``text`` in a form that does not depend on how they were written."""
    words: list[str] = []
    for token in _tokens(text):
        words.extend(_expand(token))
    items: list[tuple[str, bool]] = []  # (token, written as number words)
    i = 0
    while i < len(words):
        word = words[i]
        match = re.fullmatch(r"(\d+(?:\.\d+)?)(st|nd|rd|th)", word)
        if match:
            items.append((f"{match.group(1)}th", False))
            i += 1
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?", word) and i + 1 < len(words) and words[i + 1] in SCALES:
            items.append((str(int(Decimal(word) * SCALES[words[i + 1]])), False))  # "8 billion" reads as "eight billion"
            i += 2
            continue
        found = _read_number(words, i)
        if found:
            value, nxt, ordinal = found
            text_value = str(value)
            if ordinal:
                items.append((f"{text_value}th", False))
            else:
                digits = []
                j = nxt
                if j < len(words) and words[j] == "point" and j + 1 < len(words) and words[j + 1] in UNITS:
                    j += 1
                    while j < len(words) and words[j] in UNITS:
                        digits.append(str(UNITS[words[j]]))
                        j += 1
                    text_value += "." + "".join(digits)
                    nxt = j
                    if nxt < len(words) and words[nxt] in SCALES:
                        text_value = str(int(Decimal(text_value) * SCALES[words[nxt]]))  # "one point five million"
                        nxt += 1
                items.append((text_value, not digits))
            i = nxt
            continue
        items.append((word, False))
        i += 1
    out: list[str] = []
    for word in _merge_years(items):
        if re.fullmatch(r"\d+\.\d+", word):
            word = word.rstrip("0").rstrip(".")  # "3.40" and "three point four" are the same number
        mapped = UNIT_WORDS.get(word) or SPELLINGS.get(word)
        out.extend(mapped.split() if mapped else [word])
    return out


def _distance(reference: list[str], heard: list[str]) -> int:
    """Word edit distance where a word heard as two (or two as one) counts as right when the letters agree."""
    n, m = len(reference), len(heard)
    previous = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        previous[i][0] = i
    for j in range(m + 1):
        previous[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = min(previous[i - 1][j] + 1, previous[i][j - 1] + 1, previous[i - 1][j - 1] + (reference[i - 1] != heard[j - 1]))
            for k in (2, 3):
                if i >= k and "".join(reference[i - k:i]) == heard[j - 1]:
                    best = min(best, previous[i - k][j - 1])
                if j >= k and "".join(heard[j - k:j]) == reference[i - 1]:
                    best = min(best, previous[i - 1][j - k])
            previous[i][j] = best
    return previous[n][m]


def word_error_rate(intended: str, heard: str) -> float:
    """The share of the intended words that were not heard, 0 to 1 (more than 1 only if much extra was heard, capped)."""
    reference, hypothesis = normalize(intended), normalize(heard)
    if not reference:
        return 1.0  # nothing to compare against: a clip is never certified by an empty reference
    return min(1.0, _distance(reference, hypothesis) / len(reference))


def unsupported(text: str) -> str | None:
    """Why ``text`` cannot be narrated, or None. Only English is supported for now: the word check reads English
    words, and text in another script would be dropped by it and could never be told apart from silence."""
    for char in text:
        if char.isalpha() and not (unicodedata.name(char, "").startswith("LATIN")):
            return "Only English text is supported for now; this text has letters from another alphabet"
    if not normalize(text):
        return "The text has no words to read aloud"
    return None
