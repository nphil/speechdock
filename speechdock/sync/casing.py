"""Ordinary capitalisation for subtitles typed in capitals (broadcast captions), and small slips of case.

Only letter case, broken apostrophes and a missing space after a full stop change; words, their order and cue times
never do. How a word is written comes from, in this order: the same word at the same place in the video's own English
track, how the video's own track and the show's other subtitles write it, and how the rest of the library writes it.
"""
from __future__ import annotations

import json
import re
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path

from .. import tidy

SHOUTING = 0.6  # share of a file's words in capitals from which the whole file counts as typed in capitals
MIN_WORDS = 50  # fewer words than this say nothing about how a file is typed
CHUNK = 60  # cues aligned with the video's own track at a time
SLACK = 6.0  # seconds that track may be away from the subtitle
PAUSE = 3.0  # seconds without a line after which an unpunctuated sentence is taken to be over

WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*['’]?(?![^\W_])|[^\W_]+", re.UNICODE)
TAG = re.compile(r"<[^>]*>|\{[^}]*\}")
BRACKET = re.compile(r"\[[^\]]*\]|\([^)]*\)")
LABEL = re.compile(r"^(\s*(?:-\s*|>>\s*)?)([A-Z][\w.'’#&-]*(?: [\w.'’#&-]+){0,3}):(?=\s|$)", re.MULTILINE)
# "DON´T", "DON ́T" (a combining accent after a space), "IT`S": the apostrophe of old caption files
ACCENT = re.compile(r"(?<=[^\W\d_]) ?[´`\u0301\u2032](?=[^\W\d_])")
LOOSE_ACCENT = re.compile(r" ?[´\u0301\u2032]")
GLUED = re.compile(r"(?<!www)(?<=[^\W\d_]{2})([.?!])(?=[A-Z][A-Za-z' ])")  # "UNDERSTAND?I can"
MUSIC = re.compile(r"[♪♫♬#¶]")
ELLIPSIS = re.compile(r"\.{2,}|…")
ABBREVIATIONS = frozenset("mr mrs ms dr st jr sr vs prof sgt lt col gen capt det lit etc rev".split())
TITLES = frozenset("mr mrs ms dr prof sgt lt col capt det rev".split())  # a name follows
DETERMINERS = frozenset("a an the this that these those my your his her our their some any no every".split())
ORDINAL = re.compile(r"^\d+(?:st|nd|rd|th|s)$", re.IGNORECASE)
SUFFIXES = ("'s", "'re", "'ll", "'ve", "'d", "'m", "s'", "'")
INFLECTED = re.compile(r"(?:ing|ed|er|est|ly|s|es|in'|able|ness|less|y)$")
# words that are only ever capitalised where a sentence begins
SMALL = frozenset("""and but so because if when what that that's there's then you you're you've you'll your we we're we've we'll our he
he's she she's his her they they're they've their it's just like not is are was were do did don't didn't can can't could would should how
how's why where my me us them this these those or as at for from with about""".split())


def norm(piece: str) -> str:
    return piece.lower().replace("’", "'")


def typed_in_capitals(cues: list[tidy.Cue]) -> bool:
    """Whether most words of the file (sound descriptions and speaker labels aside) are in capitals."""
    up = total = 0
    for cue in cues:
        text = LABEL.sub(" ", BRACKET.sub(" ", TAG.sub(" ", cue.text)))
        for match in WORD.finditer(text):
            piece = match.group()
            if len(piece) > 1 and piece[0].isalpha():
                total += 1
                up += piece.isupper()
    return total >= MIN_WORDS and up / total > SHOUTING


def _capital_i(match: re.Match) -> str:
    """"COMlNG", "l'M": in a file typed in capitals a small L among capitals is an I that was misread."""
    piece = match.group()
    others = [ch for ch in piece if ch.isalpha() and ch != "l"]
    if "l" in piece and (all(ch.isupper() for ch in others) or re.fullmatch(r"l['’](?:m|ll|ve|d)", piece)):
        return "I" + piece[1:] if re.fullmatch(r"l['’].*", piece) else piece.replace("l", "I")
    return piece


def punctuation(text: str) -> str:
    return GLUED.sub(r"\1 ", LOOSE_ACCENT.sub("'", ACCENT.sub("'", text)))


# ------------------------------------------------------------------------------------------------ words in place
@dataclass
class Spot:
    """A word of a cue. ``start``: it begins a sentence; None when the punctuation leaves it open (``guess`` then
    says what is likelier). ``fixed``: letters that are never changed (labels, dotted abbreviations)."""
    cue: int
    a: int
    b: int
    piece: str
    start: bool | None
    guess: bool = False
    fixed: bool = False
    aside: bool = False  # part of a sound description

    @property
    def norm(self) -> str:
        return norm(self.piece).rstrip("'") or norm(self.piece)

    @property
    def begins(self) -> bool:
        return self.guess if self.start is None else self.start


def _between(gap: str, before: str) -> tuple[bool | None, bool]:
    """(start, guess) of the word after ``gap``, which follows the word ``before`` in the same cue."""
    if re.search(r"\n\s*(?:-|>>)", gap) or MUSIC.search(gap) or ">>" in gap:
        return True, True
    rest = ELLIPSIS.sub("", gap)
    if re.search(r"[?!]", rest) or (re.search(r"\.[\"'”’)]*\s", rest + " ") and "." in rest):
        if "?" not in rest and "!" not in rest and (norm(before) in ABBREVIATIONS or (len(before) == 1 and before not in "Ii")):
            return False, False
        return (True, True) if re.search(r"\s", gap) else (False, False)
    if re.search(r"[,:]\s+[\"“]$", rest):
        return True, True
    if ELLIPSIS.search(gap) or "--" in gap or "—" in gap or ":" in gap:
        return None, False
    return False, False


def _across(tail: str, head: str, before: str, pause: float) -> tuple[bool | None, bool]:
    """(start, guess) of a cue's first word, given what the last cue ended on."""
    if re.search(r"^\s*(?:-(?!-)|>>)", head):
        return True, True
    rest = ELLIPSIS.sub("", tail)
    if re.search(r"[.?!]", rest):
        abbreviated = "?" not in rest and "!" not in rest and norm(before) in ABBREVIATIONS
        return (False, False) if abbreviated else (True, True)
    if ELLIPSIS.search(tail) or "--" in tail or "—" in tail:
        return None, not ELLIPSIS.search(head)
    return (None, True) if pause > PAUSE else (False, False)


def spots(cues: list[tidy.Cue]) -> list[Spot]:
    out: list[Spot] = []
    last: tuple[str, str, int] | None = None  # (text after the last spoken word, that word, when its cue ended)
    for index, cue in enumerate(cues):
        text = TAG.sub(lambda m: " " * len(m.group()), cue.text)
        inside = [m.span() for m in BRACKET.finditer(text)]
        labels = [m.span(2) for m in LABEL.finditer(text)]
        plain = list(text)  # what is spoken: descriptions and labels blanked, line breaks kept
        for a, b in inside + [(a, b + 1) for a, b in labels]:
            plain[a:b] = [ch if ch == "\n" else " " for ch in plain[a:b]]
        spoken = "".join(plain)
        previous: re.Match | None = None
        fresh_until: int | None = None
        for match in WORD.finditer(text):
            a, b = match.span()
            piece = match.group()
            dotted = len(piece) == 1 and piece.isalpha() and (
                bool(re.match(r"\.[^\W\d_]", text[b:b + 2])) or bool(re.search(r"[^\W\d_]\.$", text[max(0, a - 2):a])))
            box = next(((x, y) for x, y in inside if x <= a < y), None)
            if any(x <= a < y for x, y in labels):
                out.append(Spot(index, a, b, piece, True, True, True))
                continue
            if box:
                first = fresh_until != box[1]
                fresh_until = box[1]
                out.append(Spot(index, a, b, piece, first, first, dotted, True))
                continue
            if previous is None:
                head = spoken[:a]
                if last is None or MUSIC.search(head) or any(y < a for _, y in labels):
                    start, guess = True, True
                else:
                    start, guess = _across(last[0], head, last[1], (cue.start - last[2]) / 1000)
            elif any(previous.end() <= x < a for x, _ in labels):
                start, guess = True, True
            else:
                start, guess = _between(spoken[previous.end():a], previous.group())
            out.append(Spot(index, a, b, piece, start, guess, dotted))
            previous = match
        if previous is not None:
            last = (spoken[previous.end():], previous.group(), cue.end)
    return out


# ------------------------------------------------------------------------------------------------ how words are written
class Lexicon:
    """How often each word is written each way in places where the case says something (inside a sentence)."""

    def __init__(self, forms: dict[str, Counter] | None = None):
        self.forms: dict[str, Counter] = forms or {}

    def add(self, cues: list[tidy.Cue]) -> None:
        for spot in spots(cues):
            piece = spot.piece.rstrip("'’")
            if spot.fixed or spot.aside or not piece or not piece[0].isalpha():
                continue
            if spot.start is False or (len(piece) > 1 and not piece[1:].islower()):
                self.forms.setdefault(spot.norm, Counter())[piece.replace("’", "'")] += 1

    def form(self, word: str, least: int) -> str | None:
        found = self.forms.get(word)
        if not found or found.total() < least:
            return None
        best, count = found.most_common(1)[0]
        small = found.get(word, 0)
        return word if small and small * 2 >= count else best

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_text(json.dumps({w: dict(c.most_common(3)) for w, c in self.forms.items()}), "utf-8")
        part.replace(path)

    @classmethod
    def load(cls, path: Path) -> Lexicon:
        return cls({w: Counter(c) for w, c in json.loads(path.read_text("utf-8")).items()})

    @classmethod
    def of_files(cls, files: Iterable[Path], most: int | None = None) -> Lexicon:
        """Learned from subtitle files (from ``most`` of them); ones typed in capitals or unreadable teach nothing."""
        out, used = cls(), 0
        for path in files:
            try:
                cues = tidy.parse_srt(tidy.decode(path.read_bytes()))
            except (OSError, ValueError):
                continue
            if not typed_in_capitals(cues):
                out.add(cues)
                used += 1
                if used == most:
                    break
        return out


def _written(word: str, before: str, local: Lexicon, library: Lexicon) -> str:
    """How ``word`` is written inside a sentence, after the word ``before``."""
    if re.match(r"^i(?:'|$)", word):
        return "I" + word[1:]
    if word[0].isdigit():
        return word if ORDINAL.match(word) else word.upper()
    def known(text: str) -> str | None:
        return local.form(text, 2) or library.form(text, 2) or local.form(text, 1)
    if found := known(word):
        return found
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) > len(suffix) + 1:
            stem = word[:-len(suffix)]
            if found := known(stem):
                return found + suffix
    if library.forms and before not in DETERMINERS and "'" not in word and len(word) > 3 and not INFLECTED.search(word):
        return word[0].upper() + word[1:]  # a word nothing in a whole library uses is nearly always a name
    return word


def _aligned(mine: list[Spot], cues: list[tidy.Cue], reference: list[tidy.Cue]) -> dict[int, Spot]:
    """The same words in the video's own track: index in ``mine`` -> that track's word."""
    other = [s for s in spots(reference) if not s.fixed]
    times = [reference[s.cue].start / 1000 for s in other]
    out: dict[int, Spot] = {}
    k = 0
    while k < len(mine):
        first = mine[k].cue
        end = k
        while end < len(mine) and mine[end].cue < first + CHUNK:
            end += 1
        lo = bisect_left(times, cues[first].start / 1000 - SLACK)
        hi = bisect_left(times, cues[mine[end - 1].cue].end / 1000 + SLACK)
        matcher = SequenceMatcher(None, [s.norm for s in mine[k:end]], [s.norm for s in other[lo:hi]], autojunk=False)
        for block in matcher.get_matching_blocks():
            for n in range(block.size):
                out[k + block.a + n] = other[lo + block.b + n]
        k = end
    return out


def recase(cues: list[tidy.Cue], reference: list[tidy.Cue], local: Lexicon, library: Lexicon) -> list[tidy.Cue]:
    """``cues`` (typed in capitals) in ordinary capitalisation. ``reference`` is the video's own track, or empty."""
    cues = [replace(cue, text=WORD.sub(_capital_i, punctuation(cue.text))) for cue in cues]
    mine = spots(cues)
    same = _aligned(mine, cues, reference) if reference else {}
    edits: dict[int, list[tuple[int, int, str]]] = {}
    forms: list[str] = []
    for k, spot in enumerate(mine):
        piece = spot.piece
        twin = same.get(k)
        if spot.fixed or not re.search(r"[^\W\d_]", piece):
            forms.append(piece)
            continue
        tail = "'" if piece[-1] in "'’" and not spot.norm.endswith("'") else ""
        if twin is not None and twin.start is False and not (len(twin.piece) > 1 and twin.piece.isupper()):
            form = norm(twin.piece).rstrip("'") if twin.piece[0].islower() else twin.piece.rstrip("'’")
        else:
            form = _written(spot.norm, mine[k - 1].norm if k else "", local, library)
        begins = spot.begins
        if spot.start is None and twin is not None:
            begins = twin.begins if twin.start is not None else twin.piece[0].isupper()
        title = k > 0 and mine[k - 1].cue == spot.cue and mine[k - 1].norm in TITLES and cues[spot.cue].text[mine[k - 1].b:spot.a].startswith(".")
        if begins or title or (spot.norm in ("mr", "mrs", "ms", "dr") and cues[spot.cue].text[spot.b:spot.b + 1] == "."):
            form = form[0].upper() + form[1:]
        forms.append(form + tail)
    for k in range(len(mine) - 1, -1, -1):
        spot = mine[k]
        if len(spot.piece) == 1 and not spot.fixed and k + 1 < len(mine) and mine[k + 1].cue == spot.cue and not spot.begins \
                and cues[spot.cue].text[spot.b:mine[k + 1].a] == "-" and forms[k + 1][0].lower() == spot.piece.lower():
            forms[k] = forms[k + 1][0]  # a stutter is written like the word it stumbles over: "d-don't", "S-Sam"
        if forms[k] != spot.piece:
            edits.setdefault(spot.cue, []).append((spot.a, spot.b, forms[k]))
    out = list(cues)
    for index, items in edits.items():
        text = cues[index].text
        for a, b, new in sorted(items, reverse=True):
            text = text[:a] + new + text[b:]
        out[index] = replace(cues[index], text=text)
    return out


def touch_up(cues: list[tidy.Cue]) -> list[tidy.Cue]:
    """Slips in a file that is otherwise in ordinary case: broken apostrophes, a sentence that begins small ("Okay.
    fine"), and a small word capitalised inside one ("So You're saying")."""
    cues = [replace(cue, text=punctuation(cue.text)) for cue in cues]
    found = spots(cues)
    edits: dict[int, list[tuple[int, str]]] = {}
    for k, spot in enumerate(found):
        if spot.fixed or k == 0 or found[k - 1].cue != spot.cue or MUSIC.search(cues[spot.cue].text):
            continue
        before, gap = found[k - 1], cues[spot.cue].text[found[k - 1].b:spot.a]
        following = found[k + 1] if k + 1 < len(found) and found[k + 1].cue == spot.cue else None
        if spot.start and spot.piece[0].islower() and re.fullmatch(r"[.?]\s+", gap) and len(before.piece) > 1 and not before.fixed:
            edits.setdefault(spot.cue, []).append((spot.a, spot.piece[0].upper()))
        elif spot.start is False and spot.piece[0].isupper() and spot.piece[1:].replace("’", "'").replace("'", "a").islower() \
                and spot.norm in SMALL and re.fullmatch(r",?\s+", gap) and '"' not in cues[spot.cue].text \
                and (before.piece[0].islower() or before.begins) and not (following and following.piece[0].isupper() and following.norm[0] != "i"):
            edits.setdefault(spot.cue, []).append((spot.a, spot.piece[0].lower()))
    out = list(cues)
    for index, items in edits.items():
        text = cues[index].text
        for a, new in items:
            text = text[:a] + new + text[a + 1:]
        out[index] = replace(cues[index], text=text)
    return out


def words_kept(before: list[tidy.Cue], after: list[tidy.Cue]) -> bool:
    """The check on every result: the same letters (I and l being one) in the same order in the same cues at the same times."""
    def letters(cue: tidy.Cue) -> str:
        return re.sub(r"[\W_]+", "", cue.text.replace("\u0301", "")).lower().replace("l", "i")  # I and l: see _capital_i
    return len(before) == len(after) and all(
        (a.start, a.end, a.sign) == (b.start, b.end, b.sign) and letters(a) == letters(b) for a, b in zip(before, after))
