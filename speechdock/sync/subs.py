# Adapted from Subarr (https://github.com/Jetring1992/Subarr, GPL-3.0, commit 466e555).
"""The subtitle as the sync check sees it: lines in float seconds, plus the filtering of lines that are not speech.

Parsing and writing reuse SpeechDock's tidy-up reader (SRT, WebVTT, ASS/SSA), so a repaired file keeps every line's
text and markup exactly as it was; only the times change.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .. import tidy

MUSIC = re.compile(r"[♪♫♬#¶]")
TAG = re.compile(r"<[^>]+>|\{[^}]*\}")
BRACKETED = re.compile(r"\[[^\]]*\]|\([^)]*\)")
SPEAKER = re.compile(r"^\s*(?:-\s*)?[A-Z][A-Z0-9 .'’-]{1,24}:\s*")
NONWORD = re.compile(r"[^\w\s']+", re.UNICODE)
TOP = re.compile(r"\\an[4-9]\b|\\a(?:5|6|7|9|10|11)\b")  # placed at the top/middle: usually a sign
TLNOTE = re.compile(r"(?i)^\s*(?:\(|\[)?\s*(?:t/?n|tl\s*note|translator'?s?\s*note)\b")


@dataclass
class Line:
    start: float
    end: float
    text: str  # as written, tags kept
    sign: bool = False  # on-screen text (ASS signs/songs), not speech

    @property
    def plain(self) -> str:
        return TAG.sub("", self.text.replace("\\N", " ").replace("\\n", " ").replace("\\h", " ").replace("\n", " ")).strip()


@dataclass
class Subtitle:
    cues: list[Line] = field(default_factory=list)

    def speech_cues(self, strict: bool = False) -> list[Line]:
        """Lines that should line up with someone talking: no songs, signs, sound descriptions.

        strict (anime): also leave out lines placed at the top or middle of the screen and short all-caps lines,
        which in anime subtitles are nearly always translated signs, not speech."""
        out = []
        for c in self.cues:
            if c.sign:
                continue
            if strict and TOP.search(c.text):
                continue
            plain = c.plain
            if TLNOTE.search(plain):
                continue
            if strict and _sign_like(plain):
                continue
            if not plain or MUSIC.search(plain):
                continue
            if c.end - c.start > 10 or c.end <= c.start:
                continue
            if not normalize(plain):
                continue
            out.append(c)
        return out

    def retime(self, fn) -> Subtitle:
        """fn(start, end) -> (start, end). Negative times are clamped; lines pushed entirely before 0 are dropped."""
        kept = []
        for c in self.cues:
            s, e = fn(c.start, c.end)
            if e <= 0:
                continue
            c.start, c.end = max(0.0, s), max(0.01, e)
            kept.append(c)
        self.cues = kept
        return self

    def copy(self) -> Subtitle:
        return Subtitle([Line(c.start, c.end, c.text, c.sign) for c in self.cues])

    def dumps(self) -> str:
        """SRT text, lines in time order."""
        lines = []
        for c in sorted(self.cues, key=lambda c: c.start):
            start = round(c.start * 1000)
            lines.append(tidy.Cue(start, max(start + 1, round(c.end * 1000)), c.text, c.sign))
        return tidy.render(lines)


def _sign_like(plain: str) -> bool:
    """A short all-caps line with no sentence punctuation, e.g. "SHIBUYA STATION" or "EPISODE 4"."""
    letters = [ch for ch in plain if ch.isalpha()]
    if len(letters) < 3 or any(ch.islower() for ch in letters):
        return False
    return len(plain.split()) <= 5 and not re.search(r"[?!.,…\-]", plain)


def normalize(text: str) -> str:
    """Plain comparable words: lowercase, no tags, sound descriptions, speaker labels or punctuation."""
    t = TAG.sub(" ", text.replace("\\N", " ").replace("\\n", " "))
    t = BRACKETED.sub(" ", t)
    t = "\n".join(SPEAKER.sub("", line) for line in t.splitlines())
    t = NONWORD.sub(" ", t.lower()).replace("’", "'")
    return " ".join(w.strip("'") for w in t.split() if w.strip("'"))


def parse(data: bytes | str, kind: str = "srt") -> Subtitle:
    """A subtitle file (SRT, WebVTT or ASS/SSA) as lines in seconds, in time order."""
    raw = data if isinstance(data, bytes) else data.encode("utf-8")
    cues = tidy.parse_file(raw, kind.lstrip(".").lower())
    lines = [Line(c.start / 1000, c.end / 1000, c.text, c.sign) for c in cues]
    lines.sort(key=lambda c: c.start)
    return Subtitle(lines)
