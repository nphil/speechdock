"""Result types of the subtitle sync check, and the words a speech backend returns."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Spot:
    """One measured place in the video, shown in the UI."""
    t: float
    status: str  # ok | nospeech | nomatch | unclear
    mode: str | None
    offset: float | None
    note: str


@dataclass
class SyncVerdict:
    kind: str  # in_sync | offset | drift | cut | messy | mismatch | review
    detail: str  # one plain-English sentence
    mode: str  # text | timing
    offset: float | None = None  # seconds, subtitle - speech (offset/cut first part)
    slope: float | None = None  # drift ratio
    segments: list[tuple[float, float]] | None = None  # (start_time, offset) parts for cut; start_time is subtitle time
    spots: list[Spot] = field(default_factory=list)


@dataclass
class Repair:
    srt: str | None  # repaired subtitle text (SRT), None if no repair possible
    method: str | None  # shift | stretch | cut | realign
    verified: SyncVerdict | None  # check of the repaired text at NEW spots; must be in_sync to be usable
    detail: str


@dataclass
class Word:
    start: float  # seconds
    end: float
    text: str
    prob: float = 1.0


@dataclass
class Transcript:
    """Words heard in one clip, in seconds from the clip start."""
    words: list[Word]
    language: str = ""  # Whisper code, e.g. "en"; "" when unknown
    language_prob: float = 1.0
