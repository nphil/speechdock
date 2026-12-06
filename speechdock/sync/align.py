# Adapted from Subarr (https://github.com/Jetring1992/Subarr, GPL-3.0, commit 466e555).
"""Keep a subtitle's own lines but place each one where it's actually spoken.

Used when the old subtitle has the right words (same episode) but its timing is too messy to fix by shifting or
stretching. The audio is transcribed once; the subtitle's words are matched to the engine's in order, and each line
gets the time of its matched words. Lines that can't be matched (songs, signs, sound descriptions, a line the engine
missed) are placed between their neighbours, keeping their original spacing.
"""
from __future__ import annotations

from difflib import SequenceMatcher

from .model import Word
from .subs import Subtitle, normalize


def realign(sub: Subtitle, words: list[Word], min_matched: float = 0.6, strict: bool = False) -> tuple[Subtitle | None, float]:
    """Returns (new Subtitle, share of dialogue lines matched) or (None, share) if it doesn't fit well enough."""
    w_toks, w_start, w_end = [], [], []
    for w in words:
        for t in normalize(w.text).split():
            w_toks.append(t)
            w_start.append(w.start)
            w_end.append(w.end)
    speech = {id(c) for c in sub.speech_cues(strict=strict)}
    c_toks, owner = [], []
    for i, c in enumerate(sub.cues):
        if id(c) not in speech:
            continue
        for t in normalize(c.plain).split():
            c_toks.append(t)
            owner.append(i)
    if len(w_toks) < 50 or len(c_toks) < 50:
        return None, 0.0
    sm = SequenceMatcher(None, c_toks, w_toks, autojunk=False)
    hits: dict[int, list[tuple[int, int]]] = {}  # cue index -> [(position in cue tokens, spoken token index)]
    for a, b, n in sm.get_matching_blocks():
        if n < 2:  # a lone common word is too easy to match by chance
            continue
        for k in range(n):
            hits.setdefault(owner[a + k], []).append((a + k, b + k))
    first_tok: dict[int, int] = {}
    for pos, i in enumerate(owner):
        first_tok.setdefault(i, pos)
    n_tok: dict[int, int] = {}
    for i in owner:
        n_tok[i] = n_tok.get(i, 0) + 1
    anchors: dict[int, tuple[float, float]] = {}  # cue index -> (new start, new end)
    for i, hs in hits.items():
        if len(hs) < max(1, 0.4 * n_tok[i]):
            continue
        hs.sort()
        lead = hs[0][0] - first_tok[i]  # words before the first matched one
        trail = first_tok[i] + n_tok[i] - 1 - hs[-1][0]  # words after the last one
        s = w_start[hs[0][1]] - 0.3 * lead
        e = w_end[hs[-1][1]] + 0.3 * trail
        anchors[i] = (s, e)
    dialogue = len(speech)
    share = len(anchors) / max(1, dialogue)
    if share < min_matched:
        return None, share
    # drop anchors that go backwards (a repeated phrase matched in the wrong place)
    clean, last = {}, -1.0
    for i in sorted(anchors):
        if anchors[i][0] >= last - 0.5:
            clean[i] = anchors[i]
            last = anchors[i][0]
    anchors = clean
    new = sub.copy()
    idx = sorted(anchors)
    for i, c in enumerate(new.cues):
        if i in anchors:
            s, e = anchors[i]
        else:
            # keep the original spacing relative to the nearest matched lines on each side
            before = max((j for j in idx if j < i), default=None)
            after = min((j for j in idx if j > i), default=None)
            if before is None and after is None:
                continue
            ref = before if before is not None else after
            shift = anchors[ref][0] - sub.cues[ref].start
            if before is not None and after is not None:
                ob, oa = sub.cues[before].start, sub.cues[after].start
                nb, na = anchors[before][0], anchors[after][0]
                frac = (c.start - ob) / (oa - ob) if oa > ob else 0.0
                shift = (nb - ob) + frac * ((na - oa) - (nb - ob))
            s, e = c.start + shift, c.end + shift
        dur = max(0.7, min(e - s, 8.0))
        c.start, c.end = max(0.0, s), max(0.0, s) + dur
    # readable: lines that matched speech stay on at least until shortly after it, never overlap the next one
    talk = [i for i, c in enumerate(sub.cues) if id(c) in speech]
    ordered = sorted((new.cues[i] for i in talk), key=lambda c: c.start)  # signs/songs may overlap dialogue
    for a, b in zip(ordered, ordered[1:]):
        if a.end > b.start - 0.04 and a.start < b.start:
            a.end = max(a.start + 0.5, b.start - 0.04)
    return new, share
