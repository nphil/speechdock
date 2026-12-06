"""Subtitle wording: how closely a human subtitle follows what is said, and a verbatim merge that repairs it.

Subtitlers trim fillers, false starts and overlapping lines, and a recognizer is wrong about as often as a subtitle is
edited, so a pure transcript is not better than the subtitle. The merge keeps the human subtitle and changes it only
where independent recognizers agree against it:

* a run of words the subtitle skipped is INSERTED when Parakeet and a second model both heard it in that place;
* a run the subtitle words differently is REPLACED only when Parakeet and the second model agree and a third model,
  asked about a short clip around the spot, agrees too and does not side with the subtitle.

Subtitle words are never deleted, and lyrics, sound descriptions, speaker labels and positioned cues are never
touched. Cue times never change. The functions up to ``apply`` are pure; ``match`` is the one async entry that does the
listening.
"""
from __future__ import annotations

import asyncio
import logging
import re
import tempfile
from bisect import bisect_left
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from .. import tidy
from ..captions import media, names
from ..captions.cues import MAX_LINE, wrap_lines
from ..engine import EngineError
from . import measure, subs
from .model import Clip, SyncVerdict, Word
from .speech import Speech

log = logging.getLogger("speechdock.sync")

DEFAULT_BAR = 0.97  # a subtitle holding this share of the spoken words is left alone
FLOOR = 0.75  # below this the subtitle is not the same script: that is the mismatch path's business
BASE_GAIN = 0.02  # an embedded track must beat the sidecar by this much to become the base text
VALVE = 0.12  # more changes than this share of the base's words: not a near match, change nothing
CHUNK_CUES = 60  # cues aligned at a time (keeps the alignment fast on long films)
W_MARGIN = 4.0  # seconds of slack when looking up the second model's words (its word times are rough)
MAX_GAP = 1.5  # an inserted word must lie within this many seconds of the cue it goes into
MAX_REPLACE = 8  # longest run replaced at once
CLIP_BEFORE, CLIP_AFTER = 3.0, 3.0  # the third model hears this much around a candidate
CLIP_MAX = 28.0  # the engine's window bound
THIRD_BUDGET = 480.0  # seconds of audio the third model may hear per video

TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
MARKUP = re.compile(r"<[^>]*>|\{[^}]*\}|\[[^\]]*\]|\([^)]*\)")
LABEL = re.compile(r"^(\s*(?:-\s*)?)[A-Z][A-Z0-9 .'’-]{1,24}:\s*", re.MULTILINE)
SENTENCE_END = re.compile(r"[.?!…]")
I_FORM = re.compile(r"^i(?:'(?:m|ll|ve|d))?$")
FILLERS = frozenset("uh um er erm hm hmm mm mmm ah".split())
OKAY = frozenset("okay ok k".split())
EXPAND = {
    "gonna": ["going", "to"], "wanna": ["want", "to"], "gotta": ["got", "to"], "cause": ["because"], "til": ["until"],
    "em": ["them"], "yall": ["you", "all"], "kinda": ["kind", "of"], "sorta": ["sort", "of"], "lemme": ["let", "me"],
    "gimme": ["give", "me"], "dunno": ["do", "not", "know"], "ya": ["you"], "cant": ["can", "not"], "wont": ["will", "not"],
}
SUFFIX = {"s": "is", "m": "am", "re": "are", "ve": "have", "ll": "will", "d": "would"}


# ------------------------------------------------------------------------------------------------ equivalents
def canon(tokens: list[str]) -> list[str]:
    """Contractions and colloquial forms spelled out, so "gonna" and "going to" compare equal."""
    out: list[str] = []
    for token in tokens:
        key = token.replace("'", "")
        if token in ("can't", "cant"):
            out += ["can", "not"]
        elif token in ("won't", "wont"):
            out += ["will", "not"]
        elif key in EXPAND and ("'" not in token or token.lstrip("'") == token):
            out += EXPAND[key]
        elif token.endswith("n't") and len(token) > 3:
            out += [token[:-3], "not"]
        elif "'" in token and token.rsplit("'", 1)[1] in SUFFIX and token.rsplit("'", 1)[0]:
            stem, suffix = token.rsplit("'", 1)
            out += [stem, SUFFIX[suffix]]
        else:
            out.append(token)
    return out


def close_words(a: str, b: str) -> bool:
    """Two words that are the same thing spelled differently: names, spelling variants, plural/tense, fillers."""
    if a == b:
        return True
    if (a in FILLERS and b in FILLERS) or (a in OKAY and b in OKAY):
        return True
    shortest = min(len(a), len(b))
    gap = names.distance(a, b)
    if shortest >= 4 and gap <= 1:
        return True
    if shortest >= 7 and gap <= 2:
        return True
    skeleton = names.skeleton(a)
    return shortest >= 4 and bool(skeleton) and skeleton == names.skeleton(b) and gap <= 3


def equivalent(a: list[str], b: list[str]) -> bool:
    """Whether two runs of words say the same thing, so the subtitle's form is kept."""
    if a == b or any(ch.isdigit() for token in a + b for ch in token):
        return True
    if canon(a) == canon(b):
        return True
    joined = ["".join(run).replace("'", "") for run in (a, b)]
    if joined[0] == joined[1] or close_words(*joined):
        return True
    return len(a) == len(b) and all(close_words(x, y) for x, y in zip(a, b))


# ------------------------------------------------------------------------------------------------ tokens
def norm(piece: str) -> str:
    return piece.lower().replace("’", "'")


@dataclass
class Tok:
    """A word of a subtitle: which cue, where in that cue's text, its comparable form and as written."""
    cue: int
    a: int
    b: int
    norm: str
    piece: str


@dataclass
class Heard:
    """A word a recognizer heard."""
    norm: str
    piece: str
    start: float
    end: float
    prob: float


def heard_tokens(words: list[Word]) -> list[Heard]:
    out = []
    for word in sorted(words, key=lambda w: w.start):
        for match in TOKEN.finditer(word.text):
            out.append(Heard(norm(match.group()), match.group(), word.start, word.end, word.prob))
    return out


def mergeable(cue: tidy.Cue) -> bool:
    """Speech lines only: no lyrics, signs or positioned/styled-by-brace cues."""
    return not cue.sign and not subs.MUSIC.search(cue.text) and "{" not in cue.text


def cue_tokens(index: int, text: str) -> list[Tok]:
    skip = [m.span() for m in MARKUP.finditer(text)] + [m.span() for m in LABEL.finditer(text)]
    out = []
    for match in TOKEN.finditer(text):
        if any(a <= match.start() < b for a, b in skip):
            continue
        out.append(Tok(index, match.start(), match.end(), norm(match.group()), match.group()))
    return out


def tokens_of(cues: list[tidy.Cue]) -> list[Tok]:
    return [t for i, cue in enumerate(cues) if mergeable(cue) for t in cue_tokens(i, cue.text)]


# ------------------------------------------------------------------------------------------------ chunks
@dataclass
class Chunk:
    s0: int  # token range in the subtitle
    s1: int
    t0: float  # time range (seconds) the chunk owns
    t1: float


def chunks_of(tokens: list[Tok], cues: list[tidy.Cue], per: int = CHUNK_CUES) -> list[Chunk]:
    """Groups of ``per`` consecutive cues with the time ranges that belong to them (split halfway through the pauses)."""
    groups: list[list[int]] = []  # token ranges [s0, s1) plus first/last cue
    start, seen, last = 0, [], None
    for k, token in enumerate(tokens):
        if token.cue != last:
            if len(seen) == per:
                groups.append([start, k, seen[0], seen[-1]])
                start, seen = k, []
            seen.append(token.cue)
            last = token.cue
    if tokens:
        groups.append([start, len(tokens), seen[0], seen[-1]])
    out = []
    for n, (s0, s1, first, final) in enumerate(groups):
        lo = -1e9 if n == 0 else (cues[groups[n - 1][3]].end + cues[first].start) / 2000
        hi = 1e9 if n == len(groups) - 1 else (cues[final].end + cues[groups[n + 1][2]].start) / 2000
        out.append(Chunk(s0, s1, lo, hi))
    return out


def window(items: list[Heard], lo: float, hi: float) -> tuple[int, int]:
    """Index range of the heard words starting in [lo, hi); ``items`` is in time order."""
    starts = [h.start for h in items]
    return bisect_left(starts, lo), bisect_left(starts, hi)


# ------------------------------------------------------------------------------------------------ scoring
def track_score(cues: list[tidy.Cue], heard: list[Heard]) -> dict | None:
    """The wording score over a whole recognized track: share of the clear heard words the subtitle contains in order
    (``heard``), share of its words not heard (``extra``)."""
    tokens = tokens_of(cues)
    clear = [h for h in heard if h.prob >= measure.CLEAR]
    hit = total = written = 0
    for chunk in chunks_of(tokens, cues):
        a, b = window(clear, chunk.t0, chunk.t1)
        mine = [t.norm for t in tokens[chunk.s0:chunk.s1]]
        hit += measure.token_matches([h.norm for h in clear[a:b]], mine)
        total += b - a
        written += len(mine)
    if total < measure.MIN_WORDING_WORDS or not written:
        return None
    return {"heard": round(hit / total, 3), "extra": round(1 - hit / written, 3), "words": total}


# ------------------------------------------------------------------------------------------------ the plan
@dataclass
class Insert:
    before: int  # subtitle token index the words go in front of
    words: list[Heard]


@dataclass
class Reword:
    i1: int  # subtitle tokens [i1, i2) become ``words``
    i2: int
    words: list[Heard]

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end


@dataclass
class Plan:
    tokens: list[Tok]
    inserts: list[Insert] = field(default_factory=list)
    rewords: list[Reword] = field(default_factory=list)  # candidates: Parakeet and the second model agree against the subtitle

    @property
    def share(self) -> float:
        changed = sum(len(i.words) for i in self.inserts) + sum(r.i2 - r.i1 for r in self.rewords)
        return changed / max(1, len(self.tokens))


def second_agrees(wmatch: list[int | None], j1: int, j2: int) -> bool:
    """The second model has Parakeet's words j1..j2 as one run, in the same place (a neighbour follows on too)."""
    run = wmatch[j1:j2]
    if not run or any(m is None for m in run) or any(b != a + 1 for a, b in zip(run, run[1:])):
        return False
    before = wmatch[j1 - 1] if j1 > 0 else None
    after = wmatch[j2] if j2 < len(wmatch) else None
    if j1 == 0 and j2 == len(wmatch):
        return True
    ok_before = before is not None and before + 1 == run[0]
    ok_after = after is not None and after == run[-1] + 1
    if j1 == 0:
        return ok_after
    if j2 == len(wmatch):
        return ok_before
    return ok_before or ok_after


def plan_merge(cues: list[tidy.Cue], parakeet: list[Word], second: list[Word]) -> Plan:
    """Compare the subtitle with Parakeet's words and let the second model vote on every difference."""
    tokens = tokens_of(cues)
    plan = Plan(tokens)
    p, w = heard_tokens(parakeet), heard_tokens(second)
    wmatch: list[int | None] = [None] * len(p)
    ops = []  # (tag, i1, i2, j1, j2) in global indexes
    for chunk in chunks_of(tokens, cues):
        ja, jb = window(p, chunk.t0, chunk.t1)
        wa, wb = window(w, chunk.t0 - W_MARGIN, chunk.t1 + W_MARGIN)
        for block in SequenceMatcher(None, [h.norm for h in p[ja:jb]], [h.norm for h in w[wa:wb]], autojunk=False).get_matching_blocks():
            for k in range(block.size):
                wmatch[ja + block.a + k] = wa + block.b + k
        matcher = SequenceMatcher(None, [t.norm for t in tokens[chunk.s0:chunk.s1]], [h.norm for h in p[ja:jb]], autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "equal":
                ops.append((tag, chunk.s0 + i1, chunk.s0 + i2, ja + j1, ja + j2))
    for tag, i1, i2, j1, j2 in ops:
        run = p[j1:j2]
        if not run or any(h.prob < measure.CLEAR for h in run) or not second_agrees(wmatch, j1, j2):
            continue
        if tag == "insert":
            if all(h.norm in FILLERS for h in run):
                continue  # subtitlers cut fillers on purpose
            plan.inserts.append(Insert(i1, run))
        elif tag == "replace":
            if j2 - j1 > MAX_REPLACE or i2 - i1 > MAX_REPLACE or len({t.cue for t in tokens[i1:i2]}) != 1:
                continue
            if equivalent([t.norm for t in tokens[i1:i2]], [h.norm for h in run]):
                continue
            plan.rewords.append(Reword(i1, i2, run))
    return plan


# ------------------------------------------------------------------------------------------------ the third vote
@dataclass
class ThirdClip:
    start: float
    end: float
    rewords: list[int]  # indexes into plan.rewords


def third_clips(rewords: list[Reword], budget: float = THIRD_BUDGET) -> tuple[list[ThirdClip], list[int]]:
    """Short clips (3 s around each candidate, touching ones merged, none longer than the engine's window) in time
    order, until ``budget`` seconds of audio are used; the candidates left over are returned as skipped."""
    order = sorted(range(len(rewords)), key=lambda k: rewords[k].start)
    clips: list[ThirdClip] = []
    used, skipped = 0.0, []
    for k in order:
        a, b = max(0.0, rewords[k].start - CLIP_BEFORE), rewords[k].end + CLIP_AFTER
        if clips and a <= clips[-1].end and max(b, clips[-1].end) - clips[-1].start <= CLIP_MAX:
            grow = max(0.0, b - clips[-1].end)
            if used + grow > budget:
                skipped.append(k)
                continue
            clips[-1].end = max(b, clips[-1].end)
            clips[-1].rewords.append(k)
            used += grow
        else:
            if used + (b - a) > budget:
                skipped.append(k)
                continue
            clips.append(ThirdClip(a, b, [k]))
            used += b - a
    return clips, skipped


def contains(haystack: list[str], needle: list[str]) -> bool:
    n = len(needle)
    return n > 0 and any(haystack[i:i + n] == needle for i in range(len(haystack) - n + 1))


def third_confirms(plan: Plan, reword: Reword, heard: list[str]) -> bool:
    """The third model heard Parakeet's run, not the subtitle's, at this spot: both are looked for together with the
    subtitle word before and/or after the run. Without that context a common word elsewhere in the clip decides (a
    one-word swap was "not confirmed" whenever the subtitle's word occurred anywhere in the same few seconds)."""
    ours = [h.norm for h in reword.words]
    theirs = [t.norm for t in plan.tokens[reword.i1:reword.i2]]
    before = [plan.tokens[reword.i1 - 1].norm] if reword.i1 > 0 else []
    after = [plan.tokens[reword.i2].norm] if reword.i2 < len(plan.tokens) else []
    for left, right in ((before, after), (before, []), ([], after)):
        if (left or right) and contains(heard, left + ours + right):
            return not contains(heard, left + theirs + right)
    # The neighbours were heard differently: a run of two or more words is distinctive enough on its own.
    return len(ours) >= 2 and contains(heard, ours) and not contains(heard, theirs)


# ------------------------------------------------------------------------------------------------ applying
def starts_sentence(plan: Plan, cues: list[tidy.Cue], k: int) -> bool:
    """Whether a word placed in front of subtitle token ``k`` begins a sentence."""
    if k == 0:
        return True
    prev, token = plan.tokens[k - 1], plan.tokens[k]
    gap = cues[prev.cue].text[prev.b:] if prev.cue != token.cue else cues[token.cue].text[prev.b:token.a]
    if prev.cue != token.cue:
        gap += " " + cues[token.cue].text[:token.a]
    return bool(SENTENCE_END.search(MARKUP.sub("", gap)))


def case_book(plan: Plan, cues: list[tidy.Cue]) -> tuple[set[str], set[str]]:
    """(words the subtitle capitalises mid-sentence: names, words it writes in lower case somewhere)."""
    names_, lower = set(), set()
    for k, token in enumerate(plan.tokens):
        if token.piece[0].islower():
            lower.add(token.norm)
        elif token.piece[0].isupper() and not starts_sentence(plan, cues, k):
            names_.add(token.norm)
    return names_, lower


def styled(piece: str, normed: str, sentence_start: bool, names_: set[str]) -> str:
    """A recognizer's word as it is written inside a subtitle: lower case unless it starts a sentence, is "I" or is
    a name the subtitle itself capitalises."""
    if I_FORM.match(normed):
        return "I" + piece[1:]
    if sentence_start:
        return piece[0].upper() + piece[1:]
    if piece[0].isupper() and normed in names_:
        return piece
    return piece.lower() if not piece.isupper() or len(piece) == 1 else piece


def wrapped(old: str, new: str) -> str:
    """The changed cue text on at most two lines when that is possible without touching markup or dialogue dashes."""
    lines = new.split("\n")
    dialogue = len(lines) > 1 and all(line.lstrip().startswith("-") for line in lines if line.strip())
    if "<" in new or "{" in new or dialogue:
        return new
    flat = " ".join(new.split())
    if rows := wrap_lines(flat):
        return "\n".join(rows)
    if len(flat) <= MAX_LINE:
        return flat
    # it cannot fit two lines of the usual width: keep every word and let the lines run longer, as evenly as possible
    words = flat.split(" ")
    cut = min(range(1, len(words)), key=lambda k: max(len(" ".join(words[:k])), len(" ".join(words[k:])))) if len(words) > 1 else 0
    return flat if not cut else " ".join(words[:cut]) + "\n" + " ".join(words[cut:])


@dataclass
class Applied:
    cues: list[tidy.Cue]
    added: int = 0
    reworded: int = 0
    inserts: list[Insert] = field(default_factory=list)  # the ones that were placed
    rewords: list[Reword] = field(default_factory=list)  # the ones that were applied


def apply(cues: list[tidy.Cue], plan: Plan, rewords: list[Reword]) -> Applied:
    """The subtitle with the plan's inserts and the confirmed ``rewords`` written in; cue times are kept."""
    tokens = plan.tokens
    names_, lower = case_book(plan, cues)
    edits: dict[int, list[tuple[int, int, int, str]]] = {}  # cue -> (start, end, order, text)
    out = Applied(list(cues))
    reworded_from = {r.i1: r for r in rewords}
    for ins in plan.inserts:
        prev = tokens[ins.before - 1] if ins.before else None
        nxt = tokens[ins.before] if ins.before < len(tokens) else None
        spans = {k: (cues[k].start / 1000, cues[k].end / 1000) for k in {t.cue for t in (prev, nxt) if t}}
        placed = []  # (cue, position, word)
        for word in ins.words:
            def gap(k: int) -> float:
                a, b = spans[k]
                return 0.0 if a <= word.start <= b else min(abs(word.start - a), abs(word.start - b))
            cue = min(spans, key=gap)
            if gap(cue) > MAX_GAP:
                placed = []
                break
            at_end = prev is not None and cue == prev.cue and (nxt is None or nxt.cue != cue)
            placed.append((cue, prev.b if at_end else nxt.a, at_end, word))
        if not placed:
            continue
        start = starts_sentence(plan, cues, ins.before) and not placed[0][2]
        words = [styled(w.piece, w.norm, start and n == 0, names_) for n, (_, _, _, w) in enumerate(placed)]
        for cue, group in _groups(placed):
            at, at_end = group[0][1], group[0][2]
            text = " ".join(words[n] for n, item in enumerate(placed) if item in group)
            edits.setdefault(cue, []).append((at, at, 0, " " + text if at_end else text + " "))
        if start and nxt is not None and nxt.piece[0].isupper() and not I_FORM.match(nxt.norm) \
                and nxt.norm in lower and nxt.norm not in names_ and ins.before not in reworded_from:
            edits.setdefault(nxt.cue, []).append((nxt.a, nxt.a + 1, 1, nxt.piece[0].lower()))
        out.added += len(ins.words)
        out.inserts.append(ins)
    for reword in rewords:
        first, last = tokens[reword.i1], tokens[reword.i2 - 1]
        text = cues[first.cue].text
        if any(text[tokens[k].b:tokens[k + 1].a].strip() for k in range(reword.i1, reword.i2 - 1)):
            continue  # markup or punctuation inside the run: leave it
        start = first.piece[0].isupper()
        pieces = [styled(h.piece, h.norm, start and n == 0, names_) for n, h in enumerate(reword.words)]
        edits.setdefault(first.cue, []).append((first.a, last.b, 1, " ".join(pieces)))
        out.reworded += 1
        out.rewords.append(reword)
    for index, items in edits.items():
        text = cues[index].text
        for a, b, _, new in sorted(items, key=lambda e: (e[0], e[2]), reverse=True):
            text = text[:a] + new + text[b:]
        out.cues[index] = replace(cues[index], text=wrapped(cues[index].text, text))
    return out


def _groups(placed):
    """Inserted words in front of one token, split by the cue each word belongs to (time order is kept)."""
    result: list[tuple[int, list]] = []
    for item in placed:
        if result and result[-1][0] == item[0]:
            result[-1][1].append(item)
        else:
            result.append((item[0], [item]))
    return result


def expected(plan: Plan, applied: Applied) -> list[str]:
    """What the subtitle's words must be after ``applied``: the originals, the placed inserts, the confirmed rewords."""
    inserts: dict[int, list[str]] = {}
    for ins in applied.inserts:
        inserts.setdefault(ins.before, []).extend(h.norm for h in ins.words)
    rewords = {r.i1: r for r in applied.rewords}
    out, k = [], 0
    while k <= len(plan.tokens):
        out += inserts.get(k, [])
        if k == len(plan.tokens):
            break
        if k in rewords:
            out += [h.norm for h in rewords[k].words]
            k = rewords[k].i2
            continue
        out.append(plan.tokens[k].norm)
        k += 1
    return out


def render(cues: list[tidy.Cue]) -> str:
    return tidy.render(cues)


# ------------------------------------------------------------------------------------------------ the entry
@dataclass
class Outcome:
    """What ``match`` found. ``state``: ok | edited | matched | unchanged | partial, None when there was no score.
    ``srt`` is the merged file's text when something is to be written."""
    state: str | None
    detail: str
    srt: str | None = None
    record: dict = field(default_factory=dict)


def embedded_tracks(video: Path) -> list[tuple[int, str, bytes]]:
    """(stream index, kind, bytes) of every embedded English dialogue text track of the video (blocking)."""
    info = tidy.probe(video)
    tracks = [t for t in tidy.tracks_of(info.get("streams", [])) if t.text and not t.picture and not t.signs and t.lang == "en"]
    if not tracks:
        return []
    with tempfile.TemporaryDirectory(prefix="speechdock-wording-") as tmp:
        files = tidy.extract(video, [{"stream": t.index, "codec": t.codec} for t in tracks], Path(tmp))
        return [(t.index, tidy.TEXT_CODECS[t.codec], files[t.index].read_bytes()) for t in tracks if t.index in files]


def _speech_cues(cues: list[tidy.Cue]) -> list[subs.Line]:
    return subs.Subtitle([subs.Line(c.start / 1000, c.end / 1000, c.text, c.sign) for c in cues]).speech_cues()


def choose_base(sidecar: list[tidy.Cue], verdict: SyncVerdict, tracks: list[tuple[int, str, bytes]],
                cfg: measure.Config) -> tuple[list[tidy.Cue], str, dict | None]:
    """The text the merge starts from: the sidecar, or an embedded track that holds clearly more of what was said and
    lines up with the audio at the recorded spots. Returns (cues, label, the track's score)."""
    best, label, score = sidecar, "sidecar", verdict.wording
    base_heard = verdict.wording["heard"] if verdict.wording else 0.0
    tol = cfg.tolerance
    for index, kind, data in tracks:
        try:
            cues = tidy.collapse(tidy.parse_file(data, kind))
        except Exception:  # an unreadable track is not a candidate
            continue
        found, gaps = measure.wording_of(verdict.clips, _speech_cues(cues), cfg, tol)
        if found is None or len(gaps) < cfg.min_clips or not measure.close_enough(np.array(gaps), tol):
            continue
        if found["heard"] >= base_heard + BASE_GAIN:
            best, label, score, base_heard = cues, f"track {index}", found, found["heard"]
    return best, label, score


async def match(video: Path, subtitle: Path, verdict: SyncVerdict, *, audio: dict, speech: Speech, second_model: str,
                third_model: str = "", bar: float = DEFAULT_BAR, config: measure.Config | None = None,
                duration: float | None = None, progress: Callable[[float], Awaitable[None]] | None = None,
                tracks: Callable[[Path], Awaitable[list[tuple[int, str, bytes]]]] | None = None) -> Outcome:
    """Merge the spoken words into a subtitle that is in sync (see the module text). Nothing is written here."""
    cfg = config or measure.Config()

    async def report(fraction: float) -> None:
        if progress is not None:
            await progress(min(1.0, max(0.0, fraction)))

    if verdict.mode != "text" or not verdict.wording:
        return Outcome(None, "Too few clear words were heard to score the wording.")
    heard = verdict.wording["heard"]
    if heard >= bar:
        return Outcome("ok", f"{heard:.0%} of the spoken words are in the subtitle.", record={"heard_before": heard})
    if heard < FLOOR:
        return Outcome("edited", f"Only {heard:.0%} of the spoken words are in the subtitle: not a near match, so its wording was not touched.",
                       record={"heard_before": heard})
    sidecar = tidy.parse_file(subtitle.read_bytes(), "ass" if subtitle.suffix.lower() in (".ass", ".ssa") else "srt")
    found = await (tracks or _embedded)(video)
    base, label, _ = await asyncio.to_thread(choose_base, sidecar, verdict, found, cfg)
    try:
        first, second = await speech.track_models(video, audio, "en", duration, lambda f: report(0.8 * f), [None, second_model])
    except (EngineError, asyncio.TimeoutError) as exc:
        return Outcome("edited", "Waiting for the speech model; tried again another time.", record={"heard_before": heard, "error": str(exc)[:200], "retry": True})
    plan = await asyncio.to_thread(plan_merge, base, first, second)
    before = await asyncio.to_thread(track_score, sidecar, heard_tokens(first))
    record = {"base": label, "heard_before": (before or {}).get("heard", heard), "candidates": len(plan.rewords)}
    if plan.share > VALVE:
        return Outcome("edited", f"The subtitle differs from the speech in over {VALVE:.0%} of its words: not a near match, nothing changed.",
                       record=record)
    confirmed: list[Reword] = []
    state, skipped, unconfirmed = "matched", 0, 0
    if plan.rewords and third_model:
        clips, left = third_clips(plan.rewords)
        skipped = len(left)
        try:
            for number, clip in enumerate(clips):
                samples = await speech.clip(video, audio, clip.start, clip.end - clip.start)
                tokens = [h.norm for h in heard_tokens((await speech.transcribe(samples, "en", third_model)).words)] if samples is not None else []
                for k in clip.rewords:
                    if third_confirms(plan, plan.rewords[k], tokens):
                        confirmed.append(plan.rewords[k])
                await report(0.8 + 0.15 * (number + 1) / len(clips))
        except (EngineError, asyncio.TimeoutError, ValueError):  # not loaded within the short wait, or not a model of this engine
            confirmed, state = [], "partial"
    elif plan.rewords:
        skipped = len(plan.rewords)
    applied = await asyncio.to_thread(apply, base, plan, sorted(confirmed, key=lambda r: r.i1))
    not_confirmed = len(plan.rewords) - applied.reworded if state != "partial" else 0
    record.update(added=applied.added, reworded=applied.reworded, not_confirmed=not_confirmed, skipped=skipped)
    changed = bool(applied.added or applied.reworded)
    if changed:
        if [t.norm for t in tokens_of(applied.cues)] != expected(plan, applied):
            return Outcome("edited", "The merged text did not pass its own check, so nothing was written.", record=record)
        if any((a.start, a.end) != (b.start, b.end) for a, b in zip(base, applied.cues)):
            return Outcome("edited", "The merge would have moved a cue, so nothing was written.", record=record)
    after = await asyncio.to_thread(track_score, applied.cues, heard_tokens(first))
    if not changed and base is sidecar:
        if state == "partial":
            record.update(heard_after=record["heard_before"])
            return Outcome("partial", f"The speech model for rewording was not available; {len(plan.rewords)} spots wait for it.", record=record)
        return Outcome("unchanged", "Nothing could be confirmed by two recognizers, so the subtitle's wording was left as it is.", record=record)
    if before and after:
        if after["heard"] <= before["heard"] or after["extra"] > before["extra"] + 0.01:
            return Outcome("edited", "The merged text did not match the speech better than the original, so nothing was written.", record=record)
        record.update(heard_after=after["heard"], extra_after=after["extra"], words=after["words"])
    else:
        record.update(heard_after=record["heard_before"])
    if changed and not _clips_not_worse(verdict, base, applied.cues, cfg):
        return Outcome("edited", "The merged text matched the spots listened to less well, so nothing was written.", record=record)
    await report(1.0)
    detail = (f"Added {applied.added} skipped word{'s' if applied.added != 1 else ''}, reworded {applied.reworded} spot{'s' if applied.reworded != 1 else ''}"
              f" ({not_confirmed} left as written); {record['heard_before']:.0%} -> {record['heard_after']:.0%} of the spoken words"
              + (f"; based on the embedded track ({label})." if label != "sidecar" else "."))
    if state == "partial":
        detail += f" {len(plan.rewords)} rewordings wait for the speech model."
    return Outcome(state, detail, render(applied.cues), record)


async def _embedded(video: Path) -> list[tuple[int, str, bytes]]:
    try:
        return await asyncio.to_thread(embedded_tracks, video)
    except (RuntimeError, OSError, ValueError) as exc:  # an unreadable file only means no embedded base
        log.warning("Could not read the embedded subtitle tracks of %s: %s", video.name, exc)
        return []


def _clips_not_worse(verdict: SyncVerdict, before: list[tidy.Cue], after: list[tidy.Cue], cfg: measure.Config) -> bool:
    """On the recorded clips the merged text holds at least as many of the spoken words, and not more unheard ones."""
    old, _ = measure.wording_of(verdict.clips, _speech_cues(before), cfg, cfg.tolerance)
    new, _ = measure.wording_of(verdict.clips, _speech_cues(after), cfg, cfg.tolerance)
    if old is None or new is None:
        return True
    return new["heard"] >= old["heard"] - 0.005 and new["extra"] <= old["extra"] + 0.01
