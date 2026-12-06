"""Subtitle wording: how closely a human subtitle follows what is said, and a verbatim merge that repairs it.

Subtitlers trim fillers, false starts and overlapping lines, and a recognizer is wrong about as often as a subtitle is
edited, so a pure transcript is not better than the subtitle. The merge keeps the human subtitle and only puts back
words it skipped: a run of words is INSERTED when Parakeet and a second model both heard it in that place. It never
rewords and never deletes: measured against a second human subtitle, recognizers agreeing against the subtitle's own
words were wrong far more often than right. Lyrics, sound descriptions, speaker labels and positioned cues are never
touched. Cue times never change. The functions up to ``apply`` are pure; ``match`` is the one async entry that does the
listening.
"""
from __future__ import annotations

import asyncio
import logging
import re
import tempfile
from bisect import bisect_left
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from .. import tidy
from ..captions.cues import MAX_LINE, wrap_lines
from ..engine import EngineError, EngineUnavailable
from . import measure, subs
from .model import SyncVerdict, Word
from .speech import Speech

log = logging.getLogger("speechdock.sync")

DEFAULT_BAR = 0.95  # a subtitle holding this share of the spoken words is left alone
FLOOR = 0.75  # below this the subtitle is not the same script: that is the mismatch path's business
BASE_GAIN = 0.02  # an embedded track must beat the sidecar by this much to become the base text
VALVE = 0.12  # more changes than this share of the base's words: not a near match, change nothing
CHUNK_CUES = 60  # cues aligned at a time (keeps the alignment fast on long films)
W_MARGIN = 4.0  # seconds of slack when looking up the second model's words (its word times are rough)
MAX_GAP = 1.5  # inserted words must be said within this many seconds of the cue they go into
BOUND_GAP = 3.0  # ... or this many when punctuation ties them to a sentence of that cue
MAX_REPLACE = 8  # longest run of the subtitle's words matched in another spelling
ECHO = 3  # an insert made only of words the subtitle has within this many words of it is a false start or a moved word
ANCHOR = 2  # words the subtitle and the recognizer must share on each side of words that are put in
CLOSED_PAD = 0.3  # seconds around a cue that is never touched in which heard words count as that cue's
MAX_INSERT = 8  # a longer run is a line the subtitle does not have at all: it needs a cue of its own, which is not made here
MAX_CUE = 2 * MAX_LINE + 12  # characters a cue may hold after words are put in
KEEP_BREAK = 3  # a changed line may run this many characters over the usual width before the cue is wrapped again

TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|&", re.UNICODE)  # "&" is the word "and"
MARKUP = re.compile(r"<[^>]*>|\{[^}]*\}|\[[^\]]*\]|\([^)]*\)")
LABEL = re.compile(r"^(\s*(?:-\s*)?)[A-Z][A-Z0-9 .'’-]{1,24}:\s*", re.MULTILINE)
SENTENCE_END = re.compile(r"[.?!…]")
SENTENCE_TAIL = frozenset(".?!…")
TRAIL = re.compile(r"[^\s\w<{\[(]*")  # punctuation and closing quotes written straight after a word
I_FORM = re.compile(r"^i(?:'(?:m|ll|ve|d))?$")
FILLERS = frozenset("uh um er erm hm hmm mm mmm ah oh ooh aw aww ugh shh sh huh ha whoa eh".split())
DETERMINERS = frozenset("a an the this that these those my your his her our their".split())
DANGLING = frozenset("and but so or plus because 'cause cause if then well like".split())  # no sentence ends on these
ALONE = DANGLING | DETERMINERS | frozenset(  # ... and none is one of these by itself
    "i you he she it we they to of in on at for with is are was be do did have has can will would not just mr mrs ms dr".split())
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


# ------------------------------------------------------------------------------------------------ tokens
def norm(piece: str) -> str:
    return "and" if piece == "&" else piece.lower().replace("’", "'")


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
    """A word a recognizer heard. ``tail`` is the punctuation it wrote after the word (one of . ? ! … , or nothing);
    ``opens`` says the word begins a sentence in the recognizer's own punctuation."""
    norm: str
    piece: str
    start: float
    end: float
    prob: float
    tail: str = ""
    opens: bool = False

    @property
    def closes(self) -> bool:
        return self.tail in SENTENCE_TAIL


def heard_tokens(words: list[Word]) -> list[Heard]:
    out: list[Heard] = []
    for word in sorted(words, key=lambda w: w.start):
        found = list(TOKEN.finditer(word.text))
        for n, match in enumerate(found):
            rest = word.text[match.end():found[n + 1].start() if n + 1 < len(found) else len(word.text)]
            tail = next((ch for ch in rest if ch in SENTENCE_TAIL), "," if "," in rest else "")
            out.append(Heard(norm(match.group()), match.group(), word.start, word.end, word.prob, tail, not out or out[-1].closes))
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
    left: bool = True  # in the recognizer's punctuation the words carry on the sentence before them
    right: bool = True  # ... and the sentence goes on after them
    comma: bool = False  # the recognizer wrote a comma in front of them
    lower_next: bool = False  # the recognizer wrote the subtitle's next word in lower case


@dataclass
class Plan:
    tokens: list[Tok]
    inserts: list[Insert] = field(default_factory=list)

    @property
    def share(self) -> float:
        changed = sum(len(i.words) for i in self.inserts)
        return changed / max(1, len(self.tokens))


def echoes(run: list[Heard], tokens: list[Tok], k: int) -> bool:
    """The run only repeats what the subtitle has right beside it: a stutter, a line said twice, a restart ("a... an
    array"), or a word the subtitle has a few words on (words are never deleted, so putting it in would double it).
    Subtitlers cut these on purpose."""
    words = [h.norm for h in run]
    near = set(canon([t.norm for t in tokens[max(0, k - ECHO):k + ECHO]]))
    if all(word in near for word in canon(words)):
        return True
    if words in ([t.norm for t in tokens[k:k + len(words)]], [t.norm for t in tokens[max(0, k - len(words)):k]]):
        return True
    return len(words) == 1 and words[0] in DETERMINERS and k < len(tokens) and tokens[k].norm in DETERMINERS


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


def same_inside(mine: list[str], heard: list[str]) -> tuple[int, int] | None:
    """Where in ``heard`` the subtitle's own words are, spelled another way ("I'd" for "I would"), with skipped words
    before or after them."""
    if len(mine) > MAX_REPLACE or len(heard) > 2 * MAX_REPLACE:
        return None
    wanted = canon(mine)
    for size in range(len(heard), 0, -1):
        for a in range(len(heard) - size + 1):
            if canon(heard[a:a + size]) == wanted:
                return a, a + size
    return None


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
        found = matcher.get_opcodes()

        def firm(m: int, step: int) -> bool:
            """The matched words on one side of a difference hold: two or more, or what lies beyond a single one only
            adds words. Next to a spot where recognizer and subtitle part ways ("You promised" heard as "Do you
            promise") half of a change would be left out."""
            if not 0 <= m < len(found) or found[m][2] - found[m][1] >= ANCHOR:
                return True
            return not 0 <= m + step < len(found) or found[m + step][0] == "insert"

        for n, (tag, i1, i2, j1, j2) in enumerate(found):
            if tag != "equal" and firm(n - 1, -1) and firm(n + 1, 1):
                ops.append((tag, chunk.s0 + i1, chunk.s0 + i2, ja + j1, ja + j2))
    # what is said while a song line, a sign or a positioned cue is up belongs to that cue, which is never touched
    closed = [(c.start / 1000 - CLOSED_PAD, c.end / 1000 + CLOSED_PAD) for c in cues if not mergeable(c)]

    def insert(at: int, ja: int, jb: int) -> None:
        run = p[ja:jb]
        core = [h for h in run if h.norm not in FILLERS]
        if not core or echoes(core, tokens, at):  # fillers, stutters and restarts: cut on purpose by subtitlers
            return
        if len(run) > MAX_INSERT or any(a <= h.start <= b for h in run for a, b in closed):
            return
        follows = jb < len(p) and at < len(tokens) and p[jb].norm == tokens[at].norm
        plan.inserts.append(Insert(at, run, ja > 0 and not p[ja - 1].closes, jb < len(p) and not run[-1].closes,
                                   ja > 0 and p[ja - 1].tail == ",", follows and p[jb].piece[0].islower()))

    for tag, i1, i2, j1, j2 in ops:
        run = p[j1:j2]
        if not run or any(h.prob < measure.CLEAR for h in run) or not second_agrees(wmatch, j1, j2):
            continue
        if tag == "insert":
            insert(i1, j1, j2)
        elif tag == "replace":
            mine, heard = [t.norm for t in tokens[i1:i2]], [h.norm for h in run]
            if inside := same_inside(mine, heard):  # the subtitle's words in another spelling, with skipped ones around them
                insert(i1, j1, j1 + inside[0])
                insert(i2, j1 + inside[1], j2)
                continue
    return plan


# ------------------------------------------------------------------------------------------------ applying
def starts_sentence(plan: Plan, cues: list[tidy.Cue], k: int) -> bool:
    """Whether a word placed in front of subtitle token ``k`` begins a sentence."""
    if k == 0 or k >= len(plan.tokens):
        return True
    prev, token = plan.tokens[k - 1], plan.tokens[k]
    gap = cues[prev.cue].text[prev.b:] if prev.cue != token.cue else cues[token.cue].text[prev.b:token.a]
    if prev.cue != token.cue:
        gap += " " + cues[token.cue].text[:token.a]
    return bool(SENTENCE_END.search(MARKUP.sub("", gap)))


def names_of(plan: Plan, cues: list[tidy.Cue]) -> set[str]:
    """Names: the words the subtitle mostly capitalises in the middle of a sentence."""
    capital, small = Counter(), Counter()
    for k, token in enumerate(plan.tokens):
        if token.piece[0].islower():
            small[token.norm] += 1
        elif token.piece[0].isupper() and not starts_sentence(plan, cues, k):
            capital[token.norm] += 1
    return {w for w, n in capital.items() if n > small[w]}


def styled(word: Heard, capital: bool, names_: set[str]) -> str:
    """A recognizer's word as it is written inside a subtitle: lower case unless it starts a sentence, is "I", is a
    name the subtitle itself capitalises, or the recognizer capitalised it in the middle of a sentence."""
    piece = word.piece
    if I_FORM.match(word.norm):
        return "I" + piece[1:]
    if capital:
        return piece[0].upper() + piece[1:]
    if piece[0].isupper() and (word.norm in names_ or not word.opens):
        return piece
    return piece.lower() if not piece.isupper() or len(piece) == 1 else piece


def written(ins: Insert, mode: str, names_: set[str], comma: bool = False) -> list[str]:
    """The inserted words as text, one piece per word. Punctuation the recognizer wrote between them is kept; the
    last word ends the sentence only when the run is a sentence of its own, and keeps its ``comma`` when asked."""
    out = []
    for n, word in enumerate(ins.words):
        piece = styled(word, mode in ("head", "own") if n == 0 else ins.words[n - 1].closes, names_)
        if n + 1 < len(ins.words):
            piece += word.tail
        elif mode == "own":
            piece += word.tail if word.closes else "."
        elif comma and word.tail == ",":
            piece += ","
        out.append(piece)
    return out


def wrapped(old: str, new: str) -> str:
    """The changed cue text: its own line breaks when the lines still fit (a few characters over the usual width is
    better than moving the break), otherwise on two lines when that is possible without touching markup or dialogue
    dashes."""
    lines = new.split("\n")
    dialogue = len(lines) > 1 and all(line.lstrip().startswith("-") for line in lines if line.strip())
    if "<" in new or "{" in new or dialogue or (len(lines) <= 2 and max(map(len, lines)) <= MAX_LINE + KEEP_BREAK):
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
    inserts: list[Insert] = field(default_factory=list)  # the ones that were placed


def apply(cues: list[tidy.Cue], plan: Plan) -> Applied:
    """The subtitle with the plan's inserts written in; cue times are kept."""
    tokens = plan.tokens
    names_ = names_of(plan, cues)
    edits: dict[int, list[tuple[int, int, int, str]]] = {}  # cue -> (start, end, order, text)
    size: dict[int, int] = {}  # cue -> characters it holds so far
    out = Applied(list(cues))
    for ins in plan.inserts:
        prev = tokens[ins.before - 1] if ins.before else None
        nxt = tokens[ins.before] if ins.before < len(tokens) else None
        # Where the subtitle ends a sentence, the recognizer's punctuation says where the words belong: to the sentence
        # before ("tail": in front of its full stop), to the one after ("head": they begin it) or to neither ("own":
        # a sentence between the two). Elsewhere they are words inside a sentence ("inline").
        boundary = starts_sentence(plan, cues, ins.before)
        if boundary and ins.left and not ins.right and prev is not None:
            mode = "tail"
        elif boundary and ins.right and nxt is not None:
            mode = "head"
        else:
            mode = "own" if boundary else "inline"
        core = [h.norm for h in ins.words if h.norm not in FILLERS]
        if (mode in ("tail", "own") and core[-1] in DANGLING) or (mode == "own" and len(core) == 1 and core[0] in ALONE):
            continue  # a sentence would end on "but" or be the one word "I": the speaker was cut off
        place = _place(ins, mode, prev, nxt, cues)
        if place is None:
            continue  # said too far from the cue the words belong in
        cue, at, after = place
        # The words keep the commas the recognizer wrote around them, except where the subtitle's own punctuation
        # already stands on that side.
        text = " ".join(written(ins, mode, names_, not after or at > prev.b))
        size[cue] = size.get(cue, len(" ".join(cues[cue].text.split()))) + len(text) + 1
        if size[cue] > MAX_CUE:
            size[cue] -= len(text) + 1
            continue  # the cue is full: nobody reads three lines in the time of two
        lead = ", " if ins.comma and mode != "own" and at == prev.b else " "
        edits.setdefault(cue, []).append((at, at, 0, lead + text if after else text + " "))
        if mode == "head" and ins.lower_next and nxt.piece[0].isupper() and not nxt.piece[1:2].isupper() \
                and not I_FORM.match(nxt.norm) and nxt.norm not in names_:
            edits.setdefault(nxt.cue, []).append((nxt.a, nxt.a + 1, 1, nxt.piece[0].lower()))
        out.added += len(ins.words)
        out.inserts.append(ins)
    for index, items in edits.items():
        text = cues[index].text
        for a, b, _, new in sorted(items, key=lambda e: (e[0], e[2]), reverse=True):
            text = text[:a] + new + text[b:]
        out.cues[index] = replace(cues[index], text=wrapped(cues[index].text, text))
    return out


def _place(ins: Insert, mode: str, prev: Tok | None, nxt: Tok | None, cues: list[tidy.Cue]) -> tuple[int, int, bool] | None:
    """(cue, position in its text, whether the text follows the word before it) for the inserted words, which stay
    together; None when they are said too far from that cue. "tail" and "head" name the cue; otherwise it is the one
    on screen while the words are said."""
    def gap(k: int, word: Heard) -> float:
        a, b = cues[k].start / 1000, cues[k].end / 1000
        return 0.0 if a <= word.start <= b else min(abs(word.start - a), abs(word.start - b))
    if mode == "tail":
        cue = prev.cue
    elif mode == "head":
        cue = nxt.cue
    else:
        cue = min(dict.fromkeys(t.cue for t in (prev, nxt) if t), key=lambda k: sum(gap(k, word) for word in ins.words))
    if min(gap(cue, ins.words[0]), gap(cue, ins.words[-1])) > (BOUND_GAP if mode in ("tail", "head") else MAX_GAP):
        return None
    if mode == "tail" or (prev is not None and cue == prev.cue and (nxt is None or nxt.cue != cue)):
        trail = TRAIL.match(cues[cue].text, prev.b)  # what the subtitle wrote straight after the word before
        past = mode == "own" or (ins.comma and bool(trail.group()) and not SENTENCE_END.search(trail.group()))
        return cue, trail.end() if past else prev.b, True
    return cue, nxt.a, False


def expected(plan: Plan, applied: Applied) -> list[str]:
    """What the subtitle's words must be after ``applied``: the originals, the placed inserts."""
    inserts: dict[int, list[str]] = {}
    for ins in applied.inserts:
        inserts.setdefault(ins.before, []).extend(h.norm for h in ins.words)
    out, k = [], 0
    while k <= len(plan.tokens):
        out += inserts.get(k, [])
        if k == len(plan.tokens):
            break
        out.append(plan.tokens[k].norm)
        k += 1
    return out


def render(cues: list[tidy.Cue]) -> str:
    return tidy.render(cues)


# ------------------------------------------------------------------------------------------------ the entry
@dataclass
class Outcome:
    """What ``match`` found. ``state``: ok | edited | matched | unchanged, None when there was no score.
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
                bar: float | None = DEFAULT_BAR, config: measure.Config | None = None,
                duration: float | None = None, progress: Callable[[float], Awaitable[None]] | None = None,
                tracks: Callable[[Path], Awaitable[list[tuple[int, str, bytes]]]] | None = None) -> Outcome:
    """Merge the spoken words into a subtitle that is in sync (see the module text). Nothing is written here.
    ``bar`` None: merge whatever the score (asked for by hand)."""
    cfg = config or measure.Config()

    async def report(fraction: float) -> None:
        if progress is not None:
            await progress(min(1.0, max(0.0, fraction)))

    if verdict.mode != "text" or not verdict.wording:
        return Outcome(None, "Too few clear words were heard to score the wording.")
    heard = verdict.wording["heard"]
    if bar is not None and heard >= bar:
        return Outcome("ok", f"{heard:.0%} of the spoken words are in the subtitle.", record={"heard_before": heard})
    if heard < FLOOR:
        return Outcome("edited", f"Only {heard:.0%} of the spoken words are in the subtitle: not a near match, so its wording was not touched.",
                       record={"heard_before": heard})
    sidecar = tidy.parse_file(subtitle.read_bytes(), "ass" if subtitle.suffix.lower() in (".ass", ".ssa") else "srt")
    found = await (tracks or _embedded)(video)
    base, label, _ = await asyncio.to_thread(choose_base, sidecar, verdict, found, cfg)
    try:
        first, second = await speech.track_models(video, audio, "en", duration, lambda f: report(0.8 * f), [None, second_model])
    except (EngineUnavailable, asyncio.TimeoutError) as exc:
        return Outcome("edited", "Waiting for the speech model; tried again another time.", record={"heard_before": heard, "error": str(exc)[:200], "retry": True})
    except EngineError as exc:  # the engine answered and its answer was unusable: asking again gives the same
        return Outcome("edited", f"The speech engine could not transcribe this video ({str(exc)[:120]}), so the wording was not changed.",
                       record={"heard_before": heard})
    plan = await asyncio.to_thread(plan_merge, base, first, second)
    before = await asyncio.to_thread(track_score, sidecar, heard_tokens(first))
    record = {"base": label, "heard_before": (before or {}).get("heard", heard)}
    if plan.share > VALVE:
        return Outcome("edited", f"The subtitle differs from the speech in over {VALVE:.0%} of its words: not a near match, nothing changed.",
                       record=record)
    applied = await asyncio.to_thread(apply, base, plan)
    record.update(added=applied.added)
    changed = bool(applied.added)
    if changed:
        if [t.norm for t in tokens_of(applied.cues)] != expected(plan, applied):
            return Outcome("edited", "The merged text did not pass its own check, so nothing was written.", record=record)
        if any((a.start, a.end) != (b.start, b.end) for a, b in zip(base, applied.cues)):
            return Outcome("edited", "The merge would have moved a cue, so nothing was written.", record=record)
    after = await asyncio.to_thread(track_score, applied.cues, heard_tokens(first))
    if not changed and base is sidecar:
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
    detail = (f"Added {applied.added} skipped word{'s' if applied.added != 1 else ''}; {record['heard_before']:.0%} -> {record['heard_after']:.0%} of the spoken words"
              + (f"; based on the embedded track ({label})." if label != "sidecar" else "."))
    return Outcome("matched", detail, render(applied.cues), record)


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
