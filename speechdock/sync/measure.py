# Adapted from Subarr (https://github.com/Jetring1992/Subarr, GPL-3.0, commit 466e555).
"""Is a subtitle in sync with the audio, and if not, how do we fix it?

How a check works
-----------------
1. Pick spots spread through the file where the subtitle has a lot of ordinary dialogue (no songs, signs,
   sound descriptions), skipping openings and credits.
2. At each spot, cut a short clip of audio. Voice detection says whether anyone is talking; if not (music,
   a concert, silence) the clip is thrown away and a spot a couple of minutes later/earlier is tried instead.
3. Measure how far off the subtitle is at that spot:
   - text mode (audio and subtitle in the same language): the engine writes down what is said, with a time for
     every word, and each subtitle line is matched to the words it contains. gap = subtitle time - spoken time.
   - timing mode (e.g. English subtitles over Japanese audio): the pattern of "someone is talking" is lined up
     against the pattern of "a subtitle is on screen" and the shift that fits best is the gap.
4. Read the pattern of gaps across the file:
   all ~0            -> in sync
   all the same      -> constant offset   (shift every line)
   growing steadily  -> framerate drift   (stretch)
   jumps once/twice  -> different cut      (shift each part; the jump is located by checking in between)
   right words, no pattern -> messy        (place each line where it is spoken)
   words don't match -> wrong subtitle     (another episode, cut or language)
   not enough clips  -> needs review       (nothing is changed)
"""
from __future__ import annotations

import logging
import statistics
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

import numpy as np

from ..audio import RATE as SR
from .model import Clip, Spot, SyncVerdict, Transcript
from .subs import Subtitle, normalize

log = logging.getLogger("speechdock.sync")

HZ = 100

ClipFn = Callable[[float, float], Awaitable["np.ndarray | None"]]
TranscribeFn = Callable[["np.ndarray", "str | None"], Awaitable[Transcript]]
VadFn = Callable[["np.ndarray"], Awaitable[list[tuple[float, float]]]]
TickFn = Callable[[], Awaitable[None]]


@dataclass
class Config:
    clips: int = 5
    min_clips: int = 3
    clip_seconds: int = 28  # the engine's window bound, as in the caption pipeline
    tolerance: float = 0.35
    skip_edges: int = 120
    timing_seconds: int = 120
    text_search: int = 90
    timing_search: int = 120
    max_tries: int = 3


def speech_mask(regions, t0: float, t1: float, hz: int = 100) -> np.ndarray:
    """Boolean array sampling [t0, t1) at hz: True where speech."""
    n = max(1, int(round((t1 - t0) * hz)))
    m = np.zeros(n, dtype=bool)
    for s, e in regions:
        a, b = int(round((s - t0) * hz)), int(round((e - t0) * hz))
        a, b = max(0, a), min(n, b)
        if b > a:
            m[a:b] = True
    return m


# ------------------------------------------------------------------ choosing where to listen

def density(cues, duration: float, step: float = 5.0, length: float = 30.0) -> np.ndarray:
    """Characters of dialogue starting in [t, t+length) for t every `step` seconds."""
    n = int(duration // step) + 1
    starts = np.zeros(n)
    for c in cues:
        k = int(c.start // step)
        if 0 <= k < n:
            starts[k] += len(c.plain)
    w = max(1, int(length // step))
    return np.convolve(starts, np.ones(w), mode="full")[:n]


def best_spot(dens, near, radius, lo, hi, step=5.0, used=()):
    """The densest window start within `radius` of `near`, inside [lo, hi], not overlapping `used`."""
    a, b = max(lo, near - radius), min(hi, near + radius)
    best, best_v = None, -1.0
    t = a
    while t <= b:
        if all(abs(t - u) >= 20 for u in used):
            v = dens[min(len(dens) - 1, max(0, int(t // step)))]
            if v > best_v:
                best, best_v = t, v
        t += step
    return best, best_v


def anchors(duration, n, edge, phase=0.5):
    lo, hi = edge, max(edge + 1, duration - edge)
    return [lo + (hi - lo) * (i + phase) / n for i in range(n)], lo, hi


# ------------------------------------------------------------------ measuring one spot

def match_cues(words, cues, min_ratio=0.7):
    """Match subtitle lines to the spoken words. Returns [(cue, spoken_time, ratio)]."""
    toks, times = [], []
    for w in words:
        for t in normalize(w.text).split():
            toks.append(t)
            times.append(w.start)
    out = []
    if len(toks) < 3:
        return out
    for c in cues:
        ct = normalize(c.plain).split()
        if len(ct) < 2 or (len(ct) == 2 and sum(map(len, ct)) < 7):
            continue  # "yes sir", "oh no": too common to place reliably
        k = len(ct)
        scores = []
        for i in range(0, max(1, len(toks) - k + 2)):
            sl = toks[i:i + k]
            if not sl:
                break
            r = SequenceMatcher(None, ct, sl, autojunk=False).ratio()
            if r >= 0.5:
                scores.append((r, i))
        if not scores:
            continue
        scores.sort(reverse=True)
        r, i = scores[0]
        if r < min_ratio:
            continue
        # the same line said twice in the clip ("No! No!"): ambiguous, skip it
        if any(r2 >= r - 0.1 and abs(i2 - i) > k for r2, i2 in scores[1:]):
            continue
        out.append((c, times[i], r))
    return out


def match_text(words, cues, min_ratio=0.7):
    """Match subtitle lines to the spoken words. Returns [(subtitle_time, spoken_time, ratio)]."""
    return [(c.start, t, r) for c, t, r in match_cues(words, cues, min_ratio)]


def window_offset_text(pairs, tol):
    """Robust gap from matched lines: (offset, n_consistent, spread, kept pairs) or None."""
    if not pairs:
        return None
    offs = [s - p for s, p, _ in pairs]
    med = statistics.median(offs)
    keep = [(p, s - p) for s, p, _ in pairs if abs((s - p) - med) <= max(1.0, 3 * tol)]
    good = [o for _, o in keep]
    if len(good) < 3 and not (len(good) >= 2 and len(pairs) == len(good)):
        return None
    med = statistics.median(good)
    spread = statistics.median([abs(o - med) for o in good])
    if spread > max(0.5, tol * 1.5):
        return None
    return med, len(good), spread, keep


# ------------------------------------------------------------------ the wording score

CLEAR = 0.3  # a spoken word counts as clearly heard from this confidence on
MIN_WORDING_WORDS = 30  # fewer clear words than this say nothing about a subtitle's wording


def token_matches(heard: list[str], written: list[str]) -> int:
    """How many of the heard words the written words contain, in order."""
    if not heard or not written:
        return 0
    return sum(block.size for block in SequenceMatcher(None, heard, written, autojunk=False).get_matching_blocks())


def clip_wording(clip: Clip, cues, cfg: "Config", tol: float) -> tuple[int, int, int, float] | None:
    """(heard words the subtitle has, clear heard words, subtitle words, gap) inside the stretch of one clip between
    its first and last matched subtitle line; None when the clip does not line up with the subtitle. Nothing outside
    that stretch counts, so a line cut by the clip's edge cannot look like a missing or invented word."""
    spoken = [x for x in clip.words if x.prob >= CLEAR]
    near = [c for c in cues if clip.t - cfg.text_search <= c.start <= clip.t + clip.length + cfg.text_search]
    found = match_cues(spoken, near)
    res = window_offset_text([(c.start, t, r) for c, t, r in found], tol)
    if not res:
        return None
    off, _, _, keep = res
    kept = {round(p, 6) for p, _ in keep}
    lines = [c for c, t, _ in found if round(t, 6) in kept]
    lo, hi = min(kept), max(c.end for c in lines) - off
    heard = [t for x in spoken if lo - 1e-3 <= x.start <= hi for t in normalize(x.text).split()]
    written = [t for c in cues if lo - 0.5 <= c.start - off <= hi for t in normalize(c.plain).split()]
    return token_matches(heard, written), len(heard), len(written), off


def wording_of(clips: list[Clip], cues, cfg: "Config", tol: float) -> tuple[dict | None, list[float]]:
    """The wording score of a subtitle over the clips a text-mode check recorded, and the gap found at each clip that
    lines up: ``heard`` is the share of the clear spoken words the subtitle's lines contain in order, ``extra`` the
    share of the subtitle's words (in the same stretches) that were not heard, ``words`` how many clear words it rests
    on. The score is None when there are too few words to say anything."""
    hit = heard = written = 0
    gaps = []
    for clip in clips:
        counts = clip_wording(clip, cues, cfg, tol)
        if counts:
            hit, heard, written = hit + counts[0], heard + counts[1], written + counts[2]
            gaps.append(counts[3])
    if heard < MIN_WORDING_WORDS or not written:
        return None, gaps
    return {"heard": round(hit / heard, 3), "extra": round(1 - hit / written, 3), "words": heard}, gaps


RATIOS = (1.0, 25 / 23.976, 23.976 / 25, 24 / 23.976, 23.976 / 24, 25 / 24, 24 / 25)


def _xcorr(sig, kernel):
    """Valid-mode cross-correlation via FFT: out[k] = sum(sig[k:k+len(kernel)] * kernel)."""
    n = sig.size + kernel.size
    f = 1 << (n - 1).bit_length()
    r = np.fft.irfft(np.fft.rfft(sig, f) * np.conj(np.fft.rfft(kernel, f)), f)
    return r[: sig.size - kernel.size + 1]


def window_offset_timing(regions, cues, t0, length, search):
    """Line up speech regions with on-screen subtitle intervals.

    Also tries the common framerate ratios, so a drifting subtitle still lines up inside the window.
    Returns (offset_at_window_middle, z, agreement, ratio) or None."""
    speech = speech_mask(regions, t0, t0 + length, HZ).astype(np.float32)
    if speech.mean() < 0.12:
        return None
    a = 2 * speech - 1
    mid = t0 + length / 2
    best = None
    for r in RATIOS:
        # hypothesis: subtitle_time = r * (speech_time - mid) + mid + offset
        sub_regions = [((c.start - mid) / r + mid, (c.end - mid) / r + mid) for c in cues
                       if c.end > t0 - search * 1.2 and c.start < t0 + length + search * 1.2]
        sm = speech_mask(sub_regions, t0 - search, t0 + length + search, HZ).astype(np.float32)
        if sm.mean() < 0.05:
            continue
        corr = _xcorr(2 * sm - 1, a)
        if corr.size < 3:
            continue
        agree = (corr + a.size) / (2 * a.size)
        k = int(np.argmax(agree))
        if best is None or agree[k] > best[0]:
            best = (float(agree[k]), k, agree, r)
    if best is None:
        return None
    p1, k, agree, r = best
    far = np.concatenate([agree[:max(0, k - HZ)], agree[k + HZ + 1:]])
    p2 = float(far.max()) if far.size else 0.0
    z = (p1 - float(agree.mean())) / (float(agree.std()) + 1e-9)
    if p1 < 0.6 or z < 3.5 or p1 - p2 < 0.03:
        return None
    off = (k / HZ - search) * r  # shift found in the stretched frame, back to subtitle seconds
    return off, z, p1, r


# ------------------------------------------------------------------ the check

class Checker:
    """One sync check of one subtitle against one audio track."""

    def __init__(self, clip_fn: ClipFn, sub: Subtitle, sub_lang: str, audio_lang: str, duration: float, cfg: Config,
                 transcribe: TranscribeFn, vad: VadFn, tolerance: float | None = None, strict: bool = False,
                 tick: TickFn | None = None):
        self.clip_fn = clip_fn  # (start, length) -> float32 samples at 16 kHz
        self.sub = sub
        self.cues = sub.speech_cues(strict=strict)
        self.tolerance = tolerance  # None: the configured one (at least 0.5s in timing mode)
        self.sub_lang = sub_lang
        self.audio_lang = audio_lang or ""
        self.duration = duration
        self.cfg = cfg
        self.transcribe = transcribe
        self.vad = vad
        self.tick = tick
        self.windows: list[dict] = []
        self.text_ok = True if not self.audio_lang else self.audio_lang == sub_lang

    @property
    def tol(self) -> float:
        if self.tolerance:
            return float(self.tolerance)
        return self.cfg.tolerance if self.text_ok else max(0.5, self.cfg.tolerance)

    async def measure(self, t0: float) -> dict:
        """Measure the gap at one spot. Returns a window dict; 'status' is ok / nospeech / nomatch / unclear."""
        if self.tick:
            await self.tick()
        cfg = self.cfg
        length = cfg.clip_seconds if self.text_ok else cfg.timing_seconds
        samples = await self.clip_fn(t0, length)
        w = {"t": round(t0, 1), "len": length}
        if samples is None or samples.size < SR * 2:
            return {**w, "status": "nospeech", "note": "couldn't read audio here"}
        length = samples.size / SR
        regions = [(t0 + s, t0 + e) for s, e in await self.vad(samples)]
        talk = sum(e - s for s, e in regions) / max(1.0, length)
        if talk < 0.15:
            return {**w, "status": "nospeech", "note": f"only {talk:.0%} talking (music, silence or effects)"}
        in_range = [c for c in self.cues if t0 - cfg.text_search <= c.start <= t0 + length + cfg.text_search]
        if self.text_ok:
            tr = await self.transcribe(samples, self.audio_lang or None)
            if tr.language and self.sub_lang and tr.language != self.sub_lang and tr.language_prob >= 0.8 and not self.audio_lang:
                # untagged audio turned out to be another language: switch to timing for the whole check
                self.text_ok = False
                return await self.measure(t0)
            if tr.words:
                words = [replace(x, start=x.start + t0, end=x.end + t0) for x in tr.words]
                spoken = [x for x in words if x.prob >= CLEAR]
                if len(spoken) < 6:
                    return {**w, "status": "nospeech", "note": "too few clear words"}
                pairs = match_text(spoken, in_range)
                res = window_offset_text(pairs, self.tol)
                if res:
                    off, n, spread, keep = res
                    # the gap is measured where the matched lines are, not at the clip start
                    w["t"] = round(statistics.median(p for p, _ in keep), 1)
                    w["clip"] = Clip(t0, length, words)
                    return {**w, "status": "ok", "mode": "text", "offset": round(off, 3), "n": n,
                            "pairs": [[round(p, 2), round(o, 3)] for p, o in keep],
                            "spread": round(spread, 3), "note": f"{n} lines matched"}
                near = [c for c in self.cues if t0 - 5 <= c.start <= t0 + length + 5]
                if len(spoken) >= 15 and len(near) >= 4 and len(pairs) <= 1:
                    return {**w, "status": "nomatch", "mode": "text",
                            "note": f"{len(spoken)} words spoken, {len(near)} subtitle lines here, none match"}
                return {**w, "status": "unclear", "mode": "text", "note": f"only {len(pairs)} line(s) matched"}
            return {**w, "status": "nospeech", "note": "the engine heard no speech"}
        res = window_offset_timing(regions, self.cues, t0, length, cfg.timing_search)
        if res:
            off, z, agree, ratio = res
            # report the gap at the middle of the window, so spots compare like in text mode
            w["t"] = round(t0 + length / 2, 1)
            return {**w, "status": "ok", "mode": "timing", "offset": round(off, 3), "n": 0, "ratio": round(ratio, 5),
                    "z": round(z, 1), "note": f"speech/subtitle pattern fit {agree:.0%}"}
        return {**w, "status": "unclear", "mode": "timing", "note": "no clear fit between speech and subtitles"}

    async def sample(self, n: int, phase: float = 0.5) -> list[dict]:
        """Measure n spots, retrying elsewhere when a spot has no dialogue."""
        cfg = self.cfg
        edge = min(cfg.skip_edges, self.duration * 0.1)
        anc, lo, hi = anchors(self.duration, n, edge, phase)
        hi = max(lo, hi - cfg.clip_seconds)
        dens = density(self.cues, self.duration)
        spacing = (hi - lo) / max(1, n)
        used, out = [w["t"] for w in self.windows], []
        for a in anc:
            tries = [a] + [a + d for d in (120, -120, 240)][:cfg.max_tries]
            for k, near in enumerate(tries):
                t, _ = best_spot(dens, near, min(60, spacing / 2), lo, hi, used=used)
                if t is None:
                    continue
                used.append(t)
                win = await self.measure(t)
                win["try"] = k + 1
                out.append(win)
                if win["status"] in ("ok", "nomatch"):
                    break
        self.windows += out
        return out

    async def run(self) -> SyncVerdict:
        if len(self.cues) < 10:
            return self.verdict("review", "This subtitle has too few dialogue lines to check.")
        await self.sample(self.cfg.clips)
        good = [w for w in self.windows if w["status"] == "ok"]
        nomatch = [w for w in self.windows if w["status"] == "nomatch"]
        if len(nomatch) >= self.cfg.min_clips and len(good) <= 1:
            return self.verdict("mismatch", f"At {len(nomatch)} spots people are talking but none of it matches the "
                                "subtitle. It's probably for another episode, another cut, or another language.")
        if len(good) < self.cfg.min_clips:
            n_ns = sum(1 for w in self.windows if w["status"] == "nospeech")
            return self.verdict("review", f"Only {len(good)} usable spot(s) out of {len(self.windows)} tried "
                                f"({n_ns} had no clear dialogue). Not enough to judge, so nothing was changed.")
        return await self.classify(good, self.tol)

    # -------------------------------------------------------------- reading the pattern
    async def classify(self, good: list[dict], tol: float) -> SyncVerdict:
        good = sorted(good, key=lambda w: w["t"])
        ts = np.array([w["t"] for w in good])
        os_ = np.array([w["offset"] for w in good])
        if np.all(np.abs(os_) <= tol) or close_enough(os_, tol):
            return self.verdict("in_sync", f"In sync: typical gap {abs(float(np.median(os_))):.2f}s, "
                                f"{int((np.abs(os_) <= tol).sum())} of {len(good)} spots within {tol:.2f}s.",
                                offset=float(np.median(os_)))
        a, b = theil_sen(ts, os_)
        resid = os_ - (a + b * ts)
        if np.all(np.abs(resid) <= tol):
            span = ts.max() - ts.min()
            if abs(b) * span <= tol or abs(b) < 2e-4:
                off = float(np.median(os_))
                late = "late" if off > 0 else "early"
                return self.verdict("offset", f"Subtitles are {abs(off):.2f}s {late} all the way through.", offset=off)
            pts = [pp for w in good for pp in w.get("pairs", [])]
            if len(pts) >= 8:  # text mode: fit every matched line, not just one number per spot
                a, b = theil_sen(np.array([p for p, _ in pts]), np.array([o for _, o in pts]))
            return self.verdict("drift", f"Subtitles drift from {a + b * ts.min():+.2f}s to {a + b * ts.max():+.2f}s "
                                f"({fps_hint(b)}).", offset=float(a), slope=float(b))
        segs = await self.find_cuts(good, tol)
        if segs:
            desc = ", ".join(f"{offset:+.1f}s" for _, offset in segs)
            return self.verdict("cut", f"Subtitles were timed for a different cut: {len(segs)} parts ({desc}).",
                                offset=segs[0][1], segments=segs)
        # Right words but gaps with no pattern that shifting or stretching fixes: placing each line where it is
        # spoken can. Timing mode only sees a speech pattern, never words, so it cannot know the words are right.
        if self.text_ok:
            return self.verdict("messy", "The words match the audio but the timing wanders; no single shift or "
                                "stretch fixes it.")
        return self.verdict("review", "The gaps don't follow a pattern that can be fixed by shifting or stretching.")

    async def find_cuts(self, good, tol, max_parts=3, max_probes=5):
        """Group spots into runs with the same gap; locate each jump by checking in between.

        Returns [(start_time, offset)] in subtitle time, or None when the gaps are not a simple cut."""
        parts = [[good[0]]]
        for w in good[1:]:
            if abs(w["offset"] - parts[-1][-1]["offset"]) <= tol:
                parts[-1].append(w)
            else:
                parts.append([w])
        if len(parts) > max_parts or len(parts) < 2:
            return None
        for p in parts:
            if max(x["offset"] for x in p) - min(x["offset"] for x in p) > tol * 2:
                return None
        segs = []
        for left, right in zip(parts, parts[1:]):
            oa, ob = statistics.median(x["offset"] for x in left), statistics.median(x["offset"] for x in right)
            lo, hi = left[-1]["t"], right[0]["t"]
            probes = 0
            while hi - lo > 90 and probes < max_probes:
                mid = (lo + hi) / 2
                win = await self.measure(mid)
                win["probe"] = True
                self.windows.append(win)
                probes += 1
                if win["status"] != "ok":
                    # no dialogue right there: nudge and keep going
                    lo_n = mid + 30 if mid + 30 < hi else lo
                    if lo_n == lo:
                        break
                    win2 = await self.measure(lo_n)
                    win2["probe"] = True
                    self.windows.append(win2)
                    probes += 1
                    if win2["status"] != "ok":
                        break
                    win, mid = win2, lo_n
                if abs(win["offset"] - oa) <= tol:
                    lo = mid
                elif abs(win["offset"] - ob) <= tol:
                    hi = mid
                else:
                    return None  # a third gap: more than a simple cut
            segs.append({"from": lo, "to": hi, "offset": oa, "next": ob})
        # where exactly is the jump? try every pause between lines in the uncertain stretch and keep the one
        # whose re-timed subtitles line up best with the speech actually heard there
        out = [(0.0, round(segs[0]["offset"], 3))]
        all_cues = sorted(self.sub.cues, key=lambda c: c.start)
        for sg in segs:
            out.append((round(await self.locate_cut(sg, all_cues), 3), round(sg["next"], 3)))
        return out

    async def locate_cut(self, sg, all_cues) -> float:
        oa, ob = sg["offset"], sg["next"]
        a, b = sorted((sg["from"] + oa, sg["to"] + ob))
        inside = [c for c in all_cues if a - 10 <= c.start <= b + 10]
        if len(inside) < 2:
            return (a + b) / 2
        cands = [(inside[i].end + inside[i + 1].start) / 2 for i in range(len(inside) - 1)]
        fallback = max((inside[i + 1].start - inside[i].end, cands[i]) for i in range(len(cands)))[1]
        t0 = max(0.0, min(sg["from"], sg["to"]) - 20)
        t1 = max(sg["from"], sg["to"]) + 20
        if t1 - t0 > 600:
            return fallback
        samples = await self.clip_fn(t0, t1 - t0)
        if samples is None or samples.size < SR * 5:
            return fallback
        regions = [(t0 + s, t0 + e) for s, e in await self.vad(samples)]
        speech = 2 * speech_mask(regions, t0, t1, HZ).astype(np.float32) - 1
        if (speech > 0).mean() < 0.1:
            return fallback
        sc = [c for c in self.cues if t0 - 60 <= c.start - min(oa, ob) and c.start - max(oa, ob) <= t1 + 60]
        best, best_score = fallback, None
        for x in cands:
            moved = [((c.start - (oa if c.start <= x else ob)), (c.end - (oa if c.start <= x else ob))) for c in sc]
            m = 2 * speech_mask(moved, t0, t1, HZ).astype(np.float32) - 1
            score = float((m * speech).sum())
            if best_score is None or score > best_score:
                best, best_score = x, score
        return best

    # -------------------------------------------------------------- the answer
    def verdict(self, kind: str, detail: str, offset=None, slope=None, segments=None) -> SyncVerdict:
        modes = {w.get("mode") for w in self.windows if w.get("status") == "ok"}
        mode = "text" if modes == {"text"} else "timing" if modes == {"timing"} else ("text" if self.text_ok else "timing")
        spots = [Spot(w["t"], w["status"], w.get("mode"), w.get("offset"), w.get("note", "")) for w in self.windows]
        clips = [w["clip"] for w in self.windows if w.get("status") == "ok" and w.get("mode") == "text" and "clip" in w]
        wording = wording_of(clips, self.cues, self.cfg, self.tol)[0] if mode == "text" and clips else None
        return SyncVerdict(kind, detail, mode, offset, slope, segments, spots, wording, clips)


NOTICEABLE = 0.3  # a typical gap smaller than this is not visible; single spots wobble by about this much


def close_enough(offsets, tol) -> bool:
    """In sync for a viewer: the typical gap is unnoticeable and at least three spots in four are within the
    tolerance. One stray spot (a line spoken off-screen, a reworded line) must not mark a whole file out of sync:
    on Community that alone flagged 11 of 110 episodes whose typical gap was 0.0-0.25 s."""
    offsets = np.asarray(offsets, dtype=float)
    return abs(float(np.median(offsets))) <= NOTICEABLE and float((np.abs(offsets) <= tol).mean()) >= 0.75


def theil_sen(x, y):
    if len(x) < 2:
        return float(np.median(y)), 0.0
    slopes = [(y[j] - y[i]) / (x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x)) if x[j] != x[i]]
    b = float(np.median(slopes)) if slopes else 0.0
    a = float(np.median(y - b * x))
    return a, b


def fps_hint(b):
    r = 1 + b
    for name, val in (("25 → 23.976 fps", 25 / 23.976), ("23.976 → 25 fps", 23.976 / 25),
                      ("24 → 23.976 fps", 24 / 23.976), ("23.976 → 24 fps", 23.976 / 24),
                      ("25 → 24 fps", 25 / 24), ("24 → 25 fps", 24 / 25)):
        if abs(r - val) < 0.0015:
            return f"looks like a {name} framerate mismatch"
    return f"{b * 3600:+.1f}s per hour"


FIXABLE = ("offset", "drift", "cut")


def apply_fix(sub: Subtitle, v: SyncVerdict) -> Subtitle:
    """A re-timed copy of sub according to verdict v."""
    new = sub.copy()
    if v.kind == "offset":
        o = v.offset
        return new.retime(lambda s, e: (s - o, e - o))
    if v.kind == "drift":
        a, b = v.offset, v.slope
        return new.retime(lambda s, e: ((s - a) / (1 + b), (e - a) / (1 + b)))
    if v.kind == "cut":
        segs = v.segments

        def fn(s, e):
            o = next(offset for start, offset in reversed(segs) if s >= start)
            return s - o, e - o
        return new.retime(fn)
    raise ValueError(f"can't fix a '{v.kind}' result")


async def verify(checker: Checker) -> SyncVerdict:
    """Re-check a fixed subtitle at fresh spots (not the ones the fix was worked out from).

    ``checker`` is built on the repaired subtitle."""
    c = checker
    await c.sample(max(3, c.cfg.min_clips), phase=0.25)
    await c.sample(2, phase=0.8)
    good = [w for w in c.windows if w["status"] == "ok"]
    tol = c.tol
    if len(good) < 2:
        return c.verdict("review", "Couldn't confirm the fix (not enough dialogue at the check spots).")
    if all(abs(w["offset"]) <= tol for w in good):
        return c.verdict("in_sync", f"Confirmed at {len(good)} new spots.", offset=float(np.median([w["offset"] for w in good])))
    if c.text_ok:
        return c.verdict("messy", "The re-timed subtitle still doesn't line up.")
    return c.verdict("review", "The re-timed subtitle still doesn't line up.")
