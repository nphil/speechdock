"""Fake speech services and a synthetic episode with known-correct subtitle timing, for the sync tests.

No audio is ever made: the fake voice detector and the fake recognizer answer from the script, which stands in for
what is really said. Everything is seeded, so the tests are deterministic.
"""
import random
from functools import lru_cache

import numpy as np

from speechdock.captions import media
from speechdock.sync.model import Transcript, Word
from speechdock.audio import RATE

SUBJ = ["the captain", "my brother", "the old doctor", "our neighbor", "the detective", "a stranger", "the teacher",
        "her father", "the pilot", "the mayor", "your cousin", "the engineer", "the waiter", "a young soldier"]
VERB = ["found", "lost", "repaired", "painted", "stole", "opened", "carried", "hid", "sold", "burned", "measured",
        "photographed", "returned", "forgot"]
OBJ = ["the blue box", "a broken radio", "the station keys", "an old map", "the silver car", "three letters",
       "the kitchen door", "a wooden chair", "the secret files", "a red umbrella", "the garden gate", "two tickets"]
WHEN = ["last night", "on Tuesday", "before the storm", "after dinner", "near the bridge", "at the harbor",
        "in the library", "behind the hospital", "during the parade", "this morning"]
VIDEO_SECONDS = 25 * 60
MUSIC = (1200, 1320)


def sentences(n: int, seed: int) -> list[str]:
    rnd = random.Random(seed)
    out = set()
    while len(out) < n:
        s = f"{rnd.choice(SUBJ)} {rnd.choice(VERB)} {rnd.choice(OBJ)} {rnd.choice(WHEN)}"
        out.add(s[0].upper() + s[1:] + ".")
    return sorted(sorted(out), key=lambda _: rnd.random())  # sets iterate in hash order: sort first


@lru_cache(maxsize=None)
def episode(seed: int = 1, minutes: int = 25, music: tuple = MUSIC) -> tuple:
    """(script [(start, end, text)] of who says what when, music cues [(start, end, text)])."""
    rnd = random.Random(seed)
    pool = sentences(600, seed)
    script, t, i = [], 3.0, 0
    while t < minutes * 60 - 8:
        if music[0] <= t < music[1]:
            t = music[1] + 2
            continue
        text = pool[i % len(pool)]
        i += 1
        duration = 1.0 + len(text) * 0.06
        script.append((t, t + duration, text))
        t += duration + rnd.choice([0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 6.0])
    lyrics = [(m, m + 4, "♪ Oh the night is long ♪") for m in range(music[0], music[1] - 4, 8)]
    return tuple(script), tuple(lyrics)


def spoken_words(script, rnd: random.Random, jitter=0.08, word_error=0.08):
    """What a recognizer hears: every word with a time, a few wrong, absolute seconds."""
    words = []
    for s, e, text in script:
        parts = text.rstrip(".").split()
        step = (e - s) / len(parts)
        for k, w in enumerate(parts):
            start = s + k * step + rnd.uniform(-jitter, jitter)
            if rnd.random() < word_error:
                w = rnd.choice(["uh", "the", "and", "fog", "plane"])
            words.append(Word(start, start + step * 0.9, " " + w, 0.9))
    return words


class FakeSpeech:
    """The ``Speech`` the sync package talks to, answering from the script instead of real audio."""

    def __init__(self, script, *, language="en", seed=3):
        self.script = list(script)
        self.language = language
        self.rnd = random.Random(seed)
        self.t0 = 0.0
        self.clips = 0
        self.track_calls = 0

    async def clip(self, video, audio, start, length):
        self.t0 = start
        self.clips += 1
        n = int((min(length, VIDEO_SECONDS - start)) * RATE)
        return np.zeros(n, dtype=np.float32) if n > 0 else None

    async def vad(self, samples):
        t1 = self.t0 + samples.size / RATE
        return [(max(s, self.t0) - self.t0, min(e, t1) - self.t0) for s, e, _ in self.script if e > self.t0 and s < t1]

    async def transcribe(self, samples, language, model=None):
        t1 = self.t0 + samples.size / RATE
        inside = [x for x in self.script if x[1] > self.t0 and x[0] < t1]
        words = [Word(w.start - self.t0, w.end - self.t0, w.text, w.prob)
                 for w in spoken_words(inside, self.rnd) if self.t0 <= w.start < t1]
        return Transcript(words, self.language, 0.99)

    async def track_words(self, video, audio, language, duration, progress, model=None):
        self.track_calls += 1
        await progress(0.5)
        await progress(1.0)
        return spoken_words(self.script, self.rnd)

    async def track_models(self, video, audio, language, duration, progress, models):
        self.track_calls += 1
        await progress(1.0)
        return [spoken_words(self.script, self.rnd) for _ in models]


async def fake_probe(path, timeout=180):
    return {"streams": [{"index": 1, "codec_type": "audio"}], "duration": float(VIDEO_SECONDS)}


AUDIO = {"index": 1, "codec_type": "audio"}


def install_probe(monkeypatch):
    monkeypatch.setattr(media, "probe", fake_probe)


def srt(cues) -> str:
    def stamp(t):
        ms = round(max(0.0, t) * 1000)
        return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
    return "".join(f"{n}\n{stamp(s)} --> {stamp(e)}\n{x}\n\n" for n, (s, e, x) in enumerate(sorted(cues), 1))


def messy_cues(truth, step=150.0, offsets=(2.0, -1.5, 3.0, -2.2, 1.2, -3.0, 2.5)):
    """Right words, but the gap changes every few minutes, up and down: no shift, stretch or single cut fixes it."""
    return [(s + offsets[int(s // step) % len(offsets)], e + offsets[int(s // step) % len(offsets)], x) for s, e, x in truth]
