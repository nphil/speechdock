"""Subtitle reading and writing for the sync check, re-placing a messy subtitle's lines, and the speech adapters."""
import random
import shutil
import subprocess

import numpy as np
import pytest

from speechdock import engine as engine_mod
from speechdock.audio import RATE
from speechdock.captions import media
from speechdock.sync import EngineSpeech, check, repair, speech as speech_mod, subs
from speechdock.sync.align import realign
from speechdock.sync.model import Word
from test_sync_fakes import AUDIO, FakeSpeech, episode, install_probe, messy_cues, sentences, srt

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg is required")


# ------------------------------------------------------------------------------------------ the subtitle

SRT = """1
00:00:01,000 --> 00:00:03,000
<i>Hello there, Captain.</i>

2
00:00:04,000 --> 00:00:06,500
[door slams]

3
00:00:07,000 --> 00:00:09,000
♪ la la la ♪

4
00:00:10,000 --> 00:00:12,000
SHIBUYA STATION

5
00:00:13,000 --> 00:00:30,000
A very long line that stays on screen far too long.

6
00:00:31,000 --> 00:00:33,000
(t/n: a pun on the word)

7
00:00:34,000 --> 00:00:36,000
- Where is it?
- JOHN: Over here.
"""


def test_speech_cues_leave_out_songs_sound_descriptions_and_notes():
    sub = subs.parse(SRT)
    assert [c.plain for c in sub.speech_cues()] == ["Hello there, Captain.", "SHIBUYA STATION", "- Where is it? - JOHN: Over here."]


def test_strict_speech_cues_also_leave_out_sign_like_lines():
    sub = subs.parse(SRT)
    assert "SHIBUYA STATION" not in [c.plain for c in sub.speech_cues(strict=True)]


def test_dumps_keeps_text_tags_and_orders_by_time():
    sub = subs.parse(SRT)
    text = sub.dumps()
    assert "<i>Hello there, Captain.</i>" in text and "♪ la la la ♪" in text
    again = subs.parse(text)
    assert [(c.start, c.end, c.text) for c in again.cues] == [(c.start, c.end, c.text) for c in sub.cues]


def test_retime_clamps_and_drops_lines_pushed_before_zero():
    sub = subs.parse(SRT).retime(lambda s, e: (s - 2, e - 2))
    assert sub.cues[0].start == 0.0 and sub.cues[0].end == 1.0
    assert len(sub.cues) == 7
    sub = subs.parse(SRT).retime(lambda s, e: (s - 3.5, e - 3.5))
    assert sub.cues[0].plain == "[door slams]"  # the first line ended before 0


def test_ass_signs_are_not_speech():
    ass = ("[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\nFormat: Name, Alignment\nStyle: Default,2\nStyle: Sign,8\n\n"
           "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
           "Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,We should go now.\n"
           "Dialogue: 0,0:00:05.00,0:00:08.00,Sign,,0,0,0,,{\\pos(10,10)}Tokyo Station\n")
    sub = subs.parse(ass, "ass")
    assert [c.plain for c in sub.speech_cues()] == ["We should go now."]


def test_normalize_drops_markup_labels_and_punctuation():
    assert subs.normalize("<i>JOHN: Don't go, [sighs] okay?</i>") == "don't go okay"


# ------------------------------------------------------------------------------------------ re-placing lines

def messy_episode(seed=5):
    rnd = random.Random(seed)
    t, script = 3.0, []
    for x in sentences(220, 3):
        d = 1.2 + len(x) * 0.045
        script.append((t, t + d, x))
        t += d + rnd.choice([0.4, 0.8, 1.5, 3.0])
    messy, off = [], 0.0
    for k, (s, e, x) in enumerate(script):
        if k % 7 == 0:
            off = rnd.uniform(-3, 3)
        messy.append((s + off + rnd.uniform(-.3, .3), e + off + 0.3, x))
    messy += [(400.0, 404.0, "♪ la la la ♪"), (100.0, 103.0, "[door slams]")]
    words = []
    for s, e, x in script:
        parts = x.rstrip(".").split()
        step = (e - s) / len(parts)
        for k, w in enumerate(parts):
            if rnd.random() < 0.08:
                w = rnd.choice(["uh", "fog", "plane"])  # the recognizer gets some words wrong
            words.append(Word(s + k * step + rnd.uniform(-.05, .05), s + (k + .9) * step, " " + w))
    return script, messy, words


def test_realign_places_lines_where_they_are_spoken():
    script, messy, words = messy_episode()
    sub = subs.parse(srt(sorted(messy)))
    new, share = realign(sub, words)
    assert new is not None and share > 0.9
    truth = {x: s for s, _, x in script}
    errs = sorted(abs(c.start - truth[c.text]) for c in new.cues if c.text in truth)
    assert errs[int(len(errs) * 0.95)] < 0.35
    assert sorted(c.text for c in new.cues if c.text in ("♪ la la la ♪", "[door slams]")) == ["[door slams]", "♪ la la la ♪"]
    assert all(c.end > c.start for c in new.cues)
    assert len(new.cues) == len(sub.cues)


def test_realign_refuses_another_episodes_subtitle():
    script, _, words = messy_episode()
    other = srt([(s, e, x) for (s, e, _), x in zip(script, sentences(220, 77))])
    new, share = realign(subs.parse(other), words)
    assert new is None and share < 0.6


def test_realign_needs_enough_words():
    new, share = realign(subs.parse(SRT), [Word(0, 1, "hello")])
    assert (new, share) == (None, 0.0)


async def test_messy_subtitle_is_found_and_realigned(tmp_path, monkeypatch):
    install_probe(monkeypatch)
    script = episode()[0]
    truth = [(s, e + 0.3, x) for s, e, x in script]
    path = tmp_path / "episode.en.srt"
    path.write_text(srt(messy_cues(truth)), encoding="utf-8")
    speech = FakeSpeech(script)
    verdict = await check(tmp_path / "episode.mkv", path, audio=AUDIO, audio_lang="eng", speech=speech)
    assert verdict.kind == "messy" and verdict.mode == "text"
    fix = await repair(tmp_path / "episode.mkv", path, verdict, audio=AUDIO, audio_lang="eng", speech=speech)
    assert speech.track_calls == 1  # the track is transcribed once
    assert fix.method == "realign" and fix.verified.kind == "in_sync"
    where = {x: s for s, _, x in truth}
    errs = sorted(abs(c.start - where[c.text]) for c in subs.parse(fix.srt).cues if c.text in where)
    assert errs[int(len(errs) * 0.95)] <= 0.35


async def test_realign_refusal_is_reported_not_written(tmp_path, monkeypatch):
    install_probe(monkeypatch)
    script = episode()[0]
    path = tmp_path / "episode.en.srt"
    path.write_text(srt(messy_cues([(s, e + 0.3, x) for s, e, x in script])), encoding="utf-8")
    from speechdock.sync import SyncVerdict
    fix = await repair(tmp_path / "episode.mkv", path, SyncVerdict("messy", "", "text"), audio=AUDIO, audio_lang="eng",
                       speech=FakeSpeech(episode(seed=99)[0]))  # the audio is another episode
    assert fix.srt is None and fix.verified is None and "found in the audio" in fix.detail


# ------------------------------------------------------------------------------------------ speech adapters

def test_language_code_reads_every_spelling():
    assert [speech_mod.language_code(x) for x in ("eng", "en", "en-US", "English", "jpn", "fra", "und", "", None, "xx")] == \
        ["en", "en", "en", "en", "ja", "fr", "", "", "", ""]


def test_regions_from_probabilities_hysteresis_and_padding():
    frame = 512 / RATE
    probs = [0.1] * 10 + [0.9] * 30 + [0.4] * 5 + [0.9] * 10 + [0.1] * 40 + [0.9] * 3 + [0.1] * 20
    regions = speech_mod.regions_from_probabilities(probs)
    # a dip to 0.4 does not end speech; 0.3 s below 0.35 does; a 3-frame blip is too short to count
    assert len(regions) == 1
    start, end = regions[0]
    assert start == pytest.approx(10 * frame - 0.1) and end == pytest.approx(55 * frame + 0.1)


class StubEngine:
    def __init__(self, tag):
        self.tag, self.calls = tag, []

    async def transcribe_words(self, wav, model, language):
        self.calls.append(("words", model, language, len(wav)))
        return [engine_mod.Word(0.5, 0.9, " hello", 0.8)], 0

    async def detect(self, wav, model):
        self.calls.append(("detect", model))
        return {"language_code": "ja", "probability": 0.95}


def stub_speech(**kw):
    engines = {}

    async def engine_for(model):
        return engines.setdefault(model, StubEngine(model))
    return EngineSpeech(engine_for, vad_model="unused.onnx", **kw), engines


async def test_english_goes_to_parakeet_and_other_languages_to_whisper_small():
    speech, engines = stub_speech()
    clip = np.zeros(RATE * 2, dtype=np.float32)
    english = await speech.transcribe(clip, "en")
    assert english.language == "en" and english.words == [Word(0.5, 0.9, " hello", 0.8)]
    await speech.transcribe(clip, "de")
    assert engines[speech_mod.PARAKEET_MODEL].calls[0][:3] == ("words", speech_mod.PARAKEET_MODEL, "en")
    assert engines[speech_mod.WHISPER_MODEL].calls[0][:3] == ("words", speech_mod.WHISPER_MODEL, "de")


async def test_unknown_language_is_detected_first_then_recognized_in_that_language():
    speech, engines = stub_speech()
    result = await speech.transcribe(np.zeros(RATE * 2, dtype=np.float32), None)
    assert (result.language, result.language_prob) == ("ja", 0.95)
    assert [c[0] for c in engines[speech_mod.WHISPER_MODEL].calls] == ["detect", "words"]
    assert speech_mod.PARAKEET_MODEL not in engines


async def test_a_window_refused_for_a_second_model_has_no_words_from_it_but_the_first_model_must_answer(monkeypatch, tmp_path):
    async def extract(video, audio, extra, work, duration, progress):
        (work / "a.pcm").write_bytes(b"\0" * 8)
        return work / "a.pcm", None, None
    monkeypatch.setattr(speech_mod.media, "extract", extract)
    monkeypatch.setattr(speech_mod.windows, "window_bounds", lambda pcm: [(0, RATE * 10), (RATE * 10, RATE * 20)])
    monkeypatch.setattr(speech_mod.windows, "read_window", lambda pcm, begin, end: b"w%d" % begin)

    class Picky(StubEngine):
        async def transcribe_words(self, wav, model, language):
            if wav == b"w0" and self.tag == self.refuses:
                raise engine_mod.ResponseRejected("Invalid or overlapping subtitle timings")
            return await super().transcribe_words(wav, model, language)

    async def engine_for(model):
        return Picky(model)

    async def progress(fraction):
        pass
    speech = EngineSpeech(engine_for, vad_model="unused.onnx", workdir=tmp_path)
    Picky.refuses = "second"
    first, second = await speech.track_models(tmp_path / "v.mkv", AUDIO, "en", 20.0, progress, [None, "second"])
    assert [w.start for w in first] == [0.5, 10.5] and [w.start for w in second] == [10.5]
    Picky.refuses = speech_mod.PARAKEET_MODEL
    with pytest.raises(engine_mod.ResponseRejected):
        await speech.track_models(tmp_path / "v.mkv", AUDIO, "en", 20.0, progress, [None, "second"])


async def test_vad_starts_each_clip_fresh_and_returns_regions(monkeypatch):
    seen = []

    class Detector:
        def __init__(self, path):
            self.state, self.context = np.ones((2, 1, 128), dtype=np.float32), np.ones((1, 64), dtype=np.float32)

        def probabilities(self, pcm):
            seen.append((self.state.sum(), self.context.sum(), len(pcm)))
            return iter([0.1] * 5 + [0.9] * 20 + [0.1] * 30)

    monkeypatch.setattr(speech_mod, "SpeechDetector", Detector)
    speech, _ = stub_speech()
    clip = np.zeros(RATE * 3, dtype=np.float32)
    first, second = await speech.vad(clip), await speech.vad(clip)
    assert first == second and len(first) == 1
    assert seen == [(0, 0, RATE * 3 * 2)] * 2
    assert await speech.vad(np.zeros(100, dtype=np.float32)) == []


@pytest.fixture(scope="module")
def two_tone_video(tmp_path_factory):
    """70 s with two audio streams (index 0: 200 Hz, index 1: 800 Hz); raw PCM, so it is quick to make."""
    path = tmp_path_factory.mktemp("sync-video") / "v.mkv"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "sine=frequency=200:sample_rate=16000:duration=70",
                    "-f", "lavfi", "-i", "sine=frequency=800:sample_rate=16000:duration=70",
                    "-map", "0", "-map", "1", "-c:a", "pcm_s16le", str(path)], check=True)
    return path


@needs_ffmpeg
async def test_clip_reads_the_chosen_stream_at_the_requested_time(two_tone_video):
    speech, _ = stub_speech()
    low = await speech.clip(two_tone_video, {"index": 0}, 10.0, 3.0)
    high = await speech.clip(two_tone_video, {"index": 1}, 10.0, 3.0)
    assert low.dtype == np.float32 and abs(low.size - 3 * RATE) <= 1024 and abs(high.size - 3 * RATE) <= 1024

    def zero_crossings(x):
        return int(np.count_nonzero(np.diff(np.signbit(x))))
    assert zero_crossings(high) > 3 * zero_crossings(low)  # 800 Hz against 200 Hz: the right stream was read
    assert await speech.clip(two_tone_video, {"index": 0}, 500.0, 3.0) is None  # past the end


@needs_ffmpeg
async def test_track_words_offsets_each_window_and_removes_its_work_files(two_tone_video, tmp_path):
    work = tmp_path / "sync-work"  # not there yet, as on a fresh data volume
    speech, engines = stub_speech(workdir=work)
    progress = []

    async def note(fraction):
        progress.append(fraction)

    words = await speech.track_words(two_tone_video, {"index": 0}, "en", 70.0, note)
    starts = [w.start for w in words]
    assert len(words) >= 3 and starts == sorted(starts) and starts[0] == pytest.approx(0.5)
    assert starts[-1] > 40  # later windows are offset by where they begin in the track
    assert progress[-1] == 1.0
    assert not [p for p in work.iterdir() if p.name.startswith("sync-")]


async def test_check_without_speech_services_is_an_error(tmp_path):
    sub = tmp_path / "v.en.srt"
    sub.write_text(SRT)
    with pytest.raises(RuntimeError, match="speech"):
        await check(tmp_path / "v.mkv", sub, audio={"index": 1}, audio_lang="en")


async def test_audio_stream_that_is_not_in_the_file_is_refused(tmp_path, monkeypatch):
    install_probe(monkeypatch)
    sub = tmp_path / "v.en.srt"
    sub.write_text(SRT)
    with pytest.raises(media.MediaError, match="not in the video"):
        await check(tmp_path / "v.mkv", sub, audio={"index": 9}, audio_lang="en", speech=FakeSpeech([]))
