"""The sync check and repair end to end, on a synthetic episode with fake speech services."""
import pytest

from speechdock.sync import check, repair
from speechdock.sync.measure import apply_fix
from speechdock.sync import subs
from test_sync_fakes import AUDIO, FakeSpeech, MUSIC, episode, install_probe, sentences, srt

TOL = 0.35
SCRIPT, LYRICS = episode()
TRUTH = [(s, e + 0.3, x) for s, e, x in SCRIPT] + list(LYRICS)


def shifted(d):
    return [(s + d, e + d, x) for s, e, x in TRUTH]


def drifted(r):
    return [(s * r, e * r, x) for s, e, x in TRUTH]


def cut(at, d):
    return [(s + (d if s >= at else 0), e + (d if s >= at else 0), x) for s, e, x in TRUTH]


OTHER_SCRIPT = episode(seed=99)[0]
WRONG_EPISODE = [(s, e + 0.3, x) for s, e, x in OTHER_SCRIPT]

CASES = {
    "in_sync": (TRUTH, "in_sync", None),
    "late_2.2s": (shifted(2.2), "offset", 2.2),
    "early_1.5s": (shifted(-1.5), "offset", -1.5),
    "framerate_25_vs_23.976": (drifted(23.976 / 25), "drift", None),
    "different_cut_+45s_at_12min": (cut(720, 45.0), "cut", None),
    "wrong_episode": (WRONG_EPISODE, "mismatch", None),
}


@pytest.fixture(autouse=True)
def probe(monkeypatch):
    install_probe(monkeypatch)


def write(tmp_path, cues):
    path = tmp_path / "episode.en.srt"
    path.write_text(srt(cues), encoding="utf-8")
    return tmp_path / "episode.mkv", path


async def run_check(tmp_path, cues, audio_lang, **kw):
    video, path = write(tmp_path, cues)
    speech = FakeSpeech(SCRIPT)
    return video, path, speech, await check(video, path, audio=AUDIO, audio_lang=audio_lang, speech=speech, **kw)


def errors_against_truth(srt_text):
    where = {x: s for s, _, x in TRUTH if "♪" not in x}
    fixed = subs.parse(srt_text)
    errs = sorted(abs(c.start - where[c.text]) for c in fixed.cues if c.text in where)
    return errs


@pytest.mark.parametrize("mode,audio_lang", [("text", "eng"), ("timing", "jpn")])
@pytest.mark.parametrize("name", CASES)
async def test_check_and_repair(tmp_path, name, mode, audio_lang):
    cues, want, want_offset = CASES[name]
    if mode == "timing" and want == "mismatch":
        pytest.skip("timing mode sees only when people talk; it cannot tell a wrong episode from a bad fit")
    video, path, speech, verdict = await run_check(tmp_path, cues, audio_lang)
    assert verdict.kind == want, verdict.detail
    assert verdict.mode == mode
    assert want_offset is None or abs(verdict.offset - want_offset) <= TOL
    assert verdict.spots and all(s.status in {"ok", "nospeech", "nomatch", "unclear"} for s in verdict.spots)
    if want in ("offset", "drift", "cut"):
        fix = await repair(video, path, verdict, audio=AUDIO, audio_lang=audio_lang, speech=speech)
        assert fix.method == {"offset": "shift", "drift": "stretch", "cut": "cut"}[want]
        assert fix.verified.kind == "in_sync", (fix.verified.detail, fix.verified.spots)
        errs = errors_against_truth(fix.srt)
        assert errs[int(len(errs) * 0.98)] <= TOL, f"worst {errs[-1]:.2f}s"
    else:
        fix = await repair(video, path, verdict, audio=AUDIO, audio_lang=audio_lang, speech=speech)
        assert fix.srt is None and fix.verified is None  # nothing to retime for these


async def test_in_sync_subtitle_is_not_touched_by_repair(tmp_path):
    video, path, speech, verdict = await run_check(tmp_path, TRUTH, "eng")
    fix = await repair(video, path, verdict, audio=AUDIO, audio_lang="eng", speech=speech)
    assert (fix.srt, fix.method, fix.verified) == (None, None, None)


async def test_cut_segments_are_subtitle_time_parts(tmp_path):
    _, _, _, verdict = await run_check(tmp_path, cut(720, 45.0), "eng")
    assert verdict.kind == "cut"
    (first_start, first), (second_start, second) = verdict.segments
    assert first_start == 0 and abs(first) <= TOL and abs(second - 45.0) <= TOL
    # the jump is placed in the pause before the first late line (the cut is at 12:00)
    assert 700 < second_start < 780
    assert verdict.offset == first


async def test_spot_on_music_is_retried_elsewhere(tmp_path):
    """The subtitle shows dialogue where the audio is only a concert: that spot is thrown away, not counted."""
    over_music = [(t, t + 3, x) for t, x in zip(range(MUSIC[0] + 2, MUSIC[1], 5), sentences(40, 7))]
    _, _, _, verdict = await run_check(tmp_path, TRUTH + over_music, "eng")
    assert verdict.kind == "in_sync", verdict.detail
    concert = [s for s in verdict.spots if MUSIC[0] <= s.t <= MUSIC[1]]
    assert concert and all(s.status == "nospeech" for s in concert)
    assert sum(s.status == "ok" for s in verdict.spots) >= 3


async def test_music_only_audio_needs_review_and_changes_nothing(tmp_path):
    video, path = write(tmp_path, TRUTH)
    speech = FakeSpeech([])  # nobody ever talks
    verdict = await check(video, path, audio=AUDIO, audio_lang="eng", speech=speech)
    assert verdict.kind == "review"
    assert all(s.status == "nospeech" for s in verdict.spots)
    fix = await repair(video, path, verdict, audio=AUDIO, audio_lang="eng", speech=speech)
    assert fix.srt is None


async def test_subtitle_with_too_few_lines_needs_review(tmp_path):
    video, path = write(tmp_path, TRUTH[:6])
    verdict = await check(video, path, audio=AUDIO, audio_lang="eng", speech=FakeSpeech(SCRIPT))
    assert verdict.kind == "review" and "too few" in verdict.detail


async def test_foreign_audio_defaults_to_timing_and_english_audio_to_text(tmp_path):
    _, _, _, english = await run_check(tmp_path, TRUTH, "en")
    _, _, _, japanese = await run_check(tmp_path, TRUTH, "ja")
    assert (english.mode, japanese.mode) == ("text", "timing")
    assert all(s.mode in (None, "timing") for s in japanese.spots)


async def test_unknown_audio_language_that_is_not_english_switches_to_timing(tmp_path):
    video, path = write(tmp_path, TRUTH)
    speech = FakeSpeech(SCRIPT, language="ja")  # the recognizer detects Japanese
    verdict = await check(video, path, audio=AUDIO, audio_lang="und", speech=speech)
    assert verdict.mode == "timing" and verdict.kind == "in_sync"


async def test_anime_dub_check_tolerates_looser_timing(tmp_path):
    """0.6 s off is a fault for a normal subtitle, but an anime dub caption follows the dub loosely (0.75 s)."""
    cues = shifted(0.6)
    _, _, _, normal = await run_check(tmp_path, cues, "eng")
    _, _, _, dub = await run_check(tmp_path, cues, "eng", anime=True)
    assert normal.kind == "offset" and dub.kind == "in_sync"


async def test_anime_timing_check_ignores_signs(tmp_path):
    sign_like = [(t, t + 2, "SHIBUYA STATION") for t in range(200, 1100, 37)]
    _, _, _, verdict = await run_check(tmp_path, TRUTH + sign_like, "jpn", anime=True)
    assert verdict.kind == "in_sync"


async def test_progress_runs_to_one_and_may_cancel(tmp_path):
    seen = []

    async def progress(fraction):
        seen.append(fraction)

    video, path = write(tmp_path, TRUTH)
    await check(video, path, audio=AUDIO, audio_lang="eng", speech=FakeSpeech(SCRIPT), progress=progress)
    assert seen[-1] == 1.0 and seen == sorted(seen) and len(seen) >= 3

    class Stop(Exception):
        pass

    def cancel(fraction):
        raise Stop

    with pytest.raises(Stop):
        await check(video, path, audio=AUDIO, audio_lang="eng", speech=FakeSpeech(SCRIPT), progress=cancel)


async def test_repair_does_not_write_files(tmp_path):
    video, path = write(tmp_path, shifted(2.2))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    speech = FakeSpeech(SCRIPT)
    verdict = await check(video, path, audio=AUDIO, audio_lang="eng", speech=speech)
    await repair(video, path, verdict, audio=AUDIO, audio_lang="eng", speech=speech)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


async def test_repair_that_does_not_check_out_is_reported_unverified(tmp_path):
    """A shift worked out from the wrong numbers must not come back as verified."""
    video, path, speech, verdict = await run_check(tmp_path, shifted(2.2), "eng")
    from dataclasses import replace
    wrong = replace(verdict, offset=-3.0)
    fix = await repair(video, path, wrong, audio=AUDIO, audio_lang="eng", speech=speech)
    assert fix.srt is not None and fix.verified.kind != "in_sync" and "did not check out" in fix.detail


def test_apply_fix_cut_keeps_part_boundaries():
    sub = subs.parse(srt([(10, 12, "a b"), (100, 102, "c d"), (200, 202, "e f")]))
    from speechdock.sync import SyncVerdict
    fixed = apply_fix(sub, SyncVerdict("cut", "", "text", 1.0, segments=[(0.0, 1.0), (150.0, 31.0)]))
    assert [round(c.start) for c in fixed.cues] == [9, 99, 169]


@pytest.mark.parametrize("offsets,expected", [
    ([0.124, -0.57, 0.059, 0.161, 0.13, 0.121, 0.065, 0.057], True),  # Community S02E17: one stray spot
    ([-0.102, 0.112, -0.004, -0.152, -0.37], True),  # S01E01: 0.15 s of wobble, not a drift worth fixing
    ([-0.543, -0.636, -0.414, -0.318, -0.474], False),  # S03E18: half a second early throughout
    ([0.257, -0.19, -0.439, -0.536, -0.303], False),  # S03E02: drifts to 0.5 s early
    ([0.051, -0.363, -0.561, -0.724, -0.114, -0.038, -0.331, -0.833, -0.135, -0.966], False),  # S06E12: wanders to 1 s
])
def test_small_wobble_is_in_sync_but_real_gaps_are_not(offsets, expected):
    from speechdock.sync.measure import close_enough
    assert close_enough(offsets, TOL) is expected
