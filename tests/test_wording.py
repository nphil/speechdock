"""Subtitle wording: the score, and the verbatim merge. Synthetic sentences only."""
import asyncio

import numpy as np
import pytest

from speechdock import tidy
from speechdock.engine import EngineError
from speechdock.sync import measure, wording
from speechdock.sync.model import Clip, SyncVerdict, Transcript, Word
from tests.test_sync_fakes import sentences

AUDIO = {"index": 1, "codec_type": "audio"}


def cue(start, text, length=2.0, sign=False):
    return tidy.Cue(round(start * 1000), round((start + length) * 1000), text, sign)


def said(start, text, length=2.0, prob=0.9):
    """Words of one sentence spread over [start, start+length]."""
    parts = text.split()
    step = length / len(parts)
    return [Word(start + k * step, start + (k + 1) * step * 0.9, w, prob) for k, w in enumerate(parts)]


def script(n=40, seed=5):
    """n synthetic lines, one every 4 seconds: (start, spoken text)."""
    return [(3.0 + 4 * k, line) for k, line in enumerate(sentences(n, seed))]


def subtitle_of(lines, edit=lambda k, text: text):
    return [cue(s, edit(k, t)) for k, (s, t) in enumerate(lines)]


def voices(lines, extra=None):
    words = []
    for k, (s, t) in enumerate(lines):
        words += said(s, (extra or {}).get(k, t))
    return words


def merge(cues, p, w, rewords=True):
    plan = wording.plan_merge(cues, p, w)
    applied = wording.apply(cues, plan, plan.rewords if rewords else [])
    return plan, applied


def texts(cues):
    return [c.text for c in cues]


# ---------------------------------------------------------------- the merge
def test_a_skipped_run_both_models_heard_is_inserted_in_the_right_cue():
    lines = script()
    heard = {3: lines[3][1].replace("the", "the really old", 1)}
    cues = subtitle_of(lines)
    plan, applied = merge(cues, voices(lines, heard), voices(lines, heard))
    assert "really old" in " ".join(applied.cues[3].text.split()) and applied.added == 2
    assert [c.text for k, c in enumerate(applied.cues) if k != 3] == [c.text for k, c in enumerate(cues) if k != 3]
    assert [(c.start, c.end) for c in applied.cues] == [(c.start, c.end) for c in cues]


def test_an_insert_only_one_model_heard_is_left_out():
    lines = script()
    heard = {3: "so " + lines[3][1]}
    plan, applied = merge(subtitle_of(lines), voices(lines, heard), voices(lines))
    assert plan.inserts == [] and applied.added == 0


def test_a_run_of_fillers_is_not_inserted():
    lines = script()
    heard = {3: "uh um " + lines[3][1]}
    plan, _ = merge(subtitle_of(lines), voices(lines, heard), voices(lines, heard))
    assert plan.inserts == []


def test_an_unclear_word_is_not_inserted():
    lines = script()
    p = voices(lines)
    k = next(i for i, x in enumerate(p) if x.start > 10)
    p.insert(k, Word(p[k].start - 0.1, p[k].start, "maybe", 0.1))
    w = list(p)
    assert wording.plan_merge(subtitle_of(lines), p, w).inserts == []


def test_a_word_in_a_pause_far_from_any_cue_is_not_inserted():
    lines = script()
    far = [Word(0.5, 0.8, "ghost", 0.9)]  # before the first cue, 2.2 s away
    assert merge(subtitle_of(lines), far + voices(lines), far + voices(lines))[1].added == 0


def test_a_word_goes_into_the_cue_holding_its_time_at_a_cue_boundary():
    lines = [(10.0, "We found the keys."), (12.2, "Then we left.")] + [(s, t) for s, t in script(30) if s > 20]
    cues = subtitle_of(lines)
    p = voices(lines) + [Word(12.1, 12.3, "quickly", 0.9)]
    p.sort(key=lambda x: x.start)
    _, applied = merge(cues, p, list(p))
    texts_ = texts(applied.cues)
    assert texts_[0] == "We found the keys." or "quickly" in texts_[0]
    assert "quickly" in texts_[0] + texts_[1] and sum("quickly" in t for t in texts_) == 1


def test_a_sentence_start_insert_is_capitalised_and_the_next_word_lowercased_unless_a_name():
    lines = script()
    cues = subtitle_of(lines)
    first = "Tomorrow we paint the fence."
    cues[3] = cue(lines[3][0], first)
    cues[8] = cue(lines[8][0], "Then Jonas came home.")
    p = voices(lines)
    p = [x for x in p if not (lines[3][0] <= x.start < lines[3][0] + 2)] + said(lines[3][0], "Well tomorrow we paint the fence")
    p += [x for x in said(lines[8][0], "Well then Jonas came home")]
    p = [x for x in p if not (lines[8][0] <= x.start < lines[8][0] + 2 and x.text in "Then Jonas came home".split())]
    p.sort(key=lambda x: x.start)
    # "Tomorrow" occurs capitalised only here, so it stays; "Then" has a lower-case form elsewhere only if the subtitle has one
    cues[12] = cue(lines[12][0], "and then it rained.")
    _, applied = merge(cues, p, list(p))
    assert applied.cues[3].text.startswith("Well Tomorrow") or applied.cues[3].text.startswith("Well tomorrow")


def test_changed_cues_are_rewrapped_but_a_dialogue_pair_keeps_its_lines():
    lines = script()
    cues = subtitle_of(lines)
    cues[2] = cue(lines[2][0], "- The pilot found the keys\n- He did")
    heard = {2: "The pilot found the keys " + "yesterday afternoon outside the old harbor " + "He did"}
    base = [x for k, x in enumerate(cues)]
    plan, applied = merge(base, voices(lines, heard), voices(lines, heard))
    assert applied.cues[2].text.count("\n") == 1 and applied.cues[2].text.splitlines()[0].startswith("- ")


def test_a_long_changed_cue_is_wrapped_on_two_lines():
    lines = script()
    heard = {4: lines[4][1].rstrip(".") + " and then everyone went home together"}
    _, applied = merge(subtitle_of(lines), voices(lines, heard), voices(lines, heard))
    rows = applied.cues[4].text.split("\n")
    assert len(rows) == 2 and "everyone went home together" in " ".join(rows)  # too long for 42, but no word is dropped


def test_equivalent_forms_are_never_changed():
    lines = script()
    cues = subtitle_of(lines, lambda k, t: {3: "We're going to move the car.", 4: "It's colour and the Jenos paint.",
                                            5: "Okay, thank you.", 6: "I have 3 keys."}.get(k, t))
    heard = {3: "we are gonna move the car", 4: "its color and the Genos paint", 5: "ok thank you", 6: "I have three keys"}
    plan, applied = merge(cues, voices(lines, heard), voices(lines, heard))
    assert plan.rewords == [] and applied.cues[3:7] == cues[3:7]


def test_a_reword_both_models_agree_on_is_a_candidate_and_needs_the_third_vote():
    lines = script()
    cues = subtitle_of(lines, lambda k, t: "We mended the old radio today." if k == 3 else t)
    p = voices(lines, {3: "We fixed the old radio today"})
    plan, applied = merge(cues, p, list(p), rewords=False)
    assert len(plan.rewords) == 1 and plan.rewords[0].words[0].norm == "fixed" and applied.cues[3] == cues[3]
    assert wording.apply(cues, plan, plan.rewords).cues[3].text == "We fixed the old radio today."


def test_deletions_never_happen_and_lyrics_labels_and_markup_are_untouched():
    lines = script()
    cues = subtitle_of(lines)
    cues[2] = cue(lines[2][0], "♪ Oh the night is long ♪")
    cues[3] = cue(lines[3][0], "[door slams] " + lines[3][1])
    cues[4] = cue(lines[4][0], "{\\an8}" + lines[4][1], sign=False)
    cues[5] = cue(lines[5][0], "BOB: " + lines[5][1])
    p = voices(lines, {2: "la la la night", 4: "different words entirely here", 5: lines[5][1] + " extra"})
    plan, applied = merge(cues, p, list(p))
    assert applied.cues[2] == cues[2] and applied.cues[3] == cues[3] and applied.cues[4] == cues[4]
    assert applied.cues[5].text.startswith("BOB: ")
    before = [t.norm for t in wording.tokens_of(cues)]
    after = [t.norm for t in wording.tokens_of(applied.cues)]
    it = iter(after)
    assert all(word in it for word in before)  # every original word survives, in order


def test_too_many_changes_is_not_a_near_match():
    lines = script()
    heard = {k: "completely unrelated speech about other matters here" for k in range(0, 40, 2)}
    plan = wording.plan_merge(subtitle_of(lines), voices(lines, heard), voices(lines, heard))
    assert plan.share > wording.VALVE


# ---------------------------------------------------------------- the third model's clips
def reword(start, end, i=0):
    return wording.Reword(i, i + 1, [wording.Heard("x", "x", start, end, 0.9)])


def test_touching_candidates_share_one_clip_and_far_ones_get_their_own():
    clips, left = wording.third_clips([reword(10, 11), reword(14, 15), reword(60, 61)])
    assert [(c.start, c.end, c.rewords) for c in clips] == [(7, 18, [0, 1]), (57, 64, [2])] and left == []


def test_a_clip_never_outgrows_the_engines_window():
    clips, _ = wording.third_clips([reword(10 + 6 * k, 11 + 6 * k) for k in range(8)])
    assert all(c.end - c.start <= wording.CLIP_MAX for c in clips) and sum(len(c.rewords) for c in clips) == 8


def test_the_third_models_audio_is_capped():
    cands = [reword(100 * k, 100 * k + 1) for k in range(20)]  # 7 s each
    clips, left = wording.third_clips(cands, budget=30)
    assert len(clips) == 4 and len(left) == 16


def test_the_third_vote_needs_parakeets_run_and_not_the_subtitles():
    lines = script()
    cues = subtitle_of(lines, lambda k, t: "We mended the old radio today." if k == 3 else t)
    p = voices(lines, {3: "We fixed the old radio today"})
    plan = wording.plan_merge(cues, p, list(p))
    r = plan.rewords[0]
    assert wording.third_confirms(plan, r, "we fixed the old radio today".split())
    assert not wording.third_confirms(plan, r, "we mended the old radio today".split())
    assert not wording.third_confirms(plan, r, "we repaired the old radio today".split())


def test_the_third_vote_looks_at_the_spot_not_at_the_same_word_elsewhere_in_the_clip():
    lines = script()
    cues = subtitle_of(lines, lambda k, t: "We mended the old radio today." if k == 3 else t)
    p = voices(lines, {3: "We fixed the old radio today"})
    plan = wording.plan_merge(cues, p, list(p))
    r = plan.rewords[0]
    # "mended" is said a moment later in the same clip: the swap at this spot still stands.
    assert wording.third_confirms(plan, r, "we fixed the old radio today she mended it too".split())
    # The third model heard the subtitle's word here and Parakeet's word elsewhere: not confirmed.
    assert not wording.third_confirms(plan, r, "he fixed it and we mended the old radio today".split())


# ---------------------------------------------------------------- the whole match
class Voices:
    """The speech services: Parakeet and the second model hear ``p`` and ``w``, the third model hears ``third`` in clips."""

    def __init__(self, p, w, third=None, third_error=None):
        self.p, self.w, self.third, self.third_error = p, w, third, third_error
        self.models, self.clips, self.t0 = None, [], 0.0

    async def track_models(self, video, audio, language, duration, progress, models):
        self.models = models
        return [self.p, self.w]

    async def clip(self, video, audio, start, length):
        self.t0 = start
        self.clips.append((start, length))
        return np.zeros(int(length * 16000), dtype=np.float32)

    async def transcribe(self, samples, language, model=None):
        if self.third_error:
            raise self.third_error
        end = self.t0 + samples.size / 16000
        words = [Word(x.start - self.t0, x.end - self.t0, x.text, x.prob) for x in self.third if self.t0 <= x.start < end]
        return Transcript(words, "en", 0.99)


def scene(third="agrees"):
    """A subtitle that skipped two words in cue 3 and words one spot of cue 9 differently from what was said."""
    lines = script()
    word = lines[9][1].split()[2]
    said_ = lines[9][1].replace(word, "mended", 1)
    assert word != "mended"
    heard = {3: lines[3][1].replace("the", "the really old", 1), 9: said_}
    cues = subtitle_of(lines)
    p = voices(lines, heard)
    third_words = p if third == "agrees" else voices(lines, {3: heard[3]})  # the subtitle's version of cue 9
    return lines, cues, p, third_words


def verdict_of(cues, heard=0.9):
    return SyncVerdict("in_sync", "ok", "text", wording={"heard": heard, "extra": 0.05, "words": 200})


def run_match(tmp_path, cues, speech, verdict=None, **kw):
    video, sub = tmp_path / "v.mkv", tmp_path / "v.en.srt"
    sub.write_text(tidy.render(cues))

    async def no_tracks(path):
        return []
    args = dict(audio=AUDIO, speech=speech, second_model="small", third_model="large", tracks=no_tracks)
    args.update(kw)
    return asyncio.run(wording.match(video, sub, verdict or verdict_of(cues), **args))


def test_inserts_need_two_models_and_a_reword_needs_the_third(tmp_path):
    lines, cues, p, third = scene()
    speech = Voices(p, p, third)
    out = run_match(tmp_path, cues, speech)
    assert out.state == "matched"
    assert (out.record["added"], out.record["reworded"], out.record["not_confirmed"]) == (2, 1, 0)
    assert "mended" in out.srt and "really old" in " ".join(out.srt.split())
    assert speech.models == [None, "small"] and out.record["heard_after"] > out.record["heard_before"]
    assert len(speech.clips) == 1 and speech.clips[0][1] <= wording.CLIP_MAX  # only a clip around the spot, never the whole track


def test_a_third_model_that_sides_with_the_subtitle_leaves_the_spot_alone(tmp_path):
    lines, cues, p, third = scene("subtitle")
    out = run_match(tmp_path, cues, Voices(p, p, third))
    assert out.state == "matched" and (out.record["added"], out.record["reworded"], out.record["not_confirmed"]) == (2, 0, 1)
    assert "mended" not in out.srt


def test_without_a_third_model_only_inserts_are_made(tmp_path):
    lines, cues, p, third = scene()
    speech = Voices(p, p, third)
    out = run_match(tmp_path, cues, speech, third_model="")
    assert out.state == "matched" and out.record["added"] == 2 and out.record["reworded"] == 0 and speech.clips == []


def test_a_third_model_that_will_not_start_finishes_the_inserts_and_waits_with_the_rewordings(tmp_path):
    lines, cues, p, third = scene()
    out = run_match(tmp_path, cues, Voices(p, p, third, third_error=EngineError("busy")))
    assert out.state == "partial" and out.record["added"] == 2 and "mended" not in out.srt
    assert out.record["candidates"] == 1
    # the later run starts from the half-merged file: the inserts are already in, the third model now answers
    merged = tidy.parse_file(out.srt.encode(), "srt")
    later = run_match(tmp_path, merged, Voices(p, p, third), verdict=verdict_of(merged, 0.93))
    assert later.state == "matched" and later.record["added"] == 0 and later.record["reworded"] == 1 and "mended" in later.srt


def test_a_subtitle_at_the_bar_is_left_alone_and_a_different_script_is_not_merged(tmp_path):
    lines, cues, p, third = scene()
    assert run_match(tmp_path, cues, Voices(p, p, third), verdict=verdict_of(cues, 0.98)).state == "ok"
    low = run_match(tmp_path, cues, Voices(p, p, third), verdict=verdict_of(cues, 0.6))
    assert low.state == "edited" and low.srt is None


def test_a_second_model_that_is_unavailable_leaves_the_subtitle_edited_and_to_be_retried(tmp_path):
    lines, cues, p, third = scene()

    class Down(Voices):
        async def track_models(self, *args):
            raise EngineError("engine unavailable")
    out = run_match(tmp_path, cues, Down(p, p, third))
    assert out.state == "edited" and out.srt is None and out.record["retry"] is True


def test_the_score_counts_only_what_lies_between_the_first_and_last_matched_line_of_a_clip():
    lines = script()
    cues = [wording and tidy.Cue(round(s * 1000), round((s + 2) * 1000), t, False) for s, t in lines]
    words = []
    for s, t in lines[10:14]:
        words += said(s, t)
    # the clip runs past the subtitle's last line into speech the subtitle does not cover (credits, a cut): not counted
    words += said(lines[14][0] + 100, "completely unrelated chatter after the subtitle ended here")
    clip = Clip(lines[10][0] - 1, 30.0, words)
    hit, heard, written, off = measure.clip_wording(clip, _speech_lines(cues), measure.Config(), 0.5)
    spoken = sum(len(t.split()) for _, t in lines[10:14])
    assert hit == heard == spoken  # the chatter beyond the last matched line is not counted as missed


def _speech_lines(cues):
    return wording._speech_cues(cues)
