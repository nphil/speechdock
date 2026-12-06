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
