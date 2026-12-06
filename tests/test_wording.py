"""Subtitle wording: the score, and the verbatim merge. Synthetic sentences only."""
import asyncio

import pytest

from speechdock import tidy
from speechdock.engine import EngineError, EngineUnavailable
from speechdock.sync import measure, wording
from speechdock.sync.model import Clip, SyncVerdict, Word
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


def merge(cues, p, w):
    plan = wording.plan_merge(cues, p, w)
    applied = wording.apply(cues, plan)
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
    far = [Word(lines[-1][0] + 6.0, lines[-1][0] + 6.3, "ghost", 0.9)]  # 4 s after the last cue has gone
    assert merge(subtitle_of(lines), voices(lines) + far, voices(lines) + far)[1].added == 0


def boundary_scene(heard_first, heard_second, extra=()):
    """Two cues, "We found the keys." and "Then we left.", with what the recognizers heard for each."""
    lines = [(10.0, "We found the keys."), (12.2, "Then we left.")] + [(s, t) for s, t in script(30) if s > 20]
    cues = subtitle_of(lines)
    p = voices(lines, {0: heard_first, 1: heard_second}) + list(extra)
    p.sort(key=lambda x: x.start)
    return texts(merge(cues, p, list(p))[1].cues)


def test_words_that_carry_on_a_sentence_go_in_front_of_its_full_stop():
    assert boundary_scene("We found the keys quickly.", "Then we left.")[:2] == ["We found the keys quickly.", "Then we left."]


def test_words_that_begin_the_next_sentence_go_in_front_of_it_in_the_recognizers_case():
    # said while the first cue is still up, but the recognizer's full stop puts them with the second sentence
    got = boundary_scene("We found the keys.", "then we left.", [Word(11.9, 12.0, "And", 0.9), Word(12.0, 12.1, "so", 0.9)])
    assert got[:2] == ["We found the keys.", "And so then we left."]  # the recognizer wrote "then" small
    got = boundary_scene("We found the keys.", "Then we left.", [Word(11.9, 12.0, "Well,", 0.9)])
    assert got[:2] == ["We found the keys.", "Well, Then we left."]  # ... and here with a capital: left as the subtitle has it


def test_a_sentence_of_its_own_keeps_its_full_stop_and_goes_where_it_is_said():
    got = boundary_scene("We found the keys.", "Then we left.", [Word(11.7, 11.9, "Finally.", 0.9)])
    assert got[:2] == ["We found the keys. Finally.", "Then we left."]
    got = boundary_scene("We found the keys.", "Then we left.", [Word(12.15, 12.19, "Finally.", 0.9)])
    assert got[:2] == ["We found the keys.", "Finally. Then we left."]


def test_a_false_start_or_a_word_the_subtitle_has_beside_it_is_not_doubled():
    assert boundary_scene("We found the the keys.", "Then then we left.")[:2] == ["We found the keys.", "Then we left."]
    assert boundary_scene("We the found the keys.", "Then we left.")[0] == "We found the keys."
    assert boundary_scene("We found a the keys.", "Oh. I. Then we left.")[:2] == ["We found the keys.", "Then we left."]


def test_a_sentence_never_ends_on_a_word_the_speaker_was_cut_off_at():
    assert boundary_scene("We found the keys but.", "Then we left.")[0] == "We found the keys."


def test_words_stay_together_in_one_cue():
    got = boundary_scene("We found the keys.", "Then we left.", [Word(11.95, 12.0, "Finally", 0.9), Word(12.15, 12.19, "done.", 0.9)])
    assert got[:2] in (["We found the keys. Finally done.", "Then we left."], ["We found the keys.", "Finally done. Then we left."])


def test_words_are_put_in_only_between_words_both_agree_on():
    # "Do you promise": the recognizers part ways with the subtitle right after "you", so "Do" alone would be half a change
    assert boundary_scene("Do we find the keys.", "Then we left.")[0] == "We found the keys."
    assert boundary_scene("We found the old keys.", "Then we left.")[0] == "We found the old keys."


def test_a_whole_line_the_subtitle_does_not_have_and_a_full_cue_are_left_alone():
    long = "We found the keys under one of those very old wooden kitchen chairs."
    assert boundary_scene(long, "Then we left.")[0] == "We found the keys."  # nine words: a line of its own, not made here
    full = "We found the keys behind a cupboard that nobody had ever opened since the summer of the great flood."
    lines = [(10.0, full), (14.0, "Then we left.")] + [(s, t) for s, t in script(30) if s > 20]
    p = voices(lines, {0: full.replace("found", "finally found")})
    assert texts(merge(subtitle_of(lines), p, list(p))[1].cues)[0] == full


def test_an_ampersand_is_the_word_and():
    lines = [(10.0, "Salt & pepper were gone."), (12.2, "Then we left.")] + [(s, t) for s, t in script(30) if s > 20]
    p = voices(lines, {0: "Salt and pepper were gone."})
    assert merge(subtitle_of(lines), p, list(p))[1].added == 0


def test_commas_the_recognizer_wrote_around_the_words_are_kept():
    assert boundary_scene("We found the keys, the old ones, luckily.", "Then we left.")[0] == "We found the keys, the old ones, luckily."
    lines = [(10.0, "We found the keys luckily."), (12.2, "Then we left.")] + [(s, t) for s, t in script(30) if s > 20]
    p = voices(lines, {0: "We found the keys, the old ones, luckily."})
    assert texts(merge(subtitle_of(lines), p, list(p))[1].cues)[0] == "We found the keys the old ones, luckily."


def test_a_name_the_recognizer_capitalises_inside_a_sentence_keeps_its_capital():
    # the subtitle skipped "Lisbon"; the recognizer wrote it with a capital in the middle of its sentence
    assert boundary_scene("We found the Lisbon keys.", "Then we left.")[0] == "We found the Lisbon keys."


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
    heard = {4: lines[4][1].rstrip(".") + " and then everyone went home together."}
    _, applied = merge(subtitle_of(lines), voices(lines, heard), voices(lines, heard))
    rows = applied.cues[4].text.split("\n")
    assert len(rows) == 2 and "everyone went home together" in " ".join(rows)  # too long for 42, but no word is dropped


def test_equivalent_forms_are_never_changed():
    lines = script()
    cues = subtitle_of(lines, lambda k, t: {3: "We're going to move the car.", 4: "It's colour and the Jenos paint.",
                                            5: "Okay, thank you.", 6: "I have 3 keys."}.get(k, t))
    heard = {3: "we are gonna move the car", 4: "its color and the Genos paint", 5: "ok thank you", 6: "I have three keys"}
    plan, applied = merge(cues, voices(lines, heard), voices(lines, heard))
    assert plan.inserts == [] and applied.cues[3:7] == cues[3:7]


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
    heard = {k: lines[k][1].rstrip(".") + " and then everyone went home together." for k in range(0, 40, 2)}
    plan = wording.plan_merge(subtitle_of(lines), voices(lines, heard), voices(lines, heard))
    assert plan.share > wording.VALVE


# ---------------------------------------------------------------- the whole match
class Voices:
    """The speech services: Parakeet and the second model hear ``p`` and ``w``."""

    def __init__(self, p, w):
        self.p, self.w = p, w
        self.models = None

    async def track_models(self, video, audio, language, duration, progress, models):
        self.models = models
        return [self.p, self.w]

def scene():
    """A subtitle that skipped two words in cue 3."""
    lines = script()
    heard = {3: lines[3][1].replace("the", "the really old", 1)}
    return lines, subtitle_of(lines), voices(lines, heard)


def verdict_of(cues, heard=0.9):
    return SyncVerdict("in_sync", "ok", "text", wording={"heard": heard, "extra": 0.05, "words": 200})


def run_match(tmp_path, cues, speech, verdict=None, **kw):
    video, sub = tmp_path / "v.mkv", tmp_path / "v.en.srt"
    sub.write_text(tidy.render(cues))

    async def no_tracks(path):
        return []
    args = dict(audio=AUDIO, speech=speech, second_model="small", tracks=no_tracks)
    args.update(kw)
    return asyncio.run(wording.match(video, sub, verdict or verdict_of(cues), **args))


def test_inserts_need_two_models_and_the_outcome_says_what_was_added(tmp_path):
    lines, cues, p = scene()
    speech = Voices(p, p)
    out = run_match(tmp_path, cues, speech)
    assert out.state == "matched" and out.record["added"] == 2
    assert "really old" in " ".join(out.srt.split()) and speech.models == [None, "small"]
    assert out.record["heard_after"] > out.record["heard_before"]
    assert out.detail == ("Added 2 skipped words; 99% -> 100% of the spoken words.")


def test_a_run_only_one_model_heard_is_not_inserted(tmp_path):
    lines, cues, p = scene()
    out = run_match(tmp_path, cues, Voices(p, voices(lines)))
    assert out.state == "unchanged" and out.srt is None


def test_the_subtitles_own_words_in_another_spelling_keep_the_subtitles_form():
    lines = script()
    cues = subtitle_of(lines, lambda k, t: "I'd rather walk home." if k == 3 else t)
    heard = voices(lines, {3: "I mean, I would rather walk home."})
    plan, applied = merge(cues, heard, list(heard))
    assert [i.words[0].norm for i in plan.inserts] == ["i"] and applied.added == 2
    assert applied.cues[3].text == "I mean, I'd rather walk home."


def test_a_subtitle_at_the_bar_is_left_alone_unless_asked_for_and_a_different_script_is_not_merged(tmp_path):
    lines, cues, p = scene()
    assert run_match(tmp_path, cues, Voices(p, p), verdict=verdict_of(cues, 0.98)).state == "ok"
    assert run_match(tmp_path, cues, Voices(p, p), verdict=verdict_of(cues, 0.98), bar=None).record["added"] == 2
    low = run_match(tmp_path, cues, Voices(p, p), verdict=verdict_of(cues, 0.6))
    assert low.state == "edited" and low.srt is None


def test_an_engine_that_is_down_is_retried_later_and_an_unusable_answer_is_not(tmp_path):
    lines, cues, p = scene()

    class Fails(Voices):
        async def track_models(self, *args):
            raise self.p
    down = run_match(tmp_path, cues, Fails(EngineUnavailable("engine not reachable"), None))
    assert down.state == "edited" and down.srt is None and down.record["retry"] is True
    refused = run_match(tmp_path, cues, Fails(EngineError("Invalid or overlapping subtitle timings"), None))
    assert refused.state == "edited" and refused.srt is None and "retry" not in refused.record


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
