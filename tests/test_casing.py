"""Subtitles typed in capitals become ordinary text; words, their order and cue times never change."""
from collections import Counter
from pathlib import Path

import pytest

from speechdock import tidy
from speechdock.sync import casing
from speechdock.sync.casing import Lexicon, recase, touch_up, typed_in_capitals, words_kept
from tests.test_subtitle_sync_service import Lab, audio
from speechdock.sync import SyncVerdict
import speechdock.sync as sync

LIBRARY = Lexicon({w: Counter({f: 9}) for w, f in {
    "dean": "Dean", "sam": "Sam", "fbi": "FBI", "bobby": "Bobby", "mrs": "Mrs", "god": "God", "tv": "TV"}.items()}
    | {w: Counter({w: 50}) for w in ("a and are before come damn doing don't fine gutter he help his i'm if in is it it's just know like look man me mind no "
                                     "not of okay on or out please right said say so that the then there they this to turn wait we we're well what when "
                                     "why it'll coming will with would yeah you your car door opens engine get anything can understand understood knocked was").split()})


def cues(*texts, step=2000):
    return [tidy.Cue(n * step, n * step + step - 100, text) for n, text in enumerate(texts)]


def cased(*texts, reference=(), library=LIBRARY):
    before = cues(*texts)
    after = recase(before, cues(*reference), Lexicon(), library)
    assert words_kept(before, after)
    return [cue.text for cue in after]


def test_sentences_names_and_acronyms():
    assert cased("OR ANYTHING. DEAN, WOULD YOU GET YOUR MIND\nOUT OF THE GUTTER, PLEASE? right?") == [
        "Or anything. Dean, would you get your mind\nout of the gutter, please? Right?"]
    assert cased("MRS. DEAN SAID THE FBI", "IS ON THE TV.", "NO. WHY?") == ["Mrs. Dean said the FBI", "is on the TV.", "No. Why?"]


def test_old_apostrophes_and_glued_sentences():
    assert cased("IT´S FINE. WE ́RE FINE.") == ["It's fine. We're fine."]
    assert cased("YOU UNDERSTAND?I can HELP.") == ["You understand? I can help."]


def test_a_small_l_misread_for_an_i_and_names_after_titles():
    assert cased("l´M COMlNG lN THE CAR, WlTH DEAN. YOU will HELP. lT´LL TURN.") == ["I'm coming in the car, with Dean. You will help. It'll turn."]
    assert cased("SAY SO, MS. CAR") == ["Say so, Ms. Car"]


def test_labels_descriptions_music_and_dotted_words_are_left_sensible():
    assert cased("Sam: SO, WE´RE FINE.", "[ CAR DOOR OPENS ]", "- WAIT.\n- WHY?", "THE U.S.A. CAR") == [
        "Sam: So, we're fine.", "[ Car door opens ]", "- Wait.\n- Why?", "The U.S.A. car"]


def test_a_sentence_runs_on_over_cues_and_breaks():
    assert cased("WELL, IF YOU", "KNOW THIS --", "WAIT...", "...THERE.") == ["Well, if you", "know this --", "Wait...", "...there."]
    assert cased("D-DON´T. S-SAM, W-WAIT.") == ["D-don't. S-Sam, w-wait."]


def test_the_videos_own_track_says_how_a_name_is_written():
    assert cased("SO GRACE IS HIS CAR. THE GRACE IS.") == ["So Grace is his car. The grace is."]  # unknown to the library: a name, unless "the" goes before it
    small = Lexicon({**LIBRARY.forms, "grace": Counter({"grace": 9})})
    assert cased("SO THE GRACE IS HIS CAR.", library=small) == ["So the grace is his car."]
    assert cased("SO THE GRACE IS HIS CAR.", reference=["So, the Grace is his car."], library=small) == ["So the Grace is his car."]


def test_the_lexicon_learns_only_where_case_says_something(tmp_path):
    learned = Lexicon()
    learned.add(cues("Fine, said Dean.", "Will you help Will and the FBI?", "Okay, will do.", "I will."))
    assert learned.form("dean", 1) == "Dean" and learned.form("fbi", 1) == "FBI" and learned.form("fine", 1) is None
    assert learned.form("will", 1) == "will"
    learned.save(tmp_path / "x" / "lexicon.json")
    assert Lexicon.load(tmp_path / "x" / "lexicon.json").form("dean", 1) == "Dean"


def test_only_files_typed_in_capitals_count_as_such():
    assert typed_in_capitals(cues(*["Sam: WE KNOW WHAT IT IS, right?"] * 20))
    assert not typed_in_capitals(cues(*["MAN: We know what it is. NO!", "[DOOR OPENS LOUDLY NEXT TO THE CAR]"] * 20))
    assert not typed_in_capitals(cues("EXIT"))


@pytest.mark.parametrize("before,after", [
    ("Okay. fine, I'll say it.", "Okay. Fine, I'll say it."),
    ("So You're saying Jack is here?", "So you're saying Jack is here?"),
    ("Yeah, We're fine, Bobby.", "Yeah, we're fine, Bobby."),
    ("Rod Jr. gets seasick.", "Rod Jr. gets seasick."),
    ("The U.S. government plates.", "The U.S. government plates."),
    ("See www.Somewhere.org now.", "See www.Somewhere.org now."),
    ("I love The Notebook.", "I love The Notebook."),
    ("Is that What They Said?", "Is that What They Said?"),
    ("Well... you know, I'm fine. Six a.m. call.", "Well... you know, I'm fine. Six a.m. call."),
])
def test_touching_up_mends_slips_and_nothing_else(before, after):
    assert [c.text for c in touch_up(cues(before))] == [after]


def test_the_check_notices_a_changed_word_or_time():
    a = cues("ONE TWO")
    assert words_kept(a, cues("One two")) and not words_kept(a, cues("One too")) and not words_kept(a, cues("One two", step=3000))


# ------------------------------------------------------------------------------------------------ in a sync job
@pytest.fixture
def lab(tmp_path, monkeypatch):
    found = Lab(tmp_path, monkeypatch)
    found.streams = [audio(1, "eng", True)]
    found.title.original = "English"
    found.settings(subtitle_sync="fix", subtitle_wording="off")
    found.own = []

    async def tracks(video):
        return found.own
    monkeypatch.setattr("speechdock.sync.wording._embedded", tracks)
    yield found
    found.close()


SHOUTED = tidy.render(cues(*["WE KNOW, DEAN. IT´S FINE."] * 20))
PLAIN = tidy.render(cues(*["We know, Dean. It's fine."] * 20))


async def test_a_job_writes_capitals_as_ordinary_text_and_undo_restores_them(lab):
    (lab.folder / "Show - S01E02.mkv").write_bytes(b"x")
    (lab.folder / "Show - S01E02.en.srt").write_text(tidy.render(cues(*["So we know Dean and it's fine."] * 20)))
    lab.sub.write_text(SHOUTED)
    result = await lab.run()
    assert lab.sub.read_text() == PLAIN and lab.checks[0][0] == PLAIN  # the check already sees the new text
    assert lab.row()["status"] == "in_sync" and lab.row()["job_id"] == "job1"
    assert tidy.undo(result["journal"]) and lab.sub.read_text() == SHOUTED


async def test_report_mode_changes_nothing(lab):
    lab.settings(subtitle_sync="report")
    lab.sub.write_text(SHOUTED)
    await lab.run()
    assert lab.sub.read_text() == SHOUTED


async def test_a_subtitle_that_cannot_be_retimed_gives_way_to_the_videos_own(lab):
    own = tidy.render([tidy.Cue(n * 14000, n * 14000 + 3000, f"Line {n} is said here.") for n in range(98)])
    lab.own = [(3, "srt", own.encode())]
    offset = SyncVerdict("offset", "0.5s late.", "text", offset=0.5)
    good = SyncVerdict("in_sync", "In sync.", "text", wording={"heard": 0.9, "extra": 0.1, "words": 300})
    lab.check_result = lambda subtitle: good if subtitle != lab.sub else offset
    result = await lab.run()
    assert lab.repairs == ["offset", "messy"]
    assert lab.sub.read_text() == own and lab.row()["status"] == "replaced"
    assert tidy.undo(result["journal"]) and lab.sub.read_text() == "original"


async def test_the_scan_queues_what_can_be_put_right_once(lab):
    from speechdock.sync_schedule import SyncScheduler
    scheduler = SyncScheduler(lab.store, lab.ledger, lab.app.state.ledger, None, None, lab.data)
    lab.sub.write_text(SHOUTED)
    lab.ledger.record(lab.video, lab.sub, "orig", "in_sync", "In sync.", wording_state="matched")
    assert scheduler.look_at_text() == 1 and lab.row()["status"] == "pending" and lab.row()["wording_state"] is None
    lab.ledger.record(lab.video, lab.sub, "orig", "in_sync", "In sync.")
    assert scheduler.look_at_text() == 0 and lab.row()["status"] == "in_sync"
