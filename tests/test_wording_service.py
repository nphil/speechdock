"""The wording step of a sync job: scoring, the merge in fix mode and by hand, Undo, and what the sweep picks up again."""
import sqlite3

import pytest

import speechdock.sync as sync
from speechdock import tidy
from speechdock.sync import SyncVerdict
from speechdock.sync.wording import Outcome
from speechdock.sync_ledger import SyncLedger, wording_due
from speechdock.sync_schedule import SyncScheduler
from tests.test_subtitle_sync_service import Lab, audio

MERGED = "merged"


@pytest.fixture
def lab(tmp_path, monkeypatch):
    found = Lab(tmp_path, monkeypatch)
    found.streams = [audio(1, "eng", True)]
    found.title.original = "English"
    found.calls = []
    found.outcome = lambda: Outcome("matched", "Added 2 skipped words, reworded 1 spot (0 left as written); 90% -> 96% of the spoken words.", MERGED,
                                    {"added": 2, "reworded": 1, "not_confirmed": 0, "heard_before": 0.9, "heard_after": 0.96, "extra_after": 0.02})
    found.heard = 0.9

    def scored(subtitle):
        return SyncVerdict("in_sync", "In sync.", "text", wording={"heard": found.heard, "extra": 0.04, "words": 300})
    found.check_result = scored

    async def match(video, subtitle, verdict, **kw):
        found.calls.append((subtitle.read_text(), kw["second_model"], kw["third_model"], kw["audio"]["index"]))
        result = found.outcome()
        if isinstance(result, Exception):
            raise result
        return result
    monkeypatch.setattr(sync, "match_wording", match)
    yield found
    found.close()


async def test_report_mode_scores_the_wording_and_changes_nothing(lab):
    lab.settings(subtitle_wording="report")
    result = await lab.run()
    assert lab.calls == [] and lab.sub.read_text() == "original"
    assert (lab.row()["wording_state"], lab.row()["wording"]["heard"]) == ("edited", 0.9)
    assert result["items"][0]["wording_state"] == "edited"
    lab.heard = 0.99
    await lab.run(force=True, action="check")
    assert lab.row()["wording_state"] == "ok"


async def test_fix_mode_merges_through_the_journal_and_undo_puts_the_original_back(lab):
    lab.settings(subtitle_wording="fix")
    result = await lab.run()
    assert lab.sub.read_text() == MERGED and lab.row()["status"] == "in_sync" and lab.row()["wording_state"] == "matched"
    assert lab.row()["wording"]["reworded"] == 2 - 1 and lab.row()["wording"]["heard"] == 0.96
    assert lab.calls[0][1:] == ("speechdock-small", "speechdock-large-v3-q5_0", 1)
    assert tidy.undo(result["journal"]) and lab.sub.read_text() == "original"


async def test_a_merged_subtitle_is_not_merged_again_until_it_changes(lab):
    lab.settings(subtitle_wording="fix")
    await lab.run()
    again = await lab.run("wording", job_id="job2")
    assert len(lab.calls) == 1 and again["items"][0]["unchanged"] is True
    lab.sub.write_text("someone replaced this file")
    await lab.run("wording", job_id="job3")
    assert len(lab.calls) == 2


async def test_the_merge_by_hand_runs_whatever_the_mode(lab):
    lab.settings(subtitle_wording="report")
    await lab.run("wording")
    assert lab.sub.read_text() == MERGED and lab.row()["wording_state"] == "matched"


async def test_wording_off_scores_nothing_and_never_merges(lab):
    lab.settings(subtitle_wording="off")
    await lab.run()
    assert lab.calls == [] and lab.row()["wording_state"] is None


async def test_a_failed_merge_does_not_spoil_the_timing_result(lab):
    lab.settings(subtitle_wording="fix")
    lab.outcome = lambda: RuntimeError("ffmpeg died")
    await lab.run()
    assert lab.row()["status"] == "in_sync" and lab.row()["wording_state"] == "edited" and lab.sub.read_text() == "original"
    assert "ffmpeg died" in lab.row()["wording"]["detail"]


async def test_the_merge_only_listens_to_english(lab):
    lab.streams = [audio(1, "jpn", True)]
    lab.title.original = "Japanese"
    lab.settings(subtitle_wording="fix")
    await lab.run()
    assert lab.calls == [] and lab.row()["wording_state"] == "edited"


async def test_a_half_merged_subtitle_is_picked_up_again_and_finished(lab):
    lab.settings(subtitle_wording="fix")
    lab.outcome = lambda: Outcome("partial", "1 rewording waits.", MERGED, {"added": 2, "candidates": 1, "heard_before": 0.9, "heard_after": 0.93})
    await lab.run()
    assert lab.row()["wording_state"] == "partial" and lab.sub.read_text() == MERGED
    assert wording_due(lab.row(), 0.97, True, True) and not wording_due(lab.row(), 0.97, False, True)
    lab.outcome = lambda: Outcome("matched", "done", "final", {"added": 0, "reworded": 1, "heard_before": 0.93, "heard_after": 0.97})
    await lab.run(job_id="job2")  # an ordinary automatic run: the row is due again though the file is unchanged
    assert lab.sub.read_text() == "final" and lab.row()["wording_state"] == "matched"


def test_what_the_sweep_looks_at_again():
    def row(state, **record):
        return {"status": "in_sync", "wording_state": state, "wording": record or None}
    assert wording_due(row(None), 0.97, False, True) and not wording_due(row(None), 0.97, False, False)
    assert wording_due(row("edited", heard=0.9), 0.97, True, True)
    assert not wording_due(row("edited", heard=0.9, attempted=True), 0.97, True, True)  # tried, nothing could be confirmed
    assert not wording_due(row("edited", heard=0.6), 0.97, True, True)  # not the same script
    assert wording_due(row("edited", heard=0.6, retry=True), 0.97, True, True)  # the model was not available
    assert not wording_due(row("matched", heard=0.99), 0.97, True, True) and not wording_due(row("ok", heard=0.99), 0.97, True, True)
    assert not wording_due({"status": "out_of_sync", "wording_state": None, "wording": None}, 0.97, True, True)


async def test_the_sweep_scores_old_rows_gradually_and_merges_edited_ones_in_fix_mode(lab, monkeypatch):
    import speechdock.sync_schedule as schedule
    monkeypatch.setattr(schedule, "UNSCORED_PER_NIGHT", 1)
    lab.settings(subtitle_wording="fix", subtitle_sync="fix")
    lab.ledger.record(lab.video, lab.sub, "orig", "in_sync", "ok")  # recorded by 0.7: no wording score
    second = lab.folder / "Show - S01E02.mkv"
    second.write_bytes(b"video")
    sub2 = lab.folder / "Show - S01E02.en.srt"
    sub2.write_text("x")
    lab.ledger.record(second, sub2, "orig", "in_sync", "ok")
    queued = []

    class Jobs:
        store = lab.store

        async def submit_sync(self, **kw):
            queued.append(kw["path"])
            return {}, True
    scheduler = SyncScheduler(lab.store, lab.ledger, lab.app.state.ledger, Jobs(), None, lab.data, ranking_source=None)
    async def no_rank():
        return None
    scheduler.rank = no_rank
    assert await scheduler.sweep(fix=True, night="2030-01-01") == 1  # only one old row per night
    lab.ledger.record(lab.video, lab.sub, "orig", "in_sync", "ok", wording_state="edited", wording={"heard": 0.9})
    assert await scheduler.sweep(fix=True, night="2030-01-01") == 1 and queued[-1] == str(lab.video)


def test_an_old_ledger_gets_the_wording_columns(tmp_path):
    db = sqlite3.connect(tmp_path / "old.db")
    db.executescript("CREATE TABLE subtitle_sync (subtitle TEXT PRIMARY KEY, video TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL, "
                     "verdict TEXT, detail TEXT NOT NULL DEFAULT '', actions TEXT NOT NULL DEFAULT '[]', sub_sha256 TEXT, sub_size INTEGER, "
                     "sub_mtime_ns INTEGER, video_size INTEGER, video_mtime_ns INTEGER, job_id TEXT, failures INTEGER NOT NULL DEFAULT 0, "
                     "notified INTEGER NOT NULL DEFAULT 0, checked_at TEXT, updated_at TEXT NOT NULL); "
                     "INSERT INTO subtitle_sync(subtitle,video,kind,status,updated_at) VALUES('/a.srt','/a.mkv','orig','in_sync','t');")
    db.commit()
    ledger = SyncLedger(db)
    assert ledger.get("/a.srt")["wording_state"] is None and ledger.wording_counts()["edited"] == 0
