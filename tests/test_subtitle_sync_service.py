"""Subtitle sync jobs: which audio is listened to, what happens to each verdict, how Bazarr and the ledger are used,
and when the sweep, summary and quarantine clean-up run. The listening itself (``speechdock.sync``) is faked."""
import asyncio
import json
import os
import time
from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

import speechdock.sync as sync
from speechdock import plex, tidy
from speechdock.app import SettingsPatch
from speechdock.captions import Ledger, media
from speechdock.captions.ledger import digest
from speechdock.jobs import JobManager
from speechdock.store import Store
from speechdock.sync import Repair, SyncVerdict
from speechdock.sync_ledger import SyncLedger
from speechdock.sync_schedule import Ranking, SyncScheduler, cleanup_quarantine, in_window, order
from speechdock.sync_service import Title, pick_audio, run_sync_job

REAL_CLIENT = httpx.AsyncClient
VIDEO = "/tv/Show/Season 1/Show - S01E01.mkv"
ORIGINAL, GOOD, BAD = "original", "good", "bad"


def audio(index, language, default=False, title=""):
    return {"index": index, "codec_type": "audio", "codec_name": "aac", "tags": {"language": language, "title": title},
            "disposition": {"default": int(default)}}


def verdict(kind, detail="x"):
    return SyncVerdict(kind, detail, "text")


class Titles:
    def __init__(self, title):
        self.title = title

    async def info(self, video):
        return self.title


class Lab:
    def __init__(self, tmp_path, monkeypatch):
        self.tv = tmp_path / "tv"
        self.folder = self.tv / "Show" / "Season 1"
        self.folder.mkdir(parents=True)
        self.video = self.folder / "Show - S01E01.mkv"
        self.video.write_bytes(b"video")
        self.sub = self.folder / "Show - S01E01.en.srt"
        self.sub.write_text(ORIGINAL)
        self.data = tmp_path / "data"
        self.store = Store(self.data)
        monkeypatch.setenv("SPDOCK_CAPTION_ROOTS", json.dumps({"/tv": str(self.tv)}))
        monkeypatch.setenv("SPDOCK_DATA_DIR", str(self.data))
        for name in ("SPDOCK_ALIGNMENT_PLEX_URL", "SPDOCK_SONARR_URL", "SPDOCK_RADARR_URL", "SPDOCK_BAZARR_URL"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(tidy, "LIBRARIES", (str(self.tv),))
        self.ledger = SyncLedger(self.store.db)
        self.title = Title(False, "Japanese")
        self.app = SimpleNamespace(state=SimpleNamespace(store=self.store, sync_ledger=self.ledger, ledger=Ledger(self.store.db),
                                                         titles=Titles(self.title)))
        self.checks, self.repairs = [], []
        self.streams = [audio(1, "jpn", True), audio(2, "eng")]
        self.check_result = lambda subtitle: verdict("in_sync")
        self.repair_result = lambda subtitle, found: Repair(None, None, None, "no")
        self.monkeypatch = monkeypatch

        async def probe(path):
            return {"streams": self.streams, "duration": 1400.0}

        async def check(video, subtitle, **kw):
            self.checks.append((subtitle.read_text(), kw["audio_lang"], kw["audio"]["index"], kw["anime"]))
            return self.check_result(subtitle)

        async def repair(video, subtitle, found, **kw):
            self.repairs.append(found.kind)
            return self.repair_result(subtitle, found)
        monkeypatch.setattr(media, "probe", probe)
        monkeypatch.setattr(sync, "check", check)
        monkeypatch.setattr(sync, "repair", repair)

    def settings(self, **values):
        self.store.update_settings(values)

    async def run(self, action="auto", source="tidy", job_id="job1", **request):
        job = {"id": job_id, "source": source, "request": {"path": VIDEO, "action": action, "subtitle": None, "anime": None, "force": False, **request}}

        async def progress(value, duration=None):
            return None

        async def engine_for(model):
            raise AssertionError("the engine is not needed here")
        return (await run_sync_job(self.app, job, progress, self.data, engine_for))["result_json"]

    def row(self):
        return self.ledger.get(self.sub)

    def close(self):
        self.store.close()


@pytest.fixture
def lab(tmp_path, monkeypatch):
    found = Lab(tmp_path, monkeypatch)
    yield found
    found.close()


# ------------------------------------------------------------------------------------------ audio choice
def test_the_original_language_is_listened_to_and_commentary_never():
    streams = [audio(1, "eng", True), audio(2, "jpn"), audio(3, "jpn", title="Director's Commentary")]
    assert pick_audio(streams, "Japanese")[0]["index"] == 2
    assert pick_audio(streams, "Japanese")[1] == "ja"
    assert pick_audio([audio(1, "eng", True), audio(2, "eng", title="Commentary")], "English")[0]["index"] == 1
    assert pick_audio([audio(1, "eng", title="Commentary")], "English") is None


def test_without_a_known_original_a_dub_is_not_trusted_but_english_alone_is():
    assert pick_audio([audio(1, "eng", True), audio(2, "fra")], None) == (audio(2, "fra"), "fr")
    assert pick_audio([audio(1, "eng", True)], None)[1] == "en"
    assert pick_audio([audio(1, "", True)], None)[1] == "und"
    assert pick_audio([audio(1, "eng"), audio(2, "eng", True)], "English")[0]["index"] == 2  # the default track wins


# ------------------------------------------------------------------------------------------ fixing
async def test_a_fix_is_written_through_the_journal_and_undo_puts_the_original_back(lab):
    lab.settings(subtitle_sync="fix")
    lab.check_result = lambda subtitle: verdict("offset")
    lab.repair_result = lambda subtitle, found: Repair(GOOD, "shift", verdict("in_sync"), "Shifted every line.")
    result = await lab.run()
    assert lab.sub.read_text() == GOOD and result["items"][0]["status"] == "fixed" and lab.row()["status"] == "fixed"
    assert lab.checks[0][1:3] == ("ja", 1)  # timing mode against the original-language track, not the English dub
    assert any(entry["op"] == "move" for entry in result["journal"])
    quarantined = [p for p in (lab.data / "subtitle-quarantine" / "job1").rglob("*") if p.is_file()]
    assert [p.read_text() for p in quarantined] == [ORIGINAL]
    assert tidy.undo(result["journal"]) and lab.sub.read_text() == ORIGINAL


def spots(*offsets):
    return [sync.Spot(60.0 * n, "ok", "text", offset, "") for n, offset in enumerate(offsets)]


async def test_a_repair_that_does_not_check_out_is_never_written(lab):
    lab.settings(subtitle_sync="fix")
    lab.check_result = lambda subtitle: SyncVerdict("drift", "x", "text", spots=spots(0.1, -0.9, -1.7))
    lab.repair_result = lambda subtitle, found: Repair(GOOD, "stretch", verdict("offset"), "did not check out")
    result = await lab.run()
    assert lab.sub.read_text() == ORIGINAL and result["items"][0]["status"] == "attention"  # foreign audio: no generating either
    assert "translate" in result["items"][0]["detail"] and result["journal"] == []


async def test_a_slightly_off_subtitle_that_cannot_be_retimed_is_kept_not_replaced(lab, monkeypatch):
    # Community S02E22's gaps: about half a second early, re-timing failing must not throw the subtitle away.
    lab.settings(subtitle_sync="fix")
    bazarr = Bazarr(lab, monkeypatch, [GOOD])
    lab.check_result = lambda subtitle: SyncVerdict("cut", "x", "text", spots=spots(-0.41, -0.48, -0.10, -0.51, -0.50))
    lab.repair_result = lambda subtitle, found: Repair(GOOD, "cut", verdict("messy"), "did not check out")
    result = await lab.run()
    assert lab.sub.read_text() == ORIGINAL and bazarr.downloads() == [] and result["journal"] == []
    assert result["items"][0]["status"] == "attention" and "kept as it is" in result["items"][0]["detail"]


def timed(shift=0.0, n=40):
    stamp = lambda t: f"00:{int(t // 60):02d}:{t % 60:06.3f}".replace(".", ",")
    return "".join(f"{i + 1}\n{stamp(10 * i + 5 + shift)} --> {stamp(10 * i + 7 + shift)}\nLine {i}\n\n" for i in range(n))


def own_dub(lab, shift=0.0):
    dub = lab.video.with_name(lab.video.stem + ".en.cc.srt")
    dub.write_text(timed(shift))
    lab.app.state.ledger.record(lab.video, "written", {}, sidecar=dub, sha256=digest(dub))


async def test_a_timing_only_reading_the_dub_captions_contradict_is_in_sync(lab):
    # My Hero Academia S06E21: the timing-only check read "5 s late"; the lines sat on the dub's.
    lab.settings(subtitle_sync="fix")
    lab.sub.write_text(timed())
    own_dub(lab, 0.1)
    lab.check_result = lambda subtitle: SyncVerdict("offset", "5 s late", "timing", 5.0)
    result = await lab.run()
    assert result["items"][0]["status"] == "in_sync" and lab.repairs == [] and result["journal"] == []


async def test_a_timing_only_reading_with_no_second_reference_changes_nothing(lab):
    lab.settings(subtitle_sync="fix")
    lab.check_result = lambda subtitle: SyncVerdict("offset", "5 s late", "timing", 5.0)
    result = await lab.run()
    assert result["items"][0]["status"] == "review" and lab.repairs == [] and lab.sub.read_text() == ORIGINAL


async def test_a_timing_only_offset_the_dub_captions_confirm_is_fixed(lab):
    lab.settings(subtitle_sync="fix")
    lab.sub.write_text(timed(2.0))
    own_dub(lab)
    lab.check_result = lambda subtitle: SyncVerdict("offset", "2 s late", "timing", 2.1)
    lab.repair_result = lambda subtitle, found: Repair(GOOD, "shift", verdict("in_sync"), "Shifted every line.")
    result = await lab.run()
    assert result["items"][0]["status"] == "fixed" and lab.sub.read_text() == GOOD


async def test_a_release_dub_caption_is_heard_against_the_english_audio_and_then_vouches_for_the_translation(lab):
    # My Hero Academia from Kitsune: the dub caption came with the release. It is checked by matching words in the
    # English audio; once heard in sync it shows the timing-only "5 s late" for the translation was wrong.
    lab.settings(subtitle_sync="fix")
    lab.sub.write_text(timed())
    dub = lab.video.with_name(lab.video.stem + ".en.cc.srt")
    dub.write_text(timed(0.1))
    lab.check_result = lambda subtitle: (SyncVerdict("in_sync", "heard", "text") if subtitle == dub
                                         else SyncVerdict("offset", "5 s late", "timing", 5.0))
    result = await lab.run()
    assert [(lang, index) for _, lang, index, _ in lab.checks] == [("en", 2), ("ja", 1)]  # dub first, on its own track
    assert {item["subtitle"]: item["status"] for item in result["items"]} == {str(dub): "in_sync", str(lab.sub): "in_sync"}
    assert lab.repairs == [] and result["journal"] == []


async def test_a_dub_caption_far_from_the_english_audio_but_on_the_translation_flags_the_audio_not_the_caption(lab):
    # My Hero Academia S06E21: the caption sat on the translation; the English track was 39.6 s off.
    lab.settings(subtitle_sync="fix")
    lab.sub.write_text(timed())
    dub = lab.video.with_name(lab.video.stem + ".en.cc.srt")
    dub.write_text(timed(0.1))
    lab.check_result = lambda subtitle: (SyncVerdict("offset", "39.63s early", "text", -39.63) if subtitle == dub
                                         else SyncVerdict("in_sync", "ok", "timing"))
    result = await lab.run()
    item = next(item for item in result["items"] if item["subtitle"] == str(dub))
    assert item["status"] == "attention" and "replace this download" in item["detail"]
    assert lab.repairs == [] and dub.read_text() == timed(0.1)


async def test_reporting_changes_nothing_and_fixing_later_reuses_what_was_heard(lab):
    lab.check_result = lambda subtitle: verdict("offset")
    lab.repair_result = lambda subtitle, found: Repair(GOOD, "shift", verdict("in_sync"), "ok")
    await lab.run()  # default mode: report
    assert lab.sub.read_text() == ORIGINAL and lab.row()["status"] == "out_of_sync" and lab.repairs == []
    lab.settings(subtitle_sync="fix", sync_window_start="00:00", sync_window_end="00:00")  # the window is always open
    result = await lab.run(job_id="job2", source="sweep")
    assert len(lab.checks) == 1 and lab.repairs == ["offset"]  # no second listening
    assert lab.sub.read_text() == GOOD and result["items"][0]["status"] == "fixed"


async def test_a_checked_unchanged_subtitle_is_not_checked_again_but_a_changed_one_is(lab):
    await lab.run()
    again = await lab.run(job_id="job2")
    assert len(lab.checks) == 1 and again["items"][0]["unchanged"] is True
    lab.sub.write_text("edited by someone")
    await lab.run(job_id="job3")
    assert len(lab.checks) == 2
    await lab.run("check", job_id="job4")  # a manual check always listens
    assert len(lab.checks) == 3


async def test_off_does_nothing_and_a_foldered_read_only_media_is_never_written(lab, monkeypatch):
    lab.settings(subtitle_sync="off")
    assert "skipped" in await lab.run() and lab.checks == []
    lab.settings(subtitle_sync="fix")
    lab.check_result = lambda subtitle: verdict("offset")
    monkeypatch.setattr(os, "access", lambda *a, **k: False)
    result = await lab.run()
    assert lab.sub.read_text() == ORIGINAL and "read-only" in result["items"][0]["detail"] and lab.repairs == []


async def test_a_sweep_job_outside_the_window_leaves_everything_for_a_later_night(lab):
    lab.settings(sync_window_start="03:00", sync_window_end="03:01")
    result = await lab.run(source="sweep")
    assert "skipped" in result and lab.checks == [] and lab.row() is None


async def test_english_original_is_checked_against_the_english_audio_and_a_bad_check_error_is_counted(lab):
    lab.app.state.titles.title = Title(False, "English")
    await lab.run()
    assert lab.checks[0][1:3] == ("en", 2)

    async def failing(video, subtitle, **kw):
        raise media.MediaError("ffmpeg broke")
    lab.monkeypatch.setattr(sync, "check", failing)
    lab.sub.write_text("changed")
    for n in range(3):
        with pytest.raises(RuntimeError):
            await lab.run(job_id=f"f{n}")
    assert lab.row()["status"] == "attention" and "failed 3 times" in lab.row()["detail"]


async def test_english_original_with_nothing_better_gets_a_subtitle_generated(lab):
    lab.app.state.titles.title = Title(False, "English")
    lab.settings(subtitle_sync="fix")
    lab.check_result = lambda subtitle: verdict("mismatch")
    made = []

    async def generate(self, subtitle, actions):
        self.journal.write(subtitle, b"generated", "generated")
        made.append(subtitle)
    lab.monkeypatch.setattr("speechdock.sync_service.Run.generate", generate)
    result = await lab.run()
    assert made and lab.sub.read_text() == "generated" and result["items"][0]["status"] == "generated"


# ------------------------------------------------------------------------------------------ Bazarr
class Bazarr:
    """A fake Sonarr + Bazarr: its search offers ``offers`` (each a subtitle text), a download writes it beside the video."""

    def __init__(self, lab, monkeypatch, offers, history=False):
        self.lab, self.offers, self.calls, self.history = lab, offers, [], history
        for name in ("sonarr", "bazarr"):
            (lab.data / f"{name}-key").write_text("key")
            monkeypatch.setenv(f"SPDOCK_{name.upper()}_URL", f"http://{name}")
        lab.app.state.titles.title = Title(False, "Japanese", "sonarr", 5, "/tv/Show")
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: REAL_CLIENT(transport=httpx.MockTransport(self.handle)))

    def handle(self, request):
        path = request.url.path
        self.calls.append((request.method, path))
        if path == "/api/v3/episodefile":
            return httpx.Response(200, json=[{"id": 70, "path": VIDEO}])
        if path == "/api/v3/episode":
            return httpx.Response(200, json=[{"id": 900}])
        if path == "/api/providers/episodes" and request.method == "GET":
            return httpx.Response(200, json={"data": [{"provider": "opensubtitles", "language": "en", "score": 90 - n, "subtitle": str(n),
                                                       "url": f"u{n}", "forced": "False"} for n, _ in enumerate(self.offers)]
                                             + [{"provider": "whisperai", "language": "en", "score": 100, "subtitle": "w", "url": "w"}]})
        if path == "/api/providers/episodes":
            number = int(dict(item.split("=") for item in request.content.decode().split("&"))["subtitle"])
            self.lab.sub.write_text(self.offers[number])
            return httpx.Response(204)
        if path == "/api/episodes/history":
            entries = [{"provider": "opensubtitles", "subs_id": "s1", "subtitles_path": str(self.lab.sub), "language": {"code2": "en"}}] if self.history else []
            return httpx.Response(200, json={"data": entries})
        if path == "/api/episodes/blacklist":
            self.lab.sub.unlink()  # Bazarr deletes the file it blacklists
            return httpx.Response(200)
        return httpx.Response(404)

    def downloads(self):
        return [call for call in self.calls if call == ("POST", "/api/providers/episodes")]


async def test_bazarr_alternatives_are_listened_to_and_the_first_good_one_replaces_the_file(lab, monkeypatch):
    lab.settings(subtitle_sync="fix")
    bazarr = Bazarr(lab, monkeypatch, ["bad one", GOOD, "never needed"])
    lab.check_result = lambda subtitle: verdict("in_sync") if subtitle.read_text() == GOOD else verdict("mismatch")
    result = await lab.run()
    item = result["items"][0]
    assert item["status"] == "replaced" and lab.sub.read_text() == GOOD
    assert len(bazarr.downloads()) == 2 and lab.ledger.bazarr_downloads_since("2000-01-01") == 2  # whisperai was never offered
    assert tidy.undo(result["journal"]) and lab.sub.read_text() == ORIGINAL


async def test_bazarr_with_nothing_good_gives_up_after_three_and_restores_the_original(lab, monkeypatch):
    lab.settings(subtitle_sync="fix")
    bazarr = Bazarr(lab, monkeypatch, ["a", "b", "c", "d"])
    lab.check_result = lambda subtitle: verdict("mismatch")
    result = await lab.run()
    assert lab.sub.read_text() == ORIGINAL and len(bazarr.downloads()) == 3
    assert result["items"][0]["status"] == "attention" and result["journal"] == []
    assert not any((lab.data / "subtitle-quarantine").rglob("*.srt"))


async def test_the_daily_bazarr_cap_stops_downloads_and_the_original_stays(lab, monkeypatch):
    lab.settings(subtitle_sync="fix", sync_bazarr_daily_cap=1)
    bazarr = Bazarr(lab, monkeypatch, ["a", "b"])
    lab.check_result = lambda subtitle: verdict("mismatch")
    result = await lab.run()
    assert len(bazarr.downloads()) == 1 and lab.sub.read_text() == ORIGINAL
    assert result["items"][0]["status"] == "pending" and "daily limit" in result["items"][0]["detail"]


# ------------------------------------------------------------------------------------------ schedule
def test_the_window_may_run_past_midnight():
    at = lambda h, m=0: datetime(2026, 12, 5, h, m)
    assert in_window(at(3), "03:00", "08:00") and in_window(at(7, 59), "03:00", "08:00")
    assert not in_window(at(8), "03:00", "08:00") and not in_window(at(2, 59), "03:00", "08:00")
    assert in_window(at(23), "22:00", "06:00") and in_window(at(5), "22:00", "06:00") and not in_window(at(12), "22:00", "06:00")


def test_quarantine_older_than_the_retention_is_deleted_and_nothing_else(tmp_path):
    old, new = tmp_path / "old-job", tmp_path / "new-job"
    for folder in (old, new):
        (folder / "tv").mkdir(parents=True)
        (folder / "tv" / "a.srt").write_text("x")
    past = time.time() - 31 * 86400
    os.utime(old, (past, past))
    assert cleanup_quarantine(tmp_path, 30) == 1 and not old.exists() and new.exists()
    assert cleanup_quarantine(tmp_path / "missing", 30) == 0


def test_most_played_titles_go_first_then_the_newest(tmp_path):
    show, film = tmp_path / "Popular", tmp_path / "Film.mkv"
    one, two, newer = show / "S1" / "a.mkv", show / "S1" / "b.mkv", tmp_path / "Quiet" / "c.mkv"
    for path in (one, two, newer, film):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    os.utime(one, (1000, 1000))
    os.utime(two, (2000, 2000))
    ranking = Ranking([{"title": "Film", "plays": 50, "path": str(film)}, {"title": "Popular", "plays": 9, "path": str(show)}])
    assert order([newer, one, film, two], ranking) == [film, two, one, newer]
    assert order([one, two], None) == [two, one]  # no ranking: newest first


async def test_plex_ranks_titles_by_plays_in_the_last_year_and_falls_back_when_it_cannot(tmp_path, monkeypatch):
    (tmp_path / "token").write_text("t")
    monkeypatch.setenv("SPDOCK_ALIGNMENT_PLEX_URL", "http://plex")
    monkeypatch.setenv("SPDOCK_ALIGNMENT_PLEX_TOKEN_FILE", str(tmp_path / "token"))
    monkeypatch.setenv("SPDOCK_ALIGNMENT_ROOTS", json.dumps([{"plex": "/data/tv", "local": "/plex-media/tv"}]))
    seen = []

    def handler(request):
        seen.append(str(request.url))
        if request.url.path == "/status/sessions/history/all":
            # The shape Plex 1.43 returns: grandparentKey only, grandparentRatingKey absent.
            episodes = [{"type": "episode", "grandparentKey": "/library/metadata/1", "grandparentTitle": "Community"}] * 3
            return httpx.Response(200, json={"MediaContainer": {"totalSize": 5, "Metadata": episodes + [
                {"type": "episode", "grandparentKey": "/library/metadata/2", "grandparentTitle": "Rick"},
                {"type": "movie", "ratingKey": "3", "title": "Film"}]}})
        if request.url.path == "/library/metadata/1":
            return httpx.Response(200, json={"MediaContainer": {"Metadata": [{"Location": [{"path": "/data/tv/Community"}]}]}})
        if request.url.path == "/library/metadata/3":
            return httpx.Response(200, json={"MediaContainer": {"Metadata": [{"Media": [{"Part": [{"file": "/data/tv/Film.mkv"}]}]}]}})
        return httpx.Response(404)
    ranked = await plex.most_watched(transport=httpx.MockTransport(handler))
    assert ranked == [{"title": "Community", "plays": 3, "path": "/plex-media/tv/Community"},
                      {"title": "Film", "plays": 1, "path": "/plex-media/tv/Film.mkv"}]  # Rick: Plex has lost it
    assert "viewedAt" in seen[0]
    monkeypatch.delenv("SPDOCK_ALIGNMENT_PLEX_URL")
    assert await plex.most_watched() is None


class Notifier:
    def __init__(self):
        self.sent = []

    async def send(self, title, message, **kw):
        self.sent.append((title, message))
        return True


@pytest.fixture
async def night(tmp_path, monkeypatch):
    lab = Lab(tmp_path, monkeypatch)
    for show in ("Quiet", "Popular"):
        for n in (1, 2):
            video = lab.tv / show / f"{show} - S01E0{n}.mkv"
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"x")
            video.with_name(video.stem + ".en.srt").write_text(show)
    jobs = JobManager(lab.store, lambda *a: None)  # never started: submitted jobs stay queued
    notifier = Notifier()
    clock = {"now": datetime(2026, 12, 5, 4, 0)}

    async def ranking():
        return [{"title": "Popular", "plays": 40, "path": str(lab.tv / "Popular")}]
    scheduler = SyncScheduler(lab.store, lab.ledger, lab.app.state.ledger, jobs, notifier, lab.data, ranking_source=ranking,
                              clock=lambda: clock["now"])
    yield SimpleNamespace(lab=lab, jobs=jobs, notifier=notifier, clock=clock, scheduler=scheduler)
    await jobs.close()
    lab.close()


def queued(night):
    return [json.loads(row["payload"])["path"] for row in night.lab.store.db.execute("SELECT payload FROM jobs WHERE task='sync' AND status='queued' ORDER BY rowid")]


async def test_the_sweep_queues_the_most_watched_title_first_only_inside_the_window(night):
    night.lab.settings(subtitle_sync="report")
    scan = await night.scheduler.scan()
    assert scan["subtitles"] == 5  # the lab's own episode too
    await night.scheduler.tick()
    names = [path.split("/")[-2] for path in queued(night)]
    assert names[:2] == ["Popular", "Popular"] and set(names[2:]) == {"Quiet", "Season 1"}
    night.clock["now"] = datetime(2026, 12, 5, 9, 0)  # the window closed
    await night.scheduler.tick()
    assert queued(night) == []  # still-waiting sweep jobs are dropped; their subtitles stay pending
    assert night.lab.ledger.counts()["pending"] == 5


async def test_most_watched_now_queues_outside_the_window_at_the_lowest_priority(night):
    night.lab.settings(subtitle_sync="report")
    night.clock["now"] = datetime(2026, 12, 5, 14, 0)
    result = await night.scheduler.check_most_watched()
    assert result["queued"] == 2 and result["titles"][0]["title"] == "Popular"
    assert [path.split("/")[-2] for path in queued(night)] == ["Popular", "Popular"]


async def test_a_check_someone_asked_for_runs_before_the_library_sweep(lab):
    order = []

    async def processor(job, path, progress):
        order.append(job["source"])
        return {"result_text": "", "result_json": {}}
    manager = JobManager(lab.store, processor)
    for n in range(3):
        video = lab.folder / f"Show - S01E0{n + 2}.mkv"
        video.write_bytes(b"video")
        await manager.submit_sync(source="sweep" if n else "most-watched", path=f"/tv/Show/Season 1/{video.name}")
    asked, _ = await manager.submit_sync(source="subtitles", path=VIDEO, action="check")
    await manager.start()
    try:
        await manager.wait(asked["id"])
    finally:
        await manager.close()
    assert order[0] == "subtitles"


async def test_one_summary_a_day_after_the_window_closes_lists_new_attention_items(night):
    night.lab.settings(subtitle_sync="report")
    video = next(night.lab.tv.rglob("Popular - S01E01.mkv"))
    night.lab.ledger.record(video, video.with_name(video.stem + ".en.srt"), "orig", "attention", "Could not be fixed")
    night.clock["now"] = datetime(2026, 12, 5, 6, 0)  # inside the window: nothing yet
    await night.scheduler.tick()
    assert night.notifier.sent == []
    night.clock["now"] = datetime(2026, 12, 5, 9, 0)
    await night.scheduler.tick()
    await night.scheduler.summarize(night.lab.store.get_settings(), night.clock["now"])
    assert len(night.notifier.sent) == 1 and "Popular - S01E01" in night.notifier.sent[0][1]
    night.lab.ledger.record(video, video.with_name(video.stem + ".en.srt"), "orig", "attention", "Another")
    await night.scheduler.summarize(night.lab.store.get_settings(), night.clock["now"])
    assert len(night.notifier.sent) == 1  # at most one a day


# ------------------------------------------------------------------------------------------ queue and settings
class Upload:
    def __init__(self):
        import io
        self.file = io.BytesIO(b"audio")

    async def read(self, size):
        return self.file.read(size)


async def test_sync_jobs_run_after_everything_else_in_the_queue(tmp_path, monkeypatch):
    store = Store(tmp_path / "data")
    media_dir = tmp_path / "tv"
    media_dir.mkdir()
    (media_dir / "a.mkv").touch()
    monkeypatch.setenv("SPDOCK_CAPTION_ROOTS", json.dumps({"/tv": str(media_dir)}))
    ran = []

    async def processor(job, path, progress):
        ran.append(job["task"])
        return {"result_text": "", "duration_seconds": 1, "result_json": {}}
    jobs = JobManager(store, processor)
    sync_job, _ = await jobs.submit_sync(source="sweep", path=str(media_dir / "a.mkv"))
    again, created = await jobs.submit_sync(source="tidy", path=str(media_dir / "a.mkv"))
    assert not created and again["id"] == sync_job["id"]
    await jobs.submit_tidy(source="tidy", path=str(media_dir / "a.mkv"), anime=False)
    await jobs.submit(Upload(), source="ui", filename="x.wav", task="transcribe", language="en", model="m")
    await jobs.start()
    await jobs.wait(sync_job["id"])
    assert ran == ["transcribe", "tidy", "sync"]
    await jobs.close()
    store.close()


def test_settings_accept_only_valid_modes_times_and_numbers():
    assert SettingsPatch(subtitle_sync="fix", sync_window_start="03:00", sync_window_end="08:30",
                         sync_bazarr_daily_cap=0, quarantine_retention_days=30).subtitle_sync == "fix"
    for bad in ({"subtitle_sync": "yes"}, {"sync_window_start": "3am"}, {"sync_window_end": "24:00"},
                {"sync_bazarr_daily_cap": -1}, {"quarantine_retention_days": 0}):
        with pytest.raises(ValidationError):
            SettingsPatch(**bad)


async def test_the_api_queues_a_fix_reports_it_and_undoes_it(lab, monkeypatch):
    from speechdock.app import app
    lab.check_result = lambda subtitle: verdict("offset")
    lab.repair_result = lambda subtitle, found: Repair(GOOD, "shift", verdict("in_sync"), "Shifted every line.")

    async def processor(job, path, progress):
        async def engine_for(model):
            raise AssertionError
        return await run_sync_job(lab.app, job, progress, lab.data, engine_for)
    jobs = JobManager(lab.store, processor)
    scheduler = SimpleNamespace(last_scan=None, last_ranking=None)
    for name, value in (("store", lab.store), ("sync_ledger", lab.ledger), ("jobs", jobs), ("sync_scheduler", scheduler),
                        ("notifier", SimpleNamespace(configured=False))):
        monkeypatch.setattr(app.state, name, value, raising=False)
    await jobs.start()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        queued = (await client.post("/api/subtitles/sync/fix", json={"path": VIDEO})).json()["queued"]
        assert len(queued) == 1
        await jobs.wait(queued[0]["job_id"])  # a manual fix repairs whatever the setting says
        assert lab.sub.read_text() == GOOD
        listing = (await client.get("/api/subtitles/sync/list", params={"status": "fixed"})).json()
        assert listing["total"] == 1 and (await client.get("/api/subtitles/sync/status")).json()["counts"]["fixed"] == 1
        assert (await client.post("/api/subtitles/sync/undo", json={"subtitle": str(lab.sub)})).status_code == 200
        assert lab.sub.read_text() == ORIGINAL and lab.row()["status"] == "undone"
        assert (await client.post("/api/subtitles/sync/undo", json={"subtitle": str(lab.sub)})).status_code == 409
        assert (await client.post("/api/subtitles/sync/check", json={"path": "/etc/passwd"})).status_code == 422
        assert (await client.get("/api/subtitles/sync/list", params={"status": "nope"})).status_code == 422
    await jobs.close()


async def test_a_rejected_subtitle_that_bazarr_downloaded_is_blacklisted_there(lab, monkeypatch):
    lab.settings(subtitle_sync="fix")
    bazarr = Bazarr(lab, monkeypatch, ["bad one", GOOD], history=True)
    lab.check_result = lambda subtitle: verdict("in_sync") if subtitle.read_text() == GOOD else verdict("mismatch")
    result = await lab.run()
    assert result["items"][0]["status"] == "replaced" and lab.sub.read_text() == GOOD
    assert bazarr.calls.count(("POST", "/api/episodes/blacklist")) == 2  # the original, then the first candidate; the good one stays
