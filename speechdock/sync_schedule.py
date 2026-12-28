"""When subtitle sync checks run on their own: the nightly library sweep (most-watched titles first), the daily
summary of what needs attention, and the quarantine's retention clean-up.

The sweep first registers every subtitle it should check in the ledger (a scan: directory listings only), then,
only inside the nightly window, keeps a small number of sync jobs queued at the lowest priority. A subtitle
already checked and unchanged is never queued again. Titles are ranked by how often Plex says they were played
in the last year; without Plex the newest videos come first.
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path

from . import plex, tidy
from .captions import media
from .captions.ledger import Ledger
from .jobs import QueueFull
from .sync import casing
from .sync_ledger import SyncLedger, wording_due
from .tidy import VIDEO_EXT

log = logging.getLogger("speechdock.sync")
QUEUE_TARGET = 20  # sweep jobs kept waiting at a time
TICK_SECONDS = 60
SCAN_EVERY = 6 * 3600
CLEANUP_EVERY = 6 * 3600
UNSCORED_PER_NIGHT = 30  # videos checked before 0.8.0 (no wording score yet) looked at again per night, so the scoring spreads out
NOW_TITLES = 10  # titles "Check most-watched now" queues


def candidates(video: Path) -> list[tuple[Path, str]]:
    """The English subtitle files beside a video that may be checked: ``.en.srt`` and ``.en.cc.srt``."""
    found = []
    orig, cc = video.with_name(video.stem + ".en.srt"), video.with_name(video.stem + ".en.cc.srt")
    if orig.is_file():
        found.append((orig, "orig"))
    if cc.is_file():
        found.append((cc, "cc"))
    return found


def eligible(video: Path, captions: Ledger) -> list[tuple[Path, str]]:
    """What gets checked: ``.en.srt``, and ``.en.cc.srt`` unless SpeechDock wrote it (its own come from the audio and are
    in sync by construction). Uses the captions ledger, so call it from the event loop's thread."""
    return [(path, kind) for path, kind in candidates(video) if kind == "orig" or not captions.is_owned(path)]


def scan_library(roots: list[str]) -> list[tuple[Path, list[tuple[Path, str]]]]:
    """Every video under ``roots`` that has a subtitle to check, with those subtitles. Blocking (run it in a thread)."""
    found = []
    stack = list(roots)
    while stack:
        folder = stack.pop()
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        names = {entry.name for entry in entries}
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.is_dir(follow_symlinks=False):
                stack.append(entry.path)
                continue
            stem, suffix = os.path.splitext(entry.name)
            if suffix.lower() in VIDEO_EXT and (f"{stem}.en.srt" in names or f"{stem}.en.cc.srt" in names):
                found.append((Path(entry.path), candidates(Path(entry.path))))
    return found


def _minutes(value: str) -> int:
    hours, minutes = value.split(":")
    return int(hours) * 60 + int(minutes)


def in_window(now: datetime, start: str, end: str) -> bool:
    """Whether ``now`` (local time) is inside the window; a window may run past midnight, and equal ends mean always."""
    first, last, current = _minutes(start), _minutes(end), now.hour * 60 + now.minute
    if first == last:
        return True
    return first <= current < last if first < last else current >= first or current < last


class Ranking:
    """Plays per title from Plex; ``plays(video)`` is the play count of the show folder or film file it belongs to."""

    def __init__(self, entries: list[dict]):
        self.entries = entries
        self._plays = {entry["path"].rstrip("/"): entry["plays"] for entry in entries}

    def plays(self, video: Path) -> int:
        path = str(video)
        while path and path != "/":
            if path in self._plays:
                return self._plays[path]
            path = os.path.dirname(path)
        return 0

    def videos_of(self, entry: dict, videos: list[Path]) -> list[Path]:
        prefix = entry["path"].rstrip("/")
        return [v for v in videos if str(v) == prefix or str(v).startswith(prefix + "/")]


def order(videos: list[Path], ranking: Ranking | None) -> list[Path]:
    """Most played first (then newest first); without a ranking, newest first."""
    def modified(video: Path) -> float:
        try:
            return video.stat().st_mtime
        except OSError:
            return 0.0
    if ranking is None:
        return sorted(videos, key=modified, reverse=True)
    return sorted(videos, key=lambda video: (-ranking.plays(video), -modified(video)))


def cleanup_quarantine(root: Path, days: int, now: float | None = None) -> int:
    """Delete quarantine folders (one per job) older than ``days`` days; returns how many went."""
    cutoff = (now if now is not None else time.time()) - days * 86400
    removed = 0
    try:
        folders = list(os.scandir(root))
    except OSError:
        return 0
    for folder in folders:
        try:
            if folder.is_dir(follow_symlinks=False) and folder.stat().st_mtime < cutoff:
                shutil.rmtree(folder.path)
                removed += 1
        except OSError as exc:
            log.warning("Quarantine clean-up could not remove %s (%s)", folder.name, type(exc).__name__)
    return removed


def title_of(video: str) -> str:
    path = Path(video)
    return path.stem.removesuffix(".en.cc").removesuffix(".en") or path.name


class SyncScheduler:
    """Runs the sweep, the summary and the clean-up; ``submit(path, source)`` queues one sync job."""

    def __init__(self, store, ledger: SyncLedger, captions: Ledger, jobs, notifier, data_dir: Path, *, interval: float = TICK_SECONDS,
                 ranking_source=plex.most_watched, clock=datetime.now):
        self.store, self.ledger, self.captions, self.jobs, self.notifier = store, ledger, captions, jobs, notifier
        self.data_dir, self.interval, self.ranking_source, self.clock = data_dir, interval, ranking_source, clock
        self._task: asyncio.Task | None = None
        self._scanned = 0.0
        self._cleaned = 0.0
        self._night: str | None = None  # the date the current night's ranking and bookkeeping belong to
        self._ranking: Ranking | None = None
        self._tried: set[str] = set()
        self._unscored = 0
        self.last_scan: dict | None = None
        self.last_ranking: dict | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        await asyncio.sleep(90)  # let the engine and the queue come up first
        while True:
            try:
                await self.tick()
            except Exception:
                log.exception("Subtitle sync schedule failed")
            await asyncio.sleep(self.interval)

    async def tick(self) -> None:
        settings = self.store.get_settings()
        now = self.clock()
        if time.monotonic() - self._cleaned >= CLEANUP_EVERY or not self._cleaned:
            self._cleaned = time.monotonic()
            removed = await asyncio.to_thread(cleanup_quarantine, self.data_dir / "subtitle-quarantine", int(settings["quarantine_retention_days"]))
            if removed:
                log.info("Removed %d quarantine folders older than %s days", removed, settings["quarantine_retention_days"])
        mode = settings["subtitle_sync"]
        if mode == "off":
            return
        if time.monotonic() - self._scanned >= SCAN_EVERY or not self._scanned:
            await self.scan()
        if in_window(now, settings["sync_window_start"], settings["sync_window_end"]):
            await self.sweep(fix=mode == "fix", night=now.date().isoformat())
        else:
            await self._cancel_waiting()
            await self.summarize(settings, now)

    async def scan(self) -> dict:
        """Register every subtitle that should be checked and has not been (or changed since) as pending."""
        found = await asyncio.to_thread(scan_library, list(media.media_roots().values()))
        found = [(video, [(path, kind) for path, kind in subs if kind == "orig" or not self.captions.is_owned(path)]) for video, subs in found]
        found = [(video, subs) for video, subs in found if subs]

        def register() -> dict:
            present, queued = set(), 0
            for video, subs in found:
                for subtitle, kind in subs:
                    present.add(str(subtitle))
                    queued += self.ledger.see(video, subtitle, kind)
            return {"videos": len(found), "subtitles": len(present), "pending": queued, "removed": self.ledger.forget_missing(present)}
        result = await asyncio.to_thread(register)
        if self.store.get_settings()["subtitle_sync"] == "fix":
            result["pending"] += await asyncio.to_thread(self.look_at_text)
        self._scanned = time.monotonic()
        self.last_scan = {"at": self.clock().isoformat(timespec="seconds"), **result}
        return self.last_scan

    def look_at_text(self) -> int:
        """Queue the settled subtitles this version can put right: ones typed in capitals, and ones kept slightly off
        because no re-timing worked (the video's own track can stand in now). Each is looked at once; the files are small."""
        found = 0
        for row in self.ledger.unread():
            try:
                again = casing.typed_in_capitals(tidy.parse_srt(tidy.decode(Path(row["subtitle"]).read_bytes())))
            except (OSError, ValueError):
                continue
            again = again or (row["status"] == "attention" and "Slightly off" in row["detail"])
            self.ledger.read(row["subtitle"], again)
            found += again
        return found

    async def rank(self) -> Ranking | None:
        entries = await self.ranking_source()
        self._ranking = Ranking(entries) if entries is not None else None
        self.last_ranking = {"at": self.clock().isoformat(timespec="seconds"), "titles": len(entries)} if entries is not None else None
        return self._ranking

    async def sweep(self, *, fix: bool, night: str) -> int:
        """Top up the queue with the next videos to check; returns how many jobs were queued."""
        if self._night != night:
            self._night, self._tried, self._unscored = night, set(), 0
            await self.rank()  # once a night
        waiting = self.jobs.store.db.execute("SELECT COUNT(*) FROM jobs WHERE status='queued' AND task='sync' AND source='sweep'").fetchone()[0]
        room = QUEUE_TARGET - waiting
        if room <= 0:
            return 0
        rows = self.ledger.pending() + (self.ledger.unfixed() if fix else [])
        wording = self.store.get_settings()
        unscored: set[str] = set()
        if wording["subtitle_wording"] != "off":
            # Subtitles in sync whose wording was never scored get one, a few per night; edited ones are
            # merged when wording is on fix.
            merging = wording["subtitle_wording"] == "fix"
            for row in self.ledger.wording_candidates():
                if wording_due(row, float(wording["wording_bar"]), merging, True):
                    (unscored if row["wording_state"] is None else set()).add(row["video"])
                    rows.append(row)
        videos = [Path(v) for v in dict.fromkeys(row["video"] for row in rows) if v not in self._tried]
        queued = 0
        for video in order(videos, self._ranking)[:room]:
            if str(video) in unscored and str(video) not in {r["video"] for r in rows if r.get("wording_state") is not None}:
                if self._unscored >= UNSCORED_PER_NIGHT:
                    continue
                self._unscored += 1
            self._tried.add(str(video))
            try:
                queued += (await self.jobs.submit_sync(source="sweep", path=str(video), action="auto"))[1]
            except QueueFull:
                break
        return queued

    async def check_most_watched(self, titles: int = NOW_TITLES) -> dict | None:
        """Queue the not yet checked videos of the ``titles`` most played titles now, whatever the time. None when
        Plex gives no ranking."""
        ranking = await self.rank()
        if ranking is None:
            return None
        if not self._scanned:
            await self.scan()
        rows = self.ledger.pending()
        if self.store.get_settings()["subtitle_sync"] == "fix":
            rows += self.ledger.unfixed()
        videos = [Path(v) for v in dict.fromkeys(row["video"] for row in rows)]
        result, queued = [], 0
        for entry in ranking.entries[:titles]:
            count = 0
            for video in order(ranking.videos_of(entry, videos), None):
                try:
                    count += (await self.jobs.submit_sync(source="most-watched", path=str(video), action="auto"))[1]
                except QueueFull:
                    break
            queued += count
            result.append({"title": entry["title"], "plays": entry["plays"], "queued": count})
        return {"titles": result, "queued": queued}

    async def _cancel_waiting(self) -> None:
        """The window closed: sweep jobs still waiting are dropped (their subtitles stay pending for tomorrow night)."""
        rows = self.jobs.store.db.execute("SELECT id FROM jobs WHERE status='queued' AND task='sync' AND source='sweep'").fetchall()
        for row in rows:
            try:
                await self.jobs.cancel(row["id"])
            except Exception:  # started in the meantime: it checks the window itself
                pass

    async def summarize(self, settings: dict, now: datetime) -> None:
        """At most one ntfy message a day, after the window closes: how many subtitles newly need attention."""
        today = now.date().isoformat()
        if settings.get("sync_summary_day") == today or _minutes(f"{now.hour}:{now.minute}") < _minutes(settings["sync_window_end"]):
            return
        self.store.update_settings({"sync_summary_day": today})
        items = self.ledger.new_attention()
        if not items:
            return
        names = list(dict.fromkeys(title_of(item["video"]) for item in items))
        text = f"{len(items)} subtitle{'s' if len(items) != 1 else ''} need{'' if len(items) != 1 else 's'} attention: " + "; ".join(names[:5])
        if len(names) > 5:
            text += f" and {len(names) - 5} more"
        if await self.notifier.send("Subtitles need attention", text + ".", priority="default", tags="subtitles"):
            self.ledger.mark_notified([item["subtitle"] for item in items])
