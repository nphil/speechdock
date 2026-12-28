"""What the subtitle sync check found for each subtitle file beside a video, and what was done about it.

One row per subtitle file. ``status`` is one of ``STATUSES``; ``pending`` is a file seen by the library scan that
has not been checked since it (or its video) last changed. A checked file whose subtitle (SHA-256) and video
(size, modified time) are unchanged is never checked again.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path

from .captions.ledger import fingerprint
from .store import utcnow

STATUSES = ("in_sync", "fixed", "replaced", "generated", "out_of_sync", "attention", "review", "undone", "pending")
WORDING_STATES = ("ok", "edited", "matched", "unchanged")  # "" = checked, no wording score possible; NULL = not scored yet
TEXT_PASS = 1  # raise it when a new version can put more of a subtitle's text right
SETTLED = ("in_sync", "fixed", "replaced", "generated", "review", "undone")  # nothing more to do until something changes

_SCHEMA = """
CREATE TABLE IF NOT EXISTS subtitle_sync (
    subtitle TEXT PRIMARY KEY, video TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL,
    verdict TEXT, detail TEXT NOT NULL DEFAULT '', actions TEXT NOT NULL DEFAULT '[]',
    sub_sha256 TEXT, sub_size INTEGER, sub_mtime_ns INTEGER, video_size INTEGER, video_mtime_ns INTEGER,
    job_id TEXT, failures INTEGER NOT NULL DEFAULT 0, notified INTEGER NOT NULL DEFAULT 0,
    checked_at TEXT, updated_at TEXT NOT NULL, wording_state TEXT, wording TEXT, text_pass INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS subtitle_sync_status ON subtitle_sync(status);
CREATE INDEX IF NOT EXISTS subtitle_sync_video ON subtitle_sync(video);
CREATE TABLE IF NOT EXISTS sync_bazarr_downloads (ts TEXT NOT NULL, video TEXT NOT NULL, candidate TEXT NOT NULL);
"""


def sha256_of(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            sha.update(block)
    return sha.hexdigest()


def _locked(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return call


class SyncLedger:
    """Safe to use from any thread: it has its own connection to the database file (the store's connection belongs to the event loop's thread)."""

    def __init__(self, db: sqlite3.Connection):
        file = next((row[2] for row in db.execute("PRAGMA database_list") if row[1] == "main"), "")
        self.db = sqlite3.connect(file, check_same_thread=False, timeout=30) if file else db
        self.db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self.db.executescript(_SCHEMA)
        if "wording_state" not in {row[1] for row in self.db.execute("PRAGMA table_info(subtitle_sync)")}:
            self.db.execute("ALTER TABLE subtitle_sync ADD COLUMN wording_state TEXT")  # 0.8.0: the subtitle wording score
            self.db.execute("ALTER TABLE subtitle_sync ADD COLUMN wording TEXT")
        if "text_pass" not in {row[1] for row in self.db.execute("PRAGMA table_info(subtitle_sync)")}:
            self.db.execute("ALTER TABLE subtitle_sync ADD COLUMN text_pass INTEGER NOT NULL DEFAULT 0")  # 0.10.0: see unread()
        # 0.7.0-0.7.4 checked dub captions against the original-language audio (timing only) and left unconfirmed
        # timing-only readings for review: check both again now that dub captions are heard against the English dub.
        self.db.execute("UPDATE subtitle_sync SET status='pending' WHERE (kind='cc' AND json_extract(verdict,'$.mode')='timing') "
                        "OR (status='review' AND detail LIKE 'The timing-only check read:%')")
        self.db.execute("UPDATE subtitle_sync SET wording_state='matched' WHERE wording_state='partial'")   # 0.8.0 and 0.8.1 left rows waiting for a third model
        self.db.commit()

    @staticmethod
    def _row(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        item = dict(row)
        item["verdict"] = json.loads(item["verdict"]) if item["verdict"] else None
        item["actions"] = json.loads(item["actions"])
        item["wording"] = json.loads(item["wording"]) if item.get("wording") else None
        item["notified"] = bool(item["notified"])
        return item

    @_locked
    def get(self, subtitle: Path | str) -> dict | None:
        return self._row(self.db.execute("SELECT * FROM subtitle_sync WHERE subtitle=?", (str(subtitle),)).fetchone())

    @_locked
    def unchanged(self, row: dict | None, subtitle: Path, video: Path) -> bool:
        """True when ``row`` was recorded for exactly this subtitle and video: same video size and mtime, same
        subtitle bytes. The subtitle is hashed only when its size or mtime differ from the record."""
        if row is None or row["status"] == "pending":
            return False
        try:
            if fingerprint(video) != (row["video_size"], row["video_mtime_ns"]):
                return False
            size, mtime = fingerprint(subtitle)
            if (size, mtime) == (row["sub_size"], row["sub_mtime_ns"]):
                return True
            if size != row["sub_size"] or sha256_of(subtitle) != row["sub_sha256"]:
                return False
        except OSError:
            return False
        with self.db:  # only touched: remember the new modified time so the next look is cheap
            self.db.execute("UPDATE subtitle_sync SET sub_mtime_ns=? WHERE subtitle=?", (mtime, str(subtitle)))
        return True

    @_locked
    def see(self, video: Path, subtitle: Path, kind: str) -> bool:
        """Register a subtitle file found by the library scan. Returns True when it needs a check (new, or changed)."""
        row = self.get(subtitle)
        if self.unchanged(row, subtitle, video):
            return False
        if row is not None and row["status"] == "pending":
            return True
        with self.db:
            self.db.execute(
                "INSERT INTO subtitle_sync(subtitle,video,kind,status,updated_at) VALUES(?,?,?,'pending',?) "
                "ON CONFLICT(subtitle) DO UPDATE SET video=excluded.video,kind=excluded.kind,status='pending',verdict=NULL,"
                "detail='',actions='[]',wording_state=NULL,wording=NULL,text_pass=0,job_id=NULL,failures=0,notified=0,updated_at=excluded.updated_at", (str(subtitle), str(video), kind, utcnow()))
        return True

    @_locked
    def forget_missing(self, present: set[str]) -> int:
        """Drop rows for subtitle files that are gone (their video was removed or renamed)."""
        gone = [(row[0],) for row in self.db.execute("SELECT subtitle FROM subtitle_sync") if row[0] not in present]
        with self.db:
            self.db.executemany("DELETE FROM subtitle_sync WHERE subtitle=?", gone)
        return len(gone)

    @_locked
    def record(self, video: Path, subtitle: Path, kind: str, status: str, detail: str, *, verdict: dict | None = None,
               actions: list[str] | None = None, job_id: str | None = None, failures: int = 0,
               wording_state: str | None = None, wording: dict | None = None) -> None:
        """Record the result for a subtitle as it is on disk now (its hash and the video's fingerprint)."""
        try:
            sub_size, sub_mtime = fingerprint(subtitle)
            sha = sha256_of(subtitle)
        except OSError:
            sub_size = sub_mtime = sha = None  # the file is gone (for example a replacement that failed halfway)
        video_size, video_mtime = fingerprint(video)
        now = utcnow()
        with self.db:
            self.db.execute(
                "INSERT INTO subtitle_sync(subtitle,video,kind,status,verdict,detail,actions,sub_sha256,sub_size,sub_mtime_ns,video_size,"
                "video_mtime_ns,job_id,failures,notified,checked_at,updated_at,wording_state,wording) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?,?,?,?) "
                "ON CONFLICT(subtitle) DO UPDATE SET video=excluded.video,kind=excluded.kind,status=excluded.status,verdict=excluded.verdict,"
                "detail=excluded.detail,actions=excluded.actions,sub_sha256=excluded.sub_sha256,sub_size=excluded.sub_size,"
                "sub_mtime_ns=excluded.sub_mtime_ns,video_size=excluded.video_size,video_mtime_ns=excluded.video_mtime_ns,"
                "job_id=COALESCE(excluded.job_id,subtitle_sync.job_id),failures=excluded.failures,"
                "notified=CASE WHEN excluded.status='attention' AND subtitle_sync.status='attention' THEN subtitle_sync.notified ELSE 0 END,"
                "checked_at=excluded.checked_at,updated_at=excluded.updated_at,wording_state=excluded.wording_state,wording=excluded.wording",
                (str(subtitle), str(video), kind, status, json.dumps(verdict) if verdict else None, detail, json.dumps(actions or []),
                 sha, sub_size, sub_mtime, video_size, video_mtime, job_id, failures, now, now, wording_state, json.dumps(wording) if wording else None))

    @_locked
    def failed(self, video: Path, subtitle: Path, kind: str, detail: str, *, limit: int = 3) -> int:
        """A check that could not run (the engine, ffmpeg): stays pending, and after ``limit`` failures in a row is
        marked as needing attention until the file changes. Returns the failure count."""
        row = self.get(subtitle)
        count = (row["failures"] if row else 0) + 1
        if row is None:
            self.see(video, subtitle, kind)
        with self.db:
            self.db.execute("UPDATE subtitle_sync SET failures=?,detail=?,updated_at=? WHERE subtitle=?", (count, detail, utcnow(), str(subtitle)))
        if count >= limit:
            self.record(video, subtitle, kind, "attention", f"The check failed {count} times: {detail}", failures=count)
        return count

    @_locked
    def mark_undone(self, subtitle: str, detail: str) -> None:
        """The change was undone: the file is as it was, kept as it is until it changes or is checked by hand."""
        row = self.get(subtitle)
        path = Path(subtitle)
        if row is None or not path.is_file():
            return
        try:
            sub_size, sub_mtime = fingerprint(path)
            sha = sha256_of(path)
        except OSError:
            return
        with self.db:
            self.db.execute("UPDATE subtitle_sync SET status='undone',wording_state='',detail=?,sub_sha256=?,sub_size=?,sub_mtime_ns=?,updated_at=? WHERE subtitle=?",
                            (detail, sha, sub_size, sub_mtime, utcnow(), subtitle))

    @_locked
    def counts(self) -> dict[str, int]:
        found = {status: 0 for status in STATUSES}
        found.update({row[0]: row[1] for row in self.db.execute("SELECT status,COUNT(*) FROM subtitle_sync GROUP BY status")})
        return found

    @_locked
    def wording_counts(self) -> dict[str, int]:
        found = {state: 0 for state in WORDING_STATES}
        found.update({row[0]: row[1] for row in self.db.execute(
            "SELECT wording_state,COUNT(*) FROM subtitle_sync WHERE wording_state IN ('ok','edited','matched','unchanged') GROUP BY wording_state")})
        return found

    @_locked
    def wording_candidates(self) -> list[dict]:
        """Subtitles in sync that have no wording score yet, or whose wording is edited (see ``wording_due``)."""
        return [self._row(row) for row in self.db.execute(
            "SELECT * FROM subtitle_sync WHERE status IN ('in_sync','fixed') AND (wording_state IS NULL OR wording_state = 'edited') ORDER BY rowid")]

    @_locked
    def unread(self) -> list[dict]:
        """Settled subtitles whose text this version has not looked at yet (``read`` marks them)."""
        return [self._row(row) for row in self.db.execute(
            "SELECT * FROM subtitle_sync WHERE text_pass<? AND status IN ('in_sync','fixed','replaced','review','attention') ORDER BY rowid", (TEXT_PASS,))]

    @_locked
    def read(self, subtitle: str, again: bool) -> None:
        """Looked at; ``again``: there is something to put right, so it is checked again (once)."""
        with self.db:
            self.db.execute("UPDATE subtitle_sync SET text_pass=? WHERE subtitle=?", (TEXT_PASS, subtitle))
            if again:
                self.db.execute("UPDATE subtitle_sync SET status='pending',wording_state=NULL,wording=NULL,failures=0,updated_at=? WHERE subtitle=?",
                                (utcnow(), subtitle))

    @_locked
    def listing(self, status: str | None = None, limit: int = 50, offset: int = 0, search: str | None = None,
                wording: str | None = None) -> dict:
        where, args = [], []
        if wording:
            where.append("wording_state=?")
            args.append(wording)
        if status:
            where.append("status=?")
            args.append(status)
        if search:
            where.append("subtitle LIKE ? ESCAPE '\\'")
            args.append("%" + search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        total = self.db.execute("SELECT COUNT(*) FROM subtitle_sync" + clause, args).fetchone()[0]
        rows = self.db.execute("SELECT * FROM subtitle_sync" + clause + " ORDER BY updated_at DESC, rowid DESC LIMIT ? OFFSET ?", (*args, limit, offset)).fetchall()
        return {"items": [self._row(row) for row in rows], "total": total}

    @_locked
    def pending(self, limit: int | None = None) -> list[dict]:
        sql = "SELECT * FROM subtitle_sync WHERE status='pending' AND failures<3 ORDER BY rowid" + (f" LIMIT {int(limit)}" if limit else "")
        return [self._row(row) for row in self.db.execute(sql)]

    @_locked
    def unfixed(self) -> list[dict]:
        """Checked and found out of sync while only reporting: what a switch to fix mode should now repair."""
        return [self._row(row) for row in self.db.execute("SELECT * FROM subtitle_sync WHERE status='out_of_sync' ORDER BY rowid")]

    @_locked
    def new_attention(self) -> list[dict]:
        return [self._row(row) for row in self.db.execute("SELECT * FROM subtitle_sync WHERE status='attention' AND notified=0 ORDER BY updated_at")]

    @_locked
    def mark_notified(self, subtitles: list[str]) -> None:
        with self.db:
            self.db.executemany("UPDATE subtitle_sync SET notified=1 WHERE subtitle=?", [(s,) for s in subtitles])

    # ------------------------------------------------------------------ Bazarr's daily cap
    @_locked
    def bazarr_downloads_since(self, since: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM sync_bazarr_downloads WHERE ts>=?", (since,)).fetchone()[0]

    @_locked
    def note_bazarr_download(self, video: Path, candidate: str) -> None:
        with self.db:
            self.db.execute("INSERT INTO sync_bazarr_downloads(ts,video,candidate) VALUES(?,?,?)", (utcnow(), str(video), candidate))
            self.db.execute("DELETE FROM sync_bazarr_downloads WHERE ts<?", ((datetime.now(timezone.utc) - timedelta(days=30)).isoformat(),))

    @_locked
    def bazarr_tried(self, video: Path) -> set[str]:
        return {row[0] for row in self.db.execute("SELECT candidate FROM sync_bazarr_downloads WHERE video=?", (str(video),))}


WORDING_FLOOR = 0.75  # below this the subtitle is another script; nothing is merged into it


def wording_due(row: dict, bar: float, merging: bool, scoring: bool) -> bool:
    """Whether a settled row is worth looking at again for its wording. ``scoring``: wording is not off (unscored rows get a
    score); ``merging``: fix mode (edited subtitles are merged)."""
    if row["status"] not in ("in_sync", "fixed"):
        return False
    state, record = row.get("wording_state"), row.get("wording") or {}
    if state is None:
        return scoring
    if not merging:
        return False
    if state == "edited":
        return bool(record.get("retry")) or (not record.get("attempted") and WORDING_FLOOR <= record.get("heard", 0) < bar)
    return False
