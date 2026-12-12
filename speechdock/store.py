"""SQLite-backed settings and speech job history."""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


DEFAULT_SETTINGS = {
    "engine_url": os.environ.get("SPDOCK_ENGINE_URL", "https://llama.nateshome.net").rstrip("/"),
    "transcription_model": "whisper-1",
    "detection_model": "whisper-1",
    "translation_model": "speechdock-large-v3",
    "inference_timeout_seconds": 3600,
    "connect_timeout_seconds": 10,
    "max_upload_mb": 1024,
    "retention_days": 14,
    "default_language": "auto",
    "auto_captions": False,
    "auto_tidy": False,
    "subtitle_sync": "report",  # off | report | fix
    "subtitle_wording": "report",  # off | report | fix: how closely each subtitle follows the speech, and whether to merge what two or three models agree was said
    "wording_bar": 0.95,  # a subtitle holding this share of the spoken words is left alone
    "wording_second_model": "speechdock-small",  # second opinion on skipped words (listens to the whole track once)
    "sync_window_start": "03:00",  # server local time; the library sweep runs only inside this window
    "sync_window_end": "08:00",
    "sync_bazarr_daily_cap": 20,  # subtitles SpeechDock may download through Bazarr per day
    "quarantine_retention_days": 30,
    "speech_max_tries": 3,  # attempts per clip before the closest one is kept and flagged
    "speech_wer_threshold": 0.03,  # share of the words that may differ and still count as a match
    "speech_default_voice": "",
    "speech_default_format": "m4a",
}


class Store:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.speech_dir = self.data_dir / "speech"
        self.db = sqlite3.connect(self.data_dir / "speechdock.sqlite3")
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, source TEXT NOT NULL, filename TEXT NOT NULL,
                task TEXT NOT NULL, language TEXT NOT NULL, model TEXT NOT NULL,
                encode INTEGER NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL,
                started_at TEXT, finished_at TEXT, progress REAL, duration_seconds REAL,
                error TEXT, result_text TEXT, result_json TEXT, payload TEXT, restarts INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS jobs_status_created ON jobs(status, created_at);
            CREATE TABLE IF NOT EXISTS voices (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, model TEXT NOT NULL, description TEXT NOT NULL,
                anchor_text TEXT NOT NULL, seed INTEGER NOT NULL, source TEXT NOT NULL,
                anchor_seconds REAL NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS speech_segments (
                job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                idx INTEGER NOT NULL, seg_id TEXT NOT NULL, text TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
                wer REAL, transcript TEXT, flagged INTEGER NOT NULL DEFAULT 0, duration_s REAL,
                PRIMARY KEY (job_id, idx), UNIQUE (job_id, seg_id)
            );
        """)
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(jobs)")}
        if "payload" not in columns:
            self.db.execute("ALTER TABLE jobs ADD COLUMN payload TEXT")
        if "restarts" not in columns:
            self.db.execute("ALTER TABLE jobs ADD COLUMN restarts INTEGER NOT NULL DEFAULT 0")
        if "status_detail" not in columns:
            self.db.execute("ALTER TABLE jobs ADD COLUMN status_detail TEXT")
        self.db.execute(
            "INSERT OR IGNORE INTO settings(key,value) VALUES ('detection_model', COALESCE((SELECT value FROM settings WHERE key='transcription_model'), ?))",
            (json.dumps(DEFAULT_SETTINGS["detection_model"]),),
        )
        self.db.commit()

    def get_settings(self) -> dict:
        settings = dict(DEFAULT_SETTINGS)
        settings.update({row["key"]: json.loads(row["value"]) for row in self.db.execute("SELECT key,value FROM settings")})
        return settings

    def update_settings(self, values: dict) -> dict:
        with self.db:
            self.db.executemany("INSERT INTO settings(key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", [(key, json.dumps(value)) for key, value in values.items()])
        return self.get_settings()

    @staticmethod
    def _job(row: sqlite3.Row | None, detail: bool = True, internal: bool = False) -> dict | None:
        if row is None:
            return None
        job = dict(row)
        job["result_available"] = job["status"] == "completed" and (job["result_text"] is not None or job["result_json"] is not None)
        result_json = job.pop("result_json")
        payload = job.pop("payload")
        request = json.loads(payload) if payload else None
        if job["task"] == "captions":
            # The report lives in result_json; there is downloadable text only when captions were produced.
            job["result_available"] = job["status"] == "completed" and job["result_text"] is not None
        if job["task"] in ("inspect", "prune", "tidy", "sync", "speech", "voice"):
            job["result_available"] = False  # the report is structured; there is nothing to download
        if internal:
            job["encode"] = bool(job["encode"])
            job["result_json"] = json.loads(result_json) if result_json else None
            job["request"] = request
        else:
            job.pop("encode")
            if detail and job["task"] == "detect":
                job["detection"] = json.loads(result_json) if result_json else None
            if detail and job["task"] in ("transcribe", "translate") and result_json:
                # Windows whose engine reply failed the timing checks and how each was recovered (only if any were).
                job["recovery"] = json.loads(result_json).get("recovery")
            if job["task"] == "captions":
                report = json.loads(result_json) if result_json else {}
                job["captions"] = {**(request or {}), **(report if detail else {key: report[key] for key in ("outcome", "cached", "matched") if key in report})}
            if job["task"] in ("inspect", "prune"):
                # The list shows the caller's note (and a pruning's outcome); the detail carries the whole report.
                job["note"] = (request or {}).get("note")
                report = json.loads(result_json) if result_json else None
                if job["task"] == "inspect" and detail:
                    job["inspection"] = report
                if job["task"] == "prune":
                    job["prune"] = report if detail else ({"outcome": report.get("outcome")} if report else None)
            if job["task"] == "tidy":
                report = json.loads(result_json) if result_json else None
                keys = ("written", "renamed", "quarantined", "pending", "errors")
                job["tidy"] = report if detail else ({key: report.get(key) for key in keys} if report else None)
            if detail and job["task"] in ("speech", "voice") and result_json:
                job["result_json"] = json.loads(result_json)  # the finished clips, as callers read them (never in the list)
            if job["task"] == "sync":
                report = json.loads(result_json) if result_json else None
                job["sync"] = report if detail else ({"items": [{"subtitle": item["subtitle"], "status": item["status"]} for item in report.get("items", [])]} if report else None)
        if not detail:
            job.pop("result_text")
        return job

    def _with_speech(self, job: dict | None, detail: bool, internal: bool) -> dict | None:
        """Speech and voice jobs: how far each has got. The list gets counts only, worked out in the database without
        reading any text; the per-clip text, transcripts and results are part of a single job's detail."""
        if job is None or job["task"] not in ("speech", "voice") or internal:
            return job
        request = json.loads(self.db.execute("SELECT payload FROM jobs WHERE id=?", (job["id"],)).fetchone()[0] or "{}")
        if job["task"] == "voice":
            job["speech"] = {"voice": request.get("voice_id"), "name": request.get("name"), "model": request.get("model")}
            return job
        total, done, flagged, seconds = self.db.execute(
            "SELECT COUNT(*), COALESCE(SUM(status='done'),0), COALESCE(SUM(status='done' AND flagged),0), COALESCE(SUM(CASE WHEN status='done' THEN duration_s END),0) "
            "FROM speech_segments WHERE job_id=?", (job["id"],)).fetchone()
        speech = {"voice": request.get("voice"), "format": request.get("format"), "interactive": bool(request.get("interactive")),
                  "segments_total": total, "segments_done": done, "flagged": flagged, "audio_seconds": round(seconds, 2)}
        if detail:
            rows = self.db.execute("SELECT seg_id,text,status,attempts,wer,transcript,flagged,duration_s FROM speech_segments WHERE job_id=? ORDER BY idx", (job["id"],)).fetchall()
            segments = [{"id": row["seg_id"], "text": row["text"], "status": row["status"], "attempts": row["attempts"],
                         "wer": row["wer"], "transcript": row["transcript"], "flagged": bool(row["flagged"]),
                         "duration_s": row["duration_s"]} for row in rows]
            # Only the first clip that is not finished can be the one being made (or the one that stopped the job).
            current = next((clip for clip in segments if clip["status"] != "done"), None)
            if current is not None and job["status"] in ("running", "failed"):
                current["status"] = "running" if job["status"] == "running" else "failed"
            speech["segments"] = segments
        job["speech"] = speech
        return job

    def get_job(self, job_id: str, detail: bool = True, *, internal: bool = False) -> dict | None:
        return self._with_speech(self._job(self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone(), detail, internal), detail, internal)

    def list_jobs(self, limit: int = 50, offset: int = 0, status: str | None = None) -> dict:
        where = " WHERE status=?" if status else ""
        args = (status,) if status else ()
        total = self.db.execute("SELECT COUNT(*) FROM jobs" + where, args).fetchone()[0]
        # The list never needs a speech job's finished-clip report, so the database does not read it (it can be large).
        columns = ", ".join("CASE WHEN task IN ('speech','voice') THEN NULL ELSE result_json END AS result_json" if name == "result_json" else name
                            for name in (row[1] for row in self.db.execute("PRAGMA table_info(jobs)")))
        rows = self.db.execute(f"SELECT {columns} FROM jobs" + where + " ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?", (*args, limit, offset)).fetchall()
        return {"items": [self._with_speech(self._job(row, False), False, False) for row in rows], "total": total}

    def counts(self) -> dict:
        counts = {"completed": 0, "failed": 0}
        counts.update({row[0]: row[1] for row in self.db.execute("SELECT status,COUNT(*) FROM jobs WHERE status IN ('completed','failed') GROUP BY status")})
        return counts

    def close(self) -> None:
        self.db.close()
