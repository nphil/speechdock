"""Durable, bounded serial queue for local speech requests."""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .store import Store, utcnow


class QueueFull(ValueError):
    pass


class UploadTooLarge(ValueError):
    pass


class JobNotFound(ValueError):
    pass


class JobConflict(ValueError):
    pass


class JobVoiceGone(JobConflict):
    """The voice a speech job was queued for was deleted before the job was stored."""


class JobYield(Exception):
    """Raised by a long job between two pieces of work to give the queue back: the job is put back as
    waiting with everything it finished so far, and runs again when no shorter work is waiting."""


MAX_CAPTION_QUEUE = 5000
MAX_INSPECT_QUEUE = 200  # inspections and prunings each
PATH_TASKS = ("captions", "inspect", "prune", "tidy", "sync", "speech", "voice")  # jobs whose input is not a spooled upload
MAX_RESTARTS = 3  # a job that keeps being cut short by restarts stops being retried
MAX_SPEECH_QUEUE = 20  # waiting narration jobs; the short interactive ones (say-this, voice design) have a lower cap
MAX_INTERACTIVE_SPEECH = 10
# A narration job: long, saved piece by piece, and the first to step aside. Everything else (including a short
# interactive speech job) runs before it, so it never holds up other work for more than one clip.
BATCH_SPEECH = "(task='speech' AND COALESCE(json_extract(payload,'$.interactive'),0)=0)"
# A job that stepped aside because its model could not start is not eligible again until the time saved with it.
ELIGIBLE = "COALESCE(json_extract(payload,'$.not_before'),0) <= ?"
RESTART_GAVE_UP = f"Processing was interrupted by a restart {MAX_RESTARTS} times and was not retried again"


class JobManager:
    def __init__(self, store: Store, processor, settings_provider=None, on_failure=None):
        self.store = store
        self.processor = processor
        self.settings_provider = settings_provider or store.get_settings
        self.on_failure = on_failure  # async (job, message) for a job that failed (not one that was cancelled)
        self.upload_dir = store.data_dir / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._changed = asyncio.Condition()
        self._worker = None
        self._active = None
        self._active_id = None
        self._reservations = 0
        self._closing = False

    def _path(self, job_id: str) -> Path:
        # Only canonical UUIDs are accepted, so callers cannot escape uploads/.
        try:
            if str(uuid.UUID(job_id)) != job_id:
                raise ValueError
        except (ValueError, AttributeError):
            raise JobNotFound("Job not found") from None
        return self.upload_dir / job_id

    def _remove_upload(self, job_id: str) -> None:
        path = self._path(job_id)
        path.unlink(missing_ok=True)
        path.with_suffix(".pcm").unlink(missing_ok=True)

    def _remove_job_files(self, job_id: str) -> None:
        """Everything a finished job keeps on disk besides its spooled upload: speech clips."""
        self._path(job_id)
        shutil.rmtree(self.store.speech_dir / job_id, ignore_errors=True)

    async def _notify(self) -> None:
        async with self._changed:
            self._changed.notify_all()

    async def start(self) -> None:
        if self._worker is not None:
            return
        self._closing = False
        now = utcnow()
        # A job that was running when the service stopped goes back in the queue: its input (the spooled
        # upload, or the caption path) is still there. A cancel that had not finished stays a cancel.
        with self.store.db:
            self.store.db.execute("UPDATE jobs SET status='cancelled', finished_at=? WHERE status='cancelling'", (now,))
            self.store.db.execute("UPDATE jobs SET status='queued', started_at=NULL, progress=CASE WHEN task IN ('speech','voice') THEN COALESCE(progress,0) ELSE NULL END, restarts=restarts+1 WHERE status='running' AND restarts<?", (MAX_RESTARTS,))
            self.store.db.execute("UPDATE jobs SET status='failed', finished_at=?, error=? WHERE status='running'", (now, RESTART_GAVE_UP))
        queued = self.store.db.execute("SELECT id, task FROM jobs WHERE status='queued'").fetchall()
        live = {row["id"] for row in queued}
        for row in queued:
            if row["task"] not in PATH_TASKS and not self._path(row["id"]).is_file():
                with self.store.db:
                    self.store.db.execute("UPDATE jobs SET status='failed', finished_at=?, error=? WHERE id=?", (now, "The uploaded audio was lost during the restart", row["id"]))
                live.discard(row["id"])
        for path in self.upload_dir.iterdir():
            job_id = path.name[:-4] if path.name.endswith(".pcm") else path.name
            # A .pcm file is scratch from an interrupted run; an upload stays only while its job is waiting.
            if path.is_file() and (path.name.endswith(".pcm") or job_id not in live):
                try:
                    self._path(job_id)
                except JobNotFound:
                    continue
                path.unlink(missing_ok=True)
        if self.store.speech_dir.is_dir():
            known = {row[0] for row in self.store.db.execute("SELECT id FROM jobs WHERE task IN ('speech','voice')")}
            for path in self.store.speech_dir.iterdir():
                if path.name not in known:
                    shutil.rmtree(path, ignore_errors=True)
        await self.cleanup()
        self._worker = asyncio.create_task(self._run())
        self._wake.set()

    def _interrupted(self, job_id: str) -> bool:
        """A shutdown cut this job short: queue it again (True, its upload must stay) unless it was being
        cancelled or has already been cut short too often."""
        now = utcnow()
        with self.store.db:
            self.store.db.execute("UPDATE jobs SET status='cancelled', finished_at=? WHERE id=? AND status='cancelling'", (now, job_id))
            requeued = self.store.db.execute("UPDATE jobs SET status='queued', started_at=NULL, progress=CASE WHEN task IN ('speech','voice') THEN COALESCE(progress,0) ELSE NULL END, restarts=restarts+1 WHERE id=? AND status='running' AND restarts<?", (job_id, MAX_RESTARTS)).rowcount
            self.store.db.execute("UPDATE jobs SET status='failed', finished_at=?, error=? WHERE id=? AND status='running'", (now, RESTART_GAVE_UP, job_id))
        return bool(requeued)

    async def close(self) -> None:
        self._closing = True
        if self._worker is not None:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None
        if self._active_id is not None:
            if self._active is not None and not self._active.done():
                self._active.cancel()
                await asyncio.gather(self._active, return_exceptions=True)
            if not self._interrupted(self._active_id):
                self._remove_upload(self._active_id)
            self._active = None
            self._active_id = None
        await self._notify()

    def queue_status(self) -> dict:
        rows = dict(self.store.db.execute("SELECT status,COUNT(*) FROM jobs WHERE status IN ('queued','running','cancelling') GROUP BY status"))
        return {"waiting": rows.get("queued", 0), "running": rows.get("running", 0) + rows.get("cancelling", 0)}

    def _waiting_uploads(self) -> int:
        """Queued audio uploads; path-based library and import-gate jobs have separate limits."""
        return self.store.db.execute("SELECT COUNT(*) FROM jobs WHERE status='queued' AND task IN ('transcribe','translate','detect')").fetchone()[0]

    async def submit(self, upload, *, source: str, filename: str, task: str, language: str, model: str, encode: bool = True) -> dict:
        async with self._lock:
            if self._closing:
                raise JobConflict("The job queue is shutting down")
            if self._waiting_uploads() + self._reservations >= 8:
                raise QueueFull("The speech queue is full")
            self._reservations += 1
        job_id = str(uuid.uuid4())
        path = self._path(job_id)
        try:
            limit = int(self.settings_provider()["max_upload_mb"]) * 1024 * 1024
            size = 0
            with path.open("xb") as output:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > limit:
                        raise UploadTooLarge("Upload exceeds the configured size limit")
                    output.write(chunk)
            # User supplied filenames are display-only, never file paths.
            filename = re.sub(r"[\x00-\x1f\x7f]", "", str(filename).replace("\\", "/").split("/")[-1])[:255] or "upload"
            with self.store.db:
                self.store.db.execute("INSERT INTO jobs(id,source,filename,task,language,model,encode,status,created_at,progress) VALUES(?,?,?,?,?,?,?,'queued',?,NULL)", (job_id, source, filename, task, language, model, int(encode), utcnow()))
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        finally:
            async with self._lock:
                self._reservations -= 1
        self._wake.set()
        await self._notify()
        return self.store.get_job(job_id)

    async def submit_captions(self, *, source: str, path: str, force: bool, model: str) -> tuple[dict, bool]:
        """Queue a dub-caption job for one video; returns (job, created).

        A video already queued or running is not queued twice; a queued job that has not started
        is upgraded to a forced one when a forced request arrives.
        """
        async with self._lock:
            if self._closing:
                raise JobConflict("The job queue is shutting down")
            existing = self.store.db.execute(
                "SELECT id,status,payload FROM jobs WHERE task='captions' AND status IN ('queued','running','cancelling') AND json_extract(payload,'$.path')=?", (path,)).fetchone()
            if existing:
                if force and existing["status"] == "queued" and not json.loads(existing["payload"]).get("force"):
                    with self.store.db:
                        self.store.db.execute("UPDATE jobs SET payload=? WHERE id=?", (json.dumps({"path": path, "force": True}), existing["id"]))
                return self.store.get_job(existing["id"]), False
            waiting = self.store.db.execute("SELECT COUNT(*) FROM jobs WHERE status='queued' AND task='captions'").fetchone()[0]
            if waiting >= MAX_CAPTION_QUEUE:
                raise QueueFull("The caption queue is full")
            job_id = str(uuid.uuid4())
            with self.store.db:
                self.store.db.execute(
                    "INSERT INTO jobs(id,source,filename,task,language,model,encode,status,created_at,progress,payload) VALUES(?,?,?,?,?,?,1,'queued',?,NULL,?)",
                    (job_id, source, Path(path).name[:255], "captions", "en", model, utcnow(), json.dumps({"path": path, "force": force})))
        self._wake.set()
        await self._notify()
        return self.store.get_job(job_id), True

    async def submit_inspection(self, *, source: str, path: str, detect: str | list[str], note: str | None, model: str) -> tuple[dict, bool]:
        """Queue an inspection of one video; returns (job, created). The same path with the same
        ``detect`` already queued or running is not queued twice."""
        return await self._submit_path_job("inspect", source=source, path=path, model=model, request={"path": path, "detect": detect, **({"note": note} if note else {})}, same="detect")

    async def submit_prune(self, *, source: str, path: str, keep: list[str], dry_run: bool, note: str | None) -> tuple[dict, bool]:
        """Queue an audio pruning of one video; returns (job, created). A path already queued or running
        is not queued twice, whatever its keep list."""
        return await self._submit_path_job("prune", source=source, path=path, model="mkvmerge",
                                           request={"path": path, "keep": keep, "dry_run": dry_run, **({"note": note} if note else {})}, same=None)

    async def submit_tidy(self, *, source: str, path: str, anime: bool | None, after_captions: bool = False) -> tuple[dict, bool]:
        """Queue a subtitle tidy-up of one video; returns (job, created). A path already queued or running is
        not queued twice. ``after_captions``: the dub caption job this one waited for has run; it is queued by the
        running tidy-up of the same path, so only a waiting one counts as a duplicate."""
        return await self._submit_path_job("tidy", source=source, path=path, model="tidy", same=None, limit=MAX_CAPTION_QUEUE,
                                           request={"path": path, "anime": anime, "after_captions": after_captions},
                                           statuses="'queued'" if after_captions else "'queued','running'")

    async def submit_sync(self, *, source: str, path: str, action: str = "auto", subtitle: str | None = None,
                          anime: bool | None = None, force: bool = False) -> tuple[dict, bool]:
        """Queue a subtitle sync check of one video; returns (job, created). ``action``: ``auto`` follows the
        ``subtitle_sync`` setting, ``check`` only measures and records, ``fix`` repairs whatever is out of sync.
        The same path with the same action already queued or running is not queued twice."""
        return await self._submit_path_job("sync", source=source, path=path, model="sync", limit=MAX_CAPTION_QUEUE, same="action",
                                           request={"path": path, "action": action, "subtitle": subtitle, "anime": anime, "force": force})

    async def _submit_path_job(self, task: str, *, source: str, path: str, model: str, request: dict, same: str | None,
                               limit: int = MAX_INSPECT_QUEUE, statuses: str = "'queued','running'") -> tuple[dict, bool]:
        async with self._lock:
            if self._closing:
                raise JobConflict("The job queue is shutting down")
            query = f"SELECT id FROM jobs WHERE task=? AND status IN ({statuses}) AND json_extract(payload,'$.path')=?"
            args: tuple = (task, path)
            if same:
                query += f" AND json_extract(payload,'$.{same}')=json_extract(?,'$.{same}')"
                args += (json.dumps(request),)
            existing = self.store.db.execute(query, args).fetchone()
            if existing:
                return self.store.get_job(existing["id"]), False
            waiting = self.store.db.execute("SELECT COUNT(*) FROM jobs WHERE status='queued' AND task=?", (task,)).fetchone()[0]
            if waiting >= limit:
                raise QueueFull(f"The {task} queue is full")
            job_id = str(uuid.uuid4())
            with self.store.db:
                self.store.db.execute(
                    "INSERT INTO jobs(id,source,filename,task,language,model,encode,status,created_at,progress,payload) VALUES(?,?,?,?,?,?,1,'queued',?,NULL,?)",
                    (job_id, source, Path(path).name[:255], task, "auto", model, utcnow(), json.dumps(request)))
        self._wake.set()
        await self._notify()
        return self.store.get_job(job_id), True

    def other_work_waiting(self) -> bool:
        """Whether anything other than a narration job is ready to run now."""
        return self.store.db.execute(f"SELECT 1 FROM jobs WHERE status='queued' AND NOT {BATCH_SPEECH} AND {ELIGIBLE} LIMIT 1", (time.time(),)).fetchone() is not None

    def other_models_waiting(self) -> bool:
        """Whether a job that needs a model other than the speech models (so it may need their graphics memory) is ready to run."""
        return self.store.db.execute(f"SELECT 1 FROM jobs WHERE status='queued' AND task NOT IN ('speech','voice') AND {ELIGIBLE} LIMIT 1", (time.time(),)).fetchone() is not None

    def _payload(self, job_id: str):
        row = self.store.db.execute("SELECT payload FROM jobs WHERE id=?", (job_id,)).fetchone()
        return (json.loads(row[0] or "{}") if row else None)

    def _store_payload(self, job_id: str, payload: dict) -> None:
        with self.store.db:
            self.store.db.execute("UPDATE jobs SET payload=? WHERE id=?", (json.dumps(payload), job_id))

    def wait_since(self, job_id: str, key: str = "speech", now: float | None = None, *, clear: bool = False) -> float | None:
        """When this job first started waiting for graphics memory for one operation (``key``: "speech" for making a clip,
        "check" for the word check), in seconds since the epoch. It is kept in the job's own record so a pause for other work
        or a restart does not give a fresh allowance, and it is forgotten only when that same operation succeeds (``clear``):
        another operation succeeding says nothing about this one."""
        payload = self._payload(job_id)
        if payload is None:
            return None
        waits = payload.setdefault("memory_wait_since", {})
        if not isinstance(waits, dict):
            waits = payload["memory_wait_since"] = {}
        if clear:
            if key in waits:
                waits.pop(key)
                self._store_payload(job_id, payload)
            return None
        if key not in waits:
            waits[key] = time.time() if now is None else now
            self._store_payload(job_id, payload)
        return waits[key]

    def defer(self, job_id: str, seconds: float) -> None:
        """Keep this job out of the queue for ``seconds``: its model cannot start, so other ready work should run first."""
        payload = self._payload(job_id)
        if payload is not None:
            payload["not_before"] = time.time() + seconds
            self._store_payload(job_id, payload)

    def set_detail(self, job_id: str, text: str | None) -> None:
        """A short plain-language note shown with a running or waiting job (for example, why it is not moving)."""
        with self.store.db:
            self.store.db.execute("UPDATE jobs SET status_detail=? WHERE id=?", (text, job_id))

    async def submit_speech(self, *, source: str, voice: str, model: str, fmt: str, segments: list[dict], interactive: bool, label: str) -> dict:
        """Queue a speech job: clips for the given segments in a stored voice, saved one by one as they finish."""
        request = {"voice": voice, "format": fmt, "interactive": interactive}
        return await self._submit_speech_job("speech", source=source, model=model, filename=label, request=request, segments=segments, interactive=interactive)

    async def submit_voice(self, *, source: str, model: str, voice_id: str, name: str, description: str, anchor_text: str) -> dict:
        """Queue the making of a designed voice: one anchor clip from the description, checked like any other clip."""
        request = {"voice_id": voice_id, "name": name, "description": description, "model": model, "anchor_text": anchor_text, "interactive": True}
        return await self._submit_speech_job("voice", source=source, model=model, filename=f"Voice: {name}"[:255], request=request, segments=[], interactive=True)

    async def _submit_speech_job(self, task: str, *, source: str, model: str, filename: str, request: dict, segments: list[dict], interactive: bool) -> dict:
        async with self._lock:
            if self._closing:
                raise JobConflict("The job queue is shutting down")
            if interactive:
                waiting = self.store.db.execute(f"SELECT COUNT(*) FROM jobs WHERE status='queued' AND task IN ('speech','voice') AND NOT {BATCH_SPEECH}").fetchone()[0]
            else:
                waiting = self.store.db.execute(f"SELECT COUNT(*) FROM jobs WHERE status='queued' AND {BATCH_SPEECH}").fetchone()[0]
            if waiting >= (MAX_INTERACTIVE_SPEECH if interactive else MAX_SPEECH_QUEUE):
                raise QueueFull("The speech queue is full")
            # The voice was looked up before the engine was asked about the model; it may have been deleted since.
            if task == "speech" and self.store.db.execute("SELECT 1 FROM voices WHERE id=?", (request["voice"],)).fetchone() is None:
                raise JobVoiceGone("The voice no longer exists")
            job_id = str(uuid.uuid4())
            with self.store.db:
                self.store.db.execute(
                    "INSERT INTO jobs(id,source,filename,task,language,model,encode,status,created_at,progress,payload) VALUES(?,?,?,?,?,?,1,'queued',?,0,?)",
                    (job_id, source, re.sub(r"[\x00-\x1f\x7f]", " ", filename)[:255], task, "en", model, utcnow(), json.dumps(request)))
                self.store.db.executemany("INSERT INTO speech_segments(job_id,idx,seg_id,text) VALUES(?,?,?,?)",
                                          [(job_id, index, seg["id"], seg["text"]) for index, seg in enumerate(segments)])
        self._wake.set()
        await self._notify()
        return self.store.get_job(job_id)

    async def annotate(self, job_id: str, note: str) -> dict:
        """Attach a caller's note (its decision, for example) to an inspection or pruning job."""
        async with self._lock:
            job = self.store.get_job(job_id, internal=True)
            if job is None:
                raise JobNotFound("Job not found")
            if job["task"] not in ("inspect", "prune"):
                raise JobConflict("Only inspection and pruning jobs take a note")
            with self.store.db:
                self.store.db.execute("UPDATE jobs SET payload=? WHERE id=?", (json.dumps({**(job["request"] or {}), "note": note}), job_id))
        await self._notify()
        return self.store.get_job(job_id)

    async def wait(self, job_id: str) -> dict:
        async with self._changed:
            while True:
                job = self.store.get_job(job_id)
                if job is None:
                    raise JobNotFound("Job not found")
                if job["status"] in ("completed", "failed", "cancelled"):
                    return job
                if self._closing:
                    raise JobConflict("The job queue is shutting down")
                await self._changed.wait()

    async def cancel(self, job_id: str) -> dict:
        async with self._lock:
            job = self.store.get_job(job_id)
            if job is None:
                raise JobNotFound("Job not found")
            if job["status"] == "queued":
                with self.store.db:
                    self.store.db.execute("UPDATE jobs SET status='cancelled',finished_at=? WHERE id=?", (utcnow(), job_id))
                self._remove_upload(job_id)
            elif job["status"] == "running":
                with self.store.db:
                    self.store.db.execute("UPDATE jobs SET status='cancelling' WHERE id=?", (job_id,))
            elif job["status"] != "cancelling":
                raise JobConflict("Only queued or running jobs can be cancelled")
        await self._notify()
        return self.store.get_job(job_id)

    async def delete(self, job_id: str) -> None:
        async with self._lock:
            job = self.store.get_job(job_id)
            if job is None:
                raise JobNotFound("Job not found")
            if job["status"] not in ("completed", "failed", "cancelled"):
                raise JobConflict("Only finished jobs can be deleted")
            with self.store.db:
                self.store.db.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            self._remove_upload(job_id)
            self._remove_job_files(job_id)
        await self._notify()

    async def cleanup(self) -> None:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=int(self.settings_provider()["retention_days"]))).isoformat()
        async with self._lock:
            rows = self.store.db.execute("SELECT id FROM jobs WHERE status IN ('completed','failed','cancelled') AND finished_at < ?", (cutoff,)).fetchall()
            with self.store.db:
                self.store.db.executemany("DELETE FROM jobs WHERE id=?", [(row[0],) for row in rows])
            for row in rows:
                self._remove_upload(row[0])
                self._remove_job_files(row[0])
        if rows:
            await self._notify()

    async def _run(self) -> None:
        while True:
            self._wake.clear()
            async with self._lock:
                # Library work (dub captions, subtitle tidy-ups) runs after Bazarr requests, inspections and prunings,
                # in the order it was queued, so a tidy-up queued behind a caption job sees its result. Subtitle sync
                # checks come last of all.
                # Library-wide sync work (sweep, most-watched) waits behind a check someone asked for or a new import.
                row = self.store.db.execute(f"SELECT id FROM jobs WHERE status='queued' AND {ELIGIBLE} ORDER BY (CASE WHEN {BATCH_SPEECH} THEN 4 WHEN task='sync' AND source IN ('sweep','most-watched') THEN 3 WHEN task='sync' THEN 2 WHEN task IN ('captions','tidy') THEN 1 ELSE 0 END), created_at, rowid LIMIT 1", (time.time(),)).fetchone()
                if row:
                    job_id = row[0]
                    with self.store.db:
                        self.store.db.execute("UPDATE jobs SET status='running',started_at=?,progress=COALESCE(progress,0),status_detail=NULL WHERE id=?", (utcnow(), job_id))
                    job = self.store.get_job(job_id, internal=True)
                    self._active_id = job_id
                    self._active = asyncio.create_task(self.processor(job, self._path(job_id), self._progress(job_id)))
            if not row:
                later = self.store.db.execute("SELECT MIN(json_extract(payload,'$.not_before')) FROM jobs WHERE status='queued'").fetchone()[0]
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=3600 if later is None else max(0.2, min(3600, later - time.time())))
                except TimeoutError:
                    await self.cleanup()
                continue
            await self._notify()
            keep_upload = False
            try:
                result = await self._active
                async with self._lock:
                    current = self.store.get_job(job_id)
                    if current and current["status"] == "cancelling":
                        status, error = "cancelled", None
                    else:
                        status, error = "completed", None
                    with self.store.db:
                        self.store.db.execute("UPDATE jobs SET status=?,finished_at=?,progress=?,duration_seconds=COALESCE(?,duration_seconds),error=?,result_text=?,result_json=? WHERE id=?", (status, utcnow(), 1.0 if status == "completed" else current["progress"], result.get("duration_seconds"), error, result.get("result_text") if status == "completed" else None, json.dumps(result["result_json"]) if status == "completed" and result.get("result_json") is not None else None, job_id))
            except JobYield as paused:
                keep_upload = True
                with self.store.db:
                    self.store.db.execute("UPDATE jobs SET status='cancelled', finished_at=? WHERE id=? AND status='cancelling'", (utcnow(), job_id))
                    self.store.db.execute("UPDATE jobs SET status='queued', started_at=NULL, status_detail=? WHERE id=? AND status='running'", (str(paused) or None, job_id))
            except asyncio.CancelledError:
                if self._closing:
                    keep_upload = self._interrupted(job_id)
                    raise
                with self.store.db:
                    self.store.db.execute("UPDATE jobs SET status='cancelled',finished_at=? WHERE id=?", (utcnow(), job_id))
            except Exception as exc:
                # Avoid storing URLs or filesystem paths that can contain private data.
                message = re.sub(r"https?://\S+", "[engine]", str(exc))
                message = re.sub(r"(?:/[\w.~-]+){2,}", "[path]", message)
                message = re.sub(r"[\x00-\x1f\x7f]", " ", message)[:500] or "Processing failed"
                with self.store.db:
                    failed = self.store.db.execute("UPDATE jobs SET status=CASE WHEN status='cancelling' THEN 'cancelled' ELSE 'failed' END,finished_at=?,error=CASE WHEN status='cancelling' THEN NULL ELSE ? END WHERE id=? RETURNING status", (utcnow(), message, job_id)).fetchone()
                if self.on_failure and failed and failed[0] == "failed":
                    try:
                        await self.on_failure(self.store.get_job(job_id, internal=True), message)
                    except Exception:  # an alert must never take the queue down
                        pass
            finally:
                if not keep_upload:
                    self._remove_upload(job_id)
                self._active = None
                self._active_id = None
                await self._notify()
            await self.cleanup()

    def _progress(self, job_id: str):
        async def update(progress: float | None, duration_seconds: float | None = None) -> None:
            job = self.store.get_job(job_id)
            if job and job["status"] == "cancelling":
                raise asyncio.CancelledError
            if progress is None:
                return  # only a check that the job was not cancelled, e.g. while it waits for the engine
            with self.store.db:
                self.store.db.execute("UPDATE jobs SET progress=?,duration_seconds=COALESCE(?,duration_seconds) WHERE id=? AND status='running'", (max(0.0, min(1.0, float(progress))), duration_seconds, job_id))
            await self._notify()
        return update
