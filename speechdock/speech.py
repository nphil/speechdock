"""Speech jobs: turn text into checked, loudness-matched audio clips, one segment at a time.

A job is a list of segments. Each segment is made, decoded, judged (silent, distorted, wrong length), trimmed,
and listened to by the speech-to-text model; the words it heard are compared with the text. A clip that does not
match is made again with another seed, up to the "tries" setting, and the best attempt is kept (marked flagged
when it still does not match). Finished clips are saved at once, so a restart, a cancel or a pause loses at most
the segment in progress; a paused segment keeps its best attempt and the number of tries so far.

A narration job gives the queue back between tries and segments whenever any other kind of work is waiting
(``JobYield``), so no other job waits longer than about one clip. It also lets go of the speech model's graphics
memory when it pauses, so the speech-to-text models that other jobs need can load.
"""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

import numpy as np

from . import speech_audio, speech_text
from .engine import Engine, ResponseRejected, make_wait
from .jobs import JobYield
from .speech_engine import CFG_SCALE, TtsClient, is_memory_wait
from .tts_catalog import TTS_CATALOG
from .voices import DESIGN_SEED

log = logging.getLogger("speechdock.speech")

PAUSED = "Paused so other jobs can run; it continues afterwards"
WAIT_MEMORY = "Waiting for graphics memory (the speech model could not start)"
GIB = 1024.0


def memory_note(label: str, needed_mib: int | None = None) -> str:
    """What a job that waits for graphics memory shows: which model could not start and, when known, what it needs.
    No free-memory figure is shown: nothing SpeechDock can ask reports one reliably."""
    if needed_mib:
        return f"Waiting for graphics memory: {label} needs about {needed_mib / GIB:.1f} GiB free to start, and the graphics card is busy"
    return f"Waiting for graphics memory: {label} could not start because the graphics card is busy"


WAIT_ENGINE = "Waiting for the speech engine"
DEFERRED = "The speech model could not start, so other jobs go first; it tries again shortly"
DEFER_SECONDS = 120.0
SEED_RANGE = 2**31


class SpeechFailure(ValueError):
    """A job that cannot succeed; the message is shown to the user as is."""


def catalog_entry(model_id: str) -> dict | None:
    return next((entry for entry in TTS_CATALOG.values() if entry["model_id"] == model_id), None)


class Releaser:
    """Lets go of SpeechDock's own speech models so another model can use their graphics memory.

    Only models SpeechDock registered itself (and did not ask to keep loaded) are ever unloaded, and only when
    one may be loaded: ``used`` marks it, ``release`` clears it, and it starts marked because the service may
    have been restarted while the model was loaded.
    """

    def __init__(self):
        self.maybe_loaded = True
        self._lock = asyncio.Lock()

    def used(self) -> None:
        self.maybe_loaded = True

    async def release(self, app) -> bool:
        async with self._lock:
            if not self.maybe_loaded:
                return False
            released = False
            settings = app.state.store.get_settings()  # one engine address for both the check and the unload
            for model_id in app.state.models.tts_releasable():
                if not await app.state.models.tts_unload_allowed(model_id, settings):
                    continue  # the engine's entry is not the one SpeechDock registered: it is not ours to stop
                entry = catalog_entry(model_id)
                client = TtsClient(settings, model_id, sample_rate=entry["sample_rate"])
                released = await client.unload() or released
            if released:
                self.maybe_loaded = False
            return released


async def release_for_waiting_job(app, reason: str) -> None:
    """A speech-to-text job could not start its model for lack of graphics memory: free the speech model."""
    if is_memory_wait(reason):
        await app.state.tts_release.release(app)


class SpeechRun:
    def __init__(self, app, job: dict, progress):
        self.app, self.job, self.progress = app, job, progress
        self.store = app.state.store
        self.jobs = app.state.jobs
        self.release: Releaser = app.state.tts_release
        self.settings = self.store.get_settings()
        self.request = job["request"] or {}
        # Whether this job gives way to other work was decided when it was queued (``speech_routes``), never by the client.
        self.batch = job["task"] == "speech" and not self.request.get("interactive")
        self.phase = "make"
        self.detail: str | None = None

    # ----- plumbing -----
    def set_detail(self, text: str | None) -> None:
        if text != self.detail:
            self.detail = text
            self.jobs.set_detail(self.job["id"], text)

    async def on_wait(self, reason: str, waited: float) -> None:
        await self.progress(None)  # a cancelled job stops waiting
        if not is_memory_wait(reason):
            self.set_detail(WAIT_ENGINE)
            return
        # The allowance for waiting on graphics memory is kept with the job, separately for making a clip and for the word
        # check, so pausing for other work (or a restart) does not start it again from zero and one operation working
        # does not renew the other's allowance.
        key = "check" if self.phase == "check" else "speech"
        since = self.jobs.wait_since(self.job["id"], key)
        limit = float(self.settings.get("speech_wait_seconds", 21600))
        if time.time() - since > limit:
            self.jobs.wait_since(self.job["id"], key, clear=True)
            raise SpeechFailure(f"The graphics card stayed too full for {limit / 3600:g} hours, so the job gave up. Free some graphics memory and make it again.")
        self.set_detail(self.memory_detail(key))
        if key == "check":
            await self.release.release(self.app)  # make room for the speech-to-text model by letting go of ours
        if self.jobs.other_work_waiting():
            if self.batch:
                if self.jobs.other_models_waiting():
                    await self.release.release(self.app)
                raise JobYield(PAUSED)  # do not hold the queue for hours while something else could run
            # A short job keeps its priority while its model can run; when it cannot start, other ready work goes first
            # and it asks again after a pause (queueing it again at once would pick it again at once).
            if self.jobs.other_models_waiting():
                await self.release.release(self.app)
            self.jobs.defer(self.job["id"], DEFER_SECONDS)
            raise JobYield(DEFERRED)

    def memory_detail(self, key: str) -> str:
        if key == "check":
            return memory_note(f"the word-check model ({self.settings['transcription_model']})")
        entry = getattr(self, "entry", None)
        if entry is None:
            return WAIT_MEMORY
        return memory_note("the speech model", entry["free_mib"])

    async def cancellable(self, work):
        """Await ``work`` but notice a cancel within a second."""
        task = asyncio.ensure_future(work)
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=1.0)
                if done:
                    return task.result()
                await self.progress(None)
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise

    async def prepare(self) -> None:
        from .app import ready_model  # the same wait for a restarting engine that every job uses
        model = self.job["model"]
        item = await ready_model(self.app, model, "speech", make_wait(self.settings, self.on_wait))
        if item.get("kind") != "tts":
            raise SpeechFailure("This model does not make speech")
        entry = catalog_entry(model)
        if entry is None:
            raise SpeechFailure("This speech model is not known to SpeechDock")
        self.entry = entry
        self.tts = TtsClient(self.settings, model, sample_rate=entry["sample_rate"], on_wait=self.on_wait)
        stt_model = self.settings["transcription_model"]
        self.phase = "check"
        try:
            stt = await ready_model(self.app, stt_model, "transcribe", make_wait(self.settings, self.on_wait))
        except ValueError:
            raise SpeechFailure(f"The word check needs the captions model '{stt_model}', which is not registered. Register it in Models or choose another in Settings.") from None
        finally:
            self.phase = "make"
        self.stt_model = stt_model
        # The word check runs once per try. When its model is one SpeechDock registered without "keep loaded", llama-swap
        # unloads the speech model for every check and the next clip waits for a fresh load. Say so in the result.
        self.notes = []
        if stt.get("keep_loaded") is False:
            self.notes.append(f"The word-check model ({stt_model}) is not kept loaded, so every word check unloaded the speech model and each following clip waited for it to load again. Register it with keep_loaded, or put it in a persistent llama-swap group, to make narration much faster.")
        # Listening to a clip may have to wait for graphics memory as long as making one does.
        self.stt = Engine({**self.settings, "engine_wait_seconds": float(self.settings.get("speech_wait_seconds", 21600))},
                          runtime=stt["runtime"], architecture=stt["architecture"], on_wait=self.on_wait)
        self.max_tries = int(self.settings["speech_max_tries"])
        self.threshold = float(self.settings["speech_wer_threshold"])

    # ----- one clip -----
    async def _synthesize(self, text: str, instruction: str, seed: int, anchor: tuple[bytes, str] | None) -> np.ndarray:
        self.phase = "make"
        self.release.used()
        pcm = await self.cancellable(self.tts.synthesize(
            text=text, instruction=instruction, seed=seed, cfg_scale=CFG_SCALE,
            anchor_wav=anchor[0] if anchor else None, anchor_text=anchor[1] if anchor else None))
        self.jobs.wait_since(self.job["id"], "speech", clear=True)
        self.set_detail(None)
        return speech_audio.decode_pcm(pcm)

    async def _heard(self, samples: np.ndarray) -> str:
        wav = await speech_audio.for_transcription(samples)
        self.phase = "check"
        try:
            words, _ = await self.cancellable(self.stt.transcribe_words(wav, self.stt_model, "en"))
        except ResponseRejected:
            return ""  # the engine's reply could not be read; counts as "heard nothing" and the clip is tried again
        finally:
            self.phase = "make"
        self.jobs.wait_since(self.job["id"], "check", clear=True)
        self.set_detail(None)
        return " ".join(word.text.strip() for word in words if word.text.strip())

    async def attempt(self, text: str, instruction: str, seed: int, anchor: tuple[bytes, str] | None, pending: Path) -> tuple[np.ndarray | None, float, str, str | None]:
        """(samples or None, word error, heard text, why it was refused).

        A clip that was made and judged is saved at ``pending`` until it has been checked, so when the check has to wait and
        the job steps aside, the clip is not made again afterwards."""
        pending = pending.with_name(f"{pending.name}.{seed}")
        if pending.is_file():
            samples = speech_audio.decode_pcm(pending.read_bytes())
        else:
            samples = await self._synthesize(text, instruction, seed, anchor)
            reason = speech_audio.judge(samples, text)
            if reason:
                return None, 1.0, "", reason
            samples = speech_audio.tidy(samples)
            pending.parent.mkdir(parents=True, exist_ok=True)
            part = pending.with_name(pending.name + ".part")
            part.write_bytes(speech_audio.encode_pcm(samples))
            part.replace(pending)
        heard = await self._heard(samples)
        pending.unlink(missing_ok=True)
        return samples, speech_text.word_error_rate(text, heard), heard, None

    # ----- segment bookkeeping -----
    def _segment_rows(self) -> list:
        return self.store.db.execute("SELECT * FROM speech_segments WHERE job_id=? ORDER BY idx", (self.job["id"],)).fetchall()

    def _folder(self) -> Path:
        return self.store.speech_dir / self.job["id"]

    def _moving(self) -> None:
        with self.store.db:
            self.store.db.execute("UPDATE jobs SET restarts=0 WHERE id=?", (self.job["id"],))  # moving forward: a restart does not count against it

    async def _pause_if_others_wait(self) -> None:
        if self.batch and self.jobs.other_work_waiting():
            if self.jobs.other_models_waiting():
                await self.release.release(self.app)  # the speech-to-text models of the waiting jobs may need the memory
            raise JobYield(PAUSED)

    async def run_segment(self, row, instruction: str, anchor: tuple[bytes, str], fmt: str, base_seed: int) -> None:
        seg_id, text, job_id = row["seg_id"], row["text"], self.job["id"]
        folder = self._folder()
        folder.mkdir(parents=True, exist_ok=True)
        best_file = folder / f"{seg_id}.best.pcm"
        attempts, wer, heard = row["attempts"], row["wer"], row["transcript"]
        best = None
        if attempts and best_file.is_file():
            best = speech_audio.decode_pcm(best_file.read_bytes())
        elif attempts and wer is not None:
            attempts, wer, heard = 0, None, None  # the saved attempt is gone: start the segment over
        last_reason = None
        while attempts < self.max_tries:
            if attempts:
                await self._pause_if_others_wait()
            seed = (base_seed + attempts) % SEED_RANGE
            samples, error, said, reason = await self.attempt(text, instruction, seed, anchor, folder / f"{seg_id}.pending")
            attempts += 1
            if samples is None:
                last_reason = reason
            elif best is None or error < (wer if wer is not None else 2.0):
                best, wer, heard = samples, error, said
                tmp = best_file.with_name(best_file.name + ".part")
                tmp.write_bytes(speech_audio.encode_pcm(samples))
                tmp.replace(best_file)
            with self.store.db:
                self.store.db.execute("UPDATE speech_segments SET attempts=?, wer=?, transcript=? WHERE job_id=? AND idx=?",
                                      (attempts, wer, heard, job_id, row["idx"]))
            if best is not None and wer is not None and wer <= self.threshold:
                break
        if best is None:
            raise SpeechFailure(f"Segment '{seg_id}' could not be made: {last_reason or 'no usable clip'} on every one of {attempts} tries")
        target = folder / (seg_id + speech_audio.FORMATS[fmt])
        length = await self.cancellable(speech_audio.finish(best, fmt, target))
        flagged = wer is None or wer > self.threshold
        with self.store.db:
            self.store.db.execute("UPDATE speech_segments SET status='done', attempts=?, wer=?, transcript=?, flagged=?, duration_s=? WHERE job_id=? AND idx=?",
                                  (attempts, wer, heard, int(flagged), length, job_id, row["idx"]))
        best_file.unlink(missing_ok=True)

    async def run(self) -> dict:
        await self.prepare()
        voices = self.app.state.voices
        voice = voices.get(self.request["voice"])
        if voice is None:
            raise SpeechFailure("The voice for this job no longer exists")
        anchor = (voices.anchor_path(voice["id"]).read_bytes(), voice["anchor_text"])
        fmt = self.request.get("format", "m4a")
        rows = self._segment_rows()
        total = len(rows)
        await self.progress(sum(r["status"] == "done" for r in rows) / max(1, total))
        for row in rows:
            if row["status"] == "done":
                continue
            await self._pause_if_others_wait()
            await self.run_segment(row, voice["description"], anchor, fmt, int(voice.get("seed", DESIGN_SEED)))
            done = sum(1 for r in self._segment_rows() if r["status"] == "done")
            self._moving()
            await self.progress(done / max(1, total), None)
        if self.jobs.other_models_waiting():
            await self.release.release(self.app)  # leave the card to whoever is waiting
        rows = self._segment_rows()
        return {"duration_seconds": round(sum(r["duration_s"] or 0 for r in rows), 3),
                "result_json": {"voice": voice["id"], "model": self.job["model"], "format": fmt, "sample_rate": self.entry["sample_rate"],
                                **({"notes": self.notes} if self.notes else {}),
                                "segments": [{"id": r["seg_id"], "duration_s": r["duration_s"], "attempts": r["attempts"], "wer": r["wer"],
                                              "transcript": r["transcript"], "flagged": bool(r["flagged"])} for r in rows]}}

    async def run_voice(self) -> dict:
        """Design a voice: make the anchor clip from the description alone, checked like any clip."""
        await self.prepare()
        request = self.request
        best, wer, heard, last_reason, best_seed = None, 2.0, "", None, DESIGN_SEED
        for attempt in range(self.max_tries):
            seed = DESIGN_SEED + attempt
            samples, error, said, reason = await self.attempt(request["anchor_text"], request["description"], seed, None,
                                                              self._folder() / "design.pending")
            if samples is None:
                last_reason = reason
            elif error < wer:
                best, wer, heard, best_seed = samples, error, said, seed
            if best is not None and wer <= self.threshold:
                break
            await self.progress((attempt + 1) / (self.max_tries + 1))
        if best is None or wer > self.threshold:
            why = last_reason if best is None else f"the closest try was heard as: {heard!r}"
            detail = why or "no usable clip"
            raise SpeechFailure(f"No attempt matched the sentence it was asked to say after {self.max_tries} tries ({detail}). Try a shorter or plainer description.")
        length = round(speech_audio.seconds(best), 3)
        voices = self.app.state.voices
        voice_id = request["voice_id"]
        if voices.exists(voice_id):
            raise SpeechFailure("A voice with this id was made while this one was being designed")
        stored = voices.add(voice_id=voice_id, name=request["name"], model=self.job["model"], description=request["description"],
                            anchor_text=request["anchor_text"], seed=best_seed, source="designed",
                            anchor_wav=speech_audio.wav_bytes(best), anchor_seconds=length)
        return {"duration_seconds": length, "result_json": {"voice": stored["id"], "name": stored["name"], "model": self.job["model"], "wer": wer}}


async def run_speech_job(app, job: dict, progress) -> dict:
    return await SpeechRun(app, job, progress).run()


async def run_voice_job(app, job: dict, progress) -> dict:
    return await SpeechRun(app, job, progress).run_voice()


__all__ = ["run_speech_job", "run_voice_job", "release_for_waiting_job", "Releaser", "SpeechFailure", "PAUSED"]
