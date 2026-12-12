"""The speech API: voices, speech jobs and their audio.

``GET/POST /api/voices``, ``DELETE /api/voices/{id}``, ``POST /api/voices/{id}/audition``, ``POST /api/speech``
and ``GET /api/jobs/{id}/audio/{segment_id}``. Jobs themselves (status, cancel, delete) are the ordinary job
routes. A narration job is queued with ``POST /api/speech``. How urgent a job is, is decided here and nowhere
else: a request with a single short segment (the "say this" box, an audition) is interactive and is not made to wait
behind long narration; anything bigger is narration and steps aside for other work. A client cannot ask for either.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from . import speech_audio, speech_text
from .tts_catalog import TTS_CATALOG
from .jobs import JobVoiceGone
from .voices import ANCHOR_TEXT, DESIGN_SEED, MAX_ANCHOR_SECONDS, MIN_ANCHOR_SECONDS, VoiceError, valid_id

SEGMENT_ID = re.compile(r"[a-z0-9-]{1,64}")
MAX_SEGMENTS = 400
MAX_SEGMENT_CHARS = 1200
MAX_ANCHOR_UPLOAD = 20 * 1024 * 1024
MAX_FORM_BYTES = MAX_ANCHOR_UPLOAD + 256 * 1024  # the recording plus the other fields and the form's own framing
MAX_JSON_BYTES = 2 * 1024 * 1024  # 400 segments of 1200 characters, even if every character is escaped
INTERACTIVE_CHARS = 400  # a single segment up to this long is a "say this" request; longer text is narration
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean(value: str) -> str:
    return CONTROL.sub(" ", value).strip()


class Segment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    text: str = Field(min_length=1, max_length=MAX_SEGMENT_CHARS * 2)

    @field_validator("id")
    @classmethod
    def valid_id(cls, value: str) -> str:
        if not SEGMENT_ID.fullmatch(value):
            raise ValueError("A segment id uses lowercase letters, digits and dashes, up to 64 characters")
        return value

    @field_validator("text")
    @classmethod
    def valid_text(cls, value: str) -> str:
        value = _clean(value)
        if not value:
            raise ValueError("A segment needs some text")
        if len(value) > MAX_SEGMENT_CHARS:
            raise ValueError(f"A segment can have at most {MAX_SEGMENT_CHARS} characters")
        problem = speech_text.unsupported(value)
        if problem:
            raise ValueError(problem)
        return value


class SpeechBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    voice: str | None = Field(default=None, max_length=40)
    format: Literal["m4a", "wav"] | None = None
    source: str = Field(default="api", min_length=1, max_length=40)
    segments: list[Segment] = Field(min_length=1, max_length=MAX_SEGMENTS)


class DesignBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=60)
    description: str = Field(min_length=10, max_length=600)
    id: str | None = Field(default=None, max_length=40)
    model: str | None = Field(default=None, max_length=100)

    @field_validator("name", "description")
    @classmethod
    def clean(cls, value: str) -> str:
        value = _clean(re.sub(r"\s+", " ", value))
        if not value:
            raise ValueError("This cannot be empty")
        return value


class AuditionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=400)

    @field_validator("text")
    @classmethod
    def clean(cls, value: str) -> str:
        value = _clean(value)
        if not value:
            raise ValueError("Type a sentence to hear")
        problem = speech_text.unsupported(value)
        if problem:
            raise ValueError(problem)
        return value


async def bounded_body(request: Request, limit: int) -> bytes:
    """The request body, refusing it (413) as soon as it is seen to exceed ``limit`` bytes: by its announced length
    before reading, and by what has really arrived while reading, so a chunked upload cannot slip past."""
    announced = request.headers.get("content-length")
    if announced is not None:
        try:
            if int(announced) > limit:
                raise HTTPException(413, f"The request is too large (up to {limit // (1024 * 1024)} MB)")
        except ValueError:
            raise HTTPException(400, "The request length is not valid") from None
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise HTTPException(413, f"The request is too large (up to {limit // (1024 * 1024)} MB)")
    return bytes(body)


async def bounded_form(request: Request, limit: int):
    """The multipart form of a request whose body was read within ``limit`` bytes (see ``bounded_body``), with a
    small, fixed number of fields and files. The caller closes it."""
    body = await bounded_body(request, limit)
    sent = False

    async def replay():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}
    return await Request(request.scope, replay).form(max_files=1, max_fields=12)


def attach_speech_routes(app: FastAPI, model_for) -> None:
    async def tts_models(request: Request) -> dict[str, dict]:
        """Speech models this engine can use right now, by model id."""
        items = await request.app.state.models.list_models()
        return {item["model_id"]: item for item in items if item.get("kind") == "tts"}

    async def registered_model(request: Request, model: str) -> dict:
        try:
            item = await model_for(request.app, model, "speech")
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        if item.get("kind") != "tts":
            raise HTTPException(422, "This model does not make speech")
        return item

    def default_model() -> str:
        return next(iter(TTS_CATALOG.values()))["model_id"]

    @app.get("/api/voices")
    async def list_voices(request: Request):
        models = await tts_models(request)
        ready = {model_id for model_id, item in models.items() if item["registered"]}
        return request.app.state.voices.list(ready)

    @app.post("/api/voices")
    async def create_voice(request: Request):
        kind = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if kind == "application/json":
            return await design_voice(request)
        if kind == "multipart/form-data":
            return await import_voice(request)
        raise HTTPException(415, "Send JSON to design a voice from a description, or a form to import a recorded one")

    async def body_of(request: Request, model: type[BaseModel], limit: int):
        try:
            return model.model_validate_json(await bounded_body(request, limit))
        except ValidationError as exc:
            raise HTTPException(422, "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())) from None

    async def design_voice(request: Request):
        body = await body_of(request, DesignBody, 64 * 1024)
        voices = request.app.state.voices
        model = body.model or default_model()
        await registered_model(request, model)
        try:
            voice_id = valid_id(body.id) if body.id else voices.free_id(body.name)
        except VoiceError as exc:
            raise HTTPException(exc.status_code, str(exc)) from None
        if voices.exists(voice_id):
            raise HTTPException(409, "A voice with this id already exists")
        job = await request.app.state.jobs.submit_voice(source="ui", model=model, voice_id=voice_id, name=body.name,
                                                        description=body.description, anchor_text=ANCHOR_TEXT)
        return JSONResponse(job, status_code=202)

    async def import_voice(request: Request):
        try:
            form = await bounded_form(request, MAX_FORM_BYTES)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(422, "The upload could not be read as a form") from None
        try:
            return await import_voice_form(request, form)
        finally:
            await form.close()

    async def import_voice_form(request: Request, form):
        voices = request.app.state.voices
        name = _clean(str(form.get("name") or ""))
        anchor_text = _clean(str(form.get("anchor_text") or ""))
        description = _clean(re.sub(r"\s+", " ", str(form.get("description") or "")))
        upload = form.get("anchor")
        if not name or len(name) > 60:
            raise HTTPException(422, "Give the voice a name of up to 60 characters")
        if not anchor_text or len(anchor_text) > MAX_SEGMENT_CHARS:
            raise HTTPException(422, "Type the words that are spoken in the sample")
        if len(description) > 600:
            raise HTTPException(422, "The description can have at most 600 characters")
        if str(form.get("rights", "")).lower() not in ("true", "1", "yes", "on"):
            raise HTTPException(422, "Confirm that you have the right to use this recording and that it is not a copy of a real person's voice made without their consent")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(422, "Attach the sample recording")
        try:
            seed = int(str(form.get("seed") or DESIGN_SEED))
        except ValueError:
            raise HTTPException(422, "The seed must be a whole number") from None
        if not 0 <= seed <= 2**31 - 1:
            raise HTTPException(422, "The seed must be a whole number from 0 to 2147483647")
        model = str(form.get("model") or default_model())
        if model not in {entry["model_id"] for entry in TTS_CATALOG.values()}:
            raise HTTPException(422, "Unknown speech model")
        try:
            voice_id = valid_id(str(form["id"])) if form.get("id") else voices.free_id(name)
        except VoiceError as exc:
            raise HTTPException(exc.status_code, str(exc)) from None
        if voices.exists(voice_id):
            raise HTTPException(409, "A voice with this id already exists")
        data = await upload.read(MAX_ANCHOR_UPLOAD + 1)
        if len(data) > MAX_ANCHOR_UPLOAD:
            raise HTTPException(413, "The sample is too large (up to 20 MB)")
        try:
            samples = await speech_audio.decode_sample(data, MAX_ANCHOR_SECONDS)
        except speech_audio.AudioError as exc:
            raise HTTPException(422, f"That file could not be used as audio: {exc}") from None
        problem = speech_text.unsupported(anchor_text)
        if problem:
            raise HTTPException(422, problem)
        length = speech_audio.seconds(samples)
        if length < MIN_ANCHOR_SECONDS:
            raise HTTPException(422, f"The sample is too short; use between {MIN_ANCHOR_SECONDS:g} and {MAX_ANCHOR_SECONDS:g} seconds")
        problem = speech_audio.judge(samples, anchor_text)
        if problem:
            raise HTTPException(422, f"This sample cannot be used: {problem}. Check the recording and the words you typed.")
        try:
            stored = voices.add(voice_id=voice_id, name=name, model=model, description=description, anchor_text=anchor_text, seed=seed,
                                source="imported", anchor_wav=speech_audio.wav_bytes(samples), anchor_seconds=round(length, 3))
        except VoiceError as exc:
            raise HTTPException(exc.status_code, str(exc)) from None
        return JSONResponse(stored, status_code=201)

    @app.get("/api/voices/{voice_id}/anchor")
    async def voice_anchor(request: Request, voice_id: str):
        if request.app.state.voices.get(voice_id) is None:
            raise HTTPException(404, "Voice not found")
        return FileResponse(request.app.state.voices.anchor_path(voice_id), media_type="audio/wav", filename=f"{voice_id}-sample.wav")

    @app.delete("/api/voices/{voice_id}")
    async def delete_voice(request: Request, voice_id: str):
        voices, store = request.app.state.voices, request.app.state.store
        if voices.get(voice_id) is None:
            raise HTTPException(404, "Voice not found")
        busy = store.db.execute("SELECT 1 FROM jobs WHERE status IN ('queued','running','cancelling') AND task='speech' AND json_extract(payload,'$.voice')=?", (voice_id,)).fetchone()
        if busy:
            raise HTTPException(409, "This voice is being used by a speech job that has not finished")
        voices.delete(voice_id)
        if store.get_settings()["speech_default_voice"] == voice_id:
            store.update_settings({"speech_default_voice": ""})
        return {"deleted": True}

    async def queue_speech(request: Request, *, voice_id: str, fmt: str, source: str, segments: list[dict], label: str) -> dict:
        voice = request.app.state.voices.get(voice_id)
        if voice is None:
            raise HTTPException(404, "Voice not found")
        await registered_model(request, voice["model"])
        # Decided here, from what was asked for: one short segment is interactive, everything else is narration.
        interactive = len(segments) == 1 and len(segments[0]["text"]) <= INTERACTIVE_CHARS
        try:
            return await request.app.state.jobs.submit_speech(source=source, voice=voice["id"], model=voice["model"], fmt=fmt,
                                                              segments=segments, interactive=interactive, label=label)
        except JobVoiceGone:
            raise HTTPException(404, "Voice not found") from None

    @app.post("/api/speech", status_code=202)
    async def create_speech(request: Request):
        body = await body_of(request, SpeechBody, MAX_JSON_BYTES)
        settings = request.app.state.store.get_settings()
        voice = body.voice or settings["speech_default_voice"]
        if not voice:
            raise HTTPException(422, "Choose a voice")
        ids = [segment.id for segment in body.segments]
        if len(set(ids)) != len(ids):
            raise HTTPException(422, "Segment ids must be unique within a job")
        first = body.segments[0].text
        snippet = first if len(first) <= 60 else first[:57].rstrip() + "..."
        label = snippet if len(body.segments) == 1 else f"{len(body.segments)} segments: {snippet}"
        return await queue_speech(request, voice_id=voice, fmt=body.format or settings["speech_default_format"], source=body.source,
                                  segments=[{"id": s.id, "text": s.text} for s in body.segments], label=label)

    @app.post("/api/voices/{voice_id}/audition", status_code=202)
    async def audition(request: Request, voice_id: str):
        body = await body_of(request, AuditionBody, 64 * 1024)
        snippet = body.text if len(body.text) <= 60 else body.text[:57].rstrip() + "..."
        return await queue_speech(request, voice_id=voice_id, fmt="m4a", source="ui", segments=[{"id": "sample", "text": body.text}],
                                  label=f"Audition: {snippet}")

    @app.get("/api/jobs/{job_id}/audio/{segment_id}")
    async def segment_audio(request: Request, job_id: str, segment_id: str):
        try:
            if str(uuid.UUID(job_id)) != job_id:
                raise ValueError
        except ValueError:
            raise HTTPException(404, "Job not found") from None
        if not SEGMENT_ID.fullmatch(segment_id):
            raise HTTPException(404, "Segment not found")
        store = request.app.state.store
        job = store.get_job(job_id, internal=True)
        if job is None or job["task"] != "speech":
            raise HTTPException(404, "Job not found")
        row = store.db.execute("SELECT status FROM speech_segments WHERE job_id=? AND seg_id=?", (job_id, segment_id)).fetchone()
        if row is None:
            raise HTTPException(404, "Segment not found")
        if row["status"] != "done":
            raise HTTPException(409, "This segment is not finished yet")
        fmt = (job["request"] or {}).get("format", "m4a")
        path = store.speech_dir / job_id / (segment_id + speech_audio.FORMATS[fmt])
        if not path.is_file():
            raise HTTPException(404, "The audio file is gone")
        return FileResponse(path, media_type=speech_audio.MEDIA_TYPES[fmt], filename=f"{segment_id}{speech_audio.FORMATS[fmt]}")
