"""Speech jobs and voices against a fake llama-swap: the real app, queue, checks, encoder and HTTP client.

The fake engine answers the speech route with a synthetic tone for the text it is sent and records every call. The
word check (the captions model) is replaced by a function that "hears" what the fake engine made, with
the mistakes a test asks for.
"""

import asyncio
import json
import re
import threading
import time
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import numpy as np
import pytest

from speechdock import app as appmod
from speechdock import speech_audio as audio
from speechdock.engine import Engine, Word
from speechdock.jobs import JobManager
from speechdock.speech import release_for_waiting_job
from speechdock.voices import ANCHOR_TEXT

MODEL = "speechdock-breeze-tts-2"
SR = audio.SAMPLE_RATE
DESCRIPTION = "A calm, steady narrator with a low, friendly voice and clear diction."


def tone(seconds, level=0.3):
    t = np.arange(int(SR * seconds)) / SR
    return (level * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def silence(seconds):
    return np.zeros(int(SR * seconds), np.float32)


def speech_for(text):
    """Raw PCM like the real model's: a short lead-in, speech about as long as the text, a tail."""
    return audio.encode_pcm(np.concatenate([silence(0.3), tone(max(1.0, len(text) / 14)), silence(0.4)]))


class FakeEngine:
    def __init__(self):
        self.calls, self.unloads, self.lock = [], [], threading.Lock()
        self.script = None      # call -> None for a normal clip, or (status, body) to answer with
        self.pcm = speech_for   # text -> raw PCM
        self.delay = 0.0
        self.heard = lambda text, seed: text
        self.last = ("", 0)

    def reset(self):
        self.__init__()


@pytest.fixture
def fake():
    engine = FakeEngine()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path.startswith("/api/models/unload/"):
                engine.unloads.append(self.path.rsplit("/", 1)[1])
                return self._send(200, b"{}")
            if self.path == f"/upstream/{MODEL}/v1/audio/speech":
                message = BytesParser(policy=email_policy).parsebytes(f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode() + body)
                fields = {part.get_param("name", header="content-disposition"): part.get_payload(decode=True) for part in message.iter_parts()}
                call = {"text": fields["text"].decode(), "seed": int(fields["seed"]), "instruction": fields["instruction"].decode(),
                        "cfg_scale": fields["cfg_scale"].decode(), "anchor": "ref_audio" in fields,
                        "ref_text": fields["ref_text"].decode() if "ref_text" in fields else None}
                with engine.lock:
                    engine.calls.append(call)
                    engine.last = (call["text"], call["seed"])
                time.sleep(engine.delay)
                answer = engine.script(call) if engine.script else None
                if answer:
                    return self._send(*answer)
                return self._send(200, engine.pcm(call["text"]))
            self._send(404, b"{}")

        def _send(self, status, body):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    engine.url = f"http://127.0.0.1:{server.server_port}"
    try:
        yield engine
    finally:
        server.shutdown()
        server.server_close()


class FakeModels:
    registered = True

    async def list_models(self):
        return [{"id": "breeze-tts-2", "model_id": MODEL, "kind": "tts", "registered": self.registered, "engine_reachable": True,
                 "translation_capable": False, "runtime": "breeze-tts", "architecture": "breeze"},
                {"id": "parakeet", "model_id": "parakeet", "kind": None, "registered": True, "engine_reachable": True,
                 "translation_capable": False, "runtime": "crispasr", "architecture": "parakeet", "keep_loaded": self.checker_keep_loaded}]

    allowed = True
    unload_settings = []
    checker_keep_loaded = None  # None: not registered by SpeechDock, so nothing is known about its group

    def tts_releasable(self):
        return [MODEL]

    async def tts_unload_allowed(self, model_id, settings=None):
        self.unload_settings.append(settings)
        return self.allowed

    runtimes = {}

    async def close(self):
        pass


class Rig:
    def __init__(self, app, client, fake):
        self.app, self.client, self.fake = app, client, fake

    @property
    def store(self):
        return self.app.state.store

    def add_voice(self, voice_id="narrator", description=DESCRIPTION):
        return self.app.state.voices.add(voice_id=voice_id, name=voice_id.title(), model=MODEL, description=description, anchor_text=ANCHOR_TEXT,
                                         seed=42, source="imported", anchor_wav=audio.wav_bytes(tone(3)), anchor_seconds=3.0)

    async def speak(self, segments, voice="narrator", **extra):
        response = await self.client.post("/api/speech", json={"voice": voice, "segments": segments, **extra})
        assert response.status_code == 202, response.text
        return response.json()

    async def job(self, job_id):
        return (await self.client.get(f"/api/jobs/{job_id}")).json()

    async def finish(self, job_id, status="completed", timeout=30):
        async with asyncio.timeout(timeout):
            while True:
                job = await self.job(job_id)
                if job["status"] in {"completed", "failed", "cancelled"}:
                    assert job["status"] == status, job
                    return job
                await asyncio.sleep(0.02)

    async def until(self, condition, timeout=15):
        async with asyncio.timeout(timeout):
            while not await condition():
                await asyncio.sleep(0.02)


@pytest.fixture
async def rig(tmp_path, monkeypatch, fake):
    monkeypatch.setattr(appmod, "DATA_DIR", tmp_path / "data")

    async def transcribe_words(self, wav, model, language):
        text, seed = fake.last
        heard = fake.heard(text, seed)
        return [Word(i * 0.3, i * 0.3 + 0.2, word) for i, word in enumerate(heard.split())], 0

    monkeypatch.setattr(Engine, "transcribe_words", transcribe_words)
    async with appmod.app.router.lifespan_context(appmod.app):
        app = appmod.app
        app.state.models = FakeModels()
        app.state.store.update_settings({"engine_url": fake.url, "transcription_model": "parakeet", "speech_busy_seconds": 0.01,
                                         "engine_retry_seconds": 0.05, "engine_wait_seconds": 5, "speech_wait_seconds": 5})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://speechdock") as client:
            yield Rig(app, client, fake)


def seg(ident, text):
    return {"id": ident, "text": text}


async def test_a_job_follows_the_contract_and_serves_each_clip(rig):
    rig.add_voice()
    voices = (await rig.client.get("/api/voices")).json()
    assert voices[0].keys() >= {"id", "name", "model", "description", "ready"} and voices[0]["id"] == "narrator" and voices[0]["ready"] is True
    job = await rig.speak([seg("intro-1", "Good morning. Breakfast is served."), seg("outro-2", "That is all for today, thank you for listening.")],
                          format="m4a", source="educator")
    assert job["task"] == "speech" and job["status"] in {"queued", "running"} and job["id"]
    done = await rig.finish(job["id"])
    result = done["result_json"]
    assert result.keys() >= {"voice", "model", "format", "sample_rate", "segments"}
    assert (result["voice"], result["model"], result["format"], result["sample_rate"]) == ("narrator", MODEL, "m4a", 24000)
    assert [s["id"] for s in result["segments"]] == ["intro-1", "outro-2"]
    for entry in result["segments"]:
        assert entry.keys() == {"id", "duration_s", "attempts", "wer", "transcript", "flagged"}
        assert entry["attempts"] == 1 and entry["wer"] == 0 and entry["flagged"] is False and entry["duration_s"] > 1
        response = await rig.client.get(f"/api/jobs/{job['id']}/audio/{entry['id']}")
        assert response.status_code == 200 and response.headers["content-type"] == "audio/mp4" and len(response.content) > 1000
        assert response.content[4:8] == b"ftyp"
    # every clip is made with the voice's sample and description, the fixed strength, and seed 42 first
    call = rig.fake.calls[0]
    assert call["anchor"] and call["ref_text"] == ANCHOR_TEXT and call["instruction"] == DESCRIPTION and call["cfg_scale"] == "4" and call["seed"] == 42
    assert done["speech"]["segments_done"] == 2 and done["speech"]["flagged"] == 0
    # a wav job gets wav
    wav_job = await rig.speak([seg("a", "Good morning.")], format="wav")
    await rig.finish(wav_job["id"])
    response = await rig.client.get(f"/api/jobs/{wav_job['id']}/audio/a")
    assert response.headers["content-type"] == "audio/wav" and response.content[:4] == b"RIFF"


async def test_requests_that_break_the_limits_are_refused(rig):
    rig.add_voice()
    good = [seg("a", "Hello there.")]
    cases = [
        ({"segments": [seg("a", "x")] * 2}, 422),                                  # duplicate ids
        ({"segments": [seg("Bad_Id", "x")]}, 422),
        ({"segments": [seg("a" * 65, "x")]}, 422),
        ({"segments": [seg("a", "x" * 1201)]}, 422),
        ({"segments": [seg(f"s{i}", "x") for i in range(401)]}, 422),
        ({"segments": []}, 422),
        ({"segments": [seg("a", "   ")]}, 422),
        ({"segments": good, "format": "mp3"}, 422),
        ({"segments": good, "voice": "nobody"}, 404),
    ]
    for body, expected in cases:
        response = await rig.client.post("/api/speech", json={"voice": "narrator", **body})
        assert response.status_code == expected, (body.keys(), response.text)
    # exactly at the limits is fine: 400 segments, 1200 characters
    at_limits = [seg(f"s{i}", "x") for i in range(399)] + [seg("z", "y" * 1200)]
    assert (await rig.client.post("/api/speech", json={"voice": "narrator", "segments": at_limits})).status_code == 202


async def test_a_wrong_word_is_retried_with_another_seed_and_the_good_clip_is_kept(rig):
    rig.add_voice()
    text = "Breakfast is served in the kitchen."
    rig.fake.heard = lambda said, seed: said + " well" if seed == 42 else said
    job = await rig.finish((await rig.speak([seg("one", text)]))["id"])
    entry = job["result_json"]["segments"][0]
    assert entry["attempts"] == 2 and entry["wer"] == 0 and entry["flagged"] is False
    assert [c["seed"] for c in rig.fake.calls] == [42, 43]


async def test_a_clip_that_never_matches_is_flagged_with_the_closest_try_and_what_was_heard(rig):
    rig.add_voice()
    rig.store.update_settings({"speech_max_tries": 3})
    text = "the quick brown fox jumps"
    heard = {42: "the quick brown fox jumped", 43: "the quick brown cat jumped", 44: "a quick brown cat jumped"}
    rig.fake.heard = lambda said, seed: heard[seed] if said == text else said
    job = await rig.finish((await rig.speak([seg("one", text), seg("two", "Hello there my friend.")]))["id"])
    first = job["result_json"]["segments"][0]
    assert first["attempts"] == 3 and first["flagged"] is True and first["wer"] == pytest.approx(0.2)
    assert first["transcript"] == "the quick brown fox jumped"  # the closest of the three tries, not the last
    assert job["speech"]["flagged"] == 1
    # the detail view shows the same for the activity list
    detail = (await rig.client.get(f"/api/jobs/{job['id']}")).json()
    assert detail["speech"]["segments_total"] == 2 and detail["status"] == "completed"
    assert job["result_json"]["segments"][1]["flagged"] is False  # the next segment is not held back by the first one's trouble


async def test_silent_clips_are_not_used_and_a_segment_that_never_works_fails_the_job_by_name(rig):
    rig.add_voice()
    rig.fake.pcm = lambda text: audio.encode_pcm(silence(3))
    job = await rig.finish((await rig.speak([seg("fine", "Hello there my friend.")]))["id"], status="failed")
    assert "fine" in job["error"] and "silent" in job["error"] and len(rig.fake.calls) == 3
    assert rig.store.db.execute("SELECT status FROM speech_segments").fetchone()[0] != "done"


async def test_silence_around_and_inside_a_clip_is_trimmed(rig):
    rig.add_voice()
    raw = np.concatenate([silence(2.0), tone(1.5), silence(4.0), tone(1.0), silence(2.0)])
    rig.fake.pcm = lambda text: audio.encode_pcm(raw)
    job = await rig.finish((await rig.speak([seg("a", "Hello there, this is a clip with a long pause inside of it.")], format="wav"))["id"])
    duration = job["result_json"]["segments"][0]["duration_s"]
    assert 2.5 < duration < 4.5 and duration < audio.seconds(raw) - 4


async def test_a_short_job_runs_between_the_clips_of_a_long_one_and_the_long_one_carries_on(rig):
    rig.add_voice()
    rig.fake.delay = 0.3
    long = await rig.speak([seg(f"p-{i}", f"This is paragraph number {i} of the narration.") for i in range(4)])
    await rig.until(lambda: _calls(rig, 1))
    short = await rig.client.post("/api/voices/narrator/audition", json={"text": "Is this the voice you want?"})
    assert short.status_code == 202
    seen_pause = False
    async with asyncio.timeout(30):
        while True:
            job = await rig.job(long["id"])
            seen_pause = seen_pause or "Paused" in (job.get("status_detail") or "")
            if job["status"] == "completed":
                break
            await asyncio.sleep(0.02)
    texts = [c["text"] for c in rig.fake.calls]
    assert texts[0].startswith("This is paragraph number 0")
    assert texts[1] == "Is this the voice you want?"  # it went next: after one clip, not after four
    assert [t for t in texts if t.startswith("This is paragraph")] == [f"This is paragraph number {i} of the narration." for i in range(4)]
    assert seen_pause and (await rig.job(short.json()["id"]))["status"] == "completed"
    result = (await rig.job(long["id"]))["result_json"]
    assert [s["id"] for s in result["segments"]] == [f"p-{i}" for i in range(4)] and not any(s["flagged"] for s in result["segments"])
    # a speech job waiting for a speech job never lets go of the speech model: only other models need its memory
    assert rig.fake.unloads == []


async def _calls(rig, n):
    return len(rig.fake.calls) >= n


async def test_a_waiting_captions_or_transcription_job_makes_the_speech_job_release_the_graphics_card(rig):
    rig.add_voice()
    rig.fake.delay = 0.2
    long = await rig.speak([seg(f"p-{i}", f"This is paragraph number {i} of the narration.") for i in range(3)])
    await rig.until(lambda: _calls(rig, 1))
    with rig.store.db:  # any job that needs another model counts; no real engine is needed to see the speech job step aside
        rig.store.db.execute("INSERT INTO jobs(id,source,filename,task,language,model,encode,status,created_at,progress,payload) "
                             "VALUES('00000000-0000-4000-8000-000000000001','api','x.wav','detect','auto','parakeet',1,'queued','2099-01-01T00:00:00Z',NULL,NULL)")
    await rig.until(lambda: _unloaded(rig))
    assert rig.fake.unloads[0] == MODEL and set(rig.fake.unloads) == {MODEL}  # only the model SpeechDock itself registered
    await rig.client.post("/api/jobs/00000000-0000-4000-8000-000000000001/cancel")
    await rig.client.post(f"/api/jobs/{long['id']}/cancel")


async def _unloaded(rig):
    return bool(rig.fake.unloads)


async def test_a_job_that_cannot_start_for_graphics_memory_waits_and_says_so_then_carries_on(rig):
    rig.add_voice()
    refusals = {"left": 3}
    body = json.dumps({"error": {"message": "unspecific error: upstream command exited prematurely"}}).encode()

    def script(call):
        if refusals["left"]:
            refusals["left"] -= 1
            return 500, body
    rig.fake.script = script
    job = await rig.speak([seg("a", "Hello there my friend.")])
    details = set()
    async with asyncio.timeout(30):
        while True:
            current = await rig.job(job["id"])
            details.add(current.get("status_detail"))
            if current["status"] == "completed":
                break
            await asyncio.sleep(0.01)
    assert any(d and "graphics memory" in d for d in details), details
    assert len(rig.fake.calls) == 4 and current["status_detail"] is None
    assert rig.fake.unloads == []  # waiting for memory never unloads anything: not even our own model, which is what is not loading


async def test_other_errors_from_the_speech_model_fail_the_job_instead_of_waiting_forever(rig):
    rig.add_voice()
    rig.fake.script = lambda call: (422, b'{"detail":"text missing"}')
    job = await rig.finish((await rig.speak([seg("a", "Hello there my friend.")]))["id"], status="failed")
    assert "422" in job["error"] and len(rig.fake.calls) == 1


async def test_a_busy_model_is_asked_again(rig):
    rig.add_voice()
    busy = {"left": 2}

    def script(call):
        if busy["left"]:
            busy["left"] -= 1
            return 409, b"busy"
    rig.fake.script = script
    await rig.finish((await rig.speak([seg("a", "Hello there my friend.")]))["id"])
    assert len(rig.fake.calls) == 3


async def test_a_restart_carries_on_at_the_first_unfinished_clip(rig):
    rig.add_voice()
    rig.fake.delay = 0.25
    job = await rig.speak([seg(f"p-{i}", f"This is paragraph number {i} of the narration.") for i in range(4)])

    async def two_done():
        return rig.store.db.execute("SELECT COUNT(*) FROM speech_segments WHERE status='done'").fetchone()[0] >= 2
    await rig.until(two_done)
    await rig.app.state.jobs.close()  # the service stops mid-job
    assert rig.store.get_job(job["id"])["status"] in {"queued", "running", "cancelled"}
    done_before = [r["seg_id"] for r in rig.store.db.execute("SELECT seg_id FROM speech_segments WHERE status='done' ORDER BY idx")]
    assert 2 <= len(done_before) < 4
    rig.fake.calls.clear()
    rig.fake.delay = 0
    jobs = JobManager(rig.store, appmod.make_processor(rig.app, rig.store), rig.store.get_settings)
    rig.app.state.jobs = jobs
    await jobs.start()
    await rig.finish(job["id"])
    redone = [c["text"] for c in rig.fake.calls]
    assert not any(f"number {i} " in text for text in redone for i in range(len(done_before)))  # finished clips are not made again
    result = (await rig.job(job["id"]))["result_json"]
    assert [s["id"] for s in result["segments"]] == [f"p-{i}" for i in range(4)]
    await jobs.close()


async def test_cancel_stops_a_job_between_clips_and_delete_removes_every_file_and_row(rig):
    rig.add_voice()
    rig.fake.delay = 0.3
    job = await rig.speak([seg(f"p-{i}", f"This is paragraph number {i} of the narration.") for i in range(5)])
    await rig.until(lambda: _calls(rig, 1))
    await rig.client.post(f"/api/jobs/{job['id']}/cancel")
    await rig.finish(job["id"], status="cancelled")
    assert len(rig.fake.calls) < 5
    folder = rig.store.speech_dir / job["id"]
    # a cancelled job's finished clips can still be fetched until it is deleted; an unfinished one answers "not yet"
    unfinished = rig.store.db.execute("SELECT seg_id FROM speech_segments WHERE status!='done' LIMIT 1").fetchone()[0]
    assert (await rig.client.get(f"/api/jobs/{job['id']}/audio/{unfinished}")).status_code == 409
    done_job = await rig.speak([seg("a", "Hello there my friend.")])
    await rig.finish(done_job["id"])
    folder = rig.store.speech_dir / done_job["id"]
    assert (folder / "a.m4a").is_file()
    assert (await rig.client.delete(f"/api/jobs/{done_job['id']}")).status_code == 400  # confirmation is required, as for any job
    assert (await rig.client.delete(f"/api/jobs/{done_job['id']}?confirm=true")).status_code == 200
    assert not folder.exists()
    assert rig.store.db.execute("SELECT COUNT(*) FROM speech_segments WHERE job_id=?", (done_job["id"],)).fetchone()[0] == 0
    assert (await rig.client.get(f"/api/jobs/{done_job['id']}/audio/a")).status_code == 404
    assert (await rig.client.get(f"/api/jobs/{job['id']}/audio/..%2F..%2Fx")).status_code in {404, 422}


async def test_audio_ids_cannot_reach_other_files(rig):
    rig.add_voice()
    job = await rig.speak([seg("a", "Hello there my friend.")])
    await rig.finish(job["id"])
    for bad in ("../a", "A", "a.m4a", "%2e%2e", "a" * 65):
        assert (await rig.client.get(f"/api/jobs/{job['id']}/audio/{bad}")).status_code in {404, 422}
    assert (await rig.client.get("/api/jobs/not-a-job/audio/a")).status_code == 404


async def test_voices_are_designed_checked_imported_listed_and_deleted(rig):
    # design from a description: queued as a job, checked like any clip, stored only when it passes
    created = await rig.client.post("/api/voices", json={"name": "Calm Narrator", "description": DESCRIPTION})
    assert created.status_code == 202
    job = await rig.finish(created.json()["id"])
    assert job["task"] == "voice" and job["result_json"]["voice"] == "calm-narrator"
    call = rig.fake.calls[0]
    assert call["seed"] == 42 and call["cfg_scale"] == "4" and call["anchor"] is False and call["text"] == ANCHOR_TEXT and call["instruction"] == DESCRIPTION
    voices = (await rig.client.get("/api/voices")).json()
    assert [v["id"] for v in voices] == ["calm-narrator"] and voices[0]["description"] == DESCRIPTION and voices[0]["ready"] is True
    sample = await rig.client.get("/api/voices/calm-narrator/anchor")
    assert sample.status_code == 200 and sample.content[:4] == b"RIFF"
    # the same name again is a clear conflict when the id is given
    assert (await rig.client.post("/api/voices", json={"name": "Again", "description": DESCRIPTION, "id": "calm-narrator"})).status_code == 409
    # importing a recorded sample with its words
    wav = audio.wav_bytes(tone(len(ANCHOR_TEXT) / 14))
    form = {"name": "My Recording", "anchor_text": ANCHOR_TEXT, "description": "Recorded by me", "rights": "true"}
    imported = await rig.client.post("/api/voices", data=form, files={"anchor": ("sample.wav", wav, "audio/wav")})
    assert imported.status_code == 201, imported.text
    assert imported.json()["id"] == "my-recording" and imported.json()["source"] == "imported" and imported.json()["anchor_seconds"] > 1
    # refused: no confirmation of the right to use it, silence, a note that is far too short for its words, junk, a duplicate id
    assert (await rig.client.post("/api/voices", data={**form, "rights": "false"}, files={"anchor": ("s.wav", wav, "audio/wav")})).status_code == 422
    assert (await rig.client.post("/api/voices", data={**form, "name": "Quiet"}, files={"anchor": ("s.wav", audio.wav_bytes(silence(4)), "audio/wav")})).status_code == 422
    assert (await rig.client.post("/api/voices", data={**form, "name": "Junk"}, files={"anchor": ("s.wav", b"not audio" * 100, "audio/wav")})).status_code == 422
    assert (await rig.client.post("/api/voices", data={**form, "name": "Mine", "id": "my-recording"}, files={"anchor": ("s.wav", wav, "audio/wav")})).status_code == 409
    assert (await rig.client.post("/api/voices", data={**form, "name": "Short"}, files={"anchor": ("s.wav", audio.wav_bytes(tone(0.4)), "audio/wav")})).status_code == 422
    assert (await rig.client.post("/api/voices", content=b"x", headers={"content-type": "text/plain"})).status_code == 415
    assert len((await rig.client.get("/api/voices")).json()) == 2
    # a default voice must exist; deleting a voice that jobs are using is refused, otherwise it is removed with its sample
    assert (await rig.client.patch("/api/settings", json={"speech_default_voice": "nobody"})).status_code == 422
    assert (await rig.client.patch("/api/settings", json={"speech_default_voice": "my-recording"})).status_code == 200
    rig.fake.delay = 0.5
    busy = await rig.speak([seg("a", "Hello there my friend.")], voice="my-recording")
    assert (await rig.client.delete("/api/voices/my-recording")).status_code == 409
    await rig.finish(busy["id"])
    assert (await rig.client.delete("/api/voices/my-recording")).status_code == 200
    assert (await rig.client.get("/api/voices/my-recording/anchor")).status_code == 404
    assert not (rig.store.data_dir / "voices" / "my-recording").exists()
    assert (await rig.client.get("/api/settings")).json()["speech_default_voice"] == ""
    assert (await rig.client.delete("/api/voices/my-recording")).status_code == 404


async def test_a_voice_that_cannot_say_its_own_sentence_is_not_stored(rig):
    rig.store.update_settings({"speech_max_tries": 2})
    rig.fake.heard = lambda said, seed: "something else entirely"
    created = await rig.client.post("/api/voices", json={"name": "Poor", "description": DESCRIPTION})
    job = await rig.finish(created.json()["id"], status="failed")
    assert "2 tries" in job["error"]
    assert [c["seed"] for c in rig.fake.calls] == [42, 43]
    assert (await rig.client.get("/api/voices")).json() == []


async def test_voice_design_and_speech_need_a_registered_model_and_a_default_voice_is_used_when_none_is_given(rig):
    rig.add_voice()
    await rig.client.patch("/api/settings", json={"speech_default_voice": "narrator", "speech_default_format": "wav"})
    job = await rig.client.post("/api/speech", json={"segments": [seg("a", "Hello there my friend.")]})
    assert job.status_code == 202
    done = await rig.finish(job.json()["id"])
    assert done["result_json"]["voice"] == "narrator" and done["result_json"]["format"] == "wav"
    FakeModels.registered = False
    try:
        assert (await rig.client.post("/api/speech", json={"voice": "narrator", "segments": [seg("a", "Hi there.")]})).status_code == 409
        assert (await rig.client.post("/api/voices", json={"name": "X Voice", "description": DESCRIPTION})).status_code == 409
        assert (await rig.client.get("/api/voices")).json()[0]["ready"] is False
    finally:
        FakeModels.registered = True


async def test_speech_settings_are_validated(rig):
    for bad in ({"speech_max_tries": 0}, {"speech_max_tries": 11}, {"speech_max_tries": "3"}, {"speech_wer_threshold": 0.9},
                {"speech_wer_threshold": -1}, {"speech_default_format": "mp3"}, {"speech_default_voice": None}, {"speech_unknown": 1}):
        assert (await rig.client.patch("/api/settings", json=bad)).status_code == 422, bad
    ok = await rig.client.patch("/api/settings", json={"speech_max_tries": 5, "speech_wer_threshold": 0.1, "speech_default_format": "wav"})
    assert ok.status_code == 200 and ok.json()["speech_max_tries"] == 5
    assert (await rig.client.get("/api/settings")).json()["speech_wer_threshold"] == 0.1


async def test_only_memory_waits_make_a_waiting_job_release_the_speech_model_and_only_when_it_may_be_loaded(rig):
    app = rig.app
    await release_for_waiting_job(app, "HTTP 503")
    assert rig.fake.unloads == []  # an ordinary outage is not about memory
    await release_for_waiting_job(app, "HTTP 500, the speech model could not start (GPU memory in use?)")
    assert rig.fake.unloads == [MODEL]  # SpeechDock's own model, by its id, and nothing else
    await release_for_waiting_job(app, "HTTP 500, the speech model could not start (GPU memory in use?)")
    assert rig.fake.unloads == [MODEL]  # already let go: no repeated calls
    rig.add_voice()
    await rig.finish((await rig.speak([seg("a", "Hello there my friend.")]))["id"])  # using the model marks it loaded again
    await release_for_waiting_job(app, "HTTP 500, the speech model could not start (GPU memory in use?)")
    assert rig.fake.unloads == [MODEL, MODEL]


async def test_the_listening_step_letting_go_of_the_speech_model_when_the_card_is_full(rig):
    """The word check needs the captions model; if that cannot start for lack of memory the speech model is released."""
    from speechdock.speech import SpeechRun
    rig.add_voice()
    job = await rig.speak([seg("a", "Hello there my friend.")])
    await rig.finish(job["id"])
    run = SpeechRun(rig.app, {**rig.store.get_job(job["id"], internal=True)}, _no_progress)
    run.phase = "make"
    await run.on_wait("HTTP 500, the speech model could not start (GPU memory in use?)", 1.0)
    assert rig.fake.unloads == []  # making a clip: our own model is the one that has to load, so keep it
    run.phase = "check"
    await run.on_wait("HTTP 500, the speech model could not start (GPU memory in use?)", 1.0)
    assert rig.fake.unloads == [MODEL]


async def _no_progress(*_args):
    return None


# ---- review fixes ----

def _payload(rig, job_id):
    return json.loads(rig.store.db.execute("SELECT payload FROM jobs WHERE id=?", (job_id,)).fetchone()[0] or "{}")


def _set_payload(rig, job_id, payload):
    with rig.store.db:
        rig.store.db.execute("UPDATE jobs SET payload=? WHERE id=?", (json.dumps(payload), job_id))


async def test_a_new_job_starts_at_zero_and_the_list_carries_counts_never_clips_or_transcripts(rig):
    rig.add_voice()
    rig.fake.delay = 0.1
    job = await rig.speak([seg("a", "Hello there my friend."), seg("b", "And a second sentence to say.")])
    assert job["progress"] == 0  # a number from the start, never null
    await rig.finish(job["id"])
    listing = (await rig.client.get("/api/jobs")).json()
    row = next(item for item in listing["items"] if item["id"] == job["id"])
    assert row["speech"] == {"voice": "narrator", "format": "m4a", "interactive": False, "segments_total": 2, "segments_done": 2,
                             "flagged": 0, "audio_seconds": row["speech"]["audio_seconds"]} and row["speech"]["audio_seconds"] > 1
    assert "segments" not in row["speech"] and "result_json" not in row
    assert "second sentence" not in json.dumps(row) and "transcript" not in json.dumps(row)
    detail = await rig.job(job["id"])
    assert [s["text"] for s in detail["speech"]["segments"]] == ["Hello there my friend.", "And a second sentence to say."]
    assert detail["result_json"]["segments"][0]["id"] == "a"


async def test_the_server_decides_what_is_interactive_and_the_client_cannot(rig):
    rig.add_voice()
    one = await rig.speak([seg("a", "Hello there my friend.")])
    long_one = await rig.speak([seg("b", "word " * 90)])  # one segment, but over 400 characters: narration
    two = await rig.speak([seg("c", "Hello there my friend."), seg("d", "Another sentence here.")])
    for job in (one, long_one, two):
        await rig.finish(job["id"])
    flags = [(await rig.job(job["id"]))["speech"]["interactive"] for job in (one, long_one, two)]
    assert flags == [True, False, False]
    refused = await rig.client.post("/api/speech", json={"voice": "narrator", "segments": [seg("e", "Hi there friend.")], "interactive": True})
    assert refused.status_code == 422  # the flag does not exist any more: a client cannot jump the queue


async def test_a_running_job_that_is_cancelled_reads_as_cancelling_until_it_stops(rig):
    rig.add_voice()
    rig.fake.delay = 0.6
    job = await rig.speak([seg("a", "Hello there my friend."), seg("b", "Another sentence here.")])
    await rig.until(lambda: _calls(rig, 1))
    answer = await rig.client.post(f"/api/jobs/{job['id']}/cancel")
    assert answer.status_code == 200 and answer.json()["status"] == "cancelling"
    await rig.finish(job["id"], status="cancelled")


async def test_the_wait_for_graphics_memory_is_kept_with_the_job_so_pausing_or_a_restart_does_not_reset_it(rig):
    rig.add_voice()
    body = json.dumps({"error": {"message": "unspecific error: upstream command exited prematurely"}}).encode()
    rig.fake.script = lambda call: (500, body)
    job = await rig.speak([seg("a", "Hello there my friend.")])
    await rig.until(lambda: _waiting_since(rig, job["id"]))
    first = _payload(rig, job["id"])["memory_wait_since"]["speech"]
    await asyncio.sleep(0.2)
    assert _payload(rig, job["id"])["memory_wait_since"]["speech"] == first  # asking again does not move the start of the wait
    payload = _payload(rig, job["id"])
    payload["memory_wait_since"] = {"speech": time.time() - 10_000}  # as if it had waited since long before a restart; the allowance is 5 s here
    _set_payload(rig, job["id"], payload)
    failed = await rig.finish(job["id"], status="failed")
    assert "too full" in failed["error"]


async def _waiting_since(rig, job_id):
    return "speech" in _payload(rig, job_id).get("memory_wait_since", {})


MEMORY_BODY = json.dumps({"error": {"message": "unspecific error: upstream command exited prematurely"}}).encode()
OTHER_ID = "00000000-0000-4000-8000-000000000002"


def _queue_other_job(rig, job_id=OTHER_ID):
    with rig.store.db:
        rig.store.db.execute("INSERT INTO jobs(id,source,filename,task,language,model,encode,status,created_at,progress,payload) "
                             "VALUES(?,'api','x.wav','detect','auto','parakeet',1,'queued','2099-01-01T00:00:00Z',NULL,NULL)", (job_id,))
    rig.app.state.jobs._wake.set()


def _other_jobs_that_really_run(rig):
    """Other (non-speech) jobs run for real here: they start, finish, and are recorded in the order they ran."""
    ran = []
    original = rig.app.state.jobs.processor

    async def processor(job, path, progress):
        if job["task"] == "detect":
            ran.append(job["id"])
            return {"duration_seconds": 0.1, "result_json": {"language": "en"}}
        return await original(job, path, progress)
    rig.app.state.jobs.processor = processor
    return ran


async def test_a_narration_job_waiting_for_memory_steps_aside_for_waiting_work_which_runs_and_narration_resumes(rig):
    rig.add_voice()
    rig.fake.script = lambda call: (500, MEMORY_BODY)
    rig.store.update_settings({"speech_wait_seconds": 60})
    ran = _other_jobs_that_really_run(rig)
    long = await rig.speak([seg("a", "Hello there my friend."), seg("b", "Another sentence here.")])
    async with asyncio.timeout(15):
        while "needs about" not in ((await rig.job(long["id"])).get("status_detail") or ""):
            await asyncio.sleep(0.02)
    detail = (await rig.job(long["id"]))["status_detail"]
    assert "the speech model needs about" in detail and "GiB free to start" in detail and "graphics card is busy" in detail
    assert "GiB needed" not in detail  # no free-memory figure is claimed: none is available
    _queue_other_job(rig)
    await rig.until(lambda: _unloaded(rig))  # it stepped aside: the waiting job's model may need the card, so ours was let go
    assert rig.fake.unloads == [MODEL]
    await rig.until(lambda: _job_is(rig, OTHER_ID, "completed"))
    assert ran == [OTHER_ID]  # the other job really ran while narration was waiting
    rig.fake.script = None  # the card is free again
    done = await rig.finish(long["id"], timeout=30)
    assert [c["id"] for c in done["result_json"]["segments"]] == ["a", "b"]


async def _job_is(rig, job_id, status):
    return (await rig.job(job_id))["status"] == status


async def test_repeated_pauses_with_a_failing_word_check_keep_the_finished_clip_and_one_deadline(rig):
    rig.add_voice()
    rig.store.update_settings({"speech_wait_seconds": 60})
    ran = _other_jobs_that_really_run(rig)
    broken = {"on": True}
    real = Engine.transcribe_words

    async def checker(self, wav, model, language):
        while broken["on"]:
            await self.on_wait("HTTP 500, the word-check model could not start", 0.0)
            await asyncio.sleep(0.02)
        return await real(self, wav, model, language)
    Engine.transcribe_words = checker
    try:
        job = await rig.speak([seg("a", "Hello there my friend."), seg("b", "Another sentence here.")])
        await rig.until(lambda: _check_wait_started(rig, job["id"]))
        first = _payload(rig, job["id"])["memory_wait_since"]["check"]
        detail = (await rig.job(job["id"]))["status_detail"]
        assert "word-check model (parakeet)" in detail and "speech model" not in detail  # names the model that is really waiting
        for number in (2, 3):
            other = f"00000000-0000-4000-8000-00000000000{number}"
            _queue_other_job(rig, other)
            await rig.until(lambda: _job_is(rig, other, "completed"))
            await rig.until(lambda: _check_wait_started(rig, job["id"]))
        assert len(ran) == 2
        assert [c["text"] for c in rig.fake.calls] == ["Hello there my friend."]  # the finished clip was not made again
        assert _payload(rig, job["id"])["memory_wait_since"]["check"] == first  # still the one deadline
        payload = _payload(rig, job["id"])
        payload["memory_wait_since"]["check"] = time.time() - 10_000
        _set_payload(rig, job["id"], payload)
        failed = await rig.finish(job["id"], status="failed")
        assert "too full" in failed["error"]
    finally:
        Engine.transcribe_words = real


async def _check_wait_started(rig, job_id):
    job = await rig.job(job_id)
    return "check" in _payload(rig, job_id).get("memory_wait_since", {}) and "word-check" in (job.get("status_detail") or "")


async def test_a_clip_that_finished_while_the_check_waited_is_checked_after_the_wait_not_made_again(rig):
    rig.add_voice()
    ran = _other_jobs_that_really_run(rig)
    broken = {"on": True}
    real = Engine.transcribe_words

    async def checker(self, wav, model, language):
        while broken["on"]:
            await self.on_wait("HTTP 500, the word-check model could not start", 0.0)
            await asyncio.sleep(0.02)
        return await real(self, wav, model, language)
    Engine.transcribe_words = checker
    try:
        job = await rig.speak([seg("a", "Hello there my friend."), seg("b", "Another sentence here.")])
        await rig.until(lambda: _check_wait_started(rig, job["id"]))
        _queue_other_job(rig)
        await rig.until(lambda: _job_is(rig, OTHER_ID, "completed"))
        broken["on"] = False
        done = await rig.finish(job["id"])
        assert [c["text"] for c in rig.fake.calls] == ["Hello there my friend.", "Another sentence here."]
        assert [c["attempts"] for c in done["result_json"]["segments"]] == [1, 1] and ran == [OTHER_ID]
    finally:
        Engine.transcribe_words = real


async def test_a_successful_speech_request_does_not_renew_the_word_check_wait(rig):
    rig.add_voice()
    job = await rig.speak([seg("a", "Hello there my friend.")])
    await rig.finish(job["id"])
    jobs = rig.app.state.jobs
    jobs.wait_since(job["id"], "check", now=1000.0)
    jobs.wait_since(job["id"], "speech", now=2000.0)
    jobs.wait_since(job["id"], "speech", clear=True)  # a clip was made
    assert jobs.wait_since(job["id"], "check") == 1000.0  # the word check is still the same wait, from the same time
    assert jobs.wait_since(job["id"], "speech", now=3000.0) == 3000.0


async def test_a_short_clip_that_cannot_start_lets_ready_work_run_and_asks_again_later(rig, monkeypatch):
    from speechdock import speech as speech_module
    monkeypatch.setattr(speech_module, "DEFER_SECONDS", 0.4)
    rig.add_voice()
    rig.fake.script = lambda call: (500, MEMORY_BODY)
    ran = _other_jobs_that_really_run(rig)
    job = await rig.speak([seg("a", "Hello there my friend.")])
    assert (await rig.job(job["id"]))["speech"]["interactive"] is True
    await rig.until(lambda: _calls(rig, 1))
    _queue_other_job(rig)
    await rig.until(lambda: _job_is(rig, OTHER_ID, "completed"))
    assert ran == [OTHER_ID] and (await rig.job(job["id"]))["status"] in {"queued", "running"}
    assert "not_before" in _payload(rig, job["id"])  # the next attempt was saved for later, not tried again at once
    rig.fake.script = None
    await rig.finish(job["id"])


async def test_a_short_clip_with_nothing_else_ready_keeps_waiting_in_place_even_with_narration_queued(rig):
    rig.add_voice()
    refusals = {"left": 4}

    def script(call):
        if refusals["left"]:
            refusals["left"] -= 1
            return 500, MEMORY_BODY
    rig.fake.script = script
    job = await rig.speak([seg("c", "Short clip here friend.")])
    narration = await rig.speak([seg("a", "Hello there my friend."), seg("b", "Another sentence here.")])
    started, requeued = False, False
    async with asyncio.timeout(20):
        while True:
            current = await rig.job(job["id"])
            started = started or current["status"] == "running"
            requeued = requeued or (started and current["status"] == "queued")
            if current["status"] == "completed":
                break
            await asyncio.sleep(0.01)
    assert started and not requeued  # narration is not "other work": the short clip keeps its place and does not step aside for it
    assert "not_before" not in _payload(rig, job["id"])
    await rig.client.post(f"/api/jobs/{narration['id']}/cancel")


async def test_the_unload_check_and_the_unload_use_one_engine_address_even_if_settings_change_in_between(rig, monkeypatch):
    from speechdock import speech as speech_module
    seen = []

    class Recording:
        def __init__(self, settings, model_id, *, sample_rate):
            seen.append(("client", settings))

        async def unload(self):
            return True
    monkeypatch.setattr(speech_module, "TtsClient", Recording)
    first = {"engine_url": "http://first.invalid"}
    answers = iter([first, {"engine_url": "http://second.invalid"}])
    rig.app.state.store.get_settings = lambda: next(answers)
    FakeModels.unload_settings.clear()
    assert await rig.app.state.tts_release.release(rig.app) is True
    assert FakeModels.unload_settings == [first] and seen == [("client", first)]


async def test_a_model_that_speechdock_did_not_register_is_never_asked_to_unload(rig):
    FakeModels.allowed = False
    try:
        await release_for_waiting_job(rig.app, "HTTP 500, the speech model could not start (GPU memory in use?)")
        assert rig.fake.unloads == []
    finally:
        FakeModels.allowed = True
    await release_for_waiting_job(rig.app, "HTTP 500, the speech model could not start (GPU memory in use?)")
    assert rig.fake.unloads == [MODEL]


async def _stream(chunks, size):
    for _ in range(chunks):
        yield b"x" * size


async def test_oversize_bodies_are_stopped_while_they_arrive_even_without_a_length(rig):
    # no Content-Length (chunked): the limit is enforced on what actually arrives
    refused = await rig.client.post("/api/speech", content=_stream(40, 65536), headers={"content-type": "application/json"})
    assert refused.status_code == 413
    refused = await rig.client.post("/api/speech", content=b"x" * (3 * 1024 * 1024), headers={"content-type": "application/json"})
    assert refused.status_code == 413
    refused = await rig.client.post("/api/voices", content=_stream(30, 1024 * 1024), headers={"content-type": "multipart/form-data; boundary=zz"})
    assert refused.status_code == 413
    refused = await rig.client.post("/api/voices/narrator/audition", content=_stream(3, 65536), headers={"content-type": "application/json"})
    assert refused.status_code == 413


async def test_a_voice_deleted_while_a_job_is_being_queued_is_a_clean_404_and_leaves_no_job_behind(rig):
    rig.add_voice()
    record = rig.app.state.voices.get("narrator")
    rig.app.state.voices.delete("narrator")
    rig.app.state.voices.get = lambda *args, **kwargs: record  # the route looked the voice up just before it was deleted
    before = rig.store.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    answer = await rig.client.post("/api/speech", json={"voice": "narrator", "segments": [seg("a", "Hello there my friend.")]})
    assert answer.status_code == 404
    assert rig.store.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == before


def test_start_up_removes_what_an_interrupted_voice_import_left_and_keeps_good_voices(rig):
    rig.add_voice("keeper")
    voices = rig.app.state.voices
    rig.add_voice("hollow")
    voices.anchor_path("hollow").unlink()  # a row whose sound is gone
    (voices.root / "stray").mkdir()
    (voices.root / "stray" / "anchor.wav").write_bytes(b"x")  # a folder with no row
    (voices.root / ".import-abc").mkdir()
    voices.reconcile()
    assert [v["id"] for v in voices.list()] == ["keeper"]
    assert sorted(p.name for p in voices.root.iterdir()) == ["keeper"]
    assert voices.free_id("Hollow") == "hollow"  # the id is free again


async def test_a_speech_model_cannot_be_used_for_listening_and_a_listening_model_cannot_speak(rig):
    for key in ("transcription_model", "translation_model", "detection_model", "wording_second_model"):
        refused = await rig.client.patch("/api/settings", json={key: MODEL})
        assert refused.status_code in (409, 422), key
    assert (await rig.client.post("/api/voices", json={"name": "Wrong", "description": DESCRIPTION, "model": "parakeet"})).status_code in (409, 422)
    from speechdock.app import model_for
    with pytest.raises(ValueError):
        await model_for(rig.app, MODEL, "transcribe")
    with pytest.raises(ValueError):
        await model_for(rig.app, "parakeet", "speech")
    assert (await model_for(rig.app, MODEL, "speech"))["model_id"] == MODEL


async def test_a_model_that_returns_far_more_sound_than_the_text_allows_fails_the_job_instead_of_filling_memory(rig):
    rig.add_voice()
    rig.fake.pcm = lambda text: b"\x01\x00" * (SR * 400)  # 400 s of "speech" for a few words
    job = await rig.finish((await rig.speak([seg("a", "Hello there my friend.")]))["id"], status="failed")
    assert "far more sound" in job["error"]


async def test_a_model_that_never_answers_is_given_up_on_at_the_clip_deadline(rig):
    rig.add_voice()
    rig.store.update_settings({"inference_timeout_seconds": 0.3})
    rig.fake.delay = 3.0
    job = await rig.finish((await rig.speak([seg("a", "Hello there my friend.")]))["id"], status="failed", timeout=20)
    assert "took too long" in job["error"]


async def test_narration_starts_at_the_voices_saved_seed_and_a_designed_voice_saves_the_seed_that_won(rig):
    voices = rig.app.state.voices
    voices.add(voice_id="seeded", name="Seeded", model=MODEL, description=DESCRIPTION, anchor_text=ANCHOR_TEXT, seed=1000,
               source="imported", anchor_wav=audio.wav_bytes(tone(3)), anchor_seconds=3.0)
    job = await rig.speak([seg("a", "Hello there my friend.")], voice="seeded")
    await rig.finish(job["id"])
    assert [c["seed"] for c in rig.fake.calls] == [1000]  # not the fixed default
    rig.fake.reset()
    rig.fake.heard = lambda text, seed: "nothing like it" if seed == 42 else text  # the first design try is not heard right
    created = await rig.client.post("/api/voices", json={"name": "Second Try", "description": DESCRIPTION})
    await rig.finish(created.json()["id"])
    assert [c["seed"] for c in rig.fake.calls] == [42, 43]
    assert voices.get("second-try")["seed"] == 43  # the seed of the anchor that passed the check
    rig.fake.reset()
    again = await rig.speak([seg("a", "Hello there my friend.")], voice="second-try")
    await rig.finish(again["id"])
    assert rig.fake.calls[0]["seed"] == 43


async def test_a_failed_job_shows_which_clip_stopped_it_and_the_rest_as_not_made(rig):
    rig.add_voice()
    rig.fake.script = lambda call: (422, b'{"detail":"text missing"}') if call["text"].startswith("Second") else None
    job = await rig.speak([seg("a", "Hello there my friend."), seg("b", "Second sentence is here."), seg("c", "Third sentence is here.")])
    failed = await rig.finish(job["id"], status="failed")
    assert [c["status"] for c in failed["speech"]["segments"]] == ["done", "failed", "pending"]


async def test_the_job_list_never_reads_a_speech_jobs_clip_report_but_the_detail_still_has_it(rig):
    rig.add_voice()
    job = await rig.speak([seg("a", "Hello there my friend.")])
    await rig.finish(job["id"])
    statements = []
    rig.store.db.set_trace_callback(statements.append)
    try:
        listing = (await rig.client.get("/api/jobs")).json()
    finally:
        rig.store.db.set_trace_callback(None)
    listed = [s for s in statements if "FROM jobs" in s and "LIMIT" in s]
    assert listed and all("result_json" not in re.sub(r"CASE WHEN .*? END AS result_json", "", s) for s in listed)
    assert "result_json" not in listing["items"][0] and (await rig.job(job["id"]))["result_json"]["segments"][0]["id"] == "a"


async def test_an_error_page_from_the_speech_model_is_read_only_as_far_as_its_start(monkeypatch):
    from speechdock import speech_engine
    from speechdock.speech_engine import TtsClient
    sent = {"chunks": 0}

    class Endless(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                sent["chunks"] += 1
                yield b"x" * 1024
                if sent["chunks"] > 50_000:
                    return

    real = httpx.AsyncClient
    monkeypatch.setattr(speech_engine.httpx, "AsyncClient",
                        lambda **kw: real(**{**kw, "transport": httpx.MockTransport(lambda request: httpx.Response(422, stream=Endless()))}))
    client = TtsClient({"engine_url": "http://engine.invalid"}, MODEL)
    with pytest.raises(speech_engine.EngineError):
        await client.synthesize(text="Hello there my friend.", instruction="x", seed=1)
    assert sent["chunks"] <= 5  # a couple of kilobytes at most, not the endless body


async def test_a_word_check_model_that_unloads_the_speech_model_every_time_is_named_in_the_result(rig):
    rig.add_voice()
    FakeModels.checker_keep_loaded = False  # registered by SpeechDock without "keep loaded": its group evicts the speech model
    try:
        job = await rig.speak([seg("a", "Hello there my friend.")])
        done = await rig.finish(job["id"])
    finally:
        FakeModels.checker_keep_loaded = None
    assert len(done["result_json"]["notes"]) == 1 and "parakeet" in done["result_json"]["notes"][0] and "not kept loaded" in done["result_json"]["notes"][0]
    FakeModels.checker_keep_loaded = True
    try:
        fine = await rig.finish((await rig.speak([seg("a", "Hello there my friend.")]))["id"])
    finally:
        FakeModels.checker_keep_loaded = None
    assert "notes" not in fine["result_json"]  # kept loaded, or not ours to judge: nothing to say
