"""Text-to-speech models: licence, pinned install of weights and runtime, registration, delete.

Everything is tiny and local: the "weights" are a few small files, the "Python" and "source" are small tarballs,
and ``uv`` is a shell script that writes one package, so the real install code runs end to end in a second.
"""

import asyncio
import copy
import hashlib
import io
import json
import os
import subprocess
import time
import shutil
import stat
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from speechdock import models as models_module
from speechdock import tts_owned, tts_runtime, tts_runtimes, tts_weights
from speechdock.catalog import CATALOG
from speechdock.models import ModelError, ModelManager
from speechdock.tts_catalog import BREEZE_LICENSE, DATA_DIR, TTS_CATALOG

CONFIG = """# Keep the operator's comments and existing models.
healthCheckTimeout: 300
models:
  whisper-large-v3-turbo:
    cmd: whisper-server --port ${PORT}
    ttl: 0
groups:
  daily:
    swap: false
    exclusive: true
    members: [whisper-large-v3-turbo]
"""

FAKE_UV = """#!/bin/sh
here=$(dirname "$0")
echo "$@" >> "$here/uv-args.log"
if [ -e "$here/uv-fail" ]; then echo "error: no matching distribution found" >&2; exit 2; fi
while [ $# -gt 0 ]; do [ "$1" = "--target" ] && target="$2"; shift; done
mkdir -p "$target/fakepkg" && echo "x = 1" > "$target/fakepkg/__init__.py"
echo cached > "$UV_CACHE_DIR/blob"
# the real uv also writes its own state (a credentials lock) into its data folder
mkdir -p "${XDG_DATA_HOME:-$HOME/.local/share}/uv/credentials" && touch "${XDG_DATA_HOME:-$HOME/.local/share}/uv/credentials/credentials.toml.lock"
"""


def tarball(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755 if name.endswith("python3") else 0o644
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def digest(data):
    return hashlib.sha256(data).hexdigest()


WEIGHTS = {"config.json": b'{"a": 1}', "sub/model.safetensors": b"weights-bytes" * 50, "LICENSE": (DATA_DIR / "breeze-tts-2-LICENSE.txt").read_bytes()}
PYTHON = tarball({"python/bin/python3": b"#!/bin/sh\n", "python/lib/x.txt": b"lib"})
SOURCE = tarball({"src-abc/breeze_infer/__init__.py": b"", "src-abc/breeze_infer/api.py": b"# server\n"})


@pytest.fixture
def served():
    class Handler(BaseHTTPRequestHandler):
        files = {"/python.tgz": PYTHON, "/src.tgz": SOURCE, **{f"/w/{k}": v for k, v in WEIGHTS.items()}}
        engine_config = None
        requests = []
        ranges = []
        range_status = None  # e.g. 416: how this server answers any Range request

        def do_GET(self):
            self.requests.append(self.path)
            if self.path == "/v1/models":
                models = YAML(typ="safe").load(self.engine_config.read_text())["models"]
                data = [{"id": ident, "meta": {"llamaswap": {**definition.get("metadata", {}), "aliases": definition.get("aliases", [])}}}
                        for ident, definition in models.items()]
                body = json.dumps({"data": data}).encode()
                code = 200
            elif self.path in self.files:
                body, code = self.files[self.path], 200
            else:
                body, code = b"", 404
            start = 0
            rng = self.headers.get("Range")
            if rng:
                self.ranges.append((self.path, rng))
            if rng and self.range_status and self.path in self.files:
                body, code = b"", self.range_status
            elif rng and code == 200 and self.path in self.files:
                start = int(rng.split("=")[1].split("-")[0])
                body, code = body[start:], 206
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", Handler
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
async def tts(tmp_path, monkeypatch, served):
    base, handler = served
    config = tmp_path / "llama" / "config.yaml"
    config.parent.mkdir()
    config.write_text(CONFIG)
    handler.engine_config = config
    handler.requests.clear()
    handler.ranges.clear()
    handler.range_status = None
    models = tmp_path / "models"
    models.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("SPDOCK_LLAMA_CONFIG", str(config))
    monkeypatch.setenv("SPDOCK_MODELS_DIR", str(models))
    monkeypatch.setenv("SPDOCK_ENGINE_MODELS_DIR", "/models/whisper/speechdock")
    validator = os.environ.get("SPDOCK_TEST_LLAMA_VALIDATOR") or shutil.which("llama-swap")
    monkeypatch.setenv("SPDOCK_LLAMA_VALIDATOR", validator or str(tmp_path / "missing-validator"))
    uv_dir = tmp_path / "uvbin"
    uv_dir.mkdir()
    uv = uv_dir / "uv"
    uv.write_text(FAKE_UV)
    uv.chmod(0o755)
    monkeypatch.setenv("SPDOCK_UV", str(uv))
    # The package list is pinned by checksum too: use a small one in a private folder.
    requirements = tmp_path / "data-files"
    requirements.mkdir()
    (requirements / "req.txt").write_text("fakepkg==1 --hash=sha256:00\n")
    monkeypatch.setattr(tts_runtime, "DATA_DIR", requirements)
    recipe = {
        "id": "fake-tts-rt",
        "python": {"url": f"{base}/python.tgz", "sha256": digest(PYTHON), "size_bytes": len(PYTHON), "strip": 1},
        "requirements": {"file": "req.txt", "sha256": digest((requirements / "req.txt").read_bytes()), "uv_args": ["--link-mode", "copy"]},
        "source": {"url": f"{base}/src.tgz", "sha256": digest(SOURCE), "size_bytes": len(SOURCE), "strip": 1},
        "launch": {"env": {"PYTHONPATH": "{runtime}/site:{runtime}/src", "HOME": "/tmp/fake-tts/home"},
                   "argv": ["env", "-u", "LD_LIBRARY_PATH", "{runtime}/python/bin/python3", "-m", "breeze_infer.api", "{weights}", "--port", "${PORT}"],
                   "scratch_dirs": ["/tmp/fake-tts/home", "/tmp/fake-tts/cache"]},
        "approx": {"python_bytes": 100, "download_bytes": 100, "installed_bytes": 100, "source_bytes": 100},
    }
    monkeypatch.setitem(tts_runtimes.RUNTIMES, "breeze-tts", recipe)
    entry = copy.deepcopy(TTS_CATALOG["breeze-tts-2"])
    entry["weights"] = {"repo": "x/y", "revision": "r" * 40, "directory": "fake-weights",
                        "files": tuple({"path": p, "size_bytes": len(b), "sha256": digest(b), "url": f"{base}/w/{p}"} for p, b in WEIGHTS.items())}
    entry["size_bytes"] = sum(len(b) for b in WEIGHTS.values())
    monkeypatch.setitem(TTS_CATALOG, "breeze-tts-2", entry)
    manager = ModelManager(data, lambda: {"engine_url": base})
    try:
        yield manager, entry, recipe, models, config, uv_dir, validator, handler
    finally:
        await manager.close()


async def finished(manager, ident="breeze-tts-2"):
    async with asyncio.timeout(30):
        while True:
            record = next((d for d in await manager.downloads() if d["id"] == ident), None)
            if record and record["status"] in {"complete", "completed", "failed", "cancelled"}:
                return record
            await asyncio.sleep(0.02)


async def test_licence_must_be_accepted_before_anything_is_downloaded(tts):
    manager, entry, _, models, _, _, _, handler = tts
    info = manager.tts_license("breeze-tts-2")
    assert info["accepted"] is False and info["sha256"] == BREEZE_LICENSE["sha256"]
    assert "Research and Non-Commercial" in info["text"] and info["summary"]
    with pytest.raises(ModelError) as refused:
        await manager.install("breeze-tts-2")
    assert refused.value.status_code == 409
    assert not handler.requests and not list(models.iterdir())
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    assert manager.tts_license("breeze-tts-2")["accepted"] is True
    with pytest.raises(ModelError):
        manager.tts_license("tiny")  # a Whisper model has no licence step


async def test_install_builds_runtime_and_weights_and_verifies_both(tts):
    manager, entry, recipe, models, _, uv_dir, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    record = await finished(manager)
    assert record["status"] == "complete", record
    runtime = models / ".runtimes" / recipe["id"]
    assert (runtime / "python" / "bin" / "python3").is_file()
    assert (runtime / "site" / "fakepkg" / "__init__.py").is_file()
    assert (runtime / "src" / "breeze_infer" / "api.py").read_bytes() == b"# server\n"
    stray = [str(p.relative_to(runtime)) for p in runtime.rglob("*") if "credentials" in p.name or ".local" in p.parts]
    assert stray == []  # uv's own data folders lived in the private cache folder, not inside the published runtime
    assert not list((models / ".runtimes").glob(".tts-build-*")) and not list((models / ".runtimes").glob(".uv-cache-*"))
    for name, data in WEIGHTS.items():
        assert (models / "fake-weights" / name).read_bytes() == data
    # uv runs only from the pinned, hash-checked list and never resolves anything else.
    args = (uv_dir / "uv-args.log").read_text()
    for needed in ("--require-hashes", "--no-deps", "--only-binary", "--target", "--compile-bytecode"):
        assert needed in args
    item = next(i for i in await manager.list_models() if i["id"] == "breeze-tts-2")
    assert item["installed"] and item["verified"] and item["can_register"] and item["license"]["accepted"]
    assert item["install_bytes"] > item["weights_bytes"] > 0 and item["kind"] == "tts"
    state = manager._tts_state()
    record = state["runtimes"][recipe["id"]]
    tts_runtime.verify_runtime(models, recipe, record, deep=True)
    assert record["manifest_sha256"] == tts_runtime.manifest_digest(runtime) and record["ino"] == (runtime.lstat().st_ino)
    assert state["staging"] == {} and state["publishing"] == {}  # nothing left half-done
    assert [p.name for p in models.iterdir() if p.name.startswith(".speechdock-tts-")] == []
    weights = state["weights"]["breeze-tts-2"]
    assert weights["dir"]["ino"] == (models / "fake-weights").lstat().st_ino and len(weights["identity"]) == len(WEIGHTS)


async def test_registration_refuses_a_runtime_whose_executable_changed_without_changing_length(tts):
    """The quick check compares sizes; registering must catch the same-length change (and so must refuse to start it)."""
    manager, entry, recipe, models, config, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    program = models / ".runtimes" / recipe["id"] / "python" / "bin" / "python3"
    original = program.read_bytes()
    program.write_bytes(original.replace(b"/bin/sh", b"/bin/zz"))  # same length, different program
    assert program.stat().st_size == len(original)
    manager._verification_cache.clear()
    assert next(i for i in await manager.list_models() if i["id"] == "breeze-tts-2")["can_register"] is True  # the quick check cannot see it
    before = config.read_bytes()
    with pytest.raises(ModelError) as refused:
        await manager.register("breeze-tts-2", confirm_reload=True)
    assert refused.value.status_code == 503 and "failed its check" in refused.value.message
    assert config.read_bytes() == before and "breeze-tts-2" not in manager._state["registrations"]


async def test_an_extra_file_in_the_runtime_makes_it_unavailable(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    (models / ".runtimes" / recipe["id"] / "site" / "fakepkg" / "extra.py").write_text("")
    manager._verification_cache.clear()
    item = next(i for i in await manager.list_models() if i["id"] == "breeze-tts-2")
    assert item["runtime_ready"] is False and item["can_register"] is False and "extra files" in item["runtime_error"]


async def test_a_damaged_runtime_makes_only_that_model_unavailable_never_the_model_list(tts, monkeypatch):
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    runtime = models / ".runtimes" / recipe["id"]
    # the manifest turned into a folder: reading it is an OS error, not a verdict
    (runtime / "manifest.json").unlink()
    (runtime / "manifest.json").mkdir()
    manager._verification_cache.clear()
    items = await manager.list_models()
    assert next(i for i in items if i["id"] == "breeze-tts-2")["runtime_ready"] is False and any(i["id"] == "tiny" for i in items)
    # the whole runtime folder replaced by a plain file
    shutil.rmtree(runtime)
    runtime.write_text("not a folder")
    manager._verification_cache.clear()
    items = await manager.list_models()
    assert next(i for i in items if i["id"] == "breeze-tts-2")["can_register"] is False and any(i["id"] == "tiny" for i in items)
    # and even a bug while reading a speech model cannot take the speech-to-text models down
    def broken(*args):
        raise RuntimeError("boom")
    monkeypatch.setattr(manager, "tts_item", broken)
    items = await manager.list_models()
    assert any(i["id"] == "tiny" for i in items) and not any(i["id"] == "breeze-tts-2" for i in items)


async def test_wrong_checksum_never_publishes_a_runtime_or_weights(tts, monkeypatch):
    manager, entry, recipe, models, _, _, _, _ = tts
    bad = dict(recipe, python=dict(recipe["python"], sha256="0" * 64))
    monkeypatch.setitem(tts_runtimes.RUNTIMES, "breeze-tts", bad)
    await manager.install("breeze-tts-2", accept_license=True)
    record = await finished(manager)
    assert record["status"] == "failed" and "checksum" in record["error"]
    assert not (models / ".runtimes" / recipe["id"]).exists()
    assert not list((models / ".runtimes").glob(".tts-build-*"))
    assert not (models / "fake-weights").exists()


async def test_failed_uv_install_reports_the_reason_and_a_retry_succeeds(tts):
    manager, entry, recipe, models, _, uv_dir, _, _ = tts
    (uv_dir / "uv-fail").write_text("")
    await manager.install("breeze-tts-2", accept_license=True)
    record = await finished(manager)
    assert record["status"] == "failed" and "no matching distribution" in record["error"]
    assert not (models / ".runtimes" / recipe["id"]).exists()
    assert not list((models / ".runtimes").glob(".tts-build-*"))
    (uv_dir / "uv-fail").unlink()
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"


async def test_corrupt_weights_download_is_discarded_and_resumes_from_good_files(tts, served):
    manager, entry, _, models, _, _, _, handler = tts
    original = handler.files["/w/config.json"]
    handler.files["/w/config.json"] = b'{"a": 2}'  # same size, wrong bytes
    await manager.install("breeze-tts-2", accept_license=True)
    record = await finished(manager)
    assert record["status"] == "failed" and "config.json" in record["error"]
    assert not (models / "fake-weights").exists()
    handler.files["/w/config.json"] = original
    handler.requests.clear()
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    assert (models / "fake-weights" / "config.json").read_bytes() == original


BIG = "sub/model.safetensors"


def seed_stage(manager, models, entry, part=None, whole=None, record=True):
    """A working folder like an interrupted install leaves: created by SpeechDock and recorded (or not)."""
    rec = tts_owned.make_private_dir(models, tts_weights.stage_prefix(entry))
    if record:
        manager._journal(f"staging/weights:{entry['id']}", rec)
    stage = models / rec["name"]
    (stage / "sub").mkdir(mode=0o700)
    if part is not None:
        (stage / (BIG + ".part")).write_bytes(part)
    if whole is not None:
        (stage / BIG).write_bytes(whole)
    return stage


async def test_a_partial_download_resumes_from_exactly_the_bytes_it_has(tts):
    manager, entry, _, models, _, _, _, handler = tts
    seed_stage(manager, models, entry, part=WEIGHTS[BIG][:100])
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    assert (models / "fake-weights" / BIG).read_bytes() == WEIGHTS[BIG]
    assert [r for r in handler.ranges if r[0] == f"/w/{BIG}"] == [(f"/w/{BIG}", "bytes=100-")]


async def test_a_complete_partial_is_checked_here_and_never_asked_for_again(tts):
    manager, entry, _, models, _, _, _, handler = tts
    seed_stage(manager, models, entry, part=WEIGHTS[BIG])  # every byte already there, only the rename was missing
    handler.range_status = 416  # a server that cannot answer a range from the very end
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    assert (models / "fake-weights" / BIG).read_bytes() == WEIGHTS[BIG]
    assert f"/w/{BIG}" not in handler.requests and not handler.ranges


async def test_a_complete_but_wrong_partial_is_discarded_and_fetched_again_from_the_start(tts):
    manager, entry, _, models, _, _, _, handler = tts
    seed_stage(manager, models, entry, part=bytes(len(WEIGHTS[BIG])))  # full length, wrong bytes
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    assert (models / "fake-weights" / BIG).read_bytes() == WEIGHTS[BIG]
    assert handler.requests.count(f"/w/{BIG}") == 1 and not handler.ranges


async def test_a_server_that_refuses_the_range_gets_the_file_again_from_the_start(tts):
    manager, entry, _, models, _, _, _, handler = tts
    seed_stage(manager, models, entry, part=bytes(100))  # wrong bytes that the server will not continue
    handler.range_status = 416
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    assert (models / "fake-weights" / BIG).read_bytes() == WEIGHTS[BIG]
    assert handler.ranges == [(f"/w/{BIG}", "bytes=100-")] and handler.requests.count(f"/w/{BIG}") == 2


async def test_only_a_folder_recorded_as_ours_is_resumed_or_touched(tts):
    manager, entry, recipe, models, _, _, _, handler = tts
    stranger = seed_stage(manager, models, entry, part=WEIGHTS[BIG][:100], record=False)  # right look, but nothing recorded it
    (stranger / "note.txt").write_text("not ours")
    predictable = models / ".speechdock-tts-breeze-tts-2"  # the name the old installer used
    predictable.mkdir()
    (predictable / "keep.txt").write_text("not ours either")
    (models / ".runtimes").mkdir()
    build = models / ".runtimes" / f".tts-build-{recipe['id']}"
    build.mkdir()
    (build / "keep.txt").write_text("nor this")
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    assert handler.ranges == []  # the stranger's partial file was not used
    assert (stranger / "note.txt").read_text() == "not ours" and (predictable / "keep.txt").read_text() == "not ours either"
    assert (build / "keep.txt").read_text() == "nor this"


async def test_a_linked_runtimes_folder_is_refused_and_nothing_is_written_through_it(tts, tmp_path):
    manager, entry, recipe, models, _, _, _, _ = tts
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (models / ".runtimes").symlink_to(elsewhere, target_is_directory=True)
    await manager.install("breeze-tts-2", accept_license=True)
    record = await finished(manager)
    assert record["status"] == "failed" and "plain folder" in record["error"]
    assert list(elsewhere.iterdir()) == []


async def test_a_partial_file_that_is_a_link_is_never_followed(tts, tmp_path):
    manager, entry, _, models, _, _, _, _ = tts
    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    stage = seed_stage(manager, models, entry)
    (stage / (BIG + ".part")).symlink_to(victim)
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    assert victim.read_text() == "precious"
    assert (models / "fake-weights" / BIG).read_bytes() == WEIGHTS[BIG]


async def test_the_space_needed_counts_only_what_is_left_to_install(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    approx = recipe["approx"]
    full = approx["python_bytes"] + approx["download_bytes"] + approx["installed_bytes"] + approx["source_bytes"] + entry["size_bytes"]
    assert manager.tts_space_needed(entry, recipe) == full
    seed_stage(manager, models, entry, part=WEIGHTS[BIG][:100])
    assert manager.tts_space_needed(entry, recipe) == full - 100
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    assert manager.tts_space_needed(entry, recipe) == 0  # a finished install needs nothing more


async def test_cancel_stops_the_install_keeps_only_recorded_working_folders_and_a_retry_finishes_and_tidies(tts):
    manager, entry, recipe, models, _, uv_dir, _, _ = tts
    slow = uv_dir / "uv"
    good = slow.read_text()
    slow.write_text(good.replace('echo "$@"', "sleep 30; echo \"$@\""))
    await manager.install("breeze-tts-2", accept_license=True)
    async with asyncio.timeout(10):
        while (await manager.downloads())[0]["phase"] != "runtime" or not list((models / ".runtimes").glob(".uv-cache-*")):
            await asyncio.sleep(0.05)
    await manager.cancel_download("breeze-tts-2")
    record = await finished(manager)
    assert record["status"] == "cancelled"
    assert not (models / ".runtimes" / recipe["id"]).exists() and not (models / "fake-weights").exists()
    left = manager._tts_state()["staging"][f"runtime:{recipe['id']}"]
    assert (models / ".runtimes" / left["stage"]["name"]).is_dir()  # kept, recorded, so the retry can start from it
    slow.write_text(good)
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    assert not list((models / ".runtimes").glob(".tts-build-*")) and not list((models / ".runtimes").glob(".uv-cache-*"))
    assert manager._tts_state()["staging"] == {}


async def test_delete_removes_weights_and_runtime_and_nothing_else(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    stranger = models / "operators-own-model.bin"
    stranger.write_bytes(b"theirs")
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    with pytest.raises(ModelError):
        await manager.delete("breeze-tts-2", confirm=False)
    result = await manager.delete("breeze-tts-2", confirm=True)
    assert result["deleted"] and result["runtime_removed"]
    assert not (models / "fake-weights").exists() and not (models / ".runtimes" / recipe["id"]).exists()
    assert stranger.read_bytes() == b"theirs"
    item = next(i for i in await manager.list_models() if i["id"] == "breeze-tts-2")
    assert not item["installed"] and item["license"]["accepted"] is False


async def test_delete_refuses_a_folder_with_files_it_does_not_own(tts):
    manager, entry, _, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    (models / "fake-weights" / "notes.txt").write_text("mine")
    with pytest.raises(ModelError):
        await manager.delete("breeze-tts-2", confirm=True)
    assert (models / "fake-weights" / "notes.txt").read_text() == "mine"
    assert (models / "fake-weights" / "config.json").is_file()


async def test_existing_unowned_folders_are_refused_never_adopted_overwritten_or_deleted(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    (models / "fake-weights").mkdir()
    (models / "fake-weights" / "keep.txt").write_text("theirs")
    with pytest.raises(ModelError) as refused:
        await manager.install("breeze-tts-2", accept_license=True)
    assert refused.value.status_code == 409 and "not put there by SpeechDock" in refused.value.message
    assert (models / "fake-weights" / "keep.txt").read_text() == "theirs"
    with pytest.raises(ModelError) as nothing:
        await manager.delete("breeze-tts-2", confirm=True)
    assert nothing.value.status_code == 409 and (models / "fake-weights" / "keep.txt").exists()
    shutil.rmtree(models / "fake-weights")
    (models / ".runtimes" / recipe["id"]).mkdir(parents=True)
    (models / ".runtimes" / recipe["id"] / "keep.txt").write_text("theirs")
    with pytest.raises(ModelError) as runtime:
        await manager.install("breeze-tts-2", accept_license=True)
    assert runtime.value.status_code == 409 and "runtime folder" in runtime.value.message
    assert (models / ".runtimes" / recipe["id"] / "keep.txt").read_text() == "theirs"


async def test_an_identical_looking_install_that_speechdock_did_not_make_is_not_adopted(tts):
    """Even a byte-perfect copy of a good install (for example one made by hand) stays foreign until SpeechDock installs it itself."""
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    state = manager._tts_state()
    state["runtimes"].clear()
    state["weights"].clear()
    manager._save()
    manager._verification_cache.clear()
    item = next(i for i in await manager.list_models() if i["id"] == "breeze-tts-2")
    assert item["installed"] is False and item["can_register"] is False and item["runtime_ready"] is False
    with pytest.raises(ModelError) as refused:
        await manager.install("breeze-tts-2", accept_license=True)
    assert refused.value.status_code == 409
    with pytest.raises(ModelError) as register:
        await manager.register("breeze-tts-2", confirm_reload=True)
    assert register.value.status_code in (409, 503)
    with pytest.raises(ModelError):
        await manager.delete("breeze-tts-2", confirm=True)
    assert (models / "fake-weights" / "config.json").is_file() and (models / ".runtimes" / recipe["id"]).is_dir()


async def test_a_replaced_folder_with_the_same_name_is_not_the_recorded_install(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    moved = models / "moved-away"
    (models / "fake-weights").rename(moved)
    shutil.copytree(moved, models / "fake-weights")  # same names and bytes, but a different folder
    assert manager._tts_weights_status(entry) is False
    with pytest.raises(ModelError):
        await manager.delete("breeze-tts-2", confirm=True)
    assert (models / "fake-weights" / "config.json").is_file()


async def test_delete_refuses_changed_files_and_proves_both_trees_before_touching_either(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    runtime = models / ".runtimes" / recipe["id"]
    (runtime / "site" / "fakepkg" / "extra.py").write_text("")  # the runtime changed: weights are intact, but nothing may be removed
    with pytest.raises(ModelError) as refused:
        await manager.delete("breeze-tts-2", confirm=True)
    assert refused.value.status_code == 409 and "nothing was deleted" in refused.value.message
    assert (models / "fake-weights" / "config.json").is_file() and runtime.is_dir()
    (runtime / "site" / "fakepkg" / "extra.py").unlink()
    config = models / "fake-weights" / "config.json"
    config.write_bytes(config.read_bytes().replace(b"1", b"2"))  # same length: a changed weights file
    with pytest.raises(ModelError) as changed:
        await manager.delete("breeze-tts-2", confirm=True)
    assert "changed" in changed.value.message and config.is_file() and runtime.is_dir()


async def test_delete_refuses_a_runtime_file_replaced_by_one_of_the_same_size_and_date(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    runtime = models / ".runtimes" / recipe["id"]
    target = next(p for p in (runtime / "site").rglob("*") if p.is_file() and not p.is_symlink() and p.stat().st_size > 0)
    info = target.stat()
    target.write_bytes(bytes((b + 1) % 256 for b in target.read_bytes()))  # same length ...
    os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))  # ... and the same date
    with pytest.raises(ModelError) as refused:
        await manager.delete("breeze-tts-2", confirm=True)
    assert refused.value.status_code == 409 and "nothing was deleted" in refused.value.message
    assert target.is_file() and (models / "fake-weights" / "config.json").is_file()


async def test_delete_refuses_extra_files_even_inside_a_pycache_folder(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    runtime = models / ".runtimes" / recipe["id"]
    cache = runtime / "site" / "fakepkg" / "__pycache__"
    cache.mkdir(exist_ok=True)
    (cache / "somebody-elses.cpython-312.pyc").write_bytes(b"not ours")
    with pytest.raises(ModelError) as refused:
        await manager.delete("breeze-tts-2", confirm=True)
    assert refused.value.status_code == 409 and (cache / "somebody-elses.cpython-312.pyc").is_file()
    assert (models / "fake-weights" / "config.json").is_file()


async def test_a_restart_never_adopts_a_runtime_whose_manifest_changed_after_it_was_renamed(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    state = manager._tts_state()
    path = models / ".runtimes" / recipe["id"]
    journalled = {"stage": tts_owned.record_of(path), "final": recipe["id"], "manifest_sha256": tts_runtime.manifest_digest(path)}
    state["runtimes"].clear()
    state["publishing"][f"runtime:{recipe['id']}"] = journalled
    (path / "manifest.json").write_text((path / "manifest.json").read_text() + "\n")  # changed between the rename and the restart
    manager.tts_recover()
    assert state["runtimes"] == {} and state["publishing"] == {}  # not adopted, journal settled
    assert path.is_dir()  # and not removed: it is not proven to be ours alone


async def test_a_restart_that_cannot_read_the_folder_yet_keeps_the_journal_and_adopts_it_on_the_next_try(tts, monkeypatch):
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    state = manager._tts_state()
    path = models / ".runtimes" / recipe["id"]
    state["runtimes"].clear()
    key = f"runtime:{recipe['id']}"
    state["publishing"][key] = {"stage": tts_owned.record_of(path), "final": recipe["id"], "manifest_sha256": tts_runtime.manifest_digest(path)}
    real = tts_runtime.runtime_record

    def unreadable(*args, **kwargs):
        raise tts_runtime.RuntimeUnreadable("could not be read right now")
    monkeypatch.setattr(tts_runtime, "runtime_record", unreadable)
    manager.tts_recover()
    assert key in state["publishing"] and state["runtimes"] == {}  # a temporary error is not a verdict
    monkeypatch.setattr(tts_runtime, "runtime_record", real)
    manager.tts_recover()
    assert state["publishing"] == {} and recipe["id"] in state["runtimes"]


async def test_a_restart_adopts_weights_only_when_every_file_still_matches_its_checksum(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    state = manager._tts_state()
    stage = tts_owned.record_of(models / "fake-weights")
    state["weights"].clear()
    state["publishing"]["weights:breeze-tts-2"] = {"stage": stage, "final": "fake-weights"}
    config = models / "fake-weights" / "config.json"
    config.write_bytes(config.read_bytes().replace(b"1", b"2"))  # same size, different bytes
    manager.tts_recover()
    assert state["weights"] == {} and state["publishing"] == {} and config.is_file()  # refused, and left alone


async def test_cancelling_during_publication_still_records_what_was_renamed_and_a_retry_works(tts, monkeypatch):
    manager, entry, recipe, models, _, _, _, _ = tts
    real = tts_runtime.publish_runtime

    def slow_publish(*args, **kwargs):
        time.sleep(0.5)
        return real(*args, **kwargs)
    monkeypatch.setattr(tts_runtime, "publish_runtime", slow_publish)
    await manager.install("breeze-tts-2", accept_license=True)
    key = f"runtime:{recipe['id']}"
    async with asyncio.timeout(20):
        while key not in manager._tts_state()["publishing"]:
            await asyncio.sleep(0.01)
    await manager.cancel_download("breeze-tts-2")  # the rename is under way
    assert (await finished(manager))["status"] == "cancelled"
    state = manager._tts_state()
    assert recipe["id"] in state["runtimes"] and key not in state["publishing"] and key not in state["staging"]
    assert (models / ".runtimes" / recipe["id"]).is_dir() and not list((models / ".runtimes").glob(".uv-cache-*"))
    monkeypatch.setattr(tts_runtime, "publish_runtime", real)
    await manager.install("breeze-tts-2", accept_license=True)  # at once, with nothing left over to collide with
    assert (await finished(manager))["status"] == "complete"


async def test_the_build_cache_is_removed_before_its_record_is_forgotten(tts, monkeypatch):
    manager, entry, recipe, models, _, _, _, _ = tts
    real = tts_owned.remove_dir

    def failing(root, rec):
        if rec and str(rec.get("name", "")).startswith(".uv-cache"):
            raise OSError("disk trouble")
        return real(root, rec)
    monkeypatch.setattr(tts_owned, "remove_dir", failing)
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "failed"
    key = f"runtime:{recipe['id']}"
    state = manager._tts_state()
    cache = state["staging"][key]["cache"]  # still on record, so the leftover can be found and removed
    assert (models / ".runtimes" / cache["name"]).is_dir()
    monkeypatch.setattr(tts_owned, "remove_dir", real)
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    assert not list((models / ".runtimes").glob(".uv-cache-*")) and manager._tts_state()["staging"] == {}


async def test_discarding_a_partial_install_removes_only_what_was_recorded(tts):
    manager, entry, recipe, models, _, uv_dir, _, _ = tts
    slow = uv_dir / "uv"
    good = slow.read_text()
    slow.write_text(good.replace('echo "$@"', "sleep 30; echo \"$@\""))
    await manager.install("breeze-tts-2", accept_license=True)
    async with asyncio.timeout(10):
        while (await manager.downloads())[0]["phase"] != "runtime" or not list((models / ".runtimes").glob(".uv-cache-*")):
            await asyncio.sleep(0.05)
    await manager.cancel_download("breeze-tts-2")
    assert (await finished(manager))["status"] == "cancelled"
    (models / ".runtimes" / "somebody-elses-folder").mkdir()
    item = next(i for i in await manager.list_models() if i["id"] == "breeze-tts-2")
    assert item["partial"] is True and item["installed"] is False
    with pytest.raises(ModelError):
        await manager.discard("breeze-tts-2", confirm=False)
    assert (await manager.discard("breeze-tts-2", confirm=True))["discarded"] is True
    assert sorted(p.name for p in (models / ".runtimes").iterdir()) == ["somebody-elses-folder"]
    assert manager._tts_state()["staging"] == {}
    item = next(i for i in await manager.list_models() if i["id"] == "breeze-tts-2")
    assert item["partial"] is False
    with pytest.raises(ModelError) as nothing:
        await manager.discard("breeze-tts-2", confirm=True)
    assert nothing.value.status_code == 409


async def test_discarding_removes_a_finished_runtime_when_the_weights_never_finished_and_refuses_a_complete_install(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    with pytest.raises(ModelError) as complete:
        await manager.discard("breeze-tts-2", confirm=True)
    assert complete.value.status_code == 409 and (models / ".runtimes" / recipe["id"]).is_dir()
    state = manager._tts_state()
    shutil.rmtree(models / "fake-weights")
    state["weights"].clear()
    item = next(i for i in await manager.list_models() if i["id"] == "breeze-tts-2")
    assert item["partial"] is True
    await manager.discard("breeze-tts-2", confirm=True)
    assert not (models / ".runtimes" / recipe["id"]).exists() and state["runtimes"] == {}


async def test_delete_fails_closed_when_the_engine_cannot_be_asked(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    manager.settings_provider = lambda: {"engine_url": "http://127.0.0.1:9"}  # nothing listens there
    with pytest.raises(ModelError) as refused:
        await manager.delete("breeze-tts-2", confirm=True)
    assert refused.value.status_code == 409 and "cannot be reached" in refused.value.message
    assert (models / "fake-weights" / "config.json").is_file() and (models / ".runtimes" / recipe["id"]).is_dir()


async def test_a_restart_in_the_middle_of_publishing_finishes_only_what_it_was_building(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    state = manager._tts_state()
    stage_weights = tts_owned.record_of(models / "fake-weights")
    stage_runtime = tts_owned.record_of(models / ".runtimes" / recipe["id"])
    state["weights"].clear()
    state["runtimes"].clear()  # the crash came after the rename and before the record was written
    digest = tts_runtime.manifest_digest(models / ".runtimes" / recipe["id"])
    state["publishing"]["weights:breeze-tts-2"] = {"stage": stage_weights, "final": "fake-weights"}
    state["publishing"][f"runtime:{recipe['id']}"] = {"stage": stage_runtime, "final": recipe["id"], "manifest_sha256": digest}
    manager.tts_recover()
    manager._verification_cache.clear()
    item = next(i for i in await manager.list_models() if i["id"] == "breeze-tts-2")
    assert item["installed"] and item["verified"] and manager._tts_state()["publishing"] == {}


async def test_a_restart_never_adopts_a_folder_that_is_not_the_one_being_published(tts):
    manager, entry, recipe, models, _, _, _, _ = tts
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    state = manager._tts_state()
    elsewhere = tts_owned.make_private_dir(models, ".speechdock-tts-other-")
    state["weights"].clear()
    state["runtimes"].clear()
    state["publishing"]["weights:breeze-tts-2"] = {"stage": elsewhere, "final": "fake-weights"}  # a different inode than the final folder
    state["publishing"][f"runtime:{recipe['id']}"] = {"stage": elsewhere, "final": recipe["id"]}
    manager.tts_recover()
    assert state["weights"] == {} and state["runtimes"] == {} and state["publishing"] == {}
    assert (models / "fake-weights").is_dir() and (models / ".runtimes" / recipe["id"]).is_dir()  # and nothing was removed either


def test_registration_entry_for_a_speech_model_carries_its_own_launch_and_guard(tts):
    manager, entry, recipe, *_ = tts
    definition = manager.tts_definition(entry)
    assert definition["ttl"] == 300 and definition["checkEndpoint"] == "/health"
    assert definition["proxy"] == "http://127.0.0.1:${PORT}" and definition["name"] == entry["name"]
    assert "PYTHONPATH=/models/whisper/speechdock/.runtimes/fake-tts-rt/site:/models/whisper/speechdock/.runtimes/fake-tts-rt/src" in definition["env"]
    cmd = definition["cmd"]
    assert f'"$F" -lt {entry["free_mib"]}' in cmd and "nvidia-smi" in cmd  # the free-memory guard
    assert "env -u LD_LIBRARY_PATH" in cmd and '--port "${PORT}"' in cmd
    assert "/models/whisper/speechdock/fake-weights" in cmd and "mkdir -p /tmp/fake-tts/home /tmp/fake-tts/cache" in cmd
    assert manager.tts_group("m", warm=False) == {"swap": True, "exclusive": False, "persistent": False, "members": ["m"]}
    assert manager.tts_group("m", warm=True)["persistent"] is True


async def test_registering_a_speech_model_leaves_every_other_entry_alone(tts):
    manager, entry, recipe, models, config, _, validator, _ = tts
    if not validator:
        pytest.skip("Set SPDOCK_TEST_LLAMA_VALIDATOR to the official llama-swap binary")
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    await manager.register("breeze-tts-2", confirm_reload=True)
    parsed = YAML().load(config.read_text())
    original = YAML().load(CONFIG)
    assert "# Keep the operator's comments" in config.read_text()
    for name, model in original["models"].items():
        assert parsed["models"][name] == model
    assert parsed["groups"]["daily"] == original["groups"]["daily"]
    model = parsed["models"][entry["model_id"]]
    assert model["ttl"] == 300 and model["checkEndpoint"] == "/health"
    group = parsed["groups"][f"speechdock-tts-{entry['id']}"]
    assert group["exclusive"] is False and list(group["members"]) == [entry["model_id"]]
    assert manager.tts_releasable() == [entry["model_id"]]
    with pytest.raises(ModelError):
        await manager.delete("breeze-tts-2", confirm=True)  # registered: refused
    await manager.unregister("breeze-tts-2", confirm_reload=True)
    parsed = YAML().load(config.read_text())
    assert entry["model_id"] not in parsed["models"] and f"speechdock-tts-{entry['id']}" not in parsed["groups"]
    assert parsed["models"] == original["models"]
    assert manager.tts_releasable() == []


def test_recipe_pins_are_complete_and_the_bundled_files_match():
    recipe = tts_runtimes.RUNTIMES["breeze-tts"]
    assert len(recipe["python"]["sha256"]) == 64 and len(recipe["source"]["sha256"]) == 64
    assert tts_runtime.requirements_file(recipe).is_file()  # raises when the bundled list does not match its pin
    assert "--require-hashes" not in recipe["requirements"]["uv_args"]  # fixed in the installer, not optional
    entry = TTS_CATALOG["breeze-tts-2"]
    assert all(len(f["sha256"]) == 64 and f["size_bytes"] > 0 and f["url"].startswith("https://huggingface.co/") and entry["weights"]["revision"] in f["url"]
               for f in entry["weights"]["files"])
    assert hashlib.sha256((DATA_DIR / BREEZE_LICENSE["file"]).read_bytes()).hexdigest() == BREEZE_LICENSE["sha256"]
    # "5(c)": the licence says no imitating a real person without consent; the summary must say it.
    assert any("real person" in line for line in BREEZE_LICENSE["summary"])


def test_speech_to_text_entries_are_written_exactly_as_before(tts):
    """The same text a 0.6.x SpeechDock wrote for a Whisper model: adding speech models must not change it."""
    manager = tts[0]
    assert manager._definition(CATALOG["tiny"]) == {
        "name": "Whisper tiny",
        "cmd": ("sh -c 'F=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d \" \" ); "
                "case \"$F\" in \"\"|*[!0-9]*) echo \"GPU memory unavailable\" >&2; exit 1;; esac; "
                "if [ \"$F\" -lt 2048 ]; then echo \"Insufficient GPU memory\" >&2; exit 1; fi; "
                "exec whisper-server --host 127.0.0.1 --port \"${PORT}\" -m /models/whisper/speechdock/ggml-tiny.bin "
                "--request-path /v1 --inference-path /audio/transcriptions --language auto'"),
        "proxy": "http://127.0.0.1:${PORT}", "checkEndpoint": "/v1/health", "ttl": 180,
    }


def test_the_start_guard_says_what_it_found_on_stderr_and_writes_nothing(tts, tmp_path):
    manager, entry, recipe, models, _, _, _, _ = tts
    assert entry["free_mib"] == TTS_CATALOG["breeze-tts-2"]["free_mib"] and entry["free_mib"] > 8752  # the measured peak, plus a margin
    manager.engine_dir = str(models)  # the engine sees the same folder under this name
    (models / ".runtimes").mkdir()
    cmd = manager.tts_definition(entry)["cmd"]
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    smi = bin_dir / "nvidia-smi"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "PORT": "1"}
    before = sorted(p.name for p in models.rglob("*"))

    def start(free):
        smi.write_text(f"#!/bin/sh\necho ' {free} '\n")
        smi.chmod(0o755)
        return subprocess.run(cmd, shell=True, env=env, capture_output=True, text=True)

    short = start(entry["free_mib"] - 1)
    assert short.returncode == 1 and f"Insufficient GPU memory: {entry['free_mib'] - 1} MiB free, {entry['free_mib']} MiB needed" in short.stderr
    start(entry["free_mib"])  # enough: the guard passes (the fake runtime then fails to exec, which is not its business)
    assert sorted(p.name for p in models.rglob("*")) == before  # no note file or anything else is written


@pytest.fixture
def validator_ok(tts, tmp_path):
    script = tmp_path / "validator-ok"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    tts[0].validator = script
    return script


async def test_only_a_model_entry_speechdock_registered_and_the_engine_still_reports_may_be_unloaded(tts, validator_ok):
    manager, entry, recipe, models, config, _, _, _ = tts
    assert await manager.tts_unload_allowed(entry["model_id"]) is False  # not registered by us
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    await manager.register("breeze-tts-2", confirm_reload=True)
    assert await manager.tts_unload_allowed(entry["model_id"]) is True
    config.write_text(config.read_text().replace("speechdock_revision: ", "speechdock_revision: changed-"))  # someone else replaced the entry
    assert await manager.tts_unload_allowed(entry["model_id"]) is False
    assert await manager.tts_unload_allowed("whisper-large-v3-turbo") is False


STT_CONFIG = """# llama-swap for the house. Comments and layout belong to the operator.
healthCheckTimeout: 300
logLevel: info

models:
  # speech to text
  whisper-large-v3-turbo:
    cmd: whisper-server --host 127.0.0.1 --port ${PORT} -m /models/whisper/ggml-large-v3-turbo.bin
    proxy: "http://127.0.0.1:${PORT}"   # quoted on purpose
    checkEndpoint: /v1/health
    ttl: 0

  whisper-small:
    cmd: |
      whisper-server --host 127.0.0.1
        --port ${PORT} -m /models/whisper/ggml-small.bin
    proxy: 'http://127.0.0.1:${PORT}'
    ttl: 600
    aliases: [small, whisper-1]

  parakeet:
    cmd: crispasr --server --port ${PORT}
    env:
      - "HF_HOME=/models/hf"
      - LD_LIBRARY_PATH=/usr/lib
    ttl: 300
  tiny-en: {cmd: "whisper-server --port ${PORT} -m /m/tiny.en.bin", ttl: 60}
  medium:
    cmd: whisper-server --port ${PORT} -m /models/whisper/ggml-medium.bin
    ttl: 180
    filters:
      strip_params: "temperature, top_p"


  # a trailing comment block that belongs to the operator
  base-en:
    cmd: whisper-server --port ${PORT} -m /models/whisper/ggml-base.en.bin
    ttl: 180
  canary:
    cmd: canary --port ${PORT}
    ttl: 0
    metadata: {owner: "me", note: x}
groups:
  daily:
    swap: false
    exclusive: true
    members: [whisper-large-v3-turbo, whisper-small]
  night:
    swap: true
    members:
      - parakeet
      - medium
"""

STT_NAMES = ["whisper-large-v3-turbo", "whisper-small", "parakeet", "tiny-en", "medium", "base-en", "canary"]


def model_blocks(text):
    """The exact bytes of every top-level model entry (from its key line to the line before the next key)."""
    lines = text.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.startswith("models:")) + 1
    end = next(i for i, line in enumerate(lines) if i > start and line and not line[0].isspace() and not line.startswith("#"))
    keys = [i for i in range(start, end) if lines[i].startswith("  ") and not lines[i].startswith("   ") and not lines[i].lstrip().startswith("#")]
    blocks = {}
    for n, first in enumerate(keys):
        stop = keys[n + 1] if n + 1 < len(keys) else end
        blocks[lines[first].split(":")[0].strip()] = "".join(lines[first:stop])
    return blocks


async def test_registering_and_unregistering_a_speech_model_leaves_all_seven_speech_to_text_entries_byte_for_byte(tts, validator_ok):
    manager, entry, recipe, models, config, _, _, _ = tts
    config.write_text(STT_CONFIG)
    original = model_blocks(STT_CONFIG)
    assert list(original) == STT_NAMES
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    await manager.register("breeze-tts-2", confirm_reload=True)
    registered = config.read_text()
    after = model_blocks(registered)
    assert entry["model_id"] in after
    for name in STT_NAMES:
        assert after[name].encode() == original[name].encode(), name  # bytes, not parsed values
    assert registered.startswith(STT_CONFIG.split("models:")[0]) and "night:\n    swap: true\n    members:\n      - parakeet\n      - medium\n" in registered
    await manager.unregister("breeze-tts-2", confirm_reload=True)
    assert config.read_text() == STT_CONFIG  # back to exactly what it was


async def test_registering_into_a_file_written_by_the_previous_release_works_and_unregistering_restores_its_bytes(tts, validator_ok):
    from tests.test_llama_yaml import LONG_CMD, written_by_082
    manager, entry, recipe, models, config, _, _, _ = tts
    original = written_by_082({"parakeet": {"name": "Parakeet", "cmd": LONG_CMD, "ttl": 180}, "tiny": {"name": "Tiny", "cmd": LONG_CMD + " --tiny", "ttl": 180}},
                              {"daily": {"swap": True, "exclusive": True, "persistent": False, "members": ["parakeet"]}})
    assert any(line.startswith("    ") and "--convert" in line and not line.lstrip().startswith("cmd:") for line in original.splitlines())  # wrapped by the old writer
    config.write_text(original)
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    await manager.register("breeze-tts-2", confirm_reload=True)
    registered = config.read_text()
    assert entry["model_id"] in registered and all(line in registered.splitlines() for line in original.splitlines())
    await manager.unregister("breeze-tts-2", confirm_reload=True)
    assert config.read_text() == original


async def test_a_file_with_odd_spacing_is_edited_and_only_the_owned_lines_change(tts, validator_ok):
    manager, entry, recipe, models, config, _, _, _ = tts
    odd = CONFIG.replace("    ttl: 0\n", "    ttl:    0\n")
    config.write_text(odd)
    await manager.install("breeze-tts-2", accept_license=True)
    assert (await finished(manager))["status"] == "complete"
    await manager.register("breeze-tts-2", confirm_reload=True)
    assert "    ttl:    0\n" in config.read_text()
    await manager.unregister("breeze-tts-2", confirm_reload=True)
    assert config.read_text() == odd
