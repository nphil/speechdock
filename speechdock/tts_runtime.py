"""Install, verify and remove the pinned runtime that serves a text-to-speech model.

The runtime is a private Python plus packages plus source, built from hash-checked inputs with
``uv`` into a private working folder on the owned model mount (created by SpeechDock, its inode recorded
before use), then renamed into place. A half-built runtime is never visible under its final name, nothing
outside the owned ``.runtimes`` folder is touched, and a folder that is not recorded as SpeechDock's is never
adopted, verified against its own manifest, or deleted.
"""

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from . import tts_owned
from .tts_catalog import DATA_DIR

BUILD_PREFIX = ".tts-build-"
CACHE_PREFIX = ".uv-cache-"
_ID = re.compile(r"[a-z0-9][a-z0-9.-]{2,63}")


class RuntimeBuildError(Exception):
    """A runtime could not be installed or no longer matches its recorded files."""


class RuntimeUnreadable(RuntimeBuildError):
    """The runtime folder could not be read right now (an I/O or permission error): not proof that it is wrong."""


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recipe_fingerprint(recipe):
    """Changes whenever any pin changes, so an older install is never taken for the new one."""
    body = json.dumps({k: v for k, v in recipe.items() if k != "approx"}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def runtimes_root(models_dir):
    return Path(models_dir) / ".runtimes"


def runtime_path(models_dir, recipe):
    if not _ID.fullmatch(recipe["id"]):
        raise RuntimeBuildError("Unsafe runtime name")
    return runtimes_root(models_dir) / recipe["id"]


def requirements_file(recipe):
    path = DATA_DIR / recipe["requirements"]["file"]
    if _sha256_file(path) != recipe["requirements"]["sha256"]:
        raise RuntimeBuildError("The bundled package list does not match its pinned checksum")
    return path


def _raise(error):
    raise error


def _tree_bytes(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def _fetch(url, destination, size, sha256, progress, cancelled):
    """Download one pinned file; it is kept only when size and checksum both match."""
    parsed = urlsplit(url)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise RuntimeBuildError("Unsupported download address")
    digest = hashlib.sha256()
    received = 0
    try:
        with httpx.Client(timeout=httpx.Timeout(60, connect=15), follow_redirects=True, max_redirects=5) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                if parsed.scheme == "https" and any(urlsplit(str(r.url)).scheme != "https" for r in [*response.history, response]):
                    raise RuntimeBuildError("Insecure download redirect refused")
                with open(destination, "wb") as out:
                    for chunk in response.iter_bytes(1024 * 1024):
                        if cancelled.is_set():
                            raise RuntimeBuildError("Cancelled")
                        received += len(chunk)
                        if received > size:
                            raise RuntimeBuildError("A download was larger than expected")
                        digest.update(chunk)
                        out.write(chunk)
                        progress(received)
                    out.flush()
                    os.fsync(out.fileno())
    except httpx.HTTPError as exc:
        raise RuntimeBuildError(f"Could not download {parsed.hostname}: {type(exc).__name__}") from None
    if received != size or digest.hexdigest() != sha256:
        raise RuntimeBuildError("A download failed its size or checksum check")


def _extract(archive, destination, strip):
    """Unpack a tarball with Python's strict 'data' filter (no escaping paths, devices or absolute links)."""
    destination.mkdir()
    with tarfile.open(archive) as tar:
        members = []
        for member in tar.getmembers():
            parts = Path(member.name).parts
            if len(parts) <= strip:
                continue
            member.name = str(Path(*parts[strip:]))
            members.append(member)
        tar.extractall(destination, members=members, filter="data")


def _manifest(root):
    files, links = {}, {}
    for current, dirs, names in os.walk(root):
        dirs.sort()
        for name in sorted(names):
            path = Path(current) / name
            rel = str(path.relative_to(root))
            if rel == "manifest.json":
                continue
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                links[rel] = os.readlink(path)
            elif stat.S_ISREG(info.st_mode):
                files[rel] = [info.st_size, _sha256_file(path)]
        for name in list(dirs):
            path = Path(current) / name
            if path.is_symlink():
                links[str(path.relative_to(root))] = os.readlink(path)
                dirs.remove(name)
    return {"files": files, "links": links}


def checked_root(models_dir, create=False):
    """The ``.runtimes`` folder, which must be a real folder and not a link to somewhere else."""
    try:
        return tts_owned.plain_folder(runtimes_root(models_dir), create=create)
    except tts_owned.OwnershipError:
        raise RuntimeBuildError("The runtime folder is not a plain folder") from None


def build_runtime(recipe, stage, cache, progress, cancelled, uv=None):
    """Blocking. Build the runtime inside ``stage`` (a private folder SpeechDock created and recorded; ``cache`` the same for
    the package cache) and write its manifest there. ``progress(fraction, step)``; ``cancelled`` is a threading.Event.
    Publishing is separate (``publish_runtime``) so the caller can journal it first."""
    stage, cache = Path(stage), Path(cache)
    uv = uv or os.environ.get("SPDOCK_UV") or shutil.which("uv")
    if not uv:
        raise RuntimeBuildError("The uv installer is missing from this SpeechDock image")
    requirements = requirements_file(recipe)
    approx = recipe["approx"]
    total = approx["python_bytes"] + approx["download_bytes"] + approx["installed_bytes"] + approx["source_bytes"]
    done = {"base": 0}

    def report(extra, step):
        progress(min(0.99, (done["base"] + extra) / total), step)

    python = recipe["python"]
    archive = stage / "python.tar.gz"
    report(0, "Downloading Python")
    _fetch(python["url"], archive, python["size_bytes"], python["sha256"],
           lambda n: report(n, "Downloading Python"), cancelled)
    _extract(archive, stage / "python", python.get("strip", 1))
    archive.unlink()
    done["base"] += approx["python_bytes"]
    interpreter = stage / "python" / "bin" / "python3"
    if not interpreter.is_file():
        raise RuntimeBuildError("The downloaded Python is not the expected layout")

    site = stage / "site"
    site.mkdir()
    # Everything uv writes besides the packages (its home, data, config and cache folders) goes to the private cache
    # folder, which is removed after the build, so nothing of it can end up inside the published runtime.
    home = cache / "home"
    home.mkdir(exist_ok=True)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home),
           "XDG_DATA_HOME": str(home / "data"), "XDG_CONFIG_HOME": str(home / "config"), "XDG_CACHE_HOME": str(home / "xdg-cache"),
           "UV_CACHE_DIR": str(cache), "UV_PYTHON_DOWNLOADS": "never", "UV_NO_CONFIG": "1",
           "UV_LINK_MODE": "copy", "NO_COLOR": "1"}
    command = [uv, "pip", "install", "--python", str(interpreter), "--target", str(site),
               "--require-hashes", "--no-deps", "--only-binary", ":all:", "--compile-bytecode",
               *recipe["requirements"].get("uv_args", ()), "-r", str(requirements)]
    tail = []
    proc = subprocess.Popen(command, cwd=stage, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def drain():
        for line in proc.stdout:
            tail.append(line.rstrip()[:300])
            del tail[:-6]
    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    while proc.poll() is None:
        if cancelled.is_set():
            proc.kill()
            proc.wait()
            raise RuntimeBuildError("Cancelled")
        report(_tree_bytes(cache) + _tree_bytes(site), "Downloading and installing packages")
        time.sleep(1)
    reader.join(5)
    if proc.returncode:
        raise RuntimeBuildError("Installing the packages failed: " + (" ".join(tail[-2:]) if tail else f"uv exited {proc.returncode}"))
    done["base"] += approx["download_bytes"] + approx["installed_bytes"]

    source = recipe["source"]
    archive = stage / "source.tar.gz"
    report(0, "Downloading the speech engine source")
    _fetch(source["url"], archive, source["size_bytes"], source["sha256"],
           lambda n: report(n, "Downloading the speech engine source"), cancelled)
    _extract(archive, stage / "src", source.get("strip", 1))
    archive.unlink()
    report(0, "Checking the installed files")
    manifest = _manifest(stage)
    manifest.update(recipe_id=recipe["id"], recipe_sha256=recipe_fingerprint(recipe), built_at=int(time.time()))
    (stage / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    if cancelled.is_set():
        raise RuntimeBuildError("Cancelled")


def publish_runtime(models_dir, recipe, stage):
    """Rename the finished build folder to the runtime's final name. Never replaces anything."""
    final = runtime_path(models_dir, recipe)
    if os.path.lexists(final):
        raise RuntimeBuildError("A runtime folder with this name already exists; refusing to overwrite it")
    root = checked_root(models_dir)
    os.rename(stage, final)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def manifest_digest(path):
    return _sha256_file(Path(path) / "manifest.json")


def runtime_record(path, recipe, expected_digest=None):
    """The ownership record of a runtime SpeechDock built: the folder's inode and the digest of its manifest. With
    ``expected_digest`` (the digest taken from the finished build before it was renamed) a manifest that is not exactly that
    one is refused: the record is never made from files that may have changed since."""
    path = Path(path)
    try:
        info = os.lstat(path)
        manifest = json.loads((path / "manifest.json").read_text())
        digest = manifest_digest(path)
        record = {"id": recipe["id"], "recipe_sha256": manifest["recipe_sha256"], "dev": info.st_dev, "ino": info.st_ino,
                  "manifest_sha256": digest,
                  "files": len(manifest["files"]), "bytes": sum(s for s, _ in manifest["files"].values())}
    except (FileNotFoundError, NotADirectoryError):
        raise RuntimeBuildError("The speech runtime folder is missing") from None
    except OSError:
        raise RuntimeUnreadable("The speech runtime folder could not be read") from None
    except (ValueError, KeyError, TypeError):
        raise RuntimeBuildError("The speech runtime's file list is damaged") from None
    if expected_digest is not None and digest != expected_digest:
        raise RuntimeBuildError("The speech runtime's file list is not the one that was built")
    return record


def verify_runtime(models_dir, recipe, record, deep=False):
    """Raise RuntimeBuildError unless the installed runtime is the one SpeechDock built and recorded: the same folder, the
    same manifest, every file and link as the manifest lists (with ``deep``, every file's checksum too). Any trouble reading
    the folder is reported as the runtime being unavailable, never as an unexpected error."""
    path = runtime_path(models_dir, recipe)
    try:
        if not isinstance(record, dict):
            raise RuntimeBuildError("The speech runtime is not one SpeechDock installed")
        info = os.lstat(path)
        if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != (record.get("dev"), record.get("ino")):
            raise RuntimeBuildError("The speech runtime folder is not the one SpeechDock installed")
        if manifest_digest(path) != record.get("manifest_sha256"):
            raise RuntimeBuildError("The speech runtime's file list was changed")
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest.get("recipe_sha256") != recipe_fingerprint(recipe) or record.get("recipe_sha256") != recipe_fingerprint(recipe):
            raise RuntimeBuildError("The installed speech runtime is from a different version")
        expected, links = manifest["files"], manifest["links"]
        seen = set()
        for current, dirs, names in os.walk(path, onerror=_raise):
            for name in (*names, *(d for d in dirs if (Path(current) / d).is_symlink())):
                rel = str((Path(current) / name).relative_to(path))
                if rel == "manifest.json":
                    continue  # nothing else is exempt: the launch command never writes bytecode, so an extra file is not ours
                seen.add(rel)
        if seen != {*expected, *links}:
            raise RuntimeBuildError("The speech runtime has missing or extra files")
        for rel, (size, digest) in expected.items():
            info = (path / rel).lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_size != size:
                raise RuntimeBuildError("The speech runtime has changed files")
            if deep and _sha256_file(path / rel) != digest:
                raise RuntimeBuildError("The speech runtime failed its checksum check")
        for rel, target in links.items():
            if not stat.S_ISLNK((path / rel).lstat().st_mode) or os.readlink(path / rel) != target:
                raise RuntimeBuildError("The speech runtime has changed links")
    except RuntimeBuildError:
        raise
    except (FileNotFoundError, NotADirectoryError, ValueError, KeyError, TypeError):
        raise RuntimeBuildError("The speech runtime is missing or damaged") from None
    except OSError:
        raise RuntimeUnreadable("The speech runtime could not be read right now") from None


def remove_runtime(models_dir, recipe, record):
    """Delete the runtime after ``verify_runtime`` has shown it is the one SpeechDock built (the caller has done so)."""
    path = runtime_path(models_dir, recipe)
    if tts_owned.same_dir(path.parent, {"name": path.name, "dev": record["dev"], "ino": record["ino"]}) is None:
        return False
    shutil.rmtree(path)
    return True


def launch(recipe, runtime_dir, weights_dir):
    """(environment list, argument vector, scratch folders) for llama-swap; ``${PORT}`` is left for llama-swap to fill."""
    def fill(text):
        return text.replace("{runtime}", str(runtime_dir)).replace("{weights}", str(weights_dir))
    spec = recipe["launch"]
    env = [f"{k}={fill(v)}" for k, v in spec["env"].items()]
    return env, [fill(a) for a in spec["argv"]], [fill(d) for d in spec.get("scratch_dirs", ())]
