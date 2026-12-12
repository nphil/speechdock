"""Download, verify and remove the multi-file weights folder of a text-to-speech model.

Files are fetched into a private working folder that SpeechDock created and recorded (continuing partial
files after an interruption), checked against the pinned size and SHA-256, and the whole folder is renamed
into place once every file is verified. SpeechDock only ever resumes, verifies or deletes a folder it can show
it created: the recorded folder inode and file identities, never just the expected name.
"""

import asyncio
import hashlib
import os
import re
import shutil
import stat
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from . import tts_owned

STAGE_PREFIX = ".speechdock-tts-"


class WeightsError(Exception):
    def __init__(self, status_code, message):
        self.status_code = status_code
        self.message = message
        super().__init__(message)


def final_path(models_dir, entry):
    name = entry["weights"]["directory"]
    if Path(name).name != name or name in (".", ".."):
        raise WeightsError(409, "Unsafe model folder name")
    return Path(models_dir) / name


def stage_prefix(entry):
    ident = entry["id"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", ident):
        raise WeightsError(409, "Unsafe model name")
    return f"{STAGE_PREFIX}{ident}-"


def _hash_file(path, limit=None):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        remaining = limit
        while True:
            chunk = f.read(1024 * 1024 if remaining is None else min(1024 * 1024, remaining))
            if not chunk:
                break
            digest.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return digest


def present_files(directory):
    """Relative paths of every regular file below ``directory`` (None when it is not a plain folder)."""
    if directory.is_symlink() or not directory.is_dir():
        return None
    found = set()
    for current, dirs, names in os.walk(directory):
        for name in names:
            found.add(str((Path(current) / name).relative_to(directory)))
        for name in dirs:
            if (Path(current) / name).is_symlink():
                found.add(str((Path(current) / name).relative_to(directory)) + "/")
    return found


def verify_weights(models_dir, entry, deep=True):
    """True only when the folder holds exactly the pinned files, each intact."""
    directory = final_path(models_dir, entry)
    expected = {f["path"]: f for f in entry["weights"]["files"]}
    found = present_files(directory)
    if found is None or found != set(expected):
        return False
    for rel, spec in expected.items():
        info = (directory / rel).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != spec["size_bytes"]:
            return False
        if deep and _hash_file(directory / rel).hexdigest() != spec["sha256"]:
            return False
    return True


def weights_identity(models_dir, entry):
    directory = final_path(models_dir, entry)
    parts = []
    for spec in entry["weights"]["files"]:
        try:
            info = (directory / spec["path"]).lstat()
        except OSError:
            return None
        parts.append((spec["path"], info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return tuple(parts)


def remaining_bytes(stage, entry):
    """Bytes still to download into ``stage`` (None means a fresh folder): what is there counts, whole files and partials."""
    left = 0
    for spec in entry["weights"]["files"]:
        have = 0
        if stage is not None:
            dest = Path(stage) / spec["path"]
            have = tts_owned.plain_file_size(dest) or tts_owned.plain_file_size(dest.with_name(dest.name + ".part")) or 0
        left += max(0, spec["size_bytes"] - have)
    return left


def _folder_below(stage, dest):
    """Create the folders between ``stage`` and ``dest``'s parent one by one, refusing to go through a link."""
    current = Path(stage)
    for part in dest.parent.relative_to(stage).parts:
        current = current / part
        try:
            current.mkdir(mode=0o700)
        except FileExistsError:
            pass
        info = os.lstat(current)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
            raise WeightsError(409, "The download folder holds something that is not a plain folder")


async def download_weights(entry, stage, progress, check_space=True):
    """Fetch every pinned file into ``stage`` (a folder SpeechDock created and recorded). ``progress(received_bytes,
    step_text)`` is called often; raises WeightsError on any failure. Nothing is renamed here."""
    spec_files = entry["weights"]["files"]
    total = sum(f["size_bytes"] for f in spec_files)
    stage = Path(stage)
    if check_space and shutil.disk_usage(stage).free < remaining_bytes(stage, entry):
        raise WeightsError(507, "Not enough free disk space for this model")
    received = 0
    last = 0.0
    async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=15), follow_redirects=True, max_redirects=5) as client:
        for spec in spec_files:
            dest = stage / spec["path"]
            try:
                _folder_below(stage, dest)
            except OSError as exc:
                raise WeightsError(409, "The download folder cannot be used safely") from exc
            part = dest.with_name(dest.name + ".part")
            size = tts_owned.plain_file_size(dest)
            if size is not None and size == spec["size_bytes"]:
                progress(received, f"Checking {spec['path']}")
                digest = await asyncio.to_thread(_hash_file, dest)
                if digest.hexdigest() == spec["sha256"]:
                    received += spec["size_bytes"]
                    progress(received, f"Downloading {spec['path']}")
                    continue
            if os.path.lexists(dest):
                dest.unlink()  # in the folder SpeechDock made: a leftover that failed its check, or something that is not a plain file
            for attempt in (0, 1):
                offset = tts_owned.plain_file_size(part) or 0
                if os.path.lexists(part) and tts_owned.plain_file_size(part) is None:
                    part.unlink()
                if offset == spec["size_bytes"]:
                    # A complete partial left before the rename: check it here instead of asking the server for nothing.
                    progress(received, f"Checking {spec['path']}")
                    if (await asyncio.to_thread(_hash_file, part)).hexdigest() == spec["sha256"]:
                        os.replace(part, dest)
                        received += spec["size_bytes"]
                        progress(received, f"Downloading {spec['path']}")
                        break
                    part.unlink()
                    offset = 0
                elif offset > spec["size_bytes"]:
                    part.unlink()
                    offset = 0
                digest = await asyncio.to_thread(_hash_file, part) if offset else hashlib.sha256()
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                try:
                    async with client.stream("GET", spec["url"], headers=headers) as response:
                        if urlsplit(spec["url"]).scheme == "https" and any(urlsplit(str(r.url)).scheme != "https" for r in [*response.history, response]):
                            raise WeightsError(502, "Insecure download redirect refused")
                        if offset and response.status_code == 416 and attempt == 0:
                            part.unlink()  # the server holds no bytes from that offset: our partial is wrong; start this file again
                            continue
                        if offset and response.status_code == 200:
                            offset, digest = 0, hashlib.sha256()  # the server ignored the range: start this file again
                        elif offset and response.status_code != 206:
                            raise WeightsError(502, f"The download server answered {response.status_code}")
                        response.raise_for_status()
                        try:
                            out = tts_owned.open_partial(part, offset)
                        except tts_owned.OwnershipError as exc:
                            raise WeightsError(409, str(exc)) from None
                        with out:
                            position = offset
                            async for chunk in response.aiter_bytes(1024 * 1024):
                                position += len(chunk)
                                if position > spec["size_bytes"]:
                                    raise WeightsError(502, "A download was larger than expected")
                                digest.update(chunk)
                                out.write(chunk)
                                now = time.monotonic()
                                if now - last >= 0.5:
                                    progress(received + position, f"Downloading {spec['path']}")
                                    last = now
                            out.flush()
                            os.fsync(out.fileno())
                except httpx.HTTPError as exc:
                    raise WeightsError(502, f"The download stopped ({type(exc).__name__}); try again to continue") from None
                if position != spec["size_bytes"] or digest.hexdigest() != spec["sha256"]:
                    part.unlink(missing_ok=True)
                    raise WeightsError(502, f"{spec['path']} failed its size or checksum check")
                os.replace(part, dest)
                received += spec["size_bytes"]
                progress(received, f"Downloading {spec['path']}")
                break
    found = present_files(stage)
    if found != {f["path"] for f in spec_files}:
        raise WeightsError(502, "The download folder holds unexpected files")
    progress(total, "Finishing")


def publish_weights(models_dir, entry, stage):
    """Rename the finished working folder to the model's final name. Never replaces anything."""
    final = final_path(models_dir, entry)
    if os.path.lexists(final):
        raise WeightsError(409, "A folder with this model's name already exists; refusing to overwrite it")
    os.rename(stage, final)
    fd = os.open(final.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def owned_files(models_dir, entry, record):
    """The files of the installed folder when it is provably the one SpeechDock installed: the recorded folder, holding
    only pinned files, each unchanged since the install. Raises WeightsError(409) with the reason otherwise."""
    directory = final_path(models_dir, entry)
    if not isinstance(record, dict) or tts_owned.same_dir(directory.parent, {**(record.get("dir") or {}), "name": directory.name}) is None:
        raise WeightsError(409, "The model folder is not the one SpeechDock installed; nothing was changed")
    found = present_files(directory)
    expected = {f["path"] for f in entry["weights"]["files"]}
    if found is None or not found <= expected:
        raise WeightsError(409, "The model folder contains files SpeechDock did not put there; nothing was changed")
    identity = weights_identity(models_dir, entry)
    if identity is None or found != expected or record.get("identity") != [list(part) for part in identity]:
        raise WeightsError(409, "The model files changed after SpeechDock installed them; nothing was changed")
    return sorted(found)


def delete_weights(models_dir, entry, record):
    """Remove the installed folder, after ``owned_files`` has shown it is SpeechDock's and untouched."""
    directory = final_path(models_dir, entry)
    for rel in owned_files(models_dir, entry, record):
        (directory / rel).unlink()
    for current, dirs, _names in os.walk(directory, topdown=False):
        os.rmdir(current)
    return True
