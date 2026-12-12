"""Folders and files SpeechDock created itself, and how it proves that later.

A speech model's install is built in private working folders and then renamed into place. SpeechDock only ever
resumes, verifies, or deletes something it can show it made: the working folder is created here with a random
name, its device and inode numbers are written to SpeechDock's own state *before* anything goes into it, and every
later use compares them again. A folder that merely has the expected name, or that someone else left behind, is
never adopted, resumed, or removed.
"""

import os
import shutil
import stat
import tempfile
from pathlib import Path


class OwnershipError(Exception):
    """A path is not what SpeechDock recorded, or is reached through a link."""


def _lstat(path):
    try:
        return os.lstat(path)
    except OSError:
        return None


def plain_folder(path, *, create=False, mode=0o755):
    """``path`` must be a real folder (not a link). With ``create`` it is made first. Returns the path."""
    path = Path(path)
    if create:
        try:
            path.mkdir(mode=mode)
        except FileExistsError:
            pass
    info = _lstat(path)
    if info is None or not stat.S_ISDIR(info.st_mode):
        raise OwnershipError(f"{path.name} is not a plain folder")
    return path


def make_private_dir(parent, prefix):
    """Create a new, uniquely named folder only SpeechDock can use. Returns the record to keep: name, device, inode."""
    parent = plain_folder(parent)
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))  # created with mode 0700
    info = os.lstat(path)
    return {"name": path.name, "dev": info.st_dev, "ino": info.st_ino}


def record_of(path):
    """The record of an existing folder (used for the weights folder after it was renamed into place)."""
    info = _lstat(path)
    if info is None or not stat.S_ISDIR(info.st_mode):
        return None
    return {"name": Path(path).name, "dev": info.st_dev, "ino": info.st_ino}


def same_dir(parent, record):
    """The folder ``record`` names under ``parent`` when it is still that very folder (same inode, a real folder
    owned by this user, no group or other access to it); otherwise None."""
    if not isinstance(record, dict) or not isinstance(record.get("name"), str) or Path(record["name"]).name != record["name"]:
        return None
    path = Path(parent) / record["name"]
    info = _lstat(path)
    if info is None or not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
        return None
    if (info.st_dev, info.st_ino) != (record.get("dev"), record.get("ino")):
        return None
    return path


def private_dir(parent, record):
    """``same_dir`` that also demands the folder is still private (mode 0700): what a working folder must be."""
    path = same_dir(parent, record)
    if path is None or stat.S_IMODE(os.lstat(path).st_mode) & 0o077:
        return None
    return path


def remove_dir(parent, record):
    """Delete the folder ``record`` names, only if it is still that folder. False when it was not (nothing is touched)."""
    path = same_dir(parent, record)
    if path is None:
        return False
    shutil.rmtree(path, ignore_errors=True)
    return True


def open_partial(path, offset):
    """Open (or create) a partial download for writing at ``offset`` without following a link: it must be a plain file
    of this user with no other name. Returns a binary file object positioned at ``offset``."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as exc:
        raise OwnershipError(f"{Path(path).name} cannot be opened safely") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid():
            raise OwnershipError(f"{Path(path).name} is not a plain file of SpeechDock's")
        out = os.fdopen(fd, "wb")
    except BaseException:
        os.close(fd)
        raise
    out.seek(offset)
    out.truncate()
    return out


def plain_file_size(path):
    """Size of ``path`` when it is a plain single-name file of this user, else None (links and odd files are ignored)."""
    info = _lstat(path)
    if info is None or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid():
        return None
    return info.st_size
