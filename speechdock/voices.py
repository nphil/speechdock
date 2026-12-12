"""Stored voices for text-to-speech.

A voice is a description in words plus one short "anchor" clip made from it (or imported). Every later clip is
made from the anchor, so the voice stays the same from one clip to the next. The anchor lives in the data
folder, the rest in the database. A voice is never taken from a real person: it is described, or it is a clip the
user has the right to use (see the model's licence).
"""
from __future__ import annotations

import os
import re
import shutil
import sqlite3
from pathlib import Path

from .store import Store, utcnow

ANCHOR_TEXT = "Today we are going to look at how something works, calmly and carefully, one small step at a time."
DESIGN_SEED = 42
MAX_ANCHOR_SECONDS = 30.0
MIN_ANCHOR_SECONDS = 1.0
ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
MAX_ID = 40


class VoiceError(ValueError):
    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


def slug(name: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:MAX_ID].strip("-")
    return text or "voice"


def valid_id(value: str) -> str:
    if not isinstance(value, str) or len(value) > MAX_ID or not ID.fullmatch(value):
        raise VoiceError("A voice id uses lowercase letters, digits and single dashes, up to 40 characters")
    return value


class Voices:
    def __init__(self, store: Store):
        self.store = store
        self.root = store.data_dir / "voices"

    def anchor_path(self, voice_id: str) -> Path:
        return self.root / valid_id(voice_id) / "anchor.wav"

    @staticmethod
    def _public(row: sqlite3.Row, ready: bool) -> dict:
        return {"id": row["id"], "name": row["name"], "model": row["model"], "description": row["description"], "ready": ready,
                "source": row["source"], "seed": row["seed"], "anchor_text": row["anchor_text"],
                "anchor_seconds": row["anchor_seconds"], "created_at": row["created_at"]}

    def list(self, ready_models: set[str] | None = None) -> list[dict]:
        rows = self.store.db.execute("SELECT * FROM voices ORDER BY created_at, id").fetchall()
        return [self._public(row, ready_models is None or row["model"] in ready_models) for row in rows if self.anchor_path(row["id"]).is_file()]

    def get(self, voice_id: str, ready_models: set[str] | None = None) -> dict | None:
        try:
            valid_id(voice_id)
        except VoiceError:
            return None
        row = self.store.db.execute("SELECT * FROM voices WHERE id=?", (voice_id,)).fetchone()
        if row is None or not self.anchor_path(voice_id).is_file():
            return None
        return self._public(row, ready_models is None or row["model"] in ready_models)

    def exists(self, voice_id: str) -> bool:
        return self.store.db.execute("SELECT 1 FROM voices WHERE id=?", (voice_id,)).fetchone() is not None

    def free_id(self, name: str) -> str:
        base = slug(name)
        candidate, n = base, 2
        while self.exists(candidate):
            suffix = f"-{n}"
            candidate = base[: MAX_ID - len(suffix)].strip("-") + suffix
            n += 1
        return candidate

    def add(self, *, voice_id: str, name: str, model: str, description: str, anchor_text: str, seed: int,
            source: str, anchor_wav: bytes, anchor_seconds: float) -> dict:
        """Store a voice. The anchor file is published first (atomically, in its own folder) and the row second, so a
        voice is only ever visible with its sound; an interruption between the two leaves a folder without a row, which
        ``reconcile`` removes at the next start. Nothing awaits in here, so the id check and the insert are one step."""
        valid_id(voice_id)
        if self.exists(voice_id):
            raise VoiceError("A voice with this id already exists", 409)
        folder = self.root / voice_id
        shutil.rmtree(folder, ignore_errors=True)  # a leftover of an interrupted earlier attempt: no row owns it
        folder.mkdir(parents=True)
        target = self.anchor_path(voice_id)
        part = folder / f"anchor.wav.{os.getpid()}.part"
        try:
            part.write_bytes(anchor_wav)
            part.replace(target)
            with self.store.db:
                self.store.db.execute(
                    "INSERT INTO voices(id,name,model,description,anchor_text,seed,source,anchor_seconds,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                    (voice_id, name, model, description, anchor_text, seed, source, anchor_seconds, utcnow()))
        except sqlite3.IntegrityError:
            shutil.rmtree(folder, ignore_errors=True)
            raise VoiceError("A voice with this id already exists", 409) from None
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return self.get(voice_id)

    def delete(self, voice_id: str) -> bool:
        valid_id(voice_id)
        with self.store.db:
            deleted = self.store.db.execute("DELETE FROM voices WHERE id=?", (voice_id,)).rowcount
        shutil.rmtree(self.root / voice_id, ignore_errors=True)
        return bool(deleted)

    def reconcile(self) -> None:
        """At start: drop what an interruption left half-done. A row whose sound is gone is invisible and would keep its id
        reserved; a folder without a row (or an import scratch folder) belongs to nobody."""
        with self.store.db:
            for row in self.store.db.execute("SELECT id FROM voices").fetchall():
                if not self.anchor_path(row["id"]).is_file():
                    self.store.db.execute("DELETE FROM voices WHERE id=?", (row["id"],))
        if not self.root.is_dir():
            return
        known = {row["id"] for row in self.store.db.execute("SELECT id FROM voices")}
        for path in self.root.iterdir():
            if path.is_symlink() or not path.is_dir():
                continue
            if path.name.startswith(".import-") or (ID.fullmatch(path.name) and path.name not in known):
                shutil.rmtree(path, ignore_errors=True)
