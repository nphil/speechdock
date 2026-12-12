"""Text-to-speech model management: licence, install (runtime + weights), status, registration pieces, delete.

Mixed into ``ModelManager`` so it shares one ownership state file, one lock and one serial install queue.
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import threading
import time
from pathlib import Path

from . import tts_owned, tts_runtime, tts_runtimes, tts_weights
from .tts_catalog import DATA_DIR, TTS_CATALOG

ACTIVE = ("queued", "downloading", "verifying")
log = logging.getLogger("speechdock.models")


def tts_entries():
    return TTS_CATALOG


def is_tts(entry):
    return entry.get("kind") == "tts"


class TtsModels:
    """Methods use ``self._state``, ``self._save``, ``self._lock``, ``self._serial``, ``self._tasks``,
    ``self.models_dir``, ``self.engine_dir`` and ``ModelError`` from the host class."""

    # ----- state -----
    def _tts_state(self):
        state = self._state.setdefault("tts", {})
        for key in ("weights", "runtimes", "license"):
            if not isinstance(state.get(key), dict):
                state[key] = {}
        return state

    def _tts_recipe(self, entry):
        recipe = tts_runtimes.RUNTIMES.get(entry["runtime"])
        if recipe is None:
            raise self._error(409, "No runtime recipe is available for this model")
        return recipe

    def _error(self, status, message):
        from .models import ModelError
        return ModelError(status, message)

    # ----- licence -----
    def tts_license(self, ident):
        entry = self._entry(ident)
        if not is_tts(entry):
            raise self._error(404, "This model has no licence to accept")
        lic = entry["license"]
        text = (DATA_DIR / lic["file"]).read_bytes()
        if hashlib.sha256(text).hexdigest() != lic["sha256"]:
            raise self._error(500, "The bundled licence text does not match its pinned checksum")
        return {"id": lic["id"], "name": lic["name"], "url": lic["url"], "sha256": lic["sha256"],
                "summary": list(lic["summary"]), "text": text.decode("utf-8"),
                "accepted": self._tts_state()["license"].get(ident, {}).get("sha256") == lic["sha256"]}

    # ----- status -----
    def _tts_runtime_record(self, recipe):
        return self._tts_state()["runtimes"].get(recipe["id"])

    def _tts_runtime_status(self, entry):
        """(ready, error) with a short cache: the check walks the runtime's files. It never raises: a runtime that cannot
        be read is reported as unavailable, and the speech-to-text models next to it are not affected."""
        recipe = tts_runtimes.RUNTIMES.get(entry["runtime"])
        if recipe is None:
            return False, "This version of SpeechDock has no runtime recipe for this model"
        record = self._tts_runtime_record(recipe)
        if not record:
            return False, None
        cached = self._verification_cache.get(("tts-runtime", recipe["id"]))
        if cached and time.monotonic() - cached[0] < 60:
            return cached[1], cached[2]
        try:
            tts_runtime.verify_runtime(self.models_dir, recipe, record)
            result = (True, None)
        except tts_runtime.RuntimeBuildError as exc:
            result = (False, str(exc))
        except Exception:  # a damaged install must never break the model list
            result = (False, "The speech runtime could not be checked")
        self._verification_cache[("tts-runtime", recipe["id"])] = (time.monotonic(), *result)
        return result

    def _tts_runtime_deep(self, entry):
        """The registration check: the recorded runtime folder, its manifest digest, every file's checksum and every link."""
        recipe = tts_runtimes.RUNTIMES.get(entry["runtime"])
        record = self._tts_runtime_record(recipe) if recipe else None
        try:
            tts_runtime.verify_runtime(self.models_dir, recipe, record, deep=True)
        except Exception:
            return False
        return True

    def _tts_weights_status(self, entry):
        record = self._tts_state()["weights"].get(entry["id"])
        if not record:
            return False
        try:
            directory = tts_weights.final_path(self.models_dir, entry)
            if tts_owned.same_dir(directory.parent, {**(record.get("dir") or {}), "name": directory.name}) is None:
                return False
            identity = tts_weights.weights_identity(self.models_dir, entry)
        except Exception:
            return False
        return identity is not None and record.get("identity") == [list(part) for part in identity]

    def tts_verified_deep(self, entry):
        try:
            return self._tts_weights_status(entry) and tts_weights.verify_weights(self.models_dir, entry, deep=True)
        except Exception:
            return False

    def tts_item(self, entry, ids, registration):
        runtime_ready, runtime_error = self._tts_runtime_status(entry)
        weights_ok = self._tts_weights_status(entry)
        download = self._state["downloads"].get(entry["id"])
        license_info = entry["license"]
        accepted = self._tts_state()["license"].get(entry["id"], {}).get("sha256") == license_info["sha256"]
        recipe = tts_runtimes.RUNTIMES.get(entry["runtime"])
        keep = json.loads(registration).get("ttl") == 0 if registration else None
        item = {k: entry.get(k) for k in ("id", "name", "description", "model_id", "filename", "size_bytes", "sha256",
                                         "multilingual", "translation_capable", "quality", "speed", "source_host", "source_filename",
                                         "runtime", "architecture", "format", "source", "language_detection_capable",
                                         "requires_language", "checksum_status", "kind")}
        item.update(
            runtime_ready=runtime_ready, runtime_error=runtime_error,
            installed=entry["id"] in self._tts_state()["weights"] and bool(recipe and self._tts_runtime_record(recipe)),
            verified=weights_ok and runtime_ready,
            registered=ids is not None and entry["model_id"] in ids, engine_reachable=ids is not None,
            keep_loaded=keep, read_only=False, download=dict(download) if download else None,
            can_register=weights_ok and runtime_ready and entry["id"] not in self._state["registrations"],
            partial=entry["id"] not in self._tts_state()["weights"] and bool(
                recipe and (self._tts_runtime_record(recipe) or f"runtime:{recipe['id']}" in self._tts_staging())
                or f"weights:{entry['id']}" in self._tts_staging()),
            can_keep_loaded=entry["can_keep_loaded"], free_mib=entry["free_mib"], ttl_seconds=entry["ttl"], facts=dict(entry["facts"]),
            license={"id": license_info["id"], "name": license_info["name"], "url": license_info["url"],
                     "summary": list(license_info["summary"]), "accepted": accepted},
            install_bytes=entry["size_bytes"] + (sum(recipe["approx"][k] for k in ("installed_bytes", "python_bytes", "source_bytes")) if recipe else 0),
            temporary_bytes=recipe["approx"]["download_bytes"] if recipe else 0,
            weights_bytes=entry["size_bytes"], sample_rate=entry["sample_rate"],
        )
        return item

    # ----- install -----
    def _tts_staging(self):
        state = self._tts_state()
        if not isinstance(state.get("staging"), dict):
            state["staging"] = {}
        if not isinstance(state.get("publishing"), dict):
            state["publishing"] = {}
        return state["staging"]

    def tts_space_needed(self, entry, recipe):
        """What this install still needs on disk, by phase: nothing for a part that is already installed (and recorded),
        and only what is missing for one that was started before (the recorded working folders)."""
        need = 0
        staging = self._tts_staging()
        if not self._tts_runtime_status(entry)[0]:
            approx = recipe["approx"]
            need += approx["python_bytes"] + approx["installed_bytes"] + approx["source_bytes"]
            cache = 0
            record = staging.get(f"runtime:{recipe['id']}")
            root = tts_runtime.runtimes_root(self.models_dir)
            path = tts_owned.same_dir(root, (record or {}).get("cache"))
            if path is not None:
                cache = min(approx["download_bytes"], tts_runtime._tree_bytes(path))
            need += approx["download_bytes"] - cache
        if not self._tts_weights_status(entry):
            record = staging.get(f"weights:{entry['id']}")
            path = tts_owned.private_dir(self.models_dir, record)
            need += tts_weights.remaining_bytes(path, entry)
        return need

    async def tts_install(self, ident, accept_license):
        entry = self._entry(ident)
        recipe = self._tts_recipe(entry)
        if not accept_license:
            raise self._error(409, "Read and accept the licence before installing this model")
        info = self.tts_license(ident)  # also proves the bundled licence text is intact
        async with self._lock:
            task = self._tasks.get(ident)
            if task and not task.done():
                return dict(self._state["downloads"][ident])
            self._tts_staging()
            await asyncio.to_thread(self.tts_recover)  # finish what an interruption left half published before looking at folders
            if ident in self._tts_state()["weights"] and self._tts_weights_status(entry):
                raise self._error(409, "This model is already installed")
            # Anything already sitting at a final name that SpeechDock did not put there is somebody else's: refuse, never overwrite.
            final = tts_weights.final_path(self.models_dir, entry)
            if os.path.lexists(final) and not self._tts_weights_status(entry) and not self._tts_publishing(f"weights:{ident}"):
                raise self._error(409, f"A folder named '{final.name}' already exists in the models folder and was not put there by SpeechDock. "
                                       "Move or rename it, then install again; SpeechDock will not overwrite or adopt it.")
            runtime_final = tts_runtime.runtime_path(self.models_dir, recipe)
            if os.path.lexists(runtime_final) and not self._tts_runtime_status(entry)[0] and not self._tts_publishing(f"runtime:{recipe['id']}"):
                raise self._error(409, f"A runtime folder named '{runtime_final.name}' already exists and was not put there by SpeechDock. "
                                       "Move or rename it, then install again; SpeechDock will not overwrite or adopt it.")
            self.models_dir.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(self.models_dir).free < self.tts_space_needed(entry, recipe):
                raise self._error(507, "Not enough free disk space for what is left to install")
            self._tts_state()["license"][ident] = {"sha256": info["sha256"], "accepted_at": int(time.time())}
            approx = recipe["approx"]
            item = {"id": ident, "status": "queued", "received_bytes": 0, "total_bytes": entry["size_bytes"] + approx["download_bytes"] + approx["installed_bytes"],
                    "progress": 0.0, "error": None, "phase": None, "step": "Waiting for another download to finish"}
            self._state["downloads"][ident] = item
            self._save()
            self._tasks[ident] = asyncio.create_task(self._tts_run(entry, recipe, item))
            return dict(item)

    def _tts_publishing(self, key):
        return key in self._tts_state().get("publishing", {})

    def _journal(self, key, value):
        """Write one entry of the install journal (``staging`` or ``publishing``) to disk before the step it describes."""
        kind, _, name = key.partition("/")
        section = self._tts_state().setdefault(kind, {})
        if value is None:
            section.pop(name, None)
        else:
            section[name] = value
        self._save()

    async def _tts_build_runtime(self, entry, recipe, item, event, runtime_total, grand):
        """Build and publish the runtime, with every folder created, journalled and checked as SpeechDock's own."""
        key = f"runtime:{recipe['id']}"
        root = await asyncio.to_thread(tts_runtime.checked_root, self.models_dir, True)
        staging = self._tts_staging()
        old = staging.get(key)
        if old:  # a build that was interrupted: its folder is removed (only if it is still the recorded one) and started again
            await asyncio.to_thread(tts_owned.remove_dir, root, old.get("stage"))
        cache_rec = (old or {}).get("cache")
        if tts_owned.private_dir(root, cache_rec) is None:
            cache_rec = await asyncio.to_thread(tts_owned.make_private_dir, root, f"{tts_runtime.CACHE_PREFIX}{recipe['id']}-")
        stage_rec = await asyncio.to_thread(tts_owned.make_private_dir, root, f"{tts_runtime.BUILD_PREFIX}{recipe['id']}-")
        self._journal(f"staging/{key}", {"stage": stage_rec, "cache": cache_rec})
        stage, cache = root / stage_rec["name"], root / cache_rec["name"]

        def on_runtime(fraction, step):
            item.update(progress=min(0.99, fraction * runtime_total / grand), step=step, received_bytes=int(fraction * runtime_total))
        future = asyncio.ensure_future(asyncio.to_thread(tts_runtime.build_runtime, recipe, stage, cache, on_runtime, event))
        try:
            while not future.done():
                await asyncio.wait({future}, timeout=1)
                self._save()
            future.result()
        except asyncio.CancelledError:
            event.set()
            await asyncio.gather(future, return_exceptions=True)
            raise
        except BaseException:
            await asyncio.to_thread(tts_owned.remove_dir, root, stage_rec)
            raise
        digest = await asyncio.to_thread(tts_runtime.manifest_digest, stage)  # what was built, taken before it is renamed
        await self._shielded(self._tts_publish_runtime(recipe, key, root, stage, stage_rec, cache_rec, digest))

    async def _shielded(self, work):
        """Run a short publication step to its end even when the install is cancelled meanwhile: stopping between the
        rename and the record would leave a finished folder with no owner on file."""
        task = asyncio.ensure_future(work)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise

    async def _tts_publish_runtime(self, recipe, key, root, stage, stage_rec, cache_rec, digest):
        final = tts_runtime.runtime_path(self.models_dir, recipe)
        self._journal(f"publishing/{key}", {"stage": stage_rec, "final": final.name, "manifest_sha256": digest})
        await asyncio.to_thread(tts_runtime.publish_runtime, self.models_dir, recipe, stage)
        record = await asyncio.to_thread(tts_runtime.runtime_record, final, recipe, digest)
        self._tts_state()["runtimes"][recipe["id"]] = record | {"installed_at": int(time.time())}
        self._verification_cache.pop(("tts-runtime", recipe["id"]), None)
        self._journal(f"publishing/{key}", None)
        await asyncio.to_thread(tts_owned.remove_dir, root, cache_rec)  # the cache goes before its record is forgotten
        self._journal(f"staging/{key}", None)

    async def _tts_download_weights(self, entry, item, runtime_total, grand):
        key = f"weights:{entry['id']}"
        ident = entry["id"]
        staging = self._tts_staging()
        stage_rec = staging.get(key)
        stage = tts_owned.private_dir(self.models_dir, stage_rec)
        if stage is None:  # nothing recorded, or what was recorded is gone or changed: a new folder (the old one is left alone)
            stage_rec = await asyncio.to_thread(tts_owned.make_private_dir, self.models_dir, tts_weights.stage_prefix(entry))
            self._journal(f"staging/{key}", stage_rec)
            stage = self.models_dir / stage_rec["name"]
        last_save = [0.0]

        def throttled(received, step):
            item.update(progress=min(0.99, (runtime_total + received) / grand), step=step, received_bytes=runtime_total + received)
            if time.monotonic() - last_save[0] > 1:
                last_save[0] = time.monotonic()
                self._save()
        await tts_weights.download_weights(entry, stage, throttled)
        item.update(status="verifying", phase="verifying", step="Checking every file", progress=0.99)
        self._save()
        await self._shielded(self._tts_publish_weights(entry, key, stage, stage_rec))

    async def _tts_publish_weights(self, entry, key, stage, stage_rec):
        directory = tts_weights.final_path(self.models_dir, entry)
        self._journal(f"publishing/{key}", {"stage": stage_rec, "final": directory.name})
        await asyncio.to_thread(tts_weights.publish_weights, self.models_dir, entry, stage)
        if not await asyncio.to_thread(tts_weights.verify_weights, self.models_dir, entry, True):
            await asyncio.to_thread(tts_owned.remove_dir, self.models_dir, {**stage_rec, "name": directory.name})
            self._journal(f"publishing/{key}", None)
            self._journal(f"staging/{key}", None)
            raise self._error(502, "The installed model files failed verification")
        self._record_weights(entry)
        self._journal(f"publishing/{key}", None)
        self._journal(f"staging/{key}", None)

    def _record_weights(self, entry):
        directory = tts_weights.final_path(self.models_dir, entry)
        identity = tts_weights.weights_identity(self.models_dir, entry)
        self._tts_state()["weights"][entry["id"]] = {
            "directory": entry["weights"]["directory"], "revision": entry["weights"]["revision"], "dir": tts_owned.record_of(directory),
            "identity": [list(p) for p in identity], "installed_at": int(time.time())}
        self._save()

    async def _tts_run(self, entry, recipe, item):
        ident = entry["id"]
        approx = recipe["approx"]
        runtime_total = approx["python_bytes"] + approx["download_bytes"] + approx["installed_bytes"] + approx["source_bytes"]
        grand = runtime_total + entry["size_bytes"]
        event = threading.Event()
        try:
            async with self._serial:
                item.update(status="downloading", step="Starting")
                self._save()
                runtime_ready, _ = await asyncio.to_thread(self._tts_runtime_status_fresh, entry)
                if not runtime_ready:
                    item["phase"] = "runtime"
                    await self._tts_build_runtime(entry, recipe, item, event, runtime_total, grand)
                elif f"runtime:{recipe['id']}" in self._tts_staging():
                    # the runtime was published but its working folders could not be removed then: finish the tidy-up
                    key = f"runtime:{recipe['id']}"
                    await asyncio.to_thread(self._tts_drop_staging, key, self._tts_staging()[key])
                    self._save()
                item["phase"] = "weights"
                if not self._tts_weights_status(entry):
                    await self._tts_download_weights(entry, item, runtime_total, grand)
                item.update(status="complete", progress=1.0, error=None, step=None, phase=None)
                self._save()
        except asyncio.CancelledError:
            item.update(status="cancelled", error=None, step=None, phase=None)
            self._save()  # working folders stay recorded, so a retry continues where this stopped
        except Exception as exc:
            message = getattr(exc, "message", None) or str(exc)
            item.update(status="failed", error=(message[:300] or "Install failed"), step=None, phase=None)
            self._save()

    def _tts_runtime_status_fresh(self, entry):
        self._verification_cache.pop(("tts-runtime", tts_runtimes.RUNTIMES[entry["runtime"]]["id"]), None)
        return self._tts_runtime_status(entry)

    def tts_recover(self):
        """Finish or forget what an interruption left half published, touching only folders recorded as SpeechDock's.

        A publication is journalled before the rename together with the digest of the finished build's manifest. It is adopted
        only when the final folder is the very folder that was being built (same inode), its manifest is exactly that digest,
        and every file and link checks out (weights: every file's checksum). A folder that fails is left alone and never
        adopted. When the folder cannot be read right now the journal is kept so the next start tries again."""
        state = self._tts_state()
        self._tts_staging()
        for key, journal in list(state["publishing"].items()):
            try:
                self._tts_recover_one(state, key, journal or {})
            except (OSError, tts_runtime.RuntimeUnreadable):
                log.warning("Could not read a speech model folder to finish an interrupted install; will try again", exc_info=True)
                continue
            except Exception:
                log.exception("Could not finish an interrupted speech model install; leaving the folders as they are and trying again later")
                continue
            state["publishing"].pop(key, None)
        self._save()

    def _tts_recover_one(self, state, key, journal):
        kind, _, name = key.partition(":")
        stage_rec = journal.get("stage") or {}
        final_rec = {**stage_rec, "name": journal.get("final", "")}
        if kind == "weights" and name in TTS_CATALOG:
            entry = TTS_CATALOG[name]
            if tts_owned.same_dir(self.models_dir, final_rec) is None:
                return  # the rename never happened, or the folder is not the one that was being built: nothing is adopted
            if tts_weights.verify_weights(self.models_dir, entry, deep=True):
                self._record_weights(entry)
                state["staging"].pop(key, None)
            else:
                log.warning("The model folder %s is not the finished download; leaving it alone", final_rec["name"])
        elif kind == "runtime":
            recipe = next((r for r in tts_runtimes.RUNTIMES.values() if r["id"] == name), None)
            root = tts_runtime.checked_root(self.models_dir)
            expected = journal.get("manifest_sha256")
            if recipe is None or not expected or tts_owned.same_dir(root, final_rec) is None:
                return
            try:
                record = tts_runtime.runtime_record(tts_runtime.runtime_path(self.models_dir, recipe), recipe, expected)
                tts_runtime.verify_runtime(self.models_dir, recipe, record, deep=True)
            except tts_runtime.RuntimeUnreadable:
                raise
            except tts_runtime.RuntimeBuildError:
                log.warning("The runtime folder %s is not the finished build; leaving it alone", final_rec["name"])
                return
            state["runtimes"][name] = record | {"installed_at": int(time.time())}
            self._verification_cache.pop(("tts-runtime", name), None)
            tts_owned.remove_dir(root, (state["staging"].get(key) or {}).get("cache"))
            state["staging"].pop(key, None)

    # ----- registration -----
    def tts_definition(self, entry):
        root = self.engine_dir
        if not root.startswith("/") or not re.fullmatch(r"/[A-Za-z0-9_./-]+", root) or ".." in Path(root).parts:
            raise self._error(503, "Unsafe engine model directory")
        recipe = self._tts_recipe(entry)
        env, argv, scratch = tts_runtime.launch(recipe, Path(root) / ".runtimes" / recipe["id"],
                                                Path(root) / entry["weights"]["directory"])
        if any(not re.fullmatch(r"[A-Za-z0-9@%+=:,./_-]+|\$\{PORT\}", part) for part in (*argv, *scratch)):
            raise self._error(503, "The speech runtime recipe contains characters that cannot be used safely in a launch command")
        prelude = f"mkdir -p {' '.join(shlex.quote(d) for d in scratch)}; " if scratch else ""
        command = " ".join('"${PORT}"' if arg == "${PORT}" else shlex.quote(arg) for arg in argv)
        # The guard only reads the card and says what it found on stderr (llama-swap puts that in its log); it writes nothing.
        cmd = ("sh -c 'F=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d \" \" ); "
               "case \"$F\" in \"\"|*[!0-9]*) echo \"GPU memory unavailable\" >&2; exit 1;; esac; "
               f"if [ \"$F\" -lt {entry['free_mib']} ]; then echo \"Insufficient GPU memory: $F MiB free, {entry['free_mib']} MiB needed\" >&2; exit 1; fi; "
               f"{prelude}exec {command}'")
        return {"name": entry["name"], "cmd": cmd, "env": env, "proxy": "http://127.0.0.1:${PORT}",
                "checkEndpoint": entry["health"], "ttl": entry["ttl"]}

    @staticmethod
    def tts_group(model_id, warm):
        """One group per speech model: never exclusive, so loading it cannot unload anyone else's model."""
        return {"swap": not warm, "exclusive": False, "persistent": warm, "members": [model_id]}

    # ----- delete -----
    async def tts_delete(self, ident, confirm):
        entry = self._entry(ident)
        if not confirm:
            raise self._error(409, "Confirm deletion of this model")
        recipe = self._tts_recipe(entry)
        async with self._lock:
            if ident in self._state["registrations"]:
                raise self._error(409, "Remove the model registration before deleting files")
            task = self._tasks.get(ident)
            if task and not task.done():
                raise self._error(409, "Cancel the download first")
            state = self._tts_state()
            weights_record = state["weights"].get(ident)
            still_used = any(other != ident and self._entry(other)["runtime"] == entry["runtime"] for other in state["weights"])
            runtime_record = None if still_used else state["runtimes"].get(recipe["id"])
            if weights_record is None and runtime_record is None:
                raise self._error(409, "SpeechDock did not install this model, so it will not delete anything for it")
            # Both trees are proved to be SpeechDock's own and unchanged before either one is touched.
            try:
                if weights_record is not None:
                    await asyncio.to_thread(tts_weights.owned_files, self.models_dir, entry, weights_record)
                    if not await asyncio.to_thread(tts_weights.verify_weights, self.models_dir, entry, True):
                        raise tts_weights.WeightsError(409, "The model files do not match their checksums; nothing was changed")
            except tts_weights.WeightsError as exc:
                raise self._error(exc.status_code, exc.message) from None
            if runtime_record is not None:
                try:  # every file and link is listed in the manifest and checksummed; anything extra or different stops the delete
                    await asyncio.to_thread(tts_runtime.verify_runtime, self.models_dir, recipe, runtime_record, True)
                except tts_runtime.RuntimeBuildError as exc:
                    raise self._error(409, f"{exc}; nothing was deleted") from None
            ids = await self._engine_ids()
            if ids is None:
                raise self._error(409, "The engine cannot be reached, so SpeechDock cannot be sure it has let go of this model; nothing was deleted")
            if entry["model_id"] in ids:
                raise self._error(409, "The engine still lists this model; wait for the reload and try again")
            runtime_removed = False
            if weights_record is not None:
                await asyncio.to_thread(tts_weights.delete_weights, self.models_dir, entry, weights_record)
            if runtime_record is not None:
                runtime_removed = await asyncio.to_thread(tts_runtime.remove_runtime, self.models_dir, recipe, runtime_record)
                state["runtimes"].pop(recipe["id"], None)
                self._verification_cache.pop(("tts-runtime", recipe["id"]), None)
            state["weights"].pop(ident, None)
            state["license"].pop(ident, None)
            self._state["downloads"].pop(ident, None)
            for key, rec in list(state.get("staging", {}).items()):  # working folders recorded as ours are cleaned up too
                if key in (f"weights:{ident}", f"runtime:{recipe['id']}") and not still_used:
                    await asyncio.to_thread(self._tts_drop_staging, key, rec)
            self._save()
            return {"id": ident, "deleted": True, "runtime_removed": runtime_removed}

    async def tts_discard(self, ident, confirm):
        """Throw away a partly finished install: the recorded working folders, and a runtime that finished while the
        weights did not. Only what SpeechDock recorded is removed, and the runtime only after it has been proved unchanged."""
        entry = self._entry(ident)
        if not confirm:
            raise self._error(409, "Confirm discarding the partial install")
        recipe = self._tts_recipe(entry)
        async with self._lock:
            task = self._tasks.get(ident)
            if task and not task.done():
                raise self._error(409, "Cancel the install first")
            if ident in self._state["registrations"]:
                raise self._error(409, "Remove the model registration first")
            state = self._tts_state()
            self._tts_staging()
            await asyncio.to_thread(self.tts_recover)
            if ident in state["weights"]:
                raise self._error(409, "This model is fully installed; use Delete files to remove it")
            keys = [k for k in (f"weights:{ident}", f"runtime:{recipe['id']}") if k in state["staging"] or k in state["publishing"]]
            if any(k in state["publishing"] for k in keys):
                raise self._error(409, "An install step is unfinished and could not be checked yet; try again in a moment")
            still_used = any(other != ident and self._entry(other)["runtime"] == entry["runtime"] for other in state["weights"])
            runtime_record = None if still_used else state["runtimes"].get(recipe["id"])
            if not keys and runtime_record is None:
                raise self._error(409, "SpeechDock has nothing recorded to discard for this model")
            if runtime_record is not None:
                try:
                    await asyncio.to_thread(tts_runtime.verify_runtime, self.models_dir, recipe, runtime_record, True)
                except tts_runtime.RuntimeBuildError as exc:
                    raise self._error(409, f"{exc}; nothing was removed") from None
            for key in keys:
                if key.startswith("runtime:") and still_used:
                    continue
                await asyncio.to_thread(self._tts_drop_staging, key, state["staging"].get(key))
            if runtime_record is not None:
                await asyncio.to_thread(tts_runtime.remove_runtime, self.models_dir, recipe, runtime_record)
                state["runtimes"].pop(recipe["id"], None)
                self._verification_cache.pop(("tts-runtime", recipe["id"]), None)
            self._state["downloads"].pop(ident, None)
            state["license"].pop(ident, None)
            self._save()
            return {"id": ident, "discarded": True}

    def _tts_drop_staging(self, key, rec):
        if key.startswith("weights:"):
            tts_owned.remove_dir(self.models_dir, rec)
        else:
            root = tts_runtime.runtimes_root(self.models_dir)
            for part in ("stage", "cache"):
                tts_owned.remove_dir(root, (rec or {}).get(part))
        self._tts_state()["staging"].pop(key, None)

    # ----- what a speech job may ask the engine to stop -----
    def tts_releasable(self):
        """Model ids of the speech models SpeechDock registered itself that are not kept loaded on purpose.
        These are the only models SpeechDock ever asks the engine to unload."""
        out = []
        for ident, registration in list(self._state["registrations"].items()):
            entry = TTS_CATALOG.get(ident)
            if entry and entry.get("unload_for_others") and json.loads(registration).get("ttl") != 0:
                out.append(entry["model_id"])
        return out

    async def tts_unload_allowed(self, model_id, settings=None):
        """Only a model entry SpeechDock registered itself may be unloaded: the engine must report, for this model id, the very
        revision SpeechDock wrote into its registration. An entry someone else put there (or replaced) is left alone."""
        for ident, registration in self._state["registrations"].items():
            entry = TTS_CATALOG.get(ident)
            if entry and entry["model_id"] == model_id:
                try:
                    revision = json.loads(registration).get("metadata", {}).get("speechdock_revision")
                except (ValueError, AttributeError):
                    return False
                return bool(revision) and await self._engine_revision(model_id, settings) == revision
        return False
