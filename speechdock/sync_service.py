"""Subtitle sync jobs: check every subtitle beside a video against its audio, repair or replace what is out of sync.

A ``sync`` job looks at one video's ``.en.srt`` (and a ``.en.cc.srt`` SpeechDock did not write). The listening itself
is ``speechdock.sync``; this module decides which audio to listen to, what to do about each verdict, and keeps the
ledger. In ``fix`` mode: an offset, drift, cut or messy subtitle is retimed (accepted only when the retimed copy
checks out at new places), otherwise Bazarr's other subtitles are tried one by one, otherwise (English original
only) a subtitle is generated from the English audio, otherwise it needs attention. Every change next to the
video goes through the tidy-up's journal, so ``/api/subtitles/undo/{job_id}`` reverses it.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import shutil
import tempfile
import time
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from . import plex, tidy
from .bazarr import Bazarr, BazarrError, candidate_key
from .audio import RATE
from .captions import media, windows
from .captions.pipeline import analyse
from .captions.subtitles import parse_subtitle
from .jobs import QueueFull
from .languages import LANGUAGES, normalize_language
from .sync_ledger import STATUSES, WORDING_STATES, SyncLedger, wording_due
from .sync_schedule import eligible, in_window, scan_library
from .sync import casing
from .sync.measure import NOTICEABLE
from .watch import Library, sources

log = logging.getLogger("speechdock.sync")
LEXICON_DAYS = 30  # how the library writes its words is learned again after this long
SHOW_FILES = 40  # other subtitles of the show read for its names
FIXABLE = ("offset", "drift", "cut", "messy")
REPLACE_FROM_SECONDS = 1.0  # a subtitle is only thrown away (Bazarr, generated) when it is wrong or this far off


def badly_off(verdict) -> bool:
    """Worth replacing: the wrong episode/cut/language, or some line at least a second away from its speech.
    Smaller gaps that re-timing could not fix are reported, never replaced or blacklisted in Bazarr."""
    if verdict.kind == "mismatch":
        return True
    return any(s.offset is not None and abs(s.offset) >= REPLACE_FROM_SECONDS for s in verdict.spots if s.status == "ok")


def dub_gap(cues, dub) -> tuple[float, float]:
    """Typical gap between a subtitle's lines and the nearest dub-caption line (seconds), and the share of lines
    within a second of it. Wording differs between a translation and a dub; when people speak does not."""
    starts = [c.start_ms / 1000 for c in dub]
    gaps = [d for d in (min((c.start_ms / 1000 - s for s in starts), key=abs) for c in cues) if abs(d) < 8] if starts else []
    if len(gaps) < 20:
        return 0.0, 0.0
    gap = statistics.median(gaps)
    return gap, sum(abs(d - gap) <= 1.0 for d in gaps) / len(gaps)


MAX_BAZARR_TRIES = 3  # subtitles tried per file
_CODES = {"eng": "en", "jpn": "ja", "kor": "ko", "fra": "fr", "fre": "fr", "deu": "de", "ger": "de", "spa": "es", "ita": "it",
          "por": "pt", "rus": "ru", "zho": "zh", "chi": "zh", "cmn": "zh", "hin": "hi", "tha": "th", "ara": "ar", "nld": "nl",
          "dut": "nl", "swe": "sv", "pol": "pl", "tur": "tr", "heb": "he", "ukr": "uk", "vie": "vi", "ind": "id", "fin": "fi"}


def code_of(value: str | None) -> str:
    """A Whisper language code for a track tag or a language name ("jpn", "Japanese"); "" when unknown."""
    value = (value or "").strip().lower().replace("_", "-").split("-")[0]
    if value in LANGUAGES:
        return value
    if value in _CODES:
        return _CODES[value]
    try:
        return normalize_language(value) if value and value != "auto" else ""
    except ValueError:
        return ""


def pick_audio(streams: list[dict], original: str | None) -> tuple[dict, str] | None:
    """The audio track to listen to and its language code ("und" when untagged): the title's original language
    when it is on the file; otherwise English when that is all there is, otherwise the non-English track (an English
    subtitle of a dubbed title translates the original). Commentary and description tracks are never used."""
    tracks = [s for s in streams if s.get("codec_type") == "audio" and not media.is_commentary(s)]
    if not tracks:
        return None

    def first(options: list[dict]) -> dict:
        return next((s for s in options if (s.get("disposition") or {}).get("default")), options[0])
    wanted = code_of(original)
    if wanted:
        same = [s for s in tracks if code_of(media.language_of(s)) == wanted]
        if same:
            return first(same), wanted
    english = [s for s in tracks if code_of(media.language_of(s)) == "en"]
    foreign = [s for s in tracks if code_of(media.language_of(s)) not in ("", "en")]
    if english and not foreign:
        return first(english), "en"
    if foreign:
        track = first(foreign)
        return track, code_of(media.language_of(track))
    track = first(tracks)
    return track, "und"


@dataclass
class Title:
    anime: bool
    original: str | None
    app: str | None = None
    id: int | None = None
    folder: str | None = None  # as Sonarr/Radarr see it


def arr_path(video: Path, roots: dict[str, str]) -> str:
    """The path Sonarr/Radarr use for a video SpeechDock has mounted."""
    text = str(video)
    for prefix, local in roots.items():
        local = local.rstrip("/")
        if text.startswith(local + "/"):
            return prefix.rstrip("/") + text[len(local):]
    return text


class TitleIndex:
    """What Sonarr/Radarr say about each title (anime, original language, id), asked at most every half hour."""
    TTL = 1800

    def __init__(self):
        self._titles: dict[str, dict] | None = None
        self._at = 0.0
        self._lock = asyncio.Lock()

    async def _load(self, found) -> dict[str, dict]:
        async with self._lock:
            if self._titles is None or time.monotonic() - self._at > self.TTL:
                try:
                    async with httpx.AsyncClient(timeout=60, trust_env=False) as client:
                        self._titles, self._at = await Library(found, client).titles(), time.monotonic()
                except (httpx.HTTPError, ValueError) as exc:
                    if self._titles is None:
                        raise RuntimeError(f"Sonarr/Radarr could not be asked which titles are anime ({type(exc).__name__})") from None
            return self._titles

    async def info(self, video: Path) -> Title:
        found = sources()
        if not ({"sonarr", "radarr"} & found.keys()):
            return Title(False, None)
        titles = await self._load(found)
        path = arr_path(video, media.media_roots())
        while path and path != "/":
            path = os.path.dirname(path)
            if path in titles:
                entry = titles[path]
                return Title(entry["anime"], entry["original"], entry["app"], entry["id"], path)
        return Title(False, None)


def verdict_from(data: dict):
    from .sync import Spot, SyncVerdict
    fields = {key: data.get(key) for key in ("kind", "detail", "mode", "offset", "slope")}
    segments = data.get("segments")
    return SyncVerdict(**fields, segments=[tuple(part) for part in segments] if segments else None,
                       spots=[Spot(**spot) for spot in data.get("spots") or []], wording=data.get("wording"))


def local_midnight_utc() -> str:
    return datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc).isoformat()


class Attention(Exception):
    """The subtitle could not be put right: ``str(self)`` says why."""


class Run:
    """One sync job: the video, its audio choice, and what happens to each of its subtitles."""

    def __init__(self, app: FastAPI, job: dict, progress, data_dir: Path, engine_for):
        self.app, self.job, self.progress, self.data_dir, self.engine_for = app, job, progress, data_dir, engine_for
        self.store, self.ledger = app.state.store, app.state.sync_ledger
        self.request = job["request"]
        self.settings = self.store.get_settings()
        self.journal = tidy.Journal(data_dir / "subtitle-quarantine" / job["id"])
        self.video: Path
        self.anime = False
        self.audio: dict
        self.audio_lang = "und"
        self.english: dict | None = None  # the English track, for dub captions
        self.fix = False
        self.merge = False  # the wording merge runs after timing is settled
        self.scoring = True
        self.speech = None
        self.part = (0.0, 1.0)
        self._own: list[tuple[int, str, bytes]] | None = None  # the video's own English text tracks, once read
        self.latest = None  # the check of a subtitle that took the place of the one the job began with

    # ------------------------------------------------------------------ calls into the checker
    def _kw(self, kind: str = "orig", anime: bool | None = None) -> dict:
        from .sync import EngineSpeech
        if self.speech is None:
            self.speech = EngineSpeech(self.engine_for, workdir=self.data_dir / "sync-work")
        # A dub caption follows the English dub: listen to that track and match words, never the original language.
        audio, lang = (self.english, "en") if kind == "cc" and self.english else (self.audio, self.audio_lang)
        return {"audio": audio, "audio_lang": lang, "sub_lang": "en", "anime": self.anime if anime is None else anime,
                "speech": self.speech}

    async def _progress(self, fraction: float | None = None) -> None:
        if fraction is None:
            await self.progress(None)
        else:
            start, end = self.part
            await self.progress(start + (end - start) * max(0.0, min(1.0, fraction)))

    async def check(self, subtitle: Path, kind: str = "orig"):
        from . import sync
        return await sync.check(self.video, subtitle, progress=self._progress, **self._kw(kind))

    async def repair(self, subtitle: Path, verdict, kind: str = "orig"):
        from . import sync
        return await sync.repair(self.video, subtitle, verdict, progress=self._progress, **self._kw(kind))

    # ------------------------------------------------------------------ the job
    async def run(self) -> dict:
        request, settings = self.request, self.settings
        mode, action = settings["subtitle_sync"], request.get("action", "auto")
        try:
            self.video = media.resolve_media_path(request["path"])
        except media.MediaError as exc:
            raise ValueError(str(exc)) from exc
        result: dict = {"video": str(self.video), "action": action, "items": []}
        if action == "auto" and mode == "off":
            return {"result_json": {**result, "skipped": "Subtitle sync checks are off."}, "duration_seconds": None}
        if self.job["source"] == "sweep" and not in_window(datetime.now(), settings["sync_window_start"], settings["sync_window_end"]):
            return {"result_json": {**result, "skipped": "Outside the nightly window; it is checked on a later night."}, "duration_seconds": None}
        self.fix = action == "fix" or (action == "auto" and mode == "fix")
        wmode = settings["subtitle_wording"]
        self.scoring = wmode != "off" or action == "wording"
        self.merge = action == "wording" or (action in ("auto", "fix") and wmode == "fix")
        self.asked = action == "wording"  # asked for by hand: merge whatever the score
        # Dub captions first: one heard in sync becomes the timing reference for the translation (confirm_timing).
        subtitles = sorted(eligible(self.video, self.app.state.ledger), key=lambda item: item[1] != "cc")
        if request.get("subtitle"):
            subtitles = [(path, kind) for path, kind in subtitles if str(path) == request["subtitle"]]
            if not subtitles:
                raise ValueError("That subtitle is not one SpeechDock checks")
        manual = action in ("check", "fix", "wording") or bool(request.get("force"))
        todo = []
        for subtitle, kind in subtitles:
            row = await asyncio.to_thread(self.ledger.get, subtitle)
            same = await asyncio.to_thread(self.ledger.unchanged, row, subtitle, self.video)
            if same and action == "wording" and row["wording_state"] == "matched":  # a merged file is merged once, until it changes
                result["items"].append(self.item(subtitle, kind, row["status"], row["detail"], row["verdict"], row["actions"], unchanged=True,
                                                 wording=(row["wording_state"], row["wording"])))
                continue
            due = same and action == "auto" and wording_due(row, float(settings["wording_bar"]), wmode == "fix", wmode != "off")
            if same and not manual and not due and not (self.fix and row["status"] == "out_of_sync"):
                result["items"].append(self.item(subtitle, kind, row["status"], row["detail"], row["verdict"], row["actions"], unchanged=True,
                                                 wording=(row["wording_state"], row["wording"])))
                continue
            todo.append((subtitle, kind, row if same and row["status"] == "out_of_sync" and not manual else None))
        await self.progress(0.02)
        errors = []
        if todo:
            try:
                await self.prepare()
            except Attention as exc:
                for subtitle, kind, _ in todo:
                    result["items"].append(await asyncio.to_thread(self.done, subtitle, kind, "attention", str(exc), None, []))
                todo = []
        for number, (subtitle, kind, stored) in enumerate(todo):
            self.part = (0.02 + 0.96 * number / len(todo), 0.02 + 0.96 * (number + 1) / len(todo))
            try:
                result["items"].append(await self.one(subtitle, kind, stored))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"[:300]
                log.warning("Sync check of %s failed: %s", subtitle.name, message)
                await asyncio.to_thread(self.ledger.failed, self.video, subtitle, kind, message)
                errors.append(message)
                result["items"].append(self.item(subtitle, kind, "pending", message, None, []))
        result.update(anime=self.anime, audio={"index": self.audio["index"], "language": self.audio_lang, "codec": self.audio.get("codec_name")} if todo else None,
                      journal=self.journal.entries)
        if self.journal.entries:
            result["plex_refreshed"] = await plex.refresh_folder(str(self.video.parent))
        await self.progress(1.0)
        if errors and len(errors) == len(todo):
            raise RuntimeError("; ".join(dict.fromkeys(errors))[:400])
        return {"result_json": result, "duration_seconds": None}

    async def prepare(self) -> None:
        request = self.request
        title = await self.app.state.titles.info(self.video)
        self.title = title
        self.anime = bool(request["anime"]) if request.get("anime") is not None else title.anime
        probed = await media.probe(self.video)
        picked = pick_audio(probed["streams"], title.original)
        if picked is None:
            raise Attention("The video has no audio track to listen to.")
        self.audio, self.audio_lang = picked
        self.english = media.pick_english_audio(probed["streams"])
        self.duration = probed["duration"]

    @staticmethod
    def item(subtitle: Path, kind: str, status: str, detail: str, verdict, actions: list[str], *, unchanged: bool = False,
             wording: tuple[str | None, dict | None] = (None, None)) -> dict:
        return {"subtitle": str(subtitle), "kind": kind, "status": status, "detail": detail, "verdict": verdict,
                "actions": actions, "unchanged": unchanged, "wording_state": wording[0], "wording": wording[1]}

    def done(self, subtitle: Path, kind: str, status: str, detail: str, verdict, actions: list[str], *, changed: bool = False,
             wording: tuple[str | None, dict | None] = (None, None)) -> dict:
        self.ledger.record(self.video, subtitle, kind, status, detail, verdict=verdict, actions=actions, job_id=self.job["id"] if changed else None,
                           wording_state=wording[0], wording=wording[1])
        return self.item(subtitle, kind, status, detail, verdict, actions, wording=wording)

    # ------------------------------------------------------------------ ordinary capitalisation
    async def own_tracks(self, _video: Path | None = None) -> list[tuple[int, str, bytes]]:
        """The video's own English dialogue tracks. The whole file is read for them, so once per job."""
        if self._own is None:
            from .sync.wording import _embedded
            self._own = await _embedded(self.video)
        return self._own

    async def library_words(self) -> casing.Lexicon:
        """How the library's subtitles write each word; learned again every ``LEXICON_DAYS`` days."""
        path = self.data_dir / "sync-lexicon.json"

        def load() -> casing.Lexicon:
            try:
                if time.time() - path.stat().st_mtime < LEXICON_DAYS * 86400:
                    return casing.Lexicon.load(path)
            except (OSError, ValueError):
                pass
            files = [subtitle for _, subs in scan_library(list(media.media_roots().values())) for subtitle, _ in subs]
            learned = casing.Lexicon.of_files(files)
            learned.save(path)
            return learned
        return await asyncio.to_thread(load)

    async def plain_case(self, subtitle: Path, actions: list[str]) -> bool:
        """Give a subtitle typed in capitals ordinary capitalisation, and mend small slips in any other. Returns
        whether the file was written."""
        if subtitle.suffix.lower() != ".srt" or not os.access(subtitle.parent, os.W_OK | os.X_OK):
            return False
        cues = await asyncio.to_thread(lambda: tidy.parse_srt(tidy.decode(subtitle.read_bytes())))
        if casing.typed_in_capitals(cues):
            tracks = []
            for _, kind, data in await self.own_tracks():
                own = tidy.collapse(tidy.parse_file(data, kind))
                if not casing.typed_in_capitals(own):
                    tracks.append(own)
            library = await self.library_words()

            def work() -> list[tidy.Cue]:
                show = self.video.parent.parent if self.video.parent.name.lower().startswith(("season", "specials")) else self.video.parent
                local = casing.Lexicon.of_files((p for p in sorted(show.rglob("*.en.srt")) if p != subtitle), SHOW_FILES)
                for own in tracks:
                    local.add(own)
                return casing.recase(cues, max(tracks, key=len, default=[]), local, library)
            new, note = await asyncio.to_thread(work), "Typed in capitals: written in ordinary capitalisation."
        else:
            new, note = casing.touch_up(cues), "Mended capitals and apostrophes."
        if new == cues:
            return False
        if not casing.words_kept(cues, new):
            log.warning("The capitalisation of %s did not pass its own check", subtitle.name)
            return False
        self.journal.write(subtitle, tidy.render(new).encode("utf-8"), note)
        actions.append(note)
        return True

    # ------------------------------------------------------------------ subtitle wording
    def score(self, verdict) -> tuple[str | None, dict | None]:
        """The ledger's wording state and record for a verdict: ok at or above the bar, else edited; "" when nothing could be scored."""
        if not self.scoring:
            return None, None
        found = getattr(verdict, "wording", None)
        if verdict.mode != "text" or not found:
            return "", None
        return ("ok" if found["heard"] >= float(self.settings["wording_bar"]) else "edited"), dict(found)

    async def merge_wording(self, subtitle: Path, kind: str, verdict, actions: list[str]) -> tuple[str | None, dict | None, bool]:
        """Merge what the speech models agree was said into an in-sync English subtitle. Returns (state, record, written)."""
        from . import sync
        state, record = self.score(verdict)
        record = record or {}
        kw = self._kw(kind)
        if kw["audio_lang"] != "en":
            return state, record, False
        if not os.access(subtitle.parent, os.W_OK | os.X_OK):
            return "edited", {**record, "attempted": True, "detail": "The media folder is read-only for SpeechDock, so the wording was not changed."}, False
        settings = self.settings
        try:
            outcome = await sync.match_wording(
                self.video, subtitle, verdict, audio=kw["audio"], second_model=settings["wording_second_model"],
                bar=None if self.asked else float(settings["wording_bar"]), duration=self.duration,
                progress=self._progress, speech=kw["speech"], tracks=self.own_tracks)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # the wording is a bonus: whatever goes wrong here must not undo the timing result
            message = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("Wording merge of %s failed: %s", subtitle.name, message)
            return "edited", {**record, "attempted": True, "detail": f"The wording could not be matched: {message}"}, False
        if outcome.state is None:
            return state, record, False
        merged = {**record, **outcome.record, "detail": outcome.detail}
        if "heard_after" in outcome.record and outcome.state == "matched":
            merged["heard"], merged["extra"] = outcome.record["heard_after"], outcome.record.get("extra_after", merged.get("extra"))
        if outcome.state in ("edited", "unchanged") and not outcome.record.get("retry"):
            merged["attempted"] = True
        wrote = bool(outcome.srt) and outcome.state == "matched"
        if wrote:
            self.journal.write(subtitle, outcome.srt.encode("utf-8"), f"wording matched to the speech: {outcome.detail}")
            actions.append(f"Matched the wording to the speech. {outcome.detail}")
        return outcome.state, merged, wrote

    def confirm_timing(self, subtitle: Path, verdict):
        """A timing-only verdict (foreign audio: speech pattern against subtitle pattern) is acted on only when a
        second reference agrees. It misfires on dense anime dialogue: My Hero Academia S06E21 read "5 s late" while
        its lines sat on the English dub's to within a second. The reference is the video's dub caption when its
        timing is known good: SpeechDock wrote it from the English audio, or it was checked against that audio by
        listening (text mode) and found in sync."""
        if verdict.mode != "timing" or verdict.kind in ("in_sync", "review"):
            return verdict
        dub = self.video.with_name(self.video.stem + ".en.cc.srt")
        heard = self.ledger.get(dub) if dub != subtitle else None
        trusted = dub != subtitle and (self.app.state.ledger.is_owned(dub) or (
            heard is not None and heard["status"] in ("in_sync", "fixed") and self.ledger.unchanged(heard, dub, self.video)))
        if trusted:
            gap, share = dub_gap(parse_subtitle(subtitle.read_bytes()), parse_subtitle(dub.read_bytes()))
            if share >= 0.6:
                if abs(gap) <= NOTICEABLE:
                    return dataclasses.replace(verdict, kind="in_sync", detail=f"In sync with the English dub captions' timing "
                                               f"(typical gap {gap:+.2f}s); the timing-only check had read: {verdict.detail}")
                if verdict.kind == "offset" and verdict.offset is not None and abs(verdict.offset - gap) <= 0.5:
                    return dataclasses.replace(verdict, detail=f"{verdict.detail} The dub captions agree ({gap:+.2f}s).")
        return dataclasses.replace(verdict, kind="review", detail=f"The timing-only check read: {verdict.detail} No second "
                                   "reference confirms it, so nothing was changed.")

    async def one(self, subtitle: Path, kind: str, stored: dict | None) -> dict:
        actions: list[str] = []
        cased = (self.fix or self.merge) and await self.plain_case(subtitle, actions)
        self.latest = None
        if stored is not None:
            verdict = verdict_from(stored["verdict"])  # found out of sync while only reporting; now it is to be fixed
        else:
            verdict = await self.check(subtitle, kind)
        verdict = self.confirm_timing(subtitle, verdict)  # small files; the caption ledger is used from this thread
        data = verdict.as_dict()
        if verdict.kind == "in_sync":
            wording, wrote = self.score(verdict), False
            if self.merge:
                state, record, wrote = await self.merge_wording(subtitle, kind, verdict, actions)
                wording = (state, record)
            return await asyncio.to_thread(self.done, subtitle, kind, "in_sync", verdict.detail, data, actions, changed=wrote or cased, wording=wording)
        if verdict.kind == "review":
            return await asyncio.to_thread(self.done, subtitle, kind, "review", verdict.detail, data, actions, changed=cased)
        if not self.fix:
            return await asyncio.to_thread(self.done, subtitle, kind, "out_of_sync", verdict.detail, data, actions, changed=cased)
        try:
            status, detail = await self.fix_one(subtitle, kind, verdict, actions)
        except Attention as exc:
            return await asyncio.to_thread(self.done, subtitle, kind, "attention", f"{verdict.detail} {exc}".strip(), data, actions, changed=cased)
        except Retry as exc:
            self.ledger.record(self.video, subtitle, kind, "pending", str(exc), verdict=data, actions=actions, job_id=self.job["id"] if exc.changed or cased else None)
            return self.item(subtitle, kind, "pending", str(exc), data, actions)
        if self.latest is not None:
            verdict, data = self.latest, self.latest.as_dict()
        settled = status == "fixed" or self.latest is not None
        wording = self.score(verdict) if settled else (None, None)
        if settled and self.merge:
            state, record, _ = await self.merge_wording(subtitle, kind, verdict, actions)
            wording = (state, record)
        return await asyncio.to_thread(self.done, subtitle, kind, status, detail, data, actions, changed=True, wording=wording)

    def dub_track_shifted(self, subtitle: Path, kind: str, verdict) -> float | None:
        """The gap, when a dub caption is far from the English audio while it agrees with the translation (a separate
        file): then the English track is what is off, not the caption (My Hero Academia S06E21: 39.6 s). None otherwise."""
        if kind != "cc" or verdict.offset is None or abs(verdict.offset) < 10:
            return None
        orig = self.video.with_name(self.video.stem + ".en.srt")
        if not orig.is_file():
            return None
        gap, share = dub_gap(parse_subtitle(orig.read_bytes()), parse_subtitle(subtitle.read_bytes()))
        return verdict.offset if share >= 0.6 and abs(gap) <= 1.0 else None

    # ------------------------------------------------------------------ fixing
    async def fix_one(self, subtitle: Path, kind: str, verdict, actions: list[str]) -> tuple[str, str]:
        if not os.access(subtitle.parent, os.W_OK | os.X_OK):
            raise Attention("The media folder is read-only for SpeechDock, so nothing was changed.")
        shifted = self.dub_track_shifted(subtitle, kind, verdict)
        if shifted is not None:
            raise Attention(f"The English audio track looks {abs(shifted):.0f}s out of step with the picture: the dub caption "
                            "and the translation agree with each other but not with the English audio. Nothing was changed; "
                            "replace this download.")
        if verdict.kind in FIXABLE:
            fixed = await self.repair(subtitle, verdict, kind)
            if fixed.srt and fixed.verified and fixed.verified.kind == "in_sync":
                self.journal.write(subtitle, fixed.srt.encode("utf-8"), f"re-timed ({fixed.method}): {verdict.detail}")
                actions.append(f"Re-timed ({fixed.method}): {fixed.detail}")
                return "fixed", fixed.detail
            actions.append(f"Re-timing did not work: {fixed.detail}")
            if verdict.mode == "text" and verdict.kind != "messy":  # no single rule fits: place every line where it is heard
                fixed = await self.repair(subtitle, dataclasses.replace(verdict, kind="messy"), kind)
                if fixed.srt and fixed.verified and fixed.verified.kind == "in_sync":
                    self.journal.write(subtitle, fixed.srt.encode("utf-8"), f"re-timed ({fixed.method}): {verdict.detail}")
                    actions.append(f"Re-timed ({fixed.method}): {fixed.detail}")
                    return "fixed", fixed.detail
        if kind != "orig":
            raise Attention("It could not be re-timed, and this subtitle is not one SpeechDock replaces.")
        if self.audio_lang == "en" and (own := await self.from_video(subtitle, actions)):
            return "replaced", own
        if not badly_off(verdict):
            raise Attention("Slightly off, and re-timing did not check out, so the subtitle was kept as it is "
                            "rather than replaced.")
        replaced = await self.from_bazarr(subtitle, actions)
        if replaced:
            return "replaced", replaced
        if self.audio_lang == "en" and not self.anime:
            await self.generate(subtitle, actions)
            return "generated", "Generated from the English audio."
        if self.audio_lang == "en":
            raise Attention("No better subtitle was found.")
        raise Attention("No better subtitle was found, and SpeechDock does not translate foreign speech.")

    async def from_video(self, subtitle: Path, actions: list[str]) -> str | None:
        """Use the video's own English track in place of a subtitle that cannot be re-timed: it was made for this
        very video. The one holding the most of what was said wins; words it skipped are put back afterwards."""
        best = None
        for index, kind, data in await self.own_tracks():
            cues = tidy.collapse(tidy.parse_file(data, kind))
            if not tidy.coverage_ok(cues, self.duration):
                continue
            with tempfile.TemporaryDirectory(prefix="speechdock-own-", dir=self._workdir()) as tmp:
                copy = Path(tmp) / subtitle.name
                copy.write_text(tidy.render(cues), "utf-8")
                verdict = await self.check(copy)
            if verdict.kind == "in_sync" and verdict.wording and (best is None or verdict.wording["heard"] > best[0].wording["heard"]):
                best = verdict, index, cues
        if best is None:
            return None
        self.latest, index, cues = best
        self.journal.write(subtitle, tidy.render(cues).encode("utf-8"), f"replaced by the video's own English subtitle (track {index})")
        actions.append(f"Replaced by the video's own English subtitle (track {index}). {self.latest.detail}")
        return f"The video's own English subtitle is used. {self.latest.detail}"

    async def generate(self, subtitle: Path, actions: list[str]) -> None:
        """Write a subtitle from the English audio (the caption pipeline), with names taken from the old one."""
        settings = self.store.get_settings()
        model = settings["transcription_model"]
        engine = await self.engine_for(model)
        with tempfile.TemporaryDirectory(prefix="speechdock-sync-", dir=self._workdir()) as tmp:
            work = Path(tmp)

            async def extracting(fraction: float) -> None:
                await self._progress(0.3 * fraction)
            pcm, _, _ = await media.extract(self.video, self.audio, [], work, self.duration, extracting)
            bounds = await asyncio.to_thread(windows.window_bounds, pcm)
            words = []
            for number, (begin, end) in enumerate(bounds, 1):
                wav = await asyncio.to_thread(windows.read_window, pcm, begin, end)
                found, _ = await engine.transcribe_words(wav, model, "en")
                offset = begin / RATE
                words.extend(dataclasses.replace(word, start=word.start + offset, end=word.end + offset) for word in found)
                await self._progress(0.3 + 0.7 * number / len(bounds))
        old = [{"meta": {}, "cues": parse_subtitle(subtitle.read_bytes(), "srt")}]
        found = await asyncio.to_thread(analyse, words, old)
        if not found["srt"]:
            raise Attention("Too little speech was recognized in the English audio to generate a subtitle.")
        self.journal.write(subtitle, found["srt"].encode("utf-8"), "generated from the English audio")
        actions.append("Generated from the English audio.")

    def _workdir(self) -> Path:
        path = self.data_dir / "sync-work"
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ------------------------------------------------------------------ Bazarr's other subtitles
    async def from_bazarr(self, subtitle: Path, actions: list[str]) -> str | None:
        found = sources()
        if "bazarr" not in found or not ({"sonarr", "radarr"} & found.keys()):
            actions.append("Bazarr is not connected, so its other subtitles were not tried.")
            return None
        title = self.title
        if title.app is None or title.id is None:
            actions.append("Sonarr/Radarr do not know this video, so Bazarr could not be asked.")
            return None
        async with httpx.AsyncClient(timeout=60, trust_env=False) as client:
            library = Library(found, client)
            if title.app == "sonarr":
                ids = await library.episode_ids(title.id, arr_path(self.video, media.media_roots()))
                media_id, series_id = (ids[0] if ids else None), title.id
            else:
                media_id, series_id = title.id, None
        if media_id is None:
            actions.append("Sonarr has no episode for this file, so Bazarr could not be asked.")
            return None
        bazarr = Bazarr(found["bazarr"].url, found["bazarr"].key)
        original = subtitle.read_bytes()
        backup = self.journal.copy_aside(subtitle)
        cap = int(self.settings["sync_bazarr_daily_cap"])
        tried = self.ledger.bazarr_tried(self.video)
        notes: list[str] = []
        current: Path | None = subtitle  # the subtitle being judged (rejected ones are removed before the next try)
        attempts = 0
        kept = False  # the original was replaced (or Bazarr's own new pick is waiting), so its backup is the Undo copy

        def snapshot() -> dict[Path, int]:
            result = {}
            for path in media.sidecar_subtitles(self.video):
                try:
                    result[path] = path.stat().st_mtime_ns
                except OSError:
                    pass
            return result

        def arrived(before: dict[Path, int]) -> list[Path]:
            return [path for path, stamp in snapshot().items() if before.get(path) != stamp and path.name.endswith(".srt") and not path.name.endswith(".cc.srt")]

        def count(candidate: str) -> None:
            self.ledger.note_bazarr_download(self.video, candidate)

        def used() -> int:
            return self.ledger.bazarr_downloads_since(local_midnight_utc())

        def restore() -> None:
            """Nothing better was found: leave the original as it was."""
            if current is not None and current != subtitle:
                current.unlink(missing_ok=True)
            if not subtitle.exists() or subtitle.read_bytes() != original:
                self._put(subtitle, original)
            if not kept:
                backup.unlink(missing_ok=True)

        async def dispose(path: Path) -> None:
            """A rejected subtitle goes: Bazarr blacklists one it downloaded (and may fetch another), else it is deleted."""
            if not path.exists():
                return
            entry = await bazarr.downloaded_by_bazarr(title.app, media_id, path)
            if entry:
                count(f"blacklist:{entry['provider']}:{entry['subs_id']}")
                await bazarr.blacklist(title.app, series_id, media_id, entry)
                notes.append(f"blacklisted the {entry['provider']} subtitle in Bazarr")
            else:
                path.unlink(missing_ok=True)

        try:
            while attempts < MAX_BAZARR_TRIES:
                if used() >= cap:
                    restore()
                    raise Retry(f"Bazarr's daily limit ({cap} download{'s' if cap != 1 else ''}) is used up; it is tried again another day.")
                before = snapshot()
                if current is not None:
                    before.pop(current, None)
                    await dispose(current)
                    current = None
                new = arrived(before)
                picked = "Bazarr's own pick"
                if not new:
                    candidates = [c for c in await bazarr.candidates(title.app, media_id) if candidate_key(c) not in tried]
                    if not candidates:
                        notes.append("Bazarr had no other subtitle to offer")
                        break
                    chosen = candidates[0]
                    tried.add(candidate_key(chosen))
                    count(candidate_key(chosen))
                    await bazarr.download(title.app, series_id, media_id, chosen)
                    picked = f"{chosen.get('provider')} (score {chosen.get('score')}%)"
                    new = arrived(before)
                    if not new:
                        attempts += 1
                        notes.append(f"the {chosen.get('provider')} download did not arrive")
                        continue
                attempts += 1
                path = max(new, key=lambda p: p.stat().st_mtime)
                for extra in (p for p in new if p != path):
                    extra.unlink(missing_ok=True)
                data = path.read_bytes()
                verdict = await self.check(path)
                final = data if verdict.kind == "in_sync" else None
                if final is None and verdict.kind in FIXABLE:
                    fixed = await self.repair(path, verdict)
                    if fixed.srt and fixed.verified and fixed.verified.kind == "in_sync":
                        final = fixed.srt.encode("utf-8")
                if final is not None:
                    self.take(subtitle, path, backup, final, picked)
                    kept = True
                    actions.extend(notes)
                    message = f"{picked}: {verdict.detail}" + ("" if final is data else " Re-timed and confirmed.")
                    actions.append(f"Replaced from Bazarr. {message}")
                    return message
                notes.append(f"{picked} was not in sync ({verdict.kind.replace('_', ' ')})")
                current = path
            before = snapshot()
            if current is not None:
                before.pop(current, None)
                await dispose(current)
                current = None
            fresh = arrived(before)
            if fresh:
                # Bazarr searched again by itself after a blacklist: its pick takes the place, and is checked on its own next
                path = max(fresh, key=lambda p: p.stat().st_mtime)
                self.take(subtitle, path, backup, path.read_bytes(), "Bazarr's own pick")
                kept = True
                raise Retry("Bazarr put a new subtitle in place; it is checked next. " + "; ".join(notes), changed=True)
            restore()
            actions.extend(notes)
            return None
        except BazarrError as exc:
            actions.extend(notes)
            actions.append(str(exc))
            restore()
            return None

    def _put(self, path: Path, data: bytes) -> None:
        tmp = path.with_name(f".{path.name}.speechdock.tmp")
        tmp.write_bytes(data)
        os.chmod(tmp, 0o666)
        os.replace(tmp, path)

    def take(self, subtitle: Path, found: Path, backup: Path, final: bytes, picked: str) -> None:
        """Make ``final`` (Bazarr's subtitle, perhaps re-timed) the file at ``subtitle``, journaled so Undo restores the original."""
        self.journal.replaced(subtitle, backup, "replaced by a subtitle from Bazarr")
        if found != subtitle:
            found.unlink(missing_ok=True)
        if subtitle.exists():
            self.journal.adopt(subtitle, final, f"downloaded by Bazarr: {picked}")
        else:
            self.journal.write(subtitle, final, f"downloaded by Bazarr: {picked}")


class Retry(Exception):
    """Nothing is decided yet: the subtitle stays pending (``changed``: a file was replaced and can be undone)."""

    def __init__(self, message: str, changed: bool = False):
        super().__init__(message)
        self.changed = changed


async def run_sync_job(app: FastAPI, job: dict, progress, data_dir: Path, engine_for) -> dict:
    return await Run(app, job, progress, data_dir, engine_for).run()


# ---------------------------------------------------------------------------------------------- API
class SyncBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    subtitle: str | None = None


class UndoBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subtitle: str


class SyncBatchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paths: list[str] = Field(min_length=1, max_length=5000)


class MostWatchedBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    titles: int = Field(default=10, ge=1, le=100)


def attach_sync_routes(app: FastAPI) -> None:
    router = APIRouter(prefix="/api/subtitles/sync", tags=["subtitles"])

    async def queue(request: Request, paths: list[str], action: str, subtitle: str | None = None) -> dict:
        queued, existing, rejected = [], [], []
        for value in dict.fromkeys(paths):
            try:
                path = str(await asyncio.to_thread(media.resolve_media_path, value))
                job, created = await request.app.state.jobs.submit_sync(source="subtitles", path=path, action=action, subtitle=subtitle, force=True)
            except (media.MediaError, QueueFull) as exc:
                rejected.append({"path": value, "error": str(exc)})
                continue
            (queued if created else existing).append({"path": path, "job_id": job["id"]})
        return {"queued": queued, "already_queued": existing, "rejected": rejected}

    @router.get("/status")
    async def status(request: Request):
        state = request.app.state
        settings = state.store.get_settings()
        counts = state.sync_ledger.counts()
        waiting = state.store.db.execute("SELECT status,COUNT(*) FROM jobs WHERE task='sync' AND status IN ('queued','running') GROUP BY status").fetchall()
        return {"mode": settings["subtitle_sync"], "window": [settings["sync_window_start"], settings["sync_window_end"]],
                "in_window": in_window(datetime.now(), settings["sync_window_start"], settings["sync_window_end"]),
                "counts": counts, "total": sum(counts.values()),
                "wording": {"mode": settings["subtitle_wording"], "bar": settings["wording_bar"], "counts": state.sync_ledger.wording_counts()}, "queue": {row[0]: row[1] for row in waiting},
                "last_scan": state.sync_scheduler.last_scan, "ranking": state.sync_scheduler.last_ranking,
                "bazarr_downloads_today": state.sync_ledger.bazarr_downloads_since(local_midnight_utc()),
                "bazarr_daily_cap": settings["sync_bazarr_daily_cap"], "plex": plex._config() is not None,
                "notifications": state.notifier.configured}

    @router.get("/list")
    async def listing(request: Request, status: str | None = None, search: str | None = None, limit: int = 50, offset: int = 0,
                      wording: str | None = None):
        if status is not None and status not in STATUSES:
            raise HTTPException(422, "Unknown status")
        if wording is not None and wording not in WORDING_STATES:
            raise HTTPException(422, "Unknown wording state")
        return request.app.state.sync_ledger.listing(status, max(1, min(limit, 200)), max(0, offset), search, wording)

    @router.post("/check", status_code=202)
    async def check_one(request: Request, body: SyncBody):
        """Queue a check of one video (or of just ``subtitle``): measures and records, whatever the mode."""
        result = await queue(request, [body.path], "check", body.subtitle)
        if result["rejected"]:
            raise HTTPException(422, result["rejected"][0]["error"])
        return result

    @router.post("/check/batch", status_code=202)
    async def check_batch(request: Request, body: SyncBatchBody):
        return await queue(request, body.paths, "check")

    @router.post("/fix", status_code=202)
    async def fix_one(request: Request, body: SyncBody):
        """Queue a repair of one video's out-of-sync subtitle(s), whatever the mode: re-time, then Bazarr, then generate."""
        result = await queue(request, [body.path], "fix", body.subtitle)
        if result["rejected"]:
            raise HTTPException(422, result["rejected"][0]["error"])
        return result

    @router.post("/wording", status_code=202)
    async def wording_one(request: Request, body: SyncBody):
        """Queue the wording merge of one video (or of just ``subtitle``), whatever the mode: the subtitle is checked, and
        where independent speech models agree it left words out or worded them differently, it is corrected. Undo puts it back."""
        result = await queue(request, [body.path], "wording", body.subtitle)
        if result["rejected"]:
            raise HTTPException(422, result["rejected"][0]["error"])
        return result

    @router.post("/wording/batch", status_code=202)
    async def wording_batch(request: Request, body: SyncBatchBody):
        return await queue(request, body.paths, "wording")

    @router.post("/most-watched", status_code=202)
    async def most_watched(request: Request, body: MostWatchedBody | None = None):
        """Queue the unchecked videos of the most-played titles now (ranked from Plex's watch history), outside the window."""
        result = await request.app.state.sync_scheduler.check_most_watched((body or MostWatchedBody()).titles)
        if result is None:
            raise HTTPException(502, "Plex's watch history is not available, so there is no most-watched ranking.")
        return result

    @router.post("/scan")
    async def scan(request: Request):
        """Look through the library now and register every subtitle not yet checked."""
        return await request.app.state.sync_scheduler.scan()

    @router.post("/undo")
    async def undo(request: Request, body: UndoBody):
        """Undo the change SpeechDock made to one subtitle (re-timed, replaced from Bazarr or generated)."""
        state = request.app.state
        subtitle = body.subtitle
        row = state.sync_ledger.get(subtitle)
        if row is None or not row["job_id"]:
            raise HTTPException(409, "SpeechDock has not changed this subtitle")
        job = state.store.get_job(row["job_id"], internal=True)
        entries = ((job or {}).get("result_json") or {}).get("journal") or []
        mine = [entry for entry in entries if subtitle in (entry.get("path"), entry.get("src"))]
        if not mine:
            raise HTTPException(409, "The record of that change is gone")
        undone = await asyncio.to_thread(tidy.undo, mine)
        if not undone:
            raise HTTPException(409, "The subtitle was changed again afterwards, or the original has been removed from the quarantine")
        await asyncio.to_thread(state.sync_ledger.mark_undone, subtitle, "Put back as it was; kept as it is until it changes or is checked again.")
        await plex.refresh_folder(str(Path(subtitle).parent))
        return {"undone": undone}

    app.include_router(router)
