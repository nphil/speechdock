"""Subtitle sync checking and repair: listen to the audio, compare with the subtitle, retime it if it can be fixed.

``check`` measures; ``repair`` builds a retimed copy and verifies it at new spots. Neither writes any file.
See ``measure.py`` for how a check works.

The speech services (audio clips, recognition, voice detection) come from a ``Speech`` object: pass one as
``speech=`` or set the process default once with ``use_speech``.
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path

from ..captions import media
from . import align, measure, subs, wording
from .measure import Config
from .model import Clip, Repair, Spot, SyncVerdict, Transcript, Word
from .speech import EngineSpeech, Speech, language_code

__all__ = ["Clip", "Config", "EngineSpeech", "Repair", "Speech", "Spot", "SyncVerdict", "Transcript", "Word", "check", "match_wording",
           "repair", "use_speech"]

ANIME_DUB_TOLERANCE = 0.75  # an anime dub caption follows the dub loosely
_speech: Speech | None = None


def use_speech(speech: Speech | None) -> None:
    """Set the speech services checks use when none is passed."""
    global _speech
    _speech = speech


def _services(speech: Speech | None) -> Speech:
    speech = speech or _speech
    if speech is None:
        raise RuntimeError("No speech services: pass speech= or call use_speech() first")
    return speech


async def _report(progress, fraction: float) -> None:
    if progress is not None:
        result = progress(min(1.0, max(0.0, fraction)))
        if asyncio.iscoroutine(result):
            await result


def _lang(code: str) -> str:
    return language_code(code) or code.lower()


def _load(subtitle: Path) -> subs.Subtitle:
    return subs.parse(subtitle.read_bytes(), subtitle.suffix)


async def _length(video: Path, audio: dict) -> float:
    probed = await media.probe(video)
    if not any(s.get("index") == audio.get("index") for s in probed["streams"]):
        raise media.MediaError("The chosen audio stream is not in the video")
    return probed["duration"] or 0.0


def _checker(speech: Speech, video: Path, audio: dict, sub: subs.Subtitle, duration: float, *, audio_lang: str,
             sub_lang: str, anime: bool, cfg: Config, tick=None) -> measure.Checker:
    text = (language_code(audio_lang) or sub_lang) == sub_lang or not language_code(audio_lang)
    return measure.Checker(
        partial(speech.clip, video, audio), sub, sub_lang, language_code(audio_lang), duration, cfg,
        transcribe=speech.transcribe, vad=speech.vad, strict=anime,
        tolerance=ANIME_DUB_TOLERANCE if anime and text else None, tick=tick)


def _ticker(progress, expected: int):
    done = 0

    async def tick() -> None:
        nonlocal done
        done += 1
        await _report(progress, 0.95 * min(1.0, done / expected))
    return tick


async def check(video: Path, subtitle: Path, *, audio: dict, audio_lang: str, sub_lang: str = "en", anime: bool = False,
                progress: Callable[[float], Awaitable[None] | None] | None = None, speech: Speech | None = None,
                config: Config | None = None) -> SyncVerdict:
    """Listen to the audio at spots through the video and say how the subtitle sits against it.

    ``audio`` is the ffprobe stream dict of the track to listen to. ``progress(fraction)`` is awaited as spots are
    measured and may raise to cancel."""
    cfg = config or Config()
    speech = _services(speech)
    sub = _load(subtitle)
    duration = await _length(video, audio)
    checker = _checker(speech, video, audio, sub, duration, audio_lang=audio_lang, sub_lang=_lang(sub_lang), anime=anime,
                       cfg=cfg, tick=_ticker(progress, cfg.clips + 3))
    verdict = await checker.run()
    await _report(progress, 1.0)
    return verdict


_METHODS = {"offset": "shift", "drift": "stretch", "cut": "cut", "messy": "realign"}


async def repair(video: Path, subtitle: Path, verdict: SyncVerdict, *, audio: dict, audio_lang: str, sub_lang: str = "en",
                 anime: bool = False, progress: Callable[[float], Awaitable[None] | None] | None = None,
                 speech: Speech | None = None, config: Config | None = None) -> Repair:
    """A retimed copy of the subtitle for an offset, drift, cut or messy verdict, checked at new spots.

    Nothing is written. Use ``srt`` only when ``verified`` is in sync."""
    method = _METHODS.get(verdict.kind)
    if method is None:
        return Repair(None, None, None, f"A '{verdict.kind}' result can't be repaired by retiming.")
    cfg = config or Config()
    speech = _services(speech)
    sub = _load(subtitle)
    sub_lang = _lang(sub_lang)
    duration = await _length(video, audio)
    if verdict.kind == "messy":
        language = language_code(audio_lang) or sub_lang

        async def listening(fraction: float) -> None:
            await _report(progress, 0.8 * fraction)

        words = await speech.track_words(video, audio, language, duration or None, listening)
        fixed, share = await asyncio.to_thread(align.realign, sub, words, 0.6, anime)
        if fixed is None:
            return Repair(None, method, None, f"Only {share:.0%} of the subtitle's lines could be found in the audio, "
                          "so they were not re-placed.")
    else:
        fixed = measure.apply_fix(sub, verdict)
    checker = _checker(speech, video, audio, fixed, duration, audio_lang=audio_lang, sub_lang=sub_lang, anime=anime, cfg=cfg,
                       tick=_ticker(progress, 5))
    verified = await measure.verify(checker)
    await _report(progress, 1.0)
    good = verified.kind == "in_sync"
    detail = {"shift": "Shifted every line.", "stretch": "Stretched the timing to match the framerate.",
              "cut": "Shifted each part of the subtitle separately.", "realign": "Placed each line where it is spoken."}[method]
    return Repair(fixed.dumps(), method, verified,
                  f"{detail} {verified.detail}" if good else f"{detail} But it did not check out: {verified.detail}")


async def match_wording(video: Path, subtitle: Path, verdict: SyncVerdict, *, audio: dict, second_model: str,
                        bar: float = wording.DEFAULT_BAR, duration: float | None = None,
                        progress: Callable[[float], Awaitable[None] | None] | None = None, speech: Speech | None = None,
                        config: Config | None = None, tracks=None) -> wording.Outcome:
    """Merge what two speech models agree was said into an in-sync English subtitle (``wording.match``).

    ``verdict`` is a text-mode check of ``subtitle`` (its recorded clips are the evidence); ``tracks`` gives the
    video's own English tracks when the caller has them already. Nothing is written."""
    async def reporting(fraction: float) -> None:
        await _report(progress, fraction)
    return await wording.match(video, subtitle, verdict, audio=audio, speech=_services(speech), second_model=second_model,
                               bar=bar, config=config, duration=duration, progress=reporting, tracks=tracks)
