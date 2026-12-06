"""What the sync check needs from SpeechDock's own machinery: audio clips, words, speech regions.

``Speech`` is the seam: the check only talks to it, so tests use a fake and the service uses ``EngineSpeech``.
``EngineSpeech`` reads clips from the video in place with ffmpeg, recognizes them through the same engine request
code the caption pipeline uses (Parakeet for English, Whisper small otherwise) and finds speech with the bundled
Silero voice detector.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from .. import engine as engine_mod
from ..languages import LANGUAGES
from ..audio import RATE, SpeechDetector, _pcm_wav, tool_failure
from ..captions import media, windows
from .model import Transcript, Word

PARAKEET_MODEL = "speechdock-import-f87f786c692e4729af3986aa65817870"  # English, real word timings
WHISPER_MODEL = "speechdock-small"  # any language, language detection
DEFAULT_VAD_MODEL = "/opt/speechdock/models/silero-vad-v5.1.onnx"

# ISO 639-2 (B and T) codes ffprobe and Sonarr/Radarr report -> the two-letter code the engine uses.
_THREE = {
    "eng": "en", "jpn": "ja", "spa": "es", "por": "pt", "fre": "fr", "fra": "fr", "ger": "de", "deu": "de", "ita": "it",
    "kor": "ko", "chi": "zh", "zho": "zh", "rus": "ru", "hin": "hi", "ara": "ar", "pol": "pl", "dut": "nl", "nld": "nl",
    "tur": "tr", "swe": "sv", "nor": "no", "nob": "no", "dan": "da", "fin": "fi", "tha": "th", "vie": "vi", "ind": "id",
    "heb": "he", "ukr": "uk", "cze": "cs", "ces": "cs", "hun": "hu", "gre": "el", "ell": "el", "rum": "ro", "ron": "ro",
    "tam": "ta", "tel": "te", "fil": "tl", "tgl": "tl", "cmn": "zh", "yue": "zh",
}
_UNKNOWN = {"", "und", "unknown", "undetermined", "zxx", "mis", "mul", "?"}


def language_code(value: str | None) -> str:
    """Any language tag (``eng``, ``en``, ``en-US``, ``English``) as the two-letter code; ``""`` when unknown."""
    code = (value or "").strip().lower().replace("_", "-")
    if code in _UNKNOWN:
        return ""
    if code in _THREE:
        return _THREE[code]
    code = code.split("-")[0]
    if code in _THREE:
        return _THREE[code]
    if code in LANGUAGES:
        return code
    names = {name: short for short, name in LANGUAGES.items()}
    return names.get(code, "")


class Speech(Protocol):
    """Audio and speech services for one check; every call may be awaited many times per video."""

    async def clip(self, video: Path, audio: dict, start: float, length: float) -> np.ndarray | None:
        """Mono 16 kHz float32 samples of the chosen audio stream, or None when they cannot be read."""

    async def transcribe(self, samples: np.ndarray, language: str | None, model: str | None = None) -> Transcript:
        """Words heard in a clip, with times in seconds from its start. ``language`` None: not known, detect it.
        ``model``: a specific speech model instead of the usual one for the language."""

    async def vad(self, samples: np.ndarray) -> list[tuple[float, float]]:
        """Speech regions of a clip, in seconds from its start."""

    async def track_words(self, video: Path, audio: dict, language: str, duration: float | None,
                          progress: Callable[[float], Awaitable[None]], model: str | None = None) -> list[Word]:
        """Every word of the whole audio track, with times in seconds from the start of the video. ``model``: a
        specific speech model instead of the usual one for the language (word times are rough for non-Parakeet ones)."""

    async def track_models(self, video: Path, audio: dict, language: str, duration: float | None,
                           progress: Callable[[float], Awaitable[None]], models: list[str | None]) -> list[list[Word]]:
        """The whole audio track recognized once per model (None: the usual one for the language), words timed."""


def regions_from_probabilities(probabilities, hop: int = 512, min_silence: float = 0.3, pad: float = 0.1,
                               min_speech: float = 0.15) -> list[tuple[float, float]]:
    """Silero's per-frame speech probabilities as speech regions: start at 0.5, end after 0.3 s below 0.35."""
    step = hop / RATE
    regions, start, quiet_since, last_loud = [], None, None, 0.0
    for index, p in enumerate(probabilities):
        t = index * step
        if p >= 0.5:
            if start is None:
                start = t
            quiet_since, last_loud = None, t + step
        elif start is not None and p < 0.35:
            quiet_since = t if quiet_since is None else quiet_since
            if t + step - quiet_since >= min_silence:
                regions.append((start, last_loud))
                start = quiet_since = None
    if start is not None:
        regions.append((start, last_loud))
    return [(max(0.0, s - pad), e + pad) for s, e in regions if e - s >= min_speech]


def _wav(samples: np.ndarray) -> bytes:
    return _pcm_wav((np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes())


class EngineSpeech:
    """``Speech`` on SpeechDock's own speech engine, voice detector and ffmpeg.

    ``engine_for(model_id)`` returns an ``Engine`` ready for that model (the service waits for the model to be
    registered, and builds the engine with its wait hook, so a restarting engine is waited for, not failed).
    """

    def __init__(self, engine_for: Callable[[str], Awaitable[engine_mod.Engine]], *, vad_model: Path | None = None,
                 workdir: Path | None = None, parakeet_model: str = PARAKEET_MODEL, whisper_model: str = WHISPER_MODEL,
                 clip_timeout: float = 180):
        self.engine_for = engine_for
        self.vad_model = Path(vad_model or os.environ.get("SPDOCK_VAD_MODEL", DEFAULT_VAD_MODEL))
        self.workdir = workdir
        self.parakeet_model, self.whisper_model = parakeet_model, whisper_model
        self.clip_timeout = clip_timeout
        self._detector: SpeechDetector | None = None
        self._detector_lock = asyncio.Lock()
        self._engines: dict[str, engine_mod.Engine] = {}

    async def _engine(self, model: str) -> engine_mod.Engine:
        if model not in self._engines:
            self._engines[model] = await self.engine_for(model)
        return self._engines[model]

    async def clip(self, video: Path, audio: dict, start: float, length: float) -> np.ndarray | None:
        # Seeking before -i reads only the part wanted, so a check never extracts the whole track.
        code, out, err = await media._run(
            ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{length:.3f}", "-i", str(video),
             "-map", f"0:{audio['index']}", "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"],
            timeout=self.clip_timeout)
        if code:
            raise media.MediaError(tool_failure("Could not read audio from the video", "ffmpeg", code, err))
        return np.frombuffer(out, dtype="<f4").astype(np.float32) if out else None

    async def _words(self, wav: bytes, language: str, model: str | None = None) -> list[Word]:
        model = model or (self.parakeet_model if language == "en" else self.whisper_model)
        found, _ = await (await self._engine(model)).transcribe_words(wav, model, language)
        return [Word(w.start, w.end, w.text, w.confidence) for w in found]

    async def transcribe(self, samples: np.ndarray, language: str | None, model: str | None = None) -> Transcript:
        wav = _wav(samples)
        probability = 1.0
        if not language:
            engine = await self._engine(self.whisper_model)
            detected = await engine.detect(wav, self.whisper_model)
            language, probability = detected["language_code"], detected.get("probability", 1.0)
        return Transcript(await self._words(wav, language, model), language, probability)

    async def vad(self, samples: np.ndarray) -> list[tuple[float, float]]:
        if samples.size < RATE // 2:
            return []
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()

        def run() -> list[float]:
            detector = self._detector
            if detector is None:
                detector = self._detector = SpeechDetector(self.vad_model)
            # The detector streams: its state belongs to one recording, so start every clip fresh.
            detector.state = np.zeros_like(detector.state)
            detector.context = np.zeros_like(detector.context)
            return list(detector.probabilities(pcm))

        async with self._detector_lock:
            probabilities = await asyncio.to_thread(run)
        return regions_from_probabilities(probabilities)

    async def track_words(self, video: Path, audio: dict, language: str, duration: float | None,
                          progress: Callable[[float], Awaitable[None]], model: str | None = None) -> list[Word]:
        return (await self.track_models(video, audio, language, duration, progress, [model]))[0]

    async def track_models(self, video: Path, audio: dict, language: str, duration: float | None,
                           progress: Callable[[float], Awaitable[None]], models: list[str | None]) -> list[list[Word]]:
        """The caption pipeline's way: read the track once, cut it at quiet points, recognize window by window, once
        per model (None: the usual one for ``language``). The first model must answer every window; a window a later
        model's answer is refused for (Whisper's cue timings fail the engine's checks now and then) just has no
        words from that model."""
        if self.workdir is not None:
            self.workdir.mkdir(parents=True, exist_ok=True)  # the data volume starts without it
        work = Path(tempfile.mkdtemp(prefix="sync-", dir=self.workdir))
        try:
            async def extracting(fraction: float) -> None:
                await progress(0.4 * fraction)

            pcm, _, _ = await media.extract(video, audio, [], work, duration, extracting)
            if not pcm.stat().st_size:
                raise media.MediaError("The audio stream contains no audio.")
            bounds = await asyncio.to_thread(windows.window_bounds, pcm)
            results: list[list[Word]] = []
            steps, done = len(bounds) * len(models), 0
            for number, model in enumerate(models):
                words: list[Word] = []
                for begin, end in bounds:
                    wav = await asyncio.to_thread(windows.read_window, pcm, begin, end)
                    offset = begin / RATE
                    try:
                        found = await self._words(wav, language, model)
                    except engine_mod.ResponseRejected:
                        if number == 0:
                            raise
                        found = []
                    words.extend(Word(w.start + offset, w.end + offset, w.text, w.prob) for w in found)
                    done += 1
                    await progress(0.4 + 0.6 * done / steps)
                results.append(words)
            return results
        finally:
            shutil.rmtree(work, ignore_errors=True)
