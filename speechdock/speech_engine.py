"""The client for a text-to-speech model that runs in llama-swap, next to the speech-to-text models.

One request makes one clip and answers with raw 24 kHz 16-bit mono sound. The model serves one request at a
time, so a request that arrives right after another finished can be told "busy" (409) for a moment; that is
retried. Waiting is of two kinds, kept apart so a job can say which: the engine is down or reloading (the usual
bounded wait), and the model could not start because the graphics card is full (a much longer wait, since a chat
model that fills the card goes away by itself when it has been idle for a while).
"""
from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable
from urllib.parse import quote

import httpx

from .engine import (ENGINE_WAIT_SECONDS, MODEL_NOT_STARTED, RETRY_CAP_SECONDS, RETRY_FIRST_SECONDS, TRANSIENT_ERRORS,
                     TRANSIENT_STATUS, EngineError, EngineUnavailable, EngineWait, _base_url)

log = logging.getLogger("speechdock.speech")

MEMORY_REASON = "the speech model could not start (graphics memory in use?)"
BUSY_RETRIES = 120
CFG_SCALE = 4
# A clip may not be longer than its text allows (the same rule ``speech_audio.judge`` applies afterwards), and a
# request may not run longer than a model working at a tenth of real time would need, with generous slack. A model
# that keeps streaming sound is stopped by both limits instead of filling memory for as long as it likes.
MAX_SECONDS_FLOOR = 8.0
MAX_CHARS_PER_SECOND_SLOWEST = 5.0
SLACK_SECONDS_PER_AUDIO_SECOND = 15.0
SLACK_BASE_SECONDS = 300.0


def clip_limits(text: str, sample_rate: int, settings: dict) -> tuple[int, float]:
    """(most PCM bytes a clip for ``text`` may have, most wall-clock seconds one request may take)."""
    seconds = max(MAX_SECONDS_FLOOR, len(text) / MAX_CHARS_PER_SECOND_SLOWEST + 3.0)
    deadline = min(float(settings.get("inference_timeout_seconds", 3600)), SLACK_BASE_SECONDS + SLACK_SECONDS_PER_AUDIO_SECOND * seconds)
    return int(seconds * sample_rate * 2), deadline


def is_memory_wait(reason: str) -> bool:
    return "could not start" in reason


class SpeechModelError(EngineError):
    """The speech model answered, but not with a usable clip."""


class TtsClient:
    """Makes clips with one registered text-to-speech model. ``on_wait(reason, waited_seconds)`` is awaited
    before every pause (a job uses it to notice a cancel and to show why it is waiting)."""

    def __init__(self, settings: dict, model_id: str, *, sample_rate: int = 24000,
                 on_wait: Callable[[str, float], Awaitable[None]] | None = None):
        self.url = _base_url(settings["engine_url"])
        self._settings = settings
        self.model_id = model_id
        self.sample_rate = sample_rate
        self.timeout = httpx.Timeout(float(settings.get("inference_timeout_seconds", 3600)), connect=float(settings.get("connect_timeout_seconds", 10)))
        first = float(settings.get("engine_retry_seconds", RETRY_FIRST_SECONDS))
        self._outage = EngineWait(float(settings.get("engine_wait_seconds", ENGINE_WAIT_SECONDS)), first, max(first, RETRY_CAP_SECONDS), on_wait)
        self._memory = EngineWait(float(settings.get("speech_wait_seconds", 21600)), first, max(first, RETRY_CAP_SECONDS * 4), on_wait)
        self._busy_pause = float(settings.get("speech_busy_seconds", 0.3))

    def _route(self, tail: str) -> str:
        # llama-swap routes a multipart request by the model in the path; the body is not read for routing.
        return f"{self.url}/upstream/{quote(self.model_id, safe='')}{tail}"

    async def synthesize(self, *, text: str, instruction: str, seed: int, cfg_scale: float = CFG_SCALE,
                         anchor_wav: bytes | None = None, anchor_text: str | None = None) -> bytes:
        """One clip as raw PCM. With an anchor, the voice of that clip is continued; without, the voice is
        designed from the instruction alone."""
        # Always a multipart form (also without a sample), which is what the model's server is documented to take.
        files = {"text": (None, text), "instruction": (None, instruction), "cfg_scale": (None, str(cfg_scale)), "seed": (None, str(seed))}
        if anchor_wav is not None:
            files["ref_text"] = (None, anchor_text or "")
            files["ref_audio"] = ("anchor.wav", anchor_wav, "audio/wav")
        max_bytes, deadline = clip_limits(text, self.sample_rate, self._settings)
        busy = 0
        while True:
            try:
                async with asyncio.timeout(deadline), httpx.AsyncClient(timeout=self.timeout, trust_env=False) as client:
                    async with client.stream("POST", self._route("/v1/audio/speech"), files=files) as response:
                        if response.status_code == 409:
                            reason = None
                            busy += 1
                            if busy > BUSY_RETRIES:
                                raise EngineError("The speech model stayed busy")
                        elif response.status_code >= 400:
                            head = bytearray()  # only the start of an error page is ever read: it is classified, never kept
                            async for chunk in response.aiter_bytes():
                                head += chunk
                                if len(head) >= 2000:
                                    break
                            body = bytes(head[:2000]).decode("utf-8", "replace")
                            if response.status_code in TRANSIENT_STATUS:
                                reason = f"HTTP {response.status_code}"
                            elif response.status_code == 500 and MODEL_NOT_STARTED.search(body):
                                reason = MEMORY_REASON
                            else:
                                raise EngineError(f"The speech model returned HTTP {response.status_code}")
                        else:
                            pcm = bytearray()
                            async for chunk in response.aiter_bytes():
                                pcm += chunk
                                if len(pcm) > max_bytes:
                                    raise SpeechModelError("The speech model returned far more sound than the text allows")
                            self._outage.recovered()
                            self._memory.recovered()
                            return bytes(pcm)
            except TimeoutError:
                raise SpeechModelError("The speech model took too long to make one clip") from None
            except TRANSIENT_ERRORS as exc:
                reason = type(exc).__name__
            except httpx.HTTPError as exc:
                raise EngineError(f"The speech model request failed: {type(exc).__name__}") from exc
            if reason is None:
                await asyncio.sleep(self._busy_pause if busy < 10 else 2.0)
            elif is_memory_wait(reason):
                await self._memory.pause(reason)
            else:
                await self._outage.pause(reason)

    async def unload(self) -> bool:
        """Ask llama-swap to stop this model so its graphics memory is free for another model. Only ever a
        model SpeechDock registered itself. False when the engine would not (or could not) do it."""
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=float(self.timeout.connect)), trust_env=False) as client:
                response = await client.post(f"{self.url}/api/models/unload/{quote(self.model_id, safe='')}")
        except httpx.HTTPError:
            return False
        if response.status_code >= 400:
            log.info("The engine did not unload %s (HTTP %s); it will leave by itself when idle", self.model_id, response.status_code)
            return False
        return True


__all__ = ["TtsClient", "SpeechModelError", "EngineUnavailable", "is_memory_wait", "MEMORY_REASON", "CFG_SCALE"]
