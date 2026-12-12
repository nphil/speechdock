"""Audio checks and finishing for speech clips: what the model returned is raw 24 kHz 16-bit mono sound.

``judge`` decides whether a clip is usable at all (silent, clipped, or the wrong length for its text).
``tidy`` trims the silence at both ends and shortens long silent stretches in the middle. ``finish`` brings
every clip to the same loudness and encodes it (AAC in an m4a file, or WAV). ``for_transcription`` makes the
16 kHz copy the word check listens to. Everything here is ffmpeg plus numpy; no model is involved.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24000
FRAME = SAMPLE_RATE // 50  # 20 ms
TARGET_LUFS = -19.0  # one level for every clip: comfortable speech, well below full scale
TRUE_PEAK_DB = {"m4a": -3.0, "wav": -1.5}  # AAC can overshoot the ceiling it was given, so the lossy format keeps more room
LEAD_PAD_S = 0.12
TAIL_PAD_S = 0.35
LONG_GAP_S = 1.5  # a silent stretch inside a clip longer than this is shortened
KEPT_GAP_S = 0.5
CLIPPED_SAMPLE = 0.999
CLIPPED_FRACTION = 0.005
MIN_CHARS_PER_SECOND = 5.0  # slower than this is a stall (a clip may take at most chars/5 + 1.5 s)
MAX_CHARS_PER_SECOND = 40.0  # faster than this is a clip that skipped words
MIN_SECONDS = 0.3
FORMATS = {"m4a": ".m4a", "wav": ".wav"}
MEDIA_TYPES = {"m4a": "audio/mp4", "wav": "audio/wav"}


class AudioError(Exception):
    """ffmpeg could not process a clip."""


def decode_pcm(pcm: bytes) -> np.ndarray:
    """Little-endian 16-bit mono PCM as floats in -1..1 (an odd trailing byte is dropped)."""
    return np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0


def encode_pcm(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def seconds(samples: np.ndarray) -> float:
    return len(samples) / SAMPLE_RATE


def _frame_db(samples: np.ndarray) -> np.ndarray:
    count = len(samples) // FRAME
    if count == 0:
        return np.full(1, -120.0)
    frames = samples[: count * FRAME].reshape(count, FRAME)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-6))


def _speech_threshold(db: np.ndarray) -> float:
    """Frames more than 40 dB under the loud part of the clip (and never above -45 dBFS) count as silence."""
    return min(-45.0, float(np.percentile(db, 95)) - 40.0)


def judge(samples: np.ndarray, text: str) -> str | None:
    """Why a clip cannot be used, or None. A clip that fails here is never a candidate for 'best attempt'."""
    length = seconds(samples)
    if length < MIN_SECONDS:
        return "the clip was empty"
    peak = float(np.max(np.abs(samples)))
    db = _frame_db(samples)
    if peak < 0.01 or float(np.percentile(db, 95)) < -50.0:
        return "the clip was silent"
    if float(np.mean(np.abs(samples) >= CLIPPED_SAMPLE)) >= CLIPPED_FRACTION:
        return "the clip was distorted (clipped)"
    chars = max(1, len(text.strip()))
    if length < chars / MAX_CHARS_PER_SECOND:
        return "the clip was far too short for the text"
    if length > chars / MIN_CHARS_PER_SECOND + 1.5:
        return "the clip was far too long for the text"
    return None


def tidy(samples: np.ndarray) -> np.ndarray:
    """Trim the silence before and after the speech (keeping a short natural pad) and shorten long silent
    stretches inside it."""
    db = _frame_db(samples)
    loud = db > _speech_threshold(db)
    if not loud.any():
        return samples
    first, last = int(np.argmax(loud)), len(loud) - 1 - int(np.argmax(loud[::-1]))
    start = max(0, first * FRAME - int(LEAD_PAD_S * SAMPLE_RATE))
    end = min(len(samples), (last + 1) * FRAME + int(TAIL_PAD_S * SAMPLE_RATE))
    samples = samples[start:end]
    # Shorten long silent runs inside what is left.
    frames = len(samples) // FRAME
    inner = ~(_frame_db(samples)[:frames] > _speech_threshold(db))
    keep_frames = int(KEPT_GAP_S * 50)
    long_frames = int(LONG_GAP_S * 50)
    pieces, position, i = [], 0, 0
    while i < frames:
        if inner[i]:
            j = i
            while j < frames and inner[j]:
                j += 1
            # The padded ends are silent by design; only a run strictly inside the speech is shortened.
            if j - i > long_frames and i > 0 and j < frames:
                pieces.append(samples[position: (i + keep_frames) * FRAME])
                position = j * FRAME
            i = j
        else:
            i += 1
    pieces.append(samples[position:])
    return np.concatenate(pieces) if len(pieces) > 1 else samples


async def _ffmpeg(args: list[str], data: bytes | None = None) -> tuple[bytes, str]:
    process = await asyncio.create_subprocess_exec(
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "info" if "loudnorm" in " ".join(args) else "error", *args,
        stdin=asyncio.subprocess.PIPE if data is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await process.communicate(data)
    except asyncio.CancelledError:
        process.kill()
        await process.wait()
        raise
    if process.returncode:
        raise AudioError("ffmpeg failed: " + re.sub(r"\s+", " ", err.decode("utf-8", "replace"))[-300:])
    return out, err.decode("utf-8", "replace")


def _raw_input() -> list[str]:
    return ["-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0"]


def _gain_only(samples: np.ndarray, ceiling_db: float) -> np.ndarray:
    """A clip too short for loudness measurement: bring its average level to the target by plain gain."""
    rms = math.sqrt(float(np.mean(np.square(samples, dtype=np.float64)))) or 1e-6
    gain = 10 ** ((TARGET_LUFS + 3.0 - 20 * math.log10(rms)) / 20)  # LUFS of a speech clip sits about 3 dB under its RMS
    peak = float(np.max(np.abs(samples))) or 1e-6
    return samples * min(gain, 10 ** (ceiling_db / 20) / peak)


async def finish(samples: np.ndarray, fmt: str, destination: Path) -> float:
    """Normalise loudness (two passes, so the whole clip gets one steady gain) and write ``destination``
    atomically as m4a (AAC, mono) or wav. Returns the length in seconds."""
    if fmt not in FORMATS:
        raise ValueError("Unknown audio format")
    pcm = encode_pcm(samples)
    target = f"I={TARGET_LUFS}:TP={TRUE_PEAK_DB[fmt]}:LRA=11"
    measured = None
    if seconds(samples) >= 0.6:
        _, report = await _ffmpeg([*_raw_input(), "-af", f"loudnorm={target}:print_format=json", "-f", "null", "-"], pcm)
        found = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", report, re.S)
        if found:
            try:
                numbers = json.loads(found.group())
                values = {key: float(numbers[key]) for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")}
                if all(math.isfinite(v) for v in values.values()):
                    measured = values
            except (ValueError, KeyError):
                measured = None
    if measured:
        filter_ = (f"loudnorm={target}:measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
                   f"measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}:"
                   f"offset={measured['target_offset']}:linear=true,aresample={SAMPLE_RATE}")
        source = pcm
    else:
        source = encode_pcm(_gain_only(samples, TRUE_PEAK_DB[fmt]))
        filter_ = f"aresample={SAMPLE_RATE}"
    codec = ["-c:a", "aac", "-b:a", "80k", "-f", "ipod", "-movflags", "+faststart"] if fmt == "m4a" else ["-c:a", "pcm_s16le", "-f", "wav"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.part")
    try:
        await _ffmpeg([*_raw_input(), "-af", filter_, "-ar", str(SAMPLE_RATE), "-ac", "1", *codec, "-y", str(temporary)], source)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return await probe_seconds(destination)


async def probe_seconds(path: Path) -> float:
    process = await asyncio.create_subprocess_exec(
        "ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await process.communicate()
    try:
        return round(float(out.decode().strip()), 3)
    except ValueError:
        raise AudioError("Could not read the length of the clip") from None


async def for_transcription(samples: np.ndarray) -> bytes:
    """A 16 kHz mono WAV of the clip, which is what the speech-to-text models take."""
    out, _ = await _ffmpeg([*_raw_input(), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", "pipe:1"], encode_pcm(samples))
    return out


DECODE_SECONDS = 30.0  # wall-clock limit for reading one uploaded sample


def sample_kind(data: bytes) -> str | None:
    """"wav" or "flac" when the file starts like one (and is a plain file, not a playlist or a link to other files)."""
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data[:4] == b"fLaC":
        return "flac"
    return None


async def decode_sample(data: bytes, limit_seconds: float) -> np.ndarray:
    """An uploaded WAV or FLAC recording as 24 kHz mono samples; refuses anything longer than ``limit_seconds``.

    FFmpeg reads the bytes from a pipe with the format fixed in advance and every protocol except the pipe
    switched off, so the file cannot name another file or a network address; the output is capped in length
    and the whole run in time.
    """
    kind = sample_kind(data)
    if kind is None:
        raise AudioError("Only WAV and FLAC recordings can be used")
    limit_bytes = int((limit_seconds + 1) * SAMPLE_RATE * 2)
    process = await asyncio.create_subprocess_exec(
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-protocol_whitelist", "pipe", "-threads", "1",
        "-t", str(limit_seconds + 1), "-f", kind, "-i", "pipe:0", "-map", "0:a:0", "-ar", str(SAMPLE_RATE), "-ac", "1",
        "-fs", str(limit_bytes), "-f", "s16le", "pipe:1",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(process.communicate(data), timeout=DECODE_SECONDS)
    except asyncio.TimeoutError:
        process.kill()
        await process.wait()
        raise AudioError("Reading the recording took too long") from None
    except BaseException:
        process.kill()
        await process.wait()
        raise
    if process.returncode:
        raise AudioError("ffmpeg failed: " + re.sub(r"\s+", " ", err.decode("utf-8", "replace"))[-300:])
    samples = decode_pcm(out[:limit_bytes])
    if seconds(samples) > limit_seconds:
        raise AudioError(f"The audio is longer than {limit_seconds:g} seconds")
    return samples


def wav_bytes(samples: np.ndarray) -> bytes:
    """The samples as a 24 kHz 16-bit mono WAV file (no loudness change: a voice's anchor stays as it was made)."""
    import io
    import wave
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(encode_pcm(samples))
    return buffer.getvalue()
