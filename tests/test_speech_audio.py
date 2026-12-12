"""Checks and clean-up of a made clip, and the real encoders (needs ffmpeg with the AAC encoder)."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from speechdock import speech_audio as audio

SR = audio.SAMPLE_RATE
ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg is not installed")


def tone(seconds, level=0.3):
    t = np.arange(int(SR * seconds)) / SR
    return (level * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def silence(seconds):
    return np.zeros(int(SR * seconds), np.float32)


def test_clips_that_cannot_be_used_are_refused_with_a_reason():
    text = "x" * 40  # about three seconds of speech
    assert audio.judge(tone(3), text) is None
    assert "empty" in audio.judge(tone(0.1), text)
    assert "silent" in audio.judge(silence(3), text)
    assert "silent" in audio.judge(tone(3, level=0.003), text)
    assert "clipped" in audio.judge(np.clip(tone(3, level=3.0), -1, 1), text)
    assert "too short" in audio.judge(tone(0.5), "x" * 400)
    assert "too long" in audio.judge(tone(30), "x" * 20)


def test_leading_and_trailing_silence_is_trimmed_and_long_internal_gaps_are_cut():
    raw = np.concatenate([silence(1.0), tone(1.5), silence(3.0), tone(1.0), silence(2.0)])
    tidy = audio.tidy(raw)
    assert audio.seconds(raw) == 8.5
    assert audio.seconds(tidy) < 1.5 + 1.0 + audio.KEPT_GAP_S + audio.LEAD_PAD_S + audio.TAIL_PAD_S + 0.2
    assert audio.seconds(tidy) > 2.5  # the speech itself is all still there
    # a short natural pause between words is left alone
    short_pause = np.concatenate([tone(1.0), silence(0.4), tone(1.0)])
    assert abs(audio.seconds(audio.tidy(short_pause)) - audio.seconds(short_pause)) < 0.6


@ffmpeg
async def test_m4a_is_real_aac_mono_and_wav_is_pcm_and_both_have_the_same_loudness(tmp_path):
    clip = audio.tidy(np.concatenate([silence(0.5), tone(2.0), silence(0.5)]))
    results = {}
    for fmt in ("m4a", "wav"):
        results[fmt] = await audio.finish(clip, fmt, tmp_path / f"out.{fmt}")
        assert (tmp_path / f"out.{fmt}").stat().st_size > 1000
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,channels,sample_rate:format=format_name,duration",
                                      "-of", "json", str(tmp_path / "out.m4a")], capture_output=True, text=True, check=True).stdout)
    assert info["streams"][0]["codec_name"] == "aac" and info["streams"][0]["channels"] == 1 and "mp4" in info["format"]["format_name"]
    wav = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,channels,sample_rate", "-of", "json",
                                     str(tmp_path / "out.wav")], capture_output=True, text=True, check=True).stdout)
    assert wav["streams"][0]["codec_name"] == "pcm_s16le" and wav["streams"][0]["sample_rate"] == "24000"
    assert abs(results["m4a"] - audio.seconds(clip)) < 0.1 and abs(results["wav"] - audio.seconds(clip)) < 0.01

    def loudness(path):
        out = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
        return float(out.rsplit("I:", 1)[1].split("LUFS")[0])
    assert abs(loudness(tmp_path / "out.m4a") - audio.TARGET_LUFS) < 1.5
    assert abs(loudness(tmp_path / "out.wav") - audio.TARGET_LUFS) < 1.5


@ffmpeg
async def test_a_peaky_clip_keeps_its_decoded_m4a_peak_clear_of_full_scale(tmp_path):
    # AAC can overshoot the level it is given: real m4a clips were measured at 0.0 and +1.0 dBFS with a -1.5 dB ceiling.
    # A quiet voice with sharp clicks reaches the ceiling at the -19 LUFS target; m4a gets 3 dB, wav stays at 1.5 dB.
    clip = tone(4.0, 0.05)
    for k in (1, 2, 3):
        start = k * SR
        clip[start:start + int(SR * 0.004)] = np.sin(2 * np.pi * 900 * np.arange(int(SR * 0.004)) / SR)

    def peak_db(path):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-"], capture_output=True, check=True).stdout
        return 20 * np.log10(float(np.max(np.abs(np.frombuffer(raw, np.float32)))))
    await audio.finish(clip, "m4a", tmp_path / "peaky.m4a")
    await audio.finish(clip, "wav", tmp_path / "peaky.wav")
    assert peak_db(tmp_path / "peaky.m4a") <= -2.5
    assert peak_db(tmp_path / "peaky.wav") <= -1.4


@ffmpeg
async def test_a_quiet_and_a_loud_clip_end_up_equally_loud_and_a_tiny_clip_still_encodes(tmp_path):
    for name, level in (("quiet", 0.02), ("loud", 0.8)):
        await audio.finish(tone(2.0, level), "wav", tmp_path / f"{name}.wav")
    levels = []
    for name in ("quiet", "loud"):
        out = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(tmp_path / f"{name}.wav"), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
        levels.append(float(out.rsplit("I:", 1)[1].split("LUFS")[0]))
    assert abs(levels[0] - levels[1]) < 1.0
    assert await audio.finish(tone(0.4), "m4a", tmp_path / "tiny.m4a") == pytest.approx(0.4, abs=0.05)


@ffmpeg
async def test_a_recorded_wav_or_flac_is_decoded_to_24k_mono_and_a_long_one_is_refused(tmp_path):
    wav = audio.wav_bytes(tone(2.0))
    samples = await audio.decode_sample(wav, 30)
    assert abs(audio.seconds(samples) - 2.0) < 0.05
    (tmp_path / "a.wav").write_bytes(wav)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "a.wav"), str(tmp_path / "a.flac")], check=True)
    assert abs(audio.seconds(await audio.decode_sample((tmp_path / "a.flac").read_bytes(), 30)) - 2.0) < 0.05
    with pytest.raises(audio.AudioError):
        await audio.decode_sample(wav, 1)


@ffmpeg
async def test_a_file_that_is_not_a_self_contained_wav_or_flac_is_refused_before_ffmpeg_sees_it(tmp_path, monkeypatch):
    secret = tmp_path / "secret.wav"
    secret.write_bytes(audio.wav_bytes(tone(1.0)))
    playlist = f"ffconcat version 1.0\nfile {secret}\n".encode()  # would make ffmpeg read another file
    for name, data in (("playlist", playlist), ("m3u8", b"#EXTM3U\nhttp://example.invalid/x.ts\n"), ("m4a", b"\x00\x00\x00\x18ftypM4A " + b"\x00" * 100),
                       ("junk", b"not audio at all" * 100), ("empty", b"")):
        with pytest.raises(audio.AudioError, match="WAV and FLAC"):
            await audio.decode_sample(data, 30)

    def refuse(*args, **kwargs):
        raise AssertionError("ffmpeg must not even start for a file of the wrong kind")
    monkeypatch.setattr(audio.asyncio, "create_subprocess_exec", refuse)
    with pytest.raises(audio.AudioError):
        await audio.decode_sample(playlist, 30)


@ffmpeg
async def test_decoding_a_recording_is_bounded_in_time(monkeypatch):
    monkeypatch.setattr(audio, "DECODE_SECONDS", 0.001)
    with pytest.raises(audio.AudioError, match="too long"):
        await audio.decode_sample(audio.wav_bytes(tone(20.0)), 30)
