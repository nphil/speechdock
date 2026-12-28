# Changelog

## 0.10.0 — 2026-12-27

- **Subtitles typed in capitals become ordinary text.** Old broadcast captions ("YOU KNOW WHAT?") are rewritten in ordinary capitalisation: sentences, names, acronyms. How a word is written comes from the video's own English track, the show's other subtitles and the rest of the library (learned once a month, on the server). Skipped words that had been put into such files in small letters no longer stand out. Words, their order and cue times never change, and Undo restores the original.
- Broken apostrophes ("DON ́T", "IT´S"), a small L misread for a capital I, and sentences stuck together ("UNDERSTAND?I can") are mended. The word matching now understands those lines, so more skipped words are found.
- In other subtitles, a sentence that begins small ("Okay. fine") and a small word capitalised inside one ("So You're saying") are mended when the subtitle is checked.
- **A slightly mistimed subtitle no longer stays as it is.** When a shift, stretch or cut does not check out, every line is placed where it is heard; when that fails too, the video's own English subtitle takes its place if it is in sync. Only then is Bazarr asked or the subtitle listed for attention.
- Subtitles checked by earlier versions are looked at once and queued again when they are typed in capitals or were kept slightly off (only when *Subtitle sync* is on *Fix*).

## 0.9.1 — 2026-12-12

- **Audio pruning handles MP4 files.** An MP4 or M4V download with audio in unwanted languages now loses those tracks the same safe way a Matroska file does (stream copy with ffmpeg, checked before it replaces the original). A file with nothing to remove is left alone whatever its container, so MP4 downloads no longer raise "Only Matroska (.mkv) files are pruned" alerts. Other containers that do need tracks removed are still refused, with a clearer message.

## 0.9.0 — 2026-12-12

- **Text to speech (English).** SpeechDock can now read English text aloud. The first speech model is Breeze TTS 2. It appears in Models with its licence and honest size, graphics-memory and speed facts. You must read and accept the licence before it installs. Installing sets up the speech software and downloads the checked model files (about 15 GB on disk; about 22 GB free is needed while it installs). Registering adds it to llama-swap like any other model; it only loads when a speech job needs it. Text in another script (for example Chinese) is refused with a clear message instead of being spoken badly.
- **Voices are described in words.** The Speech page makes a voice from a description, plays a sample, lets you try a short sentence (up to 400 characters) and deletes voices. You can also add a WAV or FLAC recording, but only your own voice or one you have permission to use. Recordings are decoded by FFmpeg without access to other files or the network, with time and size limits; SpeechDock checks level, clipping and length against your words, and says so plainly.
- **Narration for other programs.** `POST /api/speech` takes up to 400 clips and returns a job that starts at 0; `GET /api/jobs/{id}/audio/{clip}` serves each clip as M4A or WAV, levelled to the same loudness. SpeechDock listens to every clip with its transcription model, retries clips whose words do not match, and flags the closest try when none does. The server decides the priority: one short clip is interactive, anything larger is narration and is the lowest queue tier, behind every subtitle sync tier. Activity lists counts only; a job's own page shows each clip.
- **Waiting for graphics memory is honest and kept.** A job whose model cannot start says which model (the speech model, or the word-check model) and what it needs, with no invented free-memory figure; the start guard only prints what it found and writes no file. It steps aside for other work, keeps one allowance per operation across pauses and restarts, and does not make a finished clip again after waiting for the word check. A short clip that cannot start lets ready work run and tries again after two minutes. The guard needs the measured peak plus a margin (9,520 MiB, set in `tts_catalog.py`).
- **SpeechDock only touches what it made.** Install working folders are private, randomly named and recorded; an existing folder at the install location that SpeechDock did not create is refused, never adopted or overwritten. Registration deep-checks the runtime (every file, link and checksum) and the recorded manifest. Delete proves both trees are the recorded, unchanged ones and that llama-swap no longer lists the model, and does nothing if llama-swap cannot be asked. Interrupted installs continue from the bytes they have; a restart in the middle of publishing is completed only for the folder that was being built.
- **llama-swap's file is edited conservatively.** SpeechDock edits only its own entry and group as text and leaves every other byte alone (including files written by earlier SpeechDock versions and hand-styled files), proves by re-reading that the result means the old file plus that one change, and otherwise refuses and changes nothing. A speech model cannot be chosen for transcription, translation, detection or wording (and the other way round).
- **Safer recovery and delete.** After an interruption an install is finished only when the folder is the one being built, its file list and every checksum match; Delete checks every file and refuses extras (including in `__pycache__`); a cancel during the final rename still records it. **Discard partial install** removes only recorded leftovers. A narration uses the voice's saved seed, and a designed voice saves the seed that passed the check. The job list no longer reads clip reports, and a failed clip is shown as failed.
- **Fixes from a real-card run.** The word check now treats "8 billion", "3.40" and "three point four", and British plurals such as "neighbours" as the same as what was heard, so correct clips are no longer flagged. M4A clips get a 3 dB peak ceiling (AAC could overshoot to full scale). uv's own files no longer land inside the installed runtime. The Speech page and a finished job say when the word-check model is not kept loaded and so unloads the speech model on every check.
- New Settings: default voice, default audio format, tries per clip and allowed word mistakes. The image now includes FFmpeg's AAC encoder.

## 0.8.2 — 2026-12-06

- Rewording is removed, and with it the third model (`wording_third_model`) and the *Partly matched* state. Measured against a second human subtitle, three recognizers agreeing against the subtitle's own words were wrong far more often than right, so the merge now only puts skipped words back and never changes a word. A row an earlier version left as *Partly matched* is shown as *Matched to the speech*.
- Skipped words go where they belong: in front of a full stop when they carry on the sentence, in front of the next sentence when they begin it, and as their own sentence with the recognizer's punctuation otherwise.
- Not put in: interjections ("oh", "ugh"), stutters, repeated lines, restarts, cut-off endings ("...but."), anything said while a song line or sign is on screen, and words next to a spot where the recognizers and the subtitle disagree about the words that are there.
- Words that are put in stay together in one cue, and a cue is never filled beyond two full lines. A whole line the subtitle does not have (more than eight words in a row) is left out: it would need a cue of its own.
- "&" counts as "and", and skipped words next to a contraction the subtitle spelled out ("I'd" for "I would") are found.
- A changed cue keeps its line break when the lines still fit, and the word after words that now begin its sentence is written in the case the recognizer gave it.
- A stretch the second model's answer is refused for no longer stops the merge (nothing is confirmed in that stretch), and an answer the engine refuses is no longer tried again every night.
- The default `wording_bar` is 95% (was 97%): captions SpeechDock generates from the audio score a median of 96% on the spot clips, so 97% flagged nearly everything.

## 0.8.1 — 2026-12-06

- Verbatim merge: the third model's vote on a differently worded spot is read at that spot (the words together with the subtitle word before or after them), not anywhere in the clip. A correct rewording was left out whenever the subtitle's word happened to be said within the same few seconds.

## 0.8.0 — 2026-12-06

- Subtitle wording score: every English subtitle checked against English audio is scored for how many of the clearly spoken words it contains and how many of its own words were not heard. The Subtitles page shows it, with an **Edited wording** count and filter; the sync ledger and API carry `wording_state` and `wording`.
- Verbatim merge (`subtitle_wording`: off, report, fix; **Match wording to speech** per subtitle; `POST /api/subtitles/sync/wording`): words the subtitle skipped are put back when Parakeet and a second model (`wording_second_model`) both heard them, and a differently worded spot is corrected only when a third model (`wording_third_model`) confirms it on a short clip. Subtitle words are never deleted; songs, labels, signs and styling are untouched; cue times never change; Undo restores the original. If the third model cannot start the insertions are kept and the rest is retried later (*Partly matched*).
- New settings: `subtitle_wording`, `wording_bar`, `wording_second_model`, `wording_third_model`. The nightly sweep scores subtitles from older versions gradually and, in fix mode, merges edited ones.

## 0.7.7 — 2026-12-05

- Re-placing a messy subtitle line by line works on a fresh install: the working folder is created before use (it failed with "No such file or directory: /data/sync-work/...").

## 0.7.6 — 2026-12-05

- A dub caption 10 s or more from the English audio while it agrees with the translation (a separate file) points at the English audio track, not the caption: it is reported as needing attention ("replace this download") and nothing is shifted. Seen on My Hero Academia S06E21 (39.6 s).

## 0.7.5 — 2026-12-05

- Dub captions (`.en.cc.srt`) are checked against the English audio by matching words, as intended; 0.7.0-0.7.4 checked them against the original-language audio with the timing-only method.
- A dub caption heard in sync is also a timing reference for the translation of the same video, so anime with a release dub caption is confirmed, not left for review. Dub captions are checked first.
- On start-up, dub captions checked the old way and unconfirmed timing-only readings are queued again once.

## 0.7.4 — 2026-12-05

- A timing-only verdict (foreign audio, where only the speech pattern can be compared) is acted on only when a second reference agrees: SpeechDock's own dub caption of the same video, timed from its English audio. If the dub captions show the lines in place, the subtitle is in sync; without a second reference the finding is shown for review and nothing changes. On My Hero Academia the timing-only check had read one episode as 5 s late and three as drifting, while all four sat on the dub captions to within a second.

## 0.7.3 — 2026-12-05

- A sync check you ask for (Check in the Subtitles view, the API) and the check after a new import run before the library sweep and most-watched checks; they no longer wait behind thousands of queued library checks.

## 0.7.2 — 2026-12-05

- A subtitle counts as in sync when its typical gap is under 0.3 s and at least three spots in four line up. One stray spot no longer flags a whole file: on Community this cleared 11 of 16 flags, all with typical gaps of 0.0-0.25 s, and kept the 5 real ones (0.5-1.7 s).
- A subtitle is only replaced from Bazarr (or regenerated) when it is the wrong episode, cut or language, or some line is at least a second away from its speech. A slightly-off subtitle whose re-timing does not check out is kept and reported, never blacklisted in Bazarr.

## 0.7.1 — 2026-12-05

- Most-watched ranking counts shows again: Plex's watch history names a show only by `grandparentKey`, so 0.7.0 ranked films alone and skipped every show.

## 0.7.0 — 2026-12-05

- **Subtitle sync.** SpeechDock now listens to a video's audio and checks every `.en.srt` (and a `.en.cc.srt` it did not write) against it: in sync, offset, drifting, cut, messy or for another video. Anime and foreign titles are checked by timing against the original-language audio; English-original titles by text against the English audio. New **Subtitles** page with counts per result, the spots measured, and Check / Fix / Undo per subtitle (`/api/subtitles/sync/...`).
- A check is queued after every tidy-up, and a nightly sweep (default 03:00-08:00 server time) checks the rest of the library, most-watched titles first (Plex play counts over the last year; newest first without Plex). Unchanged, already-checked subtitles are never checked again. Checks run at the lowest queue priority. **Check most-watched now** queues the top titles immediately.
- New setting `subtitle_sync`: off, report only (default) or fix. Fixing re-times or re-places lines and writes only a result that checks out at new spots, through the tidy-up's journal (original kept in quarantine, undoable). If that fails, up to 3 other Bazarr subtitles are tried (daily cap, default 20; failed downloads are blacklisted); then, for English-original audio, a subtitle is generated; otherwise the subtitle needs attention. Foreign speech is never translated.
- Quarantined files are deleted after `quarantine_retention_days` (default 30). At most one ntfy summary a day lists newly needing attention subtitles.
- Added the GPL-3.0 `LICENSE`. The sync check is adapted from Subarr (https://github.com/Jetring1992/Subarr, GPL-3.0).

## 0.6.8 — 2026-11-27

- The Unraid template adds SpeechDock to the `users` group (100) so it can read group-readable media without running as root. On existing installs, append `--group-add=100` to Extra Parameters and apply; pulling the image alone does not change the saved template.

## 0.6.7 — 2026-11-22

- The tidy-up really moves a `.en.cc.srt` that does not match the dub to the quarantine. 0.6.6 decided to, but a guard that keeps the standard file names in place skipped it, so the dub caption job kept the foreign file and no dub caption was ever written (Jujutsu Kaisen S03E04 and S03E09, among others filed under the old 0.75 line). Only that case changes: other files at the standard names stay where they are.

## 0.6.6 — 2026-11-22

- The dub threshold is 0.80 (was 0.75). Measured on about 1,700 scored tracks, dub captions score 0.81-0.99 and translations up to 0.79: where a dub keeps close to the subtitles (Jujutsu Kaisen, One-Punch Man, Summer Time Rendering) the translation lands at 0.70-0.79 and was being filed as the dub caption, leaving the episode without its `.en.srt`.
- A `.en.cc.srt` SpeechDock did not write and that does not match the dub no longer fails the dub caption job: the file is still left alone, the job ends as `kept_existing` with its measurement recorded, and the tidy-up moves the file to the quarantine.
- An anime episode with English audio that has been measured but has no dub caption gets a forced dub caption job and a second tidy-up, so SpeechDock writes the missing `.en.cc.srt`.

## 0.6.5 — 2026-11-22

- The second tidy-up that follows a dub caption job is queued again. The running tidy-up of the same video counted as a duplicate of its own follow-up, so measured OCR text and new dub captions were never filed until something else tidied the video (36 of 38 picture-subtitle episodes on 22 Nov).

## 0.6.4 — 2026-11-22

- A sidecar's dub measurement only counts while the file is the one that was measured. Bazarr replaces subtitles under the same name; an old score then described different text, and a translation could be filed as the dub caption (two Food Wars! episodes in this library). Measurements now record each sidecar's SHA-256; older records count only for files not modified since they were taken.

## 0.6.3 — 2026-11-22

- Picture-only English dialogue (Blu-ray PGS) is now read by OCR during a tidy-up. For an anime with an English dub, the dub caption job (forced, so an earlier result is not reused) scores the OCR'd text against the dub audio first: below 0.75 it becomes `<video>.en.srt` with signs merged, at or above it can serve as `<video>.en.cc.srt`, and an unmeasured OCR text is never filed. Films and other shows use it as `<video>.en.srt` directly.

## 0.6.2 — 2026-11-22

- Keep subtitle tidy-up jobs out of the eight-slot audio-upload limit, so a large library backlog cannot block Bazarr and other transcription requests.

## 0.6.1 — 2026-11-22

- Interpret Bazarr history dates in their local format, so the scheduled subtitle check does not repeatedly requeue old downloads. If a date cannot be read, retain the checkpoint and report the source error instead of skipping changes.

## 0.6.0 — 2026-11-22

- Subtitle tidy-up. A `tidy` job brings one video's English subtitles into the standard layout: `<video>.en.srt` for films and TV; for anime also `<video>.en.cc.srt` matched to the English dub by the dub caption ledger's measurement, both complete with the signs-and-songs lines merged in as collapsed `{\an8}` cues. Sources: existing sidecar, embedded English text track (extracted), picture signs by OCR (Tesseract + pgsrip, now in the image), else Bazarr. Anime with English audio and no measurement gets a dub caption job first. Nothing is deleted: other languages, duplicates and replaced files move to `subtitle-quarantine/<job id>/`, and `POST /api/subtitles/undo/<job id>` reverses a job. Plex rescans only the changed folder. Queued by hand (`POST /api/subtitles/tidy`, `/tidy/batch`) or by the scheduled look.
- Scheduled look (Settings: *Tidy subtitles of new downloads automatically*): every 30 minutes, Sonarr/Radarr imports and Bazarr subtitle downloads since the last look are tidied, and nothing else is read. Sources and keys: `SPDOCK_SONARR_URL`/`RADARR`/`BAZARR` with keys in files in the data folder.
- ntfy alerts for problems: every failed job, a source unreachable for two hours (and its recovery), a tidy-up that finished with errors. One message per problem, repeated at most every six hours with a count. `SPDOCK_NTFY_URL`, `SPDOCK_NTFY_TOPIC`, token in `ntfy-token`.
- Library work (dub captions and tidy-ups) shares one place in the queue, in order, behind Bazarr requests, inspections and prunings.

## 0.5.1 — 2026-11-06

- Wait for an on-demand speech model that cannot start yet. The first overnight run of the import gate accepted 12 downloads unheard ("Speech engine returned HTTP 500"): language detection uses Whisper Large-v3, which llama-swap starts only when at least 8 GiB of GPU memory is free, and while a chat model was loaded its launch command exited and llama-swap answered HTTP 500. That 500 (recognised by the launch-command text in its body) is now waited for with growing pauses like 502/503/504; any other 500 still fails at once. `POST /api/inspect` waits at most 12 minutes for it (longer than the 10-minute idle timeout of the big chat models; other jobs keep 15), and a track not listened to because the engine stayed unavailable reports `detection_unavailable: true` next to `detection_error`, so the caller can retry later instead of trusting tags.

## 0.5.0 — 2026-11-05

- Add audio pruning for import gates. `POST /api/prune` removes the audio tracks of a Matroska file whose language is not in the caller's `keep` list (codes or names, in order of preference), by mkvmerge stream copy, and waits for the report. Untagged tracks and tags nobody can name stay, as do video, subtitles, attachments and chapters. The rewrite is checked against the original before it replaces it (no new ffprobe warning, duration within one second, stream counts, codec order, language and title tags with B/T spellings equal, chapter count, a decode check of the first and last ten seconds, and the default flag moved to the first kept language when the removed track carried it); any failure leaves the original untouched. Writes are allowed only inside `SPDOCK_PRUNE_ROOTS` (JSON list; the media mounts by default). `dry_run` reports what would go. Jobs show in Activity as "Audio pruning" and need no speech engine. The image now installs mkvtoolnix.
- The Unraid template gains an optional read-write mount for the usenet download folder nested inside the read-only download mount, and the `SPDOCK_PRUNE_ROOTS` variable.

## 0.4.0 — 2026-11-05

- Add audio inspection for import gates. `POST /api/inspect` takes a video from the download mount (`/downloads`, read-only; `SPDOCK_INSPECT_ROOTS` to change it) or the media mounts and waits for its report: every stream with its container tags (`jpn` is reported as `ja`), and for the audio tracks `detect` names (untagged ones by default, `all`, `none`, or a list of language codes to verify as well) the language Whisper hears on the longest stretch of speech in 120 seconds around the middle of the track (then at 30 % and 70 %), with whisper.cpp's probability and where the sample was taken. Commentary and audio-description tracks are never detected; a track the engine could not judge keeps its tags and reports `detection_error`; only an unreadable file fails (502 with ffprobe's message). SpeechDock decides nothing: a gate script applies its own rules and fails the download so Sonarr/Radarr blocklist and search again. Inspections show in Activity as "Audio inspection" with the caller's `source`; `PATCH /api/inspect/{job_id}` records the caller's decision beside it. They share the serial queue with Bazarr requests, ahead of caption batches, without using up the Bazarr queue limit (200 may wait); the same path is not inspected twice at once.
- Language detection replies carry whisper.cpp's `probability` when the engine reports one.
- The Unraid template gains an optional read-only download-folder mount.

## 0.3.2 — 2026-11-04

- Automatic captions only for dubs of non-English originals. An English-original title that also carries a foreign dub (for example English and Portuguese) passed the 0.3.1 filter, and because Bazarr has not fetched its `.en.srt` at import time, SpeechDock wrote a redundant `.en.cc.srt`. The webhook now also reads the title's original language from the payload (`series.originalLanguage` in Sonarr 4, `movie.originalLanguage` in Radarr 6; no Sonarr/Radarr address or API key is needed) and queues only when it is known and not English. English and unknown originals are listed as `skipped` with the reason, without probing the file, and logged. Manual requests are unfiltered.

## 0.3.1 — 2026-11-04

- Wait for a restarting engine instead of failing jobs. Two bursts of 10-20 queued jobs failed within one second ("Model … is not available" or "Speech engine returned HTTP 502"): once when the host rebooted and SpeechDock came up before its reverse proxy and llama-swap, once when llama-swap's container was recreated by an image update. A request that meets a refused or dropped connection or HTTP 502/503/504 now waits with growing pauses for up to 15 minutes (then fails naming the last reason); the waiting job keeps the head of the queue, so the queue behind it is not failed with it. Requests and caption batches are accepted while the engine is down; a model the engine lists as missing and other HTTP errors still fail at once. This covers every caller: Bazarr `/asr`, uploads and captions.
- Re-queue interrupted work. A job running when SpeechDock stops (shutdown or crash) goes back in the queue with its audio instead of failing as "interrupted by a restart"; after three interruptions it fails with that explanation. A cancel that was still pending stays cancelled.
- Recover windows whose timings fail the strict checks. On five failing Bazarr episodes 20 of 371 windows were rejected (a word with no duration, words piled on the last frame, a word starting 40 ms before the previous one ends, punctuation listed after the next word, a word stretched over 10 seconds), always identically, so retrying never helped. The same audio is now cut at quiet points near its middle and every piece goes through the same checks; only if no cut works does the full Whisper translation model get the window, and a window that still cannot be recovered fails the job naming its place in the recording. All 87 rejected windows found on those episodes recovered by cutting. Each recovered window is listed as `recovery` in the job detail. The checks themselves are unchanged.
- Decode xHE-AAC and report real decoder errors. The image used Debian 12's FFmpeg 5.1, which cannot open xHE-AAC (USAC, audio object type 42); ffprobe then exited 1 without a word and the job error read "Could not read the video: ". The image now builds FFmpeg 8.1.3 from the official source archive (pinned by SHA-256), and ffprobe/ffmpeg failures include the exit code and the real stderr (at warning level, where FFmpeg explains unsupported audio).
- Automatic captions only for dubs. The Sonarr/Radarr webhook now queues a video only if it has English audio and at least one audio track in another language; others are listed as `skipped` in the reply and nothing is recorded for them. Manual requests are unfiltered. The setting stays off by default.

## 0.3.0 — 2026-11-03

- Add dub captions. A job takes a video inside the media mounts, picks its English audio stream (the default English stream, never commentary), transcribes it with the configured transcription model in windows cut at quiet points, cleans the transcript (looped repetitions, words squeezed into the last frames of a window and low-confidence stretches such as singing are dropped), repairs misspelled names from the same file's English subtitle, builds cues of at most two 42-character lines at a 20 characters-per-second reading speed and publishes `<video base>.en.cc.srt` atomically beside the video, which Plex lists as English (CC).
- Skip real captions. Every English subtitle, embedded or beside the video, is scored against the transcript (F1 of how many of its words are heard near their cue and how many spoken words it carries). A track at 0.75 or better is a real dub caption: nothing is written and the matching track and scores are recorded. Measured on real episodes, dub captions scored 0.91-0.95 and translation tracks 0.31-0.62; a truncated or out-of-sync track also fails. English-original shows with a foreign dub are skipped by the same test.
- Never overwrite what SpeechDock did not write. Each written file is recorded with its checksum; a file it did not create, or one edited afterwards, is never replaced, even when forced. A rerun keeps SpeechDock's own file unless forced. Earlier skip decisions are reused until the video changes. `GET /api/captions` lists the decisions.
- Add `POST /api/captions`, `POST /api/captions/batch` and a Sonarr/Radarr webhook (`POST /api/captions/webhook`, On Import and On Upgrade) with an auto-captions switch in Settings, off by default. Caption jobs show in Activity with their report and run serially behind Bazarr and uploaded jobs; a caption batch never uses up their queue limit.
- Read Parakeet tokens tolerantly for captions: overlapping or empty token intervals, which fail a whole window in the strict subtitle path used for Bazarr, are repaired and counted. The strict path is unchanged.
- The Unraid template mounts the media folders read-write so captions can be created beside the videos.

## 0.2.2 — 2026-11-02

- Preserve quiet film dialogue by sending every non-digitally-silent, bounded audio window for transcription and translation. Silero remains a language-detection aid, not a filter that can silently discard subtitle audio.
- Read Parakeet native lexical token intervals through the model-specific llama-swap route. Preserve the complete transcript and punctuation without letting a delayed punctuation token turn a short word into a 16-second subtitle; keep strict completeness, timing, physical-audio and readability checks. No speech runtime rebuild or additional model is required.
- Allow an owned model registration to explicitly retain its resident policy with `keep_loaded`. A warm member uses TTL 0 in a nonexclusive, persistent, nonswapping speech group; other members retain their idle timeout. Confirm configuration reloads using a fresh engine-visible revision, preserve unrelated models and roll back unacknowledged changes.
- The retained 888.064-second Sintel prepared-audio check produced a complete 57-cue SRT from 33 real native requests. This verifies delivery and timing bounds, not a perfect transcript or independently measured acoustic accuracy.

## 0.2.1 — 2026-11-01

- Preserve the raw independent CTC token sequence for acoustic scoring. Previously, normalized boundary or repeated separators could be discarded, falsely rejecting valid alignment as weak audio. Exact independent lexical equality and all token-score, source, hash, bounds and playback/seek epoch guards remain unchanged.
- On the same 19 retained film windows, aligned results increased from 1 to 2; the other 17 remain estimated due to lexical mismatch. This does not expand audio context, change translation or model defaults, or replace the CPU known-text aligner with the selected speech-to-text model.

## 0.2.0 — 2026-11-01

- Import supported speech-model files by upload or direct public HTTPS URL, with optional expected SHA-256 and size, bounded streaming transfers, cancellation, restart recovery and explicit native registration. Preserve unrelated models and never load a model simply because it was imported.
- Identify supported Whisper GGML and legacy Parakeet/Canary GGUF formats from their contents; reject unsupported architectures and malformed files. Distinguish a supplied checksum match from a locally calculated hash.
- Package a pinned CUDA 12 CrispASR runtime for on-demand execution inside the existing llama-swap container, with verified immutable assets and a fail-closed GPU launcher. Parakeet uses its native word timing; Canary transcription uses explicitly labelled DTW estimates. Parakeet CUDA execution is verified on the Tesla P40; model quality and speed must be judged on representative speech, not hardware compatibility alone. Canary translation is not enabled.
- Keep language detection on its own compatible model when choosing a transcription backend without language identification.
- Add optional English CPU forced alignment for Marquee using exact selected Plex media/audio/subtitle identities, read-only server-side media mappings and a pinned ONNX model. Preserve authored cue bounds and retain estimated reveal for unsupported or mismatched speech; reject obsolete playback and seek generations. This source integration has local fixture proof, not production Plex or TV deployment proof.
- Clarify that a verified source revision does not imply acoustic alignment: consumers must honor each cue’s status and discard old word timing on estimated fallback or source change.

## 0.1.3 — 2026-11-01

- Accept valid subtitle cues when Whisper’s unused internal subword estimates overlap or run backward. Validate the actual cue endpoints, preserve every recognized segment and keep strict final subtitle and physical-audio timing checks.

## 0.1.2 — 2026-11-01

- Use Whisper’s aligned word/token endpoints for subtitle cue boundaries instead of coarse predicted segment times. Fix full-length movie transcription stopping on an overlong segment without dropping dialogue or widening the physical-audio timing guard.
- Preserve complete segment text, including punctuation and zero-duration internal tokens, while rejecting malformed, overlapping or out-of-bounds alignment.
- Document the exact shared SQLite file permissions required when llama-swap runs as root and SpeechDock runs as UID/GID 1000. Keep the database owner, contents and unrelated appdata permissions intact.

## 0.1.1 — 2026-11-01

- Detect speech with a checksum-pinned CPU Silero model before sending bounded audio windows to Whisper. Preserve original movie timestamps and return empty subtitles for genuine silence rather than hallucinated speech.
- Handle the observed one-tick final timestamp rounding at the exact supplied-audio boundary; keep invalid, overlapping and zero-duration subtitle rejection.
- Expose the real mounted llama-swap configuration at its engine runtime path inside the image so its exact validator can check model registration without a false missing-store-directory error.
- Make the GitHub repository, release notes, Unraid template and GHCR image public. Verify anonymous access to both `latest` and `0.1.0`, so image pulls and update checks need no GitHub credentials.
- Point the Unraid template at its public source so native template metadata can refresh. Document movie and series Whisper fallback settings and the score thresholds that keep automatic generation behind ordinary providers.

## 0.1.0 — 2026-10-31

- Add a local speech workspace with activity history, audio/video uploads, subtitle previews and SRT/WebVTT/text downloads.
- Connect Bazarr's Whisper provider to the existing llama-swap engine, including real language detection, timed subtitles and separate English-translation model selection.
- Add a pinned Whisper model catalogue with streamed, size- and checksum-verified downloads, safe cancellation, restart recovery and app-owned model management.
- Validate and back up llama-swap configuration before applying owned definitions; require confirmation for engine-wide reloads and guard model launches with GPU-memory headroom.
- Persist settings and bounded speech work in SQLite; recover interrupted work, clean temporary audio and retain only app-owned history/files.
- Package a non-root CPU-only Unraid app with branding, managed-template metadata, private GHCR releases, image labels and a manually dispatched release pipeline.
