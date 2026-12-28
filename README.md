# SpeechDock

A local speech-to-subtitles workspace for Bazarr and other clients. SpeechDock handles uploads, timed subtitle files, activity history and speech-model management; your existing llama-swap service runs the models.

One CPU-only app container. The existing llama-swap service launches model servers on demand; SpeechDock itself needs neither GPU access, a Docker socket nor a production Node.js runtime.

Version 0.3.0 adds **dub captions**: SpeechDock transcribes a video's English audio, repairs names from the file's own subtitle and writes `<video>.en.cc.srt` beside it, unless a real dub caption already exists. Earlier releases preserve quiet subtitle audio and consume Parakeet’s native lexical token intervals without stretching words to delayed punctuation. Owned registrations can retain a resident English model while other speech models remain on demand. The optional CPU known-text aligner is separate from speech recognition; backend or local client proof does not establish actual TV consumption.

Version 0.3.2 limits automatic captions to dubs of titles whose original language is not English (read from the Sonarr/Radarr webhook payload). Version 0.3.1 makes SpeechDock safe to rely on for every speech job: a restarting engine is waited for instead of failing the queue, work cut short by a restart is queued again, a window whose timings fail the strict checks is recovered by cutting it at quiet points (then by full Whisper), audio that FFmpeg 5.1 could not open (xHE-AAC) decodes with a pinned newer FFmpeg, and automatic captions are limited to dubs.

## Use it

- **Activity:** inspect queued, running and finished work; preview and download SRT, WebVTT or plain text.
- **New transcription:** upload audio or video, keep its spoken language or translate it into English.
- **Models:** download checksum-verified Whisper models, apply them to llama-swap, and remove only SpeechDock-owned models.
- **Settings:** choose the engine, transcription and translation models, language, timeouts, upload limit and history retention.
- **Dub captions:** caption a video's English dub from the API, a batch or an automatic Sonarr/Radarr webhook; see [Dub captions](#dub-captions).

For a compact setup, keep Parakeet Q5 resident for qualified English voice/subtitle work and full Whisper Large-v3 Q5 on demand for multilingual transcription, English translation and language detection. Choose registered models in Settings; an engine alias alone does not mean a model is installed. Whisper Turbo cannot translate. SpeechDock never silently substitutes Turbo for a translation model or a transcription backend for the separately selected detection model.

## Unraid installation

Use [`unraid/speechdock.xml`](unraid/speechdock.xml). The image is `ghcr.io/nphil/speechdock:latest`. The repository, release notes, template and GHCR image are public; Unraid can pull the image and check for updates without GitHub credentials.

| Container path | Host path | Access |
| --- | --- | --- |
| `/data` | `/mnt/nvme/appdata/speechdock/data` | Read/write, UID/GID 1000 |
| `/models-owned` | `/mnt/nvme/appdata/llama-models/whisper/speechdock` | Read/write, UID/GID 1000 |
| `/llama-config` | `/mnt/nvme/appdata/llama-swap` | Read/write directory containing `config.yaml` |
| `/validator/llama-swap` | `/mnt/nvme/appdata/speechdock/tools/llama-swap` | Read-only executable file |
| `/plex-media/tv`, `/plex-media/movies` | the TV and movie library folders | Read/write for dub captions (UID 1000 must be able to create files); read-only is enough for Marquee alignment alone |

The existing llama-swap mount exposes the owned-model folder as `/models/whisper/speechdock`. Do not mount a different folder on one side: downloading a model would succeed but the engine could not open it.

The two media mounts are optional. Dub captions create `<video base>.en.cc.srt` beside each video, so the mount must be **read-write** and the container user (UID 1000) must be able to create files in the show folders. Verify it with a real write before a batch run; a read-only or unwritable folder fails the job immediately with an explanation instead of after transcription.

The validator must be an executable copy of **the exact llama-swap binary deployed on that host**, not a guessed version. Refresh the copy after upgrading llama-swap. Configuration updates use same-directory temporary files, validation, backups and atomic replacement. Both the configuration directory and file need compatible UID/GID 1000 permissions; back up their original ownership and modes before preparing them. Do not recursively change ownership of unrelated models or app data.

The image maps the engine’s standard `/etc/llama-swap/config` path to the same `/llama-config` mount. The validator therefore checks the real store location, not a fabricated temporary database. If an existing store file is not writable by UID/GID 1000, registration still fails safely; no permission changes are made automatically.

When llama-swap runs as root, keep the existing database owner and grant SpeechDock’s shared group write access to that one file. For this host’s appdata layout:

```sh
chgrp 1000 /mnt/nvme/appdata/llama-swap/store.sqlite
chmod g+w /mnt/nvme/appdata/llama-swap/store.sqlite
```

Record the original group and mode first. Do not delete or recreate the database, grant world-write access, or recursively change appdata permissions to make registration pass. The configuration directory must already allow UID/GID 1000 to create the validator’s temporary configuration files.

The template maps port `3777` to `8000`. Install and recreate through Unraid's native Docker template path (`CreateDocker.php` with `updateContainer`), not `rebuild_container` or an ad-hoc `docker run` that loses managed-app metadata. A restart alone does not install a new image.

Publish internally through HomeLabber at `https://speechdock.nateshome.net`, upstream `http://192.168.1.69:3777`. Do not add per-container Tailscale. The application has no login and belongs on a trusted LAN/tailnet, not a public route.

### Reverse proxy

The UI rejects cross-origin browser changes. Uvicorn must trust the actual reverse-proxy peer before accepting its forwarded HTTPS scheme. The Unraid template provides `FORWARDED_ALLOW_IPS` for loopback and this installation's Caddy address, `192.168.1.71`. Verify the address seen by the container and change that exact list if the network differs. Never fix a proxy problem by trusting every address or disabling the origin check.

## Connect Bazarr

In **Settings → Providers → Whisper**:

| Field | Value |
| --- | --- |
| Whisper ASR Docker Endpoint | `https://speechdock.nateshome.net` |
| Connection/response timeout | `10` seconds |
| Transcription/translation timeout | `3600` seconds |
| Logging level | `INFO` |

Use **Test Connection**, enable the provider and save. Keep ordinary subtitle providers enabled. Enable Bazarr’s native Whisper fallback for both movies (`use_whisper_fallback`) and series (`use_whisper_fallback_series`); provider order alone does not make Whisper a backup.

Keep the normal subtitle-score thresholds above Whisper’s generated-subtitle score. With Bazarr’s standard 90% series / 70% movie thresholds, Whisper cannot pass the ordinary search and runs when that search finds nothing. Lowering thresholds, manually generating subtitles, or forcing an upgrade can bypass that automatic-fallback behavior. SpeechDock does not replace Bazarr’s search policy.

SpeechDock implements the Whisper ASR protocol Bazarr uses: `GET /status`, `POST /detect-language` and `POST /asr`. For `encode=false`, `audio_file` must be raw signed 16-bit little-endian PCM, 16 kHz, mono. Normal web/API uploads accept media files and normalize them with FFmpeg. `video_file` is logging metadata, never a server filesystem path.

`task=translate` means translation **into English**; the `language` query names the spoken source language, not an arbitrary translation target.

## Model safety

- The official Whisper catalogue pins exact revisions, sizes and SHA-256 hashes. Manual imports additionally accept supported files or direct public HTTPS links, with optional expected hash and size; a calculated hash alone does not establish who published a model.
- Existing shared models, including the `whisper-1` Turbo alias, are read-only. SpeechDock edits only its own `speechdock-*` definitions and `speechdock` group, preserving unrelated YAML and detecting conflicting edits.
- **Applying or removing model definitions reloads llama-swap and interrupts its loaded models.** The UI requires a separate confirmation and keeps a configuration backup. The engine must be running with configuration watching enabled.
- Loading a managed speech model can evict warmed chat models. A free-GPU-memory launch guard reserves conservative headroom; its thresholds are not measured performance or memory benchmarks. Other GPU services retain priority.
- Model-file size is not GPU-memory consumption. Full Large-v3 is about 3.1 GB on disk, and has a higher memory requirement than its quantized variants.

### Manual imports and on-demand runtimes

In **Models → Import a model**, choose a local file or a direct download URL. Supported formats are Whisper GGML and the validated legacy Parakeet/Canary GGUF variants supported by the pinned CrispASR runtime—not arbitrary chat-model GGUF, Safetensors, archives or newer incompatible speech architectures. Files are streamed into private staging, limited to 8 GiB and checked structurally before publication. URL downloads allow only public HTTPS on port 443, validate and pin DNS addresses, and recheck redirects. Signed URLs stay transient; only a source hostname and optional display filename are saved.

Supplying a publisher SHA-256 gives a **checksum match**. Without it, the UI says the checksum was calculated, not independently verified. Unknown transfer lengths show indeterminate progress. Cancellation and interrupted-start recovery never publish partial files. Removing an import affects only its verified owned file and record, not the original upload or media library.

Importing does **not** register or load a model. Review its detected format, runtime and task capabilities, then explicitly register it. The packaged CrispASR CUDA 12 runtime is copied atomically to an immutable versioned directory beneath the existing shared owned-model mount; no new container, port or always-running service is added. The GPU launcher fails rather than silently running on the CPU when CUDA is unavailable.

Parakeet subtitle transcription reads explicit lexical token intervals from the pinned runtime’s native endpoint. These remain model estimates, not independently measured word onsets. Canary uses source-validated DTW estimates and requires an explicit spoken language. Neither backend supplies verified language detection here; Canary translation is disabled. Full Whisper remains available for multilingual transcription, language detection and translation into English. Translating existing subtitle text into other languages is a separate text-translation task, such as Lingarr; it does not repair recognition or source timing.

### Local English voice deployment

The two-model deployment uses one SpeechDock-managed Parakeet Q5 definition for English voice and English subtitle generation, rather than keeping a separate `parakeet-voice` definition of the same weights. Point the existing `wyoming-openai` bridge’s `STT_MODELS` and SpeechDock’s English transcription selection at that canonical registered model. No extra app container or duplicate model download is needed.

Register the owned Parakeet model with `confirm_reload: true, keep_loaded: true`, then use its same canonical ID in the startup preload hook and consumers while preserving unrelated preload entries. Explicit `keep_loaded: false` restores the 180-second idle timeout; omitting the field preserves the existing policy. A warm member makes the `speechdock` group nonexclusive, persistent and nonswapping, while cold members keep their own idle timeout. This prevents normal idle unloading/eviction, not explicit unloads, process failure or engine reloads. The fresh revision acknowledgement proves the active configuration, not loaded readiness or audio inference. Startup preload is asynchronous; its generic `GET /` may log a 404 even when an ASR process is healthy.

Only the bridge's `STT_MODELS` changed; its Whisper-specific `STT_EXTRA_BODY` prompt was removed. TTS, MQTT, early transcription, satellite choices, the preferred Cloud assistant and the always-on CPU backup are unchanged. The existing local assistant retains its `Local (Kokoro + Whisper)` label because satellite selections and failover rules reference that name. The label no longer identifies its current recognition model.

Keep full Whisper Large-v3 Q5 on demand for language detection, multilingual transcription, English translation and VoiceStudio reference-clip ASR. Choosing Parakeet for English subtitles does not make Whisper a general retry: only a window whose Parakeet timings still fail the strict checks after being cut at quiet points goes once to the translation model (see Processing and storage); select the appropriate model before non-English transcription. Remove Turbo and other unused models only after auditing their actual callers. Model cleanup preserves failed job history and does not replace Marquee’s separate CPU known-text aligner.

The initial voice-route check streamed three retained public command recordings through the actual Home Assistant local pipeline, Wyoming bridge and llama-swap: all 12 reference words matched, stopping at speech recognition without intent execution or TTS. This is server-side proof, not a physical microphone test or evidence of LumaShow’s separately selectable voice mode. LumaShow uses the local route only when actually configured for it; do not enable a disabled device or delete a possible legacy dependency based on an unreachable device’s assumed settings.

### Optional Marquee CPU alignment

The optional `POST /api/alignment/windows` service, introduced in 0.2.0, aligns exact English subtitle text to selected audio using a pinned quantized wav2vec2 CTC model on the CPU. An independent, unprompted recognition check rejects mismatched text, silence and unsupported characters. It preserves authored cue bounds and returns estimated fallback, never invented word times, when alignment is unsafe. Requests and responses bind the exact playback, seek generation, Plex media/part/audio/subtitle identity, subtitle digest and cue manifest. The Marquee client rejects stale responses and requires the actual selected renderer-ready subtitle source.

Version 0.2.1 preserves the raw independently recognized CTC tokens for acoustic scoring, avoiding false weak-acoustic rejection when normalization removes boundary or repeated separators. Exact independent lexical equality and all token-score, source, hash, bounds and playback/seek epoch guards remain unchanged. On the same 19 retained film windows, alignment improved from 1 to 2; the other 17 remained estimated because of lexical mismatch. Audio context, translation and model defaults are unchanged. The selected speech-to-text model does not replace the separate CPU known-text aligner.

For a fresh installation, configure these trusted server-side variables and mount media before enabling the client endpoint (alignment itself only reads; dub captions need the same mounts read-write). An already-configured production installation does not need these settings re-entered just for this update:

- `SPDOCK_ALIGNMENT_PLEX_URL`: the trusted Plex server origin, without token, query or path.
- `SPDOCK_ALIGNMENT_PLEX_TOKEN_FILE`: a private readable token file; never send it from the client or include it in a URL.
- `SPDOCK_ALIGNMENT_ROOTS`: JSON mappings such as `[{"plex":"/PMS/movies","local":"/media/movies"}]` matching Plex paths to container mounts.
- `SPDOCK_ALIGNMENT_MODEL_DIR`: `/opt/speechdock/models/alignment` in the packaged image. Its model, vocabulary, configuration, provenance and Apache-2.0 license are baked in and checksummed; requests never download assets.

Missing configuration does not break ordinary SpeechDock jobs: alignment reports an explicit estimated result. Alignment admits one active CPU request and one waiting request, uses bounded windows and has no persistent result cache. Marquee diagnostics require separate session-only consent and default off. Local fixtures prove real CPU alignment and Rust HTTP exchange, including stale-generation rejection; they do not by themselves prove TV activation or deployment.

A non-null `source_revision` means the source was verified, not that a cue was acoustically aligned. Consumers must check each cue’s `status`, use word timings only for `aligned` cues, and clear previously accepted timings when a cue falls back to `estimated` or its source changes. Strict acoustic checks can reject ordinary film dialogue even with correct server configuration; an estimated response is not positive alignment proof.


## Dub captions

Some releases carry an English dub beside the original audio but only translation subtitles, so Plex offers subtitles that do not match what is said. A dub caption job transcribes the file's **English audio** and writes `<video base>.en.cc.srt` next to the video, which Plex lists as English (CC). Nothing else about the library changes.

For each video SpeechDock:

1. **Picks the English audio stream:** the default English stream, never commentary or audio description. A file with no English audio is skipped.
2. **Reads the file once** for that audio and every embedded English text subtitle. Bitmap tracks (PGS, VobSub) cannot be read and are not scored.
3. **Transcribes** with the configured transcription model (Parakeet), in windows cut at quiet points rather than mid-word, and cleans the result: looped repetitions collapse, words squeezed into the last frames of a cut-off window are dropped, and stretches the model was unsure of (singing, effects) are dropped.
4. **Skips real captions.** Every English subtitle, embedded or beside the video, is scored against the transcript: the F1 of how many of the track's words are heard near their cue and how many spoken words the track carries, so a translation, a truncated track and a badly out-of-sync track all fail. A track at 0.80 or better is a real dub caption: nothing is written and the matching track is recorded. On the library this was calibrated on (about 1,700 scored tracks), dub captions scored 0.81-0.99, mostly above 0.9, and translations up to 0.79: a dub that keeps close to the subtitles (Jujutsu Kaisen, One-Punch Man) puts its translation at 0.70-0.79. This also skips English-original shows that merely carry a foreign dub. Picture (PGS) tracks the tidy-up has OCR'd are scored too.
5. **Repairs names.** Parakeet takes no vocabulary prompt, so names it has not seen come back phonetically spelled. Names from the same file's English subtitle (embedded or `.en.srt`) correct them afterwards: a capitalized token the speaker never says in lowercase, one or two letters from a known name and either repeated or low-confidence, is replaced; ordinary words are left alone.
6. **Builds cues and publishes atomically:** at most two lines of 42 characters, split at sentence ends and pauses, stretched to a 20 characters-per-second reading speed without overlapping the next cue, written through a temporary file in the same folder.

**Never overwrites what it did not write.** SpeechDock records every caption file it creates with its checksum. A file it did not create, or one a person edited afterwards, is never replaced, even when forced: if a file named `.en.cc.srt` already agrees with the audio it counts as real captions; otherwise it is left alone and the job ends as `kept_existing` with its measurement recorded, so the tidy-up can move that file to the quarantine and ask for a real dub caption. A rerun keeps SpeechDock's own file unless `force` is set; only then is it replaced. Earlier decisions (skipped, no English audio, no speech) are reused until the video file changes.

| Outcome | Meaning |
| --- | --- |
| `written` | `<base>.en.cc.srt` was created (or replaced with `force`). |
| `matched_existing` | An existing English track agrees with the audio. Nothing written; the matching track and scores are recorded. The transcript is kept in the job for review only. |
| `already_generated` | SpeechDock's own file is there and `force` was not set. |
| `no_english_audio` / `no_speech` | There is nothing to caption. These are not failures. |

### Dub caption API

```sh
# One video (a path inside the media mounts)
curl -X POST -H 'Content-Type: application/json' -d '{"path":"/plex-media/tv/Show/Season 1/Show - S01E01.mkv"}' \
  https://speechdock.nateshome.net/api/captions
# Many videos: reports each as queued, already queued or rejected
curl -X POST -H 'Content-Type: application/json' -d '{"paths":["/plex-media/tv/…","/plex-media/movies/…"],"force":false}' \
  https://speechdock.nateshome.net/api/captions/batch
# What was decided per video (filters: outcome, path, limit, offset)
curl 'https://speechdock.nateshome.net/api/captions?outcome=matched_existing'
```

Paths must be inside the media mounts (`/plex-media/tv`, `/plex-media/movies`); other paths, symlinks leaving them and non-video files are rejected. Caption jobs appear in Activity with their report: audio stream used, every subtitle compared with its scores, name corrections and timings. They run **serially behind Bazarr and uploaded jobs** (a caption batch never uses up their queue limit), up to 5,000 waiting.

**Automatic captions.** Turn on *Create dub captions for new imports* in Settings, then add a Connect → Webhook in Sonarr and Radarr with the address `https://speechdock.nateshome.net/api/captions/webhook`, method POST, triggers **On Import** and **On Upgrade**. Only a dub is queued: a video with an English audio track plus at least one audio track in another language (commentary and audio-description tracks do not count, and untagged or `und` tracks count as neither). Other imports are not queued and are listed under `skipped` in the webhook reply; a file ffprobe cannot read is listed under `rejected` with its message. Nothing is recorded for a skipped file, and `POST /api/captions` still captions any video by hand. Imported dubs are queued with `force` (an import means a caption SpeechDock wrote for an earlier file at that path is stale, so it is replaced; files it did not write never are). With the setting off the webhook still answers 200, probes and queues nothing, and the *arr Test button works either way. `SPDOCK_CAPTION_ROOTS` maps the library paths Sonarr and Radarr report to the mounts (default `{"/tv": "/plex-media/tv", "/movies": "/plex-media/movies"}`).

**Original language.** The webhook also requires the title's original language to be known and not English: it reads `series.originalLanguage` (Sonarr 4) or `movie.originalLanguage` (Radarr 6) from the payload, an `{"id", "name"}` object, and needs no Sonarr/Radarr address or API key. An English original that merely carries a foreign dub is listed under `skipped` with "The title's original language is English", and a missing, `Unknown`, `Any` or `Original` language with "The title's original language is unknown"; such skips are not probed, not recorded, and logged as a warning. Manual `POST /api/captions` and `/batch` requests ignore this filter.

## Audio inspection

Sonarr and Radarr judge a release by its name and import whatever the file contains, so a "dual audio" download can arrive with the wrong languages, untagged tracks, or an `eng` tag on a Portuguese track. `POST /api/inspect` answers what is really in a file: every stream with its container tags, and for the audio tracks you ask about, the language Whisper hears on a sample of the track. It decides nothing itself. An import gate (an NZBGet post-processing script, a qBittorrent "run on finished" hook, anything that runs before the *arr sees the download as complete) applies its own rules to the answer and fails the download when they are broken, so the *arr blocklists it and searches again.

```sh
# Wait for the report of one video from the download folders
curl -X POST -H 'Content-Type: application/json' \
  -d '{"path":"/downloads/Show.S01E01.mkv","detect":["ja","en"],"source":"nzbget"}' \
  https://speechdock.nateshome.net/api/inspect
# Record what you decided; it shows with the job in Activity
curl -X PATCH -H 'Content-Type: application/json' -d '{"note":"Rejected: no Japanese audio (en, pt)"}' \
  https://speechdock.nateshome.net/api/inspect/<job_id>
```

`detect` chooses which audio tracks are listened to: `untagged` (the default: tracks with no language tag or `und`), `all`, `none` (tags only, no engine needed), or a list of language codes, which verifies the tracks tagged with those languages as well as untagged ones (`["ja","en"]` catches a track tagged English that is really Portuguese). Commentary and audio-description tracks are never detected. Each detected track reports the language, its name, the probability whisper.cpp gives it, and where the sample was taken: 120 seconds around the middle of the track are read, the longest stretch of speech in them (up to 28 seconds, found by the Silero detector) is sent to the detection model; if there is no speech there, 30 % and 70 % of the track are tried, then the track reports `detection_error` instead. At most 8 tracks per file are detected. The reply is the report of a job that appears in Activity as "Audio inspection" with the caller's `source`; a track the engine could not judge keeps its tags and carries `detection_error`, so a caller can still decide on what it has or let the file through. The same path is not inspected twice at once. An unreadable file answers 502 with ffprobe's message; a path outside the inspectable folders, a non-video file or a bad `detect` answers 422.

```json
{"job_id":"…","path":"/downloads/Show.S01E01.mkv","duration":1420.5,"detect":["en","ja"],
 "video":[{"index":0,"codec":"hevc","width":1920,"height":1080,…}],
 "audio":[{"index":1,"codec":"aac","channels":2,"tag":"jpn","language":"ja","title":null,"default":true,"forced":false,"commentary":false,
           "detected":{"language":"ja","name":"japanese","probability":0.98,"sample_start":704.2,"sample_seconds":22.4}},
          {"index":2,"codec":"eac3","channels":6,"tag":"eng","language":"en",…,"detected":{"language":"pt","name":"portuguese","probability":0.91,…}}],
 "subtitles":[{"index":3,"codec":"ass","tag":"eng","language":"en","forced":false,…}]}
```

`language` is the container tag as Whisper's two-letter code when known (`jpn` → `ja`), empty for untagged tracks, otherwise the tag itself. Inspectable folders are the download mount (`/downloads` by default, mount it read-only) and the media mounts; `SPDOCK_INSPECT_ROOTS` replaces the download default with a JSON object of the same shape as `SPDOCK_CAPTION_ROOTS`. Inspections run in the same serial queue as Bazarr requests (ahead of caption batches) and never use up the Bazarr queue limit; up to 200 can wait. The gate script itself is not part of SpeechDock: keep the rules where the download clients run, and let the import proceed whenever SpeechDock cannot answer.

## Audio pruning

`POST /api/prune` removes the audio tracks whose language is not wanted from a Matroska or MP4/M4V file, by stream copy (no re-encoding: mkvmerge for Matroska, ffmpeg for MP4); a file with nothing to remove is reported unchanged whatever its container, and waits for the report. The caller names what to keep; SpeechDock decides nothing. It is the second half of an import gate: once a download is accepted, its extra dubs are dropped before the media manager imports it (usenet, where the download is not seeded) or on the library copy afterwards (torrents, whose download must stay untouched for seeding; the hardlink breaks and the two copies diverge).

```sh
curl -X POST -H 'Content-Type: application/json' \
  -d '{"path":"/downloads/usenet/Show.S01E01.mkv","keep":["en","Japanese"],"source":"nzbget"}' \
  https://speechdock.nateshome.net/api/prune
```

`keep` lists language codes or names in order of preference. A track is removed only when its tag names a known language that is not kept; untagged (`und`) tracks and tags nobody can name stay, as do all video, subtitle and attachment streams and the chapters. If nothing would be removed the reply says `unchanged` and the file is not touched; if no track in a kept language would remain, the file is refused. Otherwise mkvmerge writes `.<name>.prune.mkv` beside the file and the result is checked against the original before it replaces it: ffprobe must raise no new warning, the duration must agree within one second, the stream counts per type, the codec order, the language and title tags (ISO 639-2 B/T spellings count as equal) and the chapter count must match, the first and last ten seconds of the video and every audio track must decode without error (unless the original fails the same check), and when the removed track was the default one the first kept language becomes default and must read back as such. Any failure leaves the original in place and removes the temporary file. The replacement keeps the original's modification time and permission bits (plus write for group and others when another user owns the file, so a download client or media manager can still replace or hardlink it). Only `.mkv` files are handled, and only inside the folders `SPDOCK_PRUNE_ROOTS` lists (a JSON list of mount paths; by default the media mounts), so a read-only download mount cannot be written by mistake. `dry_run: true` reports what would go. The job shows in Activity as "Audio pruning" with the caller's `source`; `PATCH /api/inspect/{job_id}` records a note on it as for inspections. Prunings share the serial queue and need no speech engine.

## Subtitle tidy-up

Every video gets its English subtitles as plain SRT files beside it, which every app plays without the Plex server burning them in:

- **Films and non-anime TV:** one `<video>.en.srt`.
- **Anime:** `<video>.en.srt` matches the original (Japanese) audio and `<video>.en.cc.srt` matches the English dub (only when the file has English audio; Plex marks it hearing-impaired). Each is complete: the signs-and-songs lines are merged in as `{\an8}` cues at the top of the screen, one cue per on-screen text instead of one per animation frame.

A tidy-up job uses, best first, an existing sidecar, an embedded English text track (extracted; video files are never changed), picture (PGS) dialogue and signs read by OCR (Tesseract via pgsrip). Which subtitle matches the dub is the dub caption ledger's measurement (agreement 0.80 or more, see Dub captions), never a track title; a sidecar's score counts only while the file is unchanged. An anime episode with English audio and no measurement yet, unmeasured OCR text, or no dub caption at all gets a dub caption job first and its tidy-up again right behind it. A video with nothing usable waits for Bazarr. A film's or show's existing `.en.srt` is never rewritten. Other languages, duplicates, numbered and forced-only copies, and every replaced file move to `subtitle-quarantine/<job id>/` in the data folder; nothing is deleted. Each job's report lists what it wrote, renamed and moved, with a journal that `POST /api/subtitles/undo/<job id>` reverses. Plex is then asked to rescan only that folder (with the alignment Plex settings).

**Scheduled.** With *Tidy subtitles of new downloads automatically* on (Settings), every `SPDOCK_TIDY_INTERVAL_MINUTES` (30) SpeechDock asks Sonarr and Radarr which files they imported and Bazarr which subtitles it downloaded or upgraded since the last look, and queues a tidy-up for those videos only. Configure `SPDOCK_SONARR_URL`, `SPDOCK_RADARR_URL`, `SPDOCK_BAZARR_URL` and put each API key in `sonarr-key`, `radarr-key` and `bazarr-key` in the data folder. Anime is what Sonarr calls anime, or a Radarr movie with genre Anime, or Animation from Japan. If the anime list cannot be read, nothing is queued and the next look starts from the same point.

```sh
curl -X POST -H 'Content-Type: application/json' -d '{"path":"/plex-media/tv/Show/Season 1/Show - S01E01.mkv"}' \
  https://speechdock.nateshome.net/api/subtitles/tidy        # one video; "anime" is looked up unless given
curl -X POST https://speechdock.nateshome.net/api/subtitles/look      # run the scheduled look now
curl https://speechdock.nateshome.net/api/subtitles/status            # sources, alerts, last look
```

**Problem alerts.** With `SPDOCK_NTFY_URL`, `SPDOCK_NTFY_TOPIC` and a write-only token in `ntfy-token` in the data folder, every failed job (any task) and a source that stays unreachable for two hours send one ntfy alert; the same problem is repeated at most every six hours, with a count of what was held back, and a source sends one more message when it answers again.

## Subtitle sync

SpeechDock listens to a video's audio at spots through the film and compares what it hears with the English subtitle beside it, so a subtitle that is early, late, slowly drifting, cut at the wrong place or simply for another video is found. The **Subtitles** page shows the result for every subtitle: *In sync*, *Fixed*, *Replaced from Bazarr*, *Generated*, *Out of sync* (reporting only), *Needs attention*, *Needs review* and *Not checked yet*, with the spots that were measured, and **Check**, **Fix** and **Undo** per subtitle.

- **What is checked.** Every `<video>.en.srt`, and `<video>.en.cc.srt` unless SpeechDock wrote it. Anime and foreign titles are checked in *timing* mode against the original-language audio (the title's original language comes from Sonarr/Radarr; a commentary track is never used); an English-original title is checked in *text* mode against the English audio.
- **When.** A check is queued after every tidy-up. A nightly sweep (default 03:00-08:00, server time, Settings) checks the rest of the library, **most-watched titles first**: SpeechDock ranks titles by plays in the last 365 days from Plex's watch history (the Plex address and token are the ones Alignment uses; without Plex, the newest videos go first). A subtitle that was checked and has not changed (SHA-256 of the subtitle, size and modified time of the video) is never checked again. Checks run at the lowest queue priority, behind transcription, captions and tidy-ups. **Check most-watched now** queues the top titles at once, outside the window.
- **Setting `subtitle_sync`** (Settings > Subtitle sync): *Do not check*, *Check and report only* (the default) or *Check and fix*. Fixing re-times the subtitle (shift, stretch, or each part separately) or re-places each line where it is spoken, and writes it only if the new timing checks out at other spots. Every change goes through the tidy-up's journal: the original is kept in `subtitle-quarantine` and **Undo** puts it back. Plex is refreshed for the folder. Read-only media is never written.
- **Alternatives from Bazarr** (fix mode, `.en.srt`). If re-timing cannot fix a subtitle, SpeechDock tries up to 3 other subtitles Bazarr offers (never from the `embeddedsubtitles` or `whisperai` providers), listens to each, and keeps the first that is in sync or can be re-timed to be. Rejected downloads are blacklisted in Bazarr; if none works the original is put back. At most `sync_bazarr_daily_cap` downloads a day (default 20).
- **Generating a subtitle** (fix mode). With English original audio and still no good subtitle, SpeechDock writes `.en.srt` from the audio with the dub caption pipeline, taking character names from the old subtitle. It never translates foreign speech: those subtitles are *Needs attention*.
- **Quarantine.** SpeechDock's quarantined files are deleted after `quarantine_retention_days` (default 30).
- **Alerts.** At most one ntfy message a day, after the window closes, lists the subtitles that newly need attention.

```sh
curl https://speechdock.nateshome.net/api/subtitles/sync/status                      # counts per result, queue, window
curl 'https://speechdock.nateshome.net/api/subtitles/sync/list?status=attention'     # filters: status, search, limit, offset
curl -X POST -H 'Content-Type: application/json' -d '{"path":"/plex-media/tv/Show/Season 1/Show - S01E01.mkv"}' \
  https://speechdock.nateshome.net/api/subtitles/sync/check                          # or /fix; /check/batch takes {"paths": [...]}
curl -X POST https://speechdock.nateshome.net/api/subtitles/sync/most-watched        # the top titles now
curl -X POST -H 'Content-Type: application/json' -d '{"subtitle":"/plex-media/tv/Show/Season 1/Show - S01E01.en.srt"}' \
  https://speechdock.nateshome.net/api/subtitles/sync/undo
```

### Subtitles typed in capitals

Broadcast captions are often typed in capitals. In *Check and fix* mode such a file is first written in ordinary capitalisation (`speechdock/sync/casing.py`): sentences from the punctuation, names and acronyms from the video's own English track, the show's other subtitles and the rest of the library (`sync-lexicon.json` in the data folder, learned again every 30 days). Broken apostrophes and sentences stuck together are mended, also in files with ordinary text. Only letter case and punctuation change, never words or times, and Undo restores the original. The six-hourly scan looks once at every subtitle checked by an earlier version and queues the ones this can put right.

A subtitle slightly out of step that no shift, stretch or cut puts right gets every line placed where it is heard. If that does not check out either, the video's own English subtitle takes its place when it is in sync.

## Subtitle wording

Timing is only half of a good subtitle. Subtitlers trim fillers and false starts, and some skip whole phrases. Every English subtitle checked in *text* mode (English audio) also gets a **wording score**: the share of the clearly spoken words that the subtitle contains, in order (*heard*), and the share of the subtitle's words that were not heard (*extra*). It is measured on the same spots as the sync check, counting only the stretch between the first and last line found in each. The **Subtitles** page shows it per subtitle and has an **Edited wording** count and filter; the API returns `wording_state` and `wording` on every item.

- **States.** *Matches the speech* (at or above `wording_bar`, default 95%), *Edited wording* (below it), *Matched to the speech* and *Wording kept* (nothing could be confirmed). Below 75% the subtitle is another script and is never merged.
- **Setting `subtitle_wording`** (Settings > Subtitle wording): *Do not score*, *Score and report only* (the default) or *Score and match the wording*. In fix mode the nightly sweep also scores subtitles checked by older versions, a few per night, and merges the edited ones.
- **The merge.** It keeps the human subtitle and only puts back words it skipped; it never rewords and never deletes a subtitle word. Parakeet listens to the whole track, `wording_second_model` (default `speechdock-small`) listens to it once more, text only. A run of words the subtitle skipped is put back only when both heard it in that place, clearly, between words the subtitle and the recognizers agree on. Left out on purpose: fillers and interjections, stutters, repeated lines, restarts, cut-off endings, anything said while a song line or a sign is on screen, and whole lines the subtitle does not have (more than eight words in a row need a cue of their own, which is not made). The words go where they belong: in front of a full stop when they carry on the sentence, in front of the next sentence when they begin it, or as a sentence of their own with the recognizer's punctuation; they stay together in one cue, which is never filled beyond two full lines. Rewording was removed because, measured against a second human subtitle, three recognizers agreeing against the subtitle were wrong far more often than right.
- **Safety.** The merged text must contain the original words plus exactly the confirmed changes, with the same cue times, and must match the speech better than the original, otherwise nothing is written. A subtitle that would need more than 12% of its words changed is not a near match and is left as it is. Every change goes through the journal: **Undo** puts the original back. A merged file is not merged again until the subtitle or the video changes.
- **The sync check's embedded tracks.** If an English text track inside the video holds clearly more of the spoken words than the `.en.srt` and lines up with the audio, the merge starts from that track instead.

```sh
curl -X POST -H 'Content-Type: application/json' -d '{"path":"/plex-media/tv/Show/Season 1/Show - S01E01.mkv"}' \
  https://speechdock.nateshome.net/api/subtitles/sync/wording        # merge now, whatever the mode; /wording/batch takes {"paths": [...]}
curl 'https://speechdock.nateshome.net/api/subtitles/sync/list?wording=edited'   # edited; also ok, matched, unchanged
```

The sync check is adapted from [Subarr](https://github.com/Jetring1992/Subarr) (GPL-3.0, commit 466e555): its way of measuring a subtitle against the audio, retiming it and asking Bazarr for alternatives. SpeechDock is released under the GPL-3.0 as well; see `LICENSE`.

## Text to speech

SpeechDock can read English text aloud with **Breeze TTS 2** (research and non-commercial licence). It is slow (about 10 seconds of work per second of audio on a Tesla P40), needs about 9.3 GiB of free graphics memory while loaded (measured peak 8,752 MiB plus a margin) and about 1 to 1.5 minutes to start, so it is meant for batch narration, not live speech. Only English is supported: text in another script is refused with a clear message, and SpeechDock's word check only works on English.

1. **Models** → Breeze TTS 2 → read and accept the licence → **Install**. This builds the speech runtime from pinned, checksummed files (Python, a locked package set, the model's source) and downloads the pinned model files; about 15 GB on disk, about 22 GB free while installing. Nothing is installed without the licence step, and every file is verified.
2. **Register** it. SpeechDock writes a model entry and group (`speechdock-tts-breeze-tts-2`, not exclusive, so it does not evict other models) into llama-swap's configuration. SpeechDock edits that file as text: it adds or removes only its own entry and group, and every other byte (comments, spacing, line endings, other models and groups) stays exactly as it was. Before saving it re-reads the result and proves it means the old file plus exactly that one change; if the file's layout is one it cannot edit that way (for example a models section written in one-line braces), it refuses and changes nothing. Unregistering restores the file's earlier bytes. llama-swap reloads.
3. **Speech** page → create a voice (a description in words, or a WAV/FLAC recording you have permission to use), try it, set a default voice in Settings.

**What SpeechDock will and will not touch.** It only resumes, verifies or deletes folders it created itself and recorded (the folder's identity and a digest of its file list are kept in SpeechDock's own state). A folder that already sits at the install location but was not made by SpeechDock is never adopted, overwritten or deleted: install refuses with a message telling you to move it. Install working folders have random names, are private to SpeechDock and are reached without following links. Delete proves both the runtime and the weights are the recorded, unchanged ones and that llama-swap no longer lists the model before it removes anything; if llama-swap cannot be asked, nothing is deleted. Delete re-checks every file's checksum in both folders and refuses if any file is different or any extra file (even in a `__pycache__` folder) is present. A cancelled or failed install keeps its recorded working files so the next try continues from the bytes it has; **Discard partial install** (Models, shown when something unfinished is recorded) removes only those recorded leftovers, and a finished runtime only after it re-checks clean. After an interruption, SpeechDock finishes a half-published folder only when it is the very folder it was building, its file list is exactly the one it built, and every checksum still matches; otherwise it leaves the folder alone and never deletes it. A folder it cannot read right now is retried later.

**The word-check model should stay loaded.** Every clip is listened to by the transcription model. If that model is not in a persistent llama-swap group, each check unloads the speech model and the next clip waits about a minute for it to load again (measured on a Tesla P40). SpeechDock can tell this only for models it registered itself: when the word-check model was registered without `keep_loaded`, the Speech page and the finished job say so plainly. It never changes groups it did not write; for other models, check llama-swap's own file.

**Graphics memory guard.** The model's launch command refuses to start unless the card has `free_mib` MiB free (9,520 by default: the measured peak, `gpu_peak_mib`, plus a margin, `gpu_margin_mib`; a real-card run measured the process peaking at 8,566 MiB and the card's free memory without it at 10,161 to 10,787 MiB, so 9,520 sits above the recommended 9,500 and below that, and should not be lowered under 9,300; both are plain numbers at the top of the Breeze entry in `speechdock/tts_catalog.py`, change them there). The guard only reads the card and prints what it found ("Insufficient GPU memory: X MiB free, Y MiB needed") to llama-swap's log; it writes no file. A job that meets the refusal waits and shows which model could not start and what the speech model needs ("Waiting for graphics memory: the speech model needs about 9.3 GiB free to start, and the graphics card is busy"), or that the word-check model could not start. No free-memory figure is shown because nothing SpeechDock can ask reports one reliably.

API (the same job queue and `/api/jobs` endpoints as other work; `https://speechdock.example` stands for your SpeechDock address):

```sh
curl -X POST https://speechdock.example/api/speech -H 'Content-Type: application/json' \
  -d '{"voice":"narrator","format":"m4a","source":"educator","segments":[{"id":"intro-1","text":"Good morning."}]}'
# 202 + a job (progress 0). Poll GET /api/jobs/{id}; when completed, result_json lists each clip
# {id,duration_s,attempts,wer,transcript,flagged}. Fetch GET /api/jobs/{id}/audio/{clip}.
# A running job that is being cancelled reads status "cancelling" (a sixth status beyond queued/running/completed/failed/cancelled) until it has stopped.
```

`GET /api/voices` lists voices. `POST /api/voices` with JSON `{name, description}` designs one (a job; no voice is stored unless the sample sentence passes the word check) and with a multipart form (`name`, `anchor_text`, `rights=true`, `anchor` file) imports one. Imports must be self-contained WAV or FLAC files (checked by their first bytes; playlists, containers that name other files and network addresses are refused), up to 30 seconds and 20 MB, and are decoded by FFmpeg with every protocol except a pipe switched off and a time limit. SpeechDock checks the recording's level, clipping and that its length fits the words; it does not listen to check the words. `DELETE /api/voices/{id}` removes one that no queued or running job uses. Request bodies are size-limited while they arrive (2 MiB for speech requests, 20 MB for an import). At most 400 clips of 1,200 characters per request; clip ids are lowercase letters, digits and `-`, unique, up to 64 characters.

How a speech job behaves: clips are made one at a time, loudness-levelled to −19 LUFS, trimmed of silence, and heard back by the transcription model. A clip is retried with another seed up to `speech_max_tries` times; the lowest word error is kept and the clip is **flagged** when it still exceeds `speech_wer_threshold` (3 % by default). **Priority is decided by the server, not the caller:** one segment of up to 400 characters is interactive (it goes first and never steps aside); anything bigger is narration. Narration is the lowest tier of the queue, behind captions, tidy-up and every kind of subtitle sync job, and between clips (and while it waits for graphics memory) it yields to any other waiting job and resumes at the first unfinished clip, also after a restart. A long backlog of other work can therefore hold narration back. How long a job waits for graphics memory (default six hours) is kept with the job, separately for making a clip and for the word check, so pausing or restarting does not start it over and one working does not renew the other. A clip that was made while the word check had to wait is kept and checked afterwards, not made again. A short interactive clip whose model cannot start lets other ready work run and asks again after two minutes; it never steps aside for narration. The Activity list shows counts only; a job's own page shows each clip with its text, tries and, when flagged, what was heard.

M4A output is AAC 80 kb/s mono 24 kHz in an MP4 container (the image's FFmpeg includes the `aac` encoder and `ipod`/`mp4` muxers); WAV is 16-bit mono 24 kHz. Voices use `cfg_scale` 4 and are stored in the data folder with their sample; at start SpeechDock removes any voice whose sample is missing and any folder no voice owns.

## Processing and storage

Speech work runs one job at a time with a bounded waiting queue. Uploads are spooled to disk and normalized in five-minute PCM blocks. Transcription and translation send every bounded non-digitally-silent window, including quiet dialogue and background audio; they do not discard samples on a speech-detector prediction. This can send substantially more audio to the model than VAD-only processing. The checksum-pinned CPU Silero detector is retained for language detection. Original movie offsets, including long openings, are preserved. Digital silence produces no subtitle cues; language detection reports when no speech is available. Recognition can still miss, mishear or hallucinate content. Cancellation takes effect at safe processing boundaries, not necessarily during an engine request.

Subtitle text is preserved from each recognized segment. Parakeet uses the existing runtime’s explicit native token intervals, grouped by canonical English word boundaries; punctuation stays in the text but cannot extend a lexical word’s timing. Whisper uses its reported first/last token endpoint estimates, which are not independently verified acoustic word boundaries. Its unused intermediate estimates can overlap or run backward and are not exposed as word intervals. Every finished cue must still have positive duration, remain non-overlapping and fit the physical audio. Unsupported or malformed timing fails clearly rather than being clipped, dropped or replaced with invented times.

**A restarting engine is waited for.** A request that meets a refused or dropped connection, or HTTP 502/503/504 (llama-swap restarting or reloading, the reverse proxy still coming up after a reboot), waits with growing pauses of 1 to 15 seconds for up to 15 minutes, then the job fails naming the last reason. The waiting job keeps the head of the queue, so the jobs behind it are not failed with it; cancelling it ends the wait. Uploads, Bazarr requests and caption batches are accepted while the engine is down (saving a model setting still needs a reachable engine). A model the engine lists as missing, and any other HTTP error (400, 404, 500), still fails at once.

**A model that cannot start yet is waited for too.** On-demand speech models (Whisper Large-v3) start only when the GPU has enough free memory; while a chat model fills the card, llama-swap answers HTTP 500 saying the model's launch command exited. That one 500 (recognised by its text) is treated like 502/503/504, because the chat model unloads on its own after its idle timeout (10 minutes for the big ones on this host). Any other 500 still fails at once. The audio inspection job (`POST /api/inspect`) waits at most 12 minutes (callers should allow at least 30 minutes for the reply); once the engine is found unavailable the file's remaining tracks are not waited for again. Every track that was not listened to for that reason carries `detection_unavailable: true` beside its `detection_error`, so an import gate can try the file again later.

**A restart does not lose work.** A job that was running when SpeechDock stopped, by shutdown or crash, goes back in the queue with its spooled audio (for captions, its path) and runs again; after three interruptions it fails with that explanation. A cancel that had not finished stays cancelled.

**Rejected timings are recovered, never invented.** Parakeet answers the same audio the same way every time, so a window whose reply fails the checks (a word with no duration, words piled on the last frame, a word starting before the previous one ends, punctuation listed after the next word, a word stretched over many seconds) is not retried unchanged. The same audio is cut at the quietest places near its middle (at least 4 seconds on both sides, up to five candidate cuts, at most 40 requests per window) and every piece goes through the same checks. Only if no cut works is the window sent once to the full Whisper model chosen for translation, under its own checks (it is cut too when its reply is rejected); a fallback model that does not start within 90 seconds is dropped. Every word and time in the result comes from a reply that passed the checks. The job detail lists each recovered window as `recovery` (start, end, `cut` or `fallback`, the original reason); a window that cannot be recovered fails the job and names its place in the recording.

Defaults: 1 GiB upload limit, six-hour audio limit and 14-day retained history. Upload limits and retention are configurable. Failed/interrupted jobs remain visible with an explanation. Removing a job or expiring its history only removes SpeechDock's own records and files, never the original media library.

Back up `/data` for settings and history. Back up the owned-model folder if avoiding model re-downloads matters. Keep llama-swap configuration backups with its normal operational backups.

## API

The UI uses the same-origin `/api` endpoints. Interactive API documentation is available at `/docs`.

```sh
curl -F file=@recording.flac -F task=transcribe -F language=auto \
  https://speechdock.nateshome.net/api/jobs
```

The response is a queued job. Read `GET /api/jobs/{id}` for status and download `GET /api/jobs/{id}/result?format=srt` after completion. Detection-job detail includes `detection: {language_code, detected_language}`; `POST /api/inspect` (see Audio inspection) returns a per-stream report of a video file; `POST /api/prune` (see Audio pruning) removes unwanted audio languages from one. Failures return real error statuses/messages, not empty fake subtitle files.

Settings are persisted after the first start. `SPDOCK_ENGINE_URL` supplies the initial engine URL; change saved settings in the UI afterward. Advanced deployment variables include `SPDOCK_DATA_DIR`, `SPDOCK_MODELS_DIR`, `SPDOCK_LLAMA_CONFIG`, `SPDOCK_ENGINE_MODELS_DIR`, `SPDOCK_LLAMA_VALIDATOR`, `SPDOCK_VAD_MODEL`, `SPDOCK_FRONTEND_DIR`, `SPDOCK_CAPTION_ROOTS`, `SPDOCK_INSPECT_ROOTS` and `SPDOCK_PRUNE_ROOTS`. The production image bundles the read-only VAD model at `/opt/speechdock/models/silero-vad-v5.1.onnx`; it never downloads models on a transcription request.

## Development

Python 3.12+, uv, Node.js and FFmpeg are required for local development. Node is needed only to build the frontend.

```sh
uv sync --locked --all-extras
npm ci --include=dev --prefix ui
npm run check --prefix ui
npm run build --prefix ui
mkdir -p .data
curl --fail --location https://raw.githubusercontent.com/snakers4/silero-vad/v5.1/src/silero_vad/data/silero_vad.onnx --output .data/silero-vad-v5.1.onnx
printf '2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f  .data/silero-vad-v5.1.onnx\n' | sha256sum --check
SPDOCK_DATA_DIR=.data SPDOCK_VAD_MODEL=.data/silero-vad-v5.1.onnx uv run uvicorn speechdock.app:app --host 0.0.0.0 --port 8000
uv run pytest
```

Model registration requires a compatible real validator. To include validator-backed integration checks, set `SPDOCK_TEST_LLAMA_VALIDATOR` to that binary before running the suite.

## Releases and updates

CI checks the Python service and frontend without publishing. The manually dispatched **Release** workflow requires a stable `X.Y.Z` matching `pyproject.toml` and human-readable release notes. It checks the app, builds and smoke-tests the exact image, publishes the versioned GHCR image, creates the GitHub release/tag and moves `latest`. A push to `main` is not a release.

Images carry source, version and revision labels. Unraid's update check must resolve both local and remote image versions; verify it after installation, along with ShipLog's access to the public release notes and the app-served icon.

The image also installs Debian's mkvtoolnix (mkvmerge, for audio pruning). It builds FFmpeg 8.1.3 from its official source archive (pinned by SHA-256 after checking the release signature; LGPL, no external codec libraries, only the encoders and muxers SpeechDock uses) instead of installing Debian 12's FFmpeg 5.1, which cannot open xHE-AAC (USAC) audio. The release smoke test checks the FFmpeg version and decodes an official xHE-AAC conformance stream from the FFmpeg FATE suite (pinned by SHA-256). Raise the pin deliberately: PCM from a new FFmpeg can differ from the old one by a few least-significant bits, and AC-3/E-AC-3 5.1 sources are mixed to mono with the stream's own downmix levels.

If a release fails partway, inspect the image tags and GitHub release before retrying. A failed health check is not enough reason for automatic rollback. Capture container health, exit/restart state and logs first; rollback by pinning a known-good image digest in the Unraid template and recreating through its native update path.
