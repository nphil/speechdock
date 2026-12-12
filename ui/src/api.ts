export type Task = 'transcribe' | 'translate' | 'detect' | 'captions' | 'inspect' | 'prune' | 'tidy' | 'sync' | 'speech' | 'voice';
export type JobStatus = 'queued' | 'running' | 'cancelling' | 'completed' | 'failed' | 'cancelled';
export type CaptionOutcome = 'written' | 'matched_existing' | 'already_generated' | 'no_english_audio' | 'no_speech';
export interface CaptionCandidate { source: 'embedded' | 'sidecar'; label: string; stream?: number; title?: string; file?: string; codec?: string; cues: number; agreement: number; precision: number; recall: number }
export interface CaptionInfo {
  path: string; force: boolean; outcome?: CaptionOutcome; cached?: boolean; matched?: CaptionCandidate | null;
  file?: string; sidecar?: string; threshold?: number; model?: string;
  audio?: { index: number; language: string; title: string; codec: string | null; channels: number | null; default: boolean; duration_seconds: number | null } | null;
  transcript?: { windows: number; words: number; cues: number; dropped: { compressed: number; unsure: number; loops: number }; timing_repairs: number } | null;
  candidates?: CaptionCandidate[];
  glossary?: { terms: number; sample: string[]; corrections: { heard: string; name: string; count: number }[] } | null;
  output?: { file: string; bytes: number; cues: number; sha256: string; replaced: boolean } | null;
  note?: string | null;
  timings?: { probe?: number; extract?: number; transcribe?: number; analyse?: number; total?: number };
}
export interface InspectedStream { index: number; codec: string | null; tag: string; language: string; title: string | null; default: boolean; forced: boolean; width?: number | null; height?: number | null }
export interface InspectedAudio extends InspectedStream {
  channels: number | null; commentary: boolean;
  detected: { language: string; name: string; probability?: number; sample_start: number; sample_seconds: number } | null;
  detection_error?: string;
}
export interface Inspection { path: string; duration: number | null; detect: string | string[]; video: InspectedStream[]; audio: InspectedAudio[]; subtitles: InspectedStream[] }
export interface PrunedTrack { index: number; codec: string | null; channels: number | null; tag: string; language: string; name: string | null; title: string | null; default: boolean }
export interface Pruning { path: string; keep: string[]; outcome: 'unchanged' | 'dry_run' | 'pruned'; removed: PrunedTrack[]; kept: PrunedTrack[]; bytes_before: number; bytes_after?: number; seconds?: number; default_set?: number | null; warnings?: string[] }
export interface SpeechClip { id: string; text: string; status: 'pending' | 'running' | 'done' | 'failed'; attempts: number; wer: number | null; transcript: string | null; flagged: boolean; duration_s: number | null }
export interface SpeechInfo { voice: string | null; name?: string | null; model?: string | null; format?: 'm4a' | 'wav' | null; interactive?: boolean; segments_total?: number; segments_done?: number; flagged?: number; audio_seconds?: number; segments?: SpeechClip[] }
export interface Clip { phase: 'waiting' | 'working' | 'done' | 'failed' | 'cancelled'; jobId: string; detail: string; error: string; progress: number | null; url: string; flagged: boolean; heard: string; seconds: number | null }
export interface Voice { id: string; name: string; model: string; description: string; ready: boolean }
export interface License { id: string; name: string; url: string; sha256: string; summary: string[]; text?: string; accepted: boolean }
const taskNames: Record<Task, string> = { transcribe: 'Transcribe', translate: 'Translate to English', detect: 'Detect language', captions: 'Dub captions', inspect: 'Audio inspection', prune: 'Audio pruning', tidy: 'Subtitle tidy-up', sync: 'Subtitle sync check', speech: 'Speech', voice: 'Voice design' };
export const taskLabel = (task: Task) => taskNames[task] ?? 'Transcribe';
export interface Job {
  id: string; source: string; filename: string; task: Task; language: string; model: string; status: JobStatus;
  created_at: string; started_at: string | null; finished_at: string | null; progress: number | null; duration_seconds: number | null;
  error: string | null; status_detail?: string | null; result_available: boolean; result_text?: string | null;
  speech?: SpeechInfo;
  result_json?: { notes?: string[]; segments?: { id: string; duration_s: number; attempts: number; wer: number | null; transcript: string | null; flagged: boolean }[] } | null;
  detection?: { language_code: string; detected_language: string } | null;
  captions?: CaptionInfo;
  note?: string | null;
  inspection?: Inspection | null;
  prune?: Pruning | { outcome: Pruning['outcome'] } | null;
  tidy?: Tidy | null;
  sync?: SyncReport | null;
}
export interface Settings { engine_url: string; transcription_model: string; translation_model: string; detection_model: string; inference_timeout_seconds: number; connect_timeout_seconds: number; max_upload_mb: number; retention_days: number; default_language: string; auto_captions: boolean; auto_tidy: boolean; subtitle_sync: 'off' | 'report' | 'fix'; subtitle_wording: 'off' | 'report' | 'fix'; wording_bar: number; wording_second_model: string;  sync_window_start: string; sync_window_end: string; sync_bazarr_daily_cap: number; quarantine_retention_days: number; speech_max_tries: number; speech_wer_threshold: number; speech_default_voice: string; speech_default_format: 'm4a' | 'wav' }
export interface Tidy { video?: string; anime?: boolean; written: string[]; renamed: [string, string][]; quarantined: string[]; pending: string[]; errors: string[]; notes?: string[]; plex_refreshed?: boolean }
export type SyncStatus = 'in_sync' | 'fixed' | 'replaced' | 'generated' | 'out_of_sync' | 'attention' | 'review' | 'undone' | 'pending';
export interface SyncSpot { t: number; status: string; mode: string | null; offset: number | null; note: string }
export interface SyncVerdict { kind: string; detail: string; mode: string; offset?: number | null; slope?: number | null; segments?: [number, number][] | null; spots: SyncSpot[] }
export type WordingState = 'ok' | 'edited' | 'matched' | 'unchanged';
export interface SyncWording { heard: number; extra: number; words: number; detail?: string; base?: string; added?: number; heard_before?: number }
export interface SyncItem {
  subtitle: string; video: string; kind: 'orig' | 'cc'; status: SyncStatus; detail: string; verdict: SyncVerdict | null; actions: string[];
  wording_state?: WordingState | '' | null; wording?: SyncWording | null; job_id: string | null; checked_at: string | null; updated_at: string; unchanged?: boolean;
}
export interface SyncReport { video?: string; action?: string; skipped?: string; anime?: boolean; audio?: { index: number; language: string; codec: string | null } | null; items: SyncItem[]; journal?: unknown[]; plex_refreshed?: boolean }
export interface SyncOverview {
  mode: 'off' | 'report' | 'fix'; window: [string, string]; in_window: boolean; counts: Record<SyncStatus, number>; total: number;
  wording: { mode: 'off' | 'report' | 'fix'; bar: number; counts: Record<WordingState, number> };
  queue: Record<string, number>; last_scan: { at: string; videos: number; subtitles: number; pending: number; removed: number } | null;
  ranking: { at: string; titles: number } | null; bazarr_downloads_today: number; bazarr_daily_cap: number; plex: boolean; notifications: boolean;
}
export interface SyncQueued { queued: { path: string; job_id: string }[]; already_queued: { path: string; job_id: string }[]; rejected: { path: string; error: string }[] }
export interface Download { id: string; status: string; received_bytes: number; total_bytes: number | null; progress: number | null; error: string | null; phase?: 'runtime' | 'weights' | 'verifying' | null; step?: string | null }
export interface Model { id: string; name: string; description: string; model_id: string; filename: string | null; size_bytes: number | null; sha256: string | null; multilingual: boolean; translation_capable: boolean; quality: string | null; speed: string | null; installed: boolean; partial?: boolean; verified: boolean; registered: boolean; engine_reachable?: boolean; read_only: boolean; download: Download | null; can_register: boolean; warning: string; runtime: string | null; architecture: string | null; format: string | null; source: string; source_host: string | null; source_filename: string | null; language_detection_capable: boolean; requires_language: boolean; checksum_status: string; runtime_ready: boolean; runtime_error: string | null;
  kind?: 'stt' | 'tts'; license?: License; facts?: { gpu_memory: string; speed: string; load: string; limits: string };
  install_bytes?: number; temporary_bytes?: number; weights_bytes?: number; free_mib?: number; ttl_seconds?: number; keep_loaded?: boolean; can_keep_loaded?: boolean }
export interface ImportRequest { name: string; source: 'upload' | 'url'; url?: string; expected_sha256?: string; expected_size_bytes?: number; source_filename?: string }
export interface EngineProbe { reachable: boolean; models: string[]; error: string | null }
export interface Overview { version: string; engine: EngineProbe & { url: string }; queue: { waiting: number; running: number }; counts: { completed: number; failed: number }; storage: { free_bytes: number }; warnings: string[] }
export class HttpError extends Error { constructor(message: string, public status: number) { super(message); } }
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try { response = await fetch(path, init); } catch { throw new Error('Cannot reach SpeechDock. Check your connection and try again.'); }
  if (!response.ok) {
    let message = response.statusText || 'Request failed';
    try { const body: unknown = await response.json(); if (body && typeof body === 'object' && 'detail' in body) { const detail = body.detail; message = typeof detail === 'string' ? detail : JSON.stringify(detail); } } catch { /* HTTP status is still useful */ }
    throw new HttpError(message, response.status);
  }
  return response.json() as Promise<T>;
}
const json = (method: string, data: unknown): RequestInit => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
const modelPath = (id: string) => '/api/models/' + encodeURIComponent(id);
const jobPath = (id: string) => '/api/jobs/' + encodeURIComponent(id);
export const api = {
  overview: () => request<Overview>('/api/overview'),
  settings: () => request<Settings>('/api/settings'),
  saveSettings: (patch: Partial<Settings>) => request<Settings>('/api/settings', json('PATCH', patch)),
  testEngine: () => request<EngineProbe>('/api/engine/test', {method:'POST'}),
  models: () => request<{items: Model[]; downloads: Download[]; runtimes: Record<string, {available: boolean; version: string | null; error: string | null}>}>('/api/models'),
  createImport: (data: ImportRequest) => request<{model: Model; download: Download}>('/api/models/imports', json('POST', data)),
  removeImport: (id: string) => request<unknown>(modelPath(id) + '/import?confirm=true', {method:'DELETE'}),
  uploadModel: (id: string, file: File, signal: AbortSignal, onProgress: (progress: number | null) => void) => new Promise<void>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const abort = () => xhr.abort();
    if (signal.aborted) { reject(new DOMException('Upload cancelled', 'AbortError')); return; }
    signal.addEventListener('abort', abort, { once: true });
    const finish = () => signal.removeEventListener('abort', abort);
    xhr.open('PUT', modelPath(id) + '/upload');
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.upload.onprogress = event => onProgress(event.lengthComputable ? event.loaded / event.total : null);
    xhr.onload = () => { finish(); if (xhr.status >= 200 && xhr.status < 300) resolve(); else { let detail = xhr.statusText || 'Upload failed'; try { const body = JSON.parse(xhr.responseText); if (body.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail); } catch { /* Keep HTTP status text. */ } reject(new Error(detail)); } };
    xhr.onerror = () => { finish(); reject(new Error('Cannot reach SpeechDock. Check your connection and try again.')); };
    xhr.onabort = () => { finish(); reject(new DOMException('Upload cancelled', 'AbortError')); };
    xhr.send(file);
  }),
  downloadModel: (id: string, acceptLicense?: boolean) => request<Download>(modelPath(id) + '/download', acceptLicense === undefined ? {method:'POST'} : json('POST', {accept_license: acceptLicense})),
  modelLicense: (id: string) => request<License>(modelPath(id) + '/license'),
  cancelDownload: (id: string) => request<Download>(modelPath(id) + '/cancel-download', {method:'POST'}),
  registerModel: (id: string) => request<unknown>(modelPath(id) + '/register', json('POST', {confirm_reload:true})),
  unregisterModel: (id: string) => request<unknown>(modelPath(id) + '/registration?confirm_reload=true', {method:'DELETE'}),
  discardPartial: (id: string) => request<unknown>(modelPath(id) + '/partial?confirm=true', {method:'DELETE'}),
  deleteModel: (id: string) => request<unknown>(modelPath(id) + '/files?confirm=true', {method:'DELETE'}),
  jobs: (limit=50, offset=0, status?: string) => { const q = new URLSearchParams({limit:String(limit), offset:String(offset)}); if(status) q.set('status', status); return request<{items: Job[]; total: number}>('/api/jobs?' + q); },
  job: (id: string) => request<Job>(jobPath(id)),
  cancelJob: (id: string) => request<Job>(jobPath(id) + '/cancel', {method:'POST'}),
  deleteJob: (id: string) => request<{deleted: boolean}>(jobPath(id) + '?confirm=true', {method:'DELETE'}),
  resultUrl: (id: string, format: 'srt' | 'vtt' | 'txt') => jobPath(id) + '/result?format=' + format,
  syncStatus: () => request<SyncOverview>('/api/subtitles/sync/status'),
  syncList: (status: string, search: string, limit = 25, offset = 0, wording = '') => { const q = new URLSearchParams({ limit: String(limit), offset: String(offset) }); if (status) q.set('status', status); if (search) q.set('search', search); if (wording) q.set('wording', wording); return request<{ items: SyncItem[]; total: number }>('/api/subtitles/sync/list?' + q); },
  syncCheck: (path: string, subtitle: string) => request<SyncQueued>('/api/subtitles/sync/check', json('POST', { path, subtitle })),
  syncFix: (path: string, subtitle: string) => request<SyncQueued>('/api/subtitles/sync/fix', json('POST', { path, subtitle })),
  syncWording: (path: string, subtitle: string) => request<SyncQueued>('/api/subtitles/sync/wording', json('POST', { path, subtitle })),
  syncUndo: (subtitle: string) => request<{ undone: number }>('/api/subtitles/sync/undo', json('POST', { subtitle })),
  syncMostWatched: () => request<{ titles: { title: string; plays: number; queued: number }[]; queued: number }>('/api/subtitles/sync/most-watched', json('POST', {})),
  syncScan: () => request<{ videos: number; subtitles: number; pending: number; removed: number }>('/api/subtitles/sync/scan', { method: 'POST' }),
  voices: () => request<Voice[]>('/api/voices'),
  designVoice: (data: { name: string; description: string }) => request<Job>('/api/voices', json('POST', data)),
  importVoice: (form: FormData) => request<Voice>('/api/voices', {method:'POST', body: form}),
  deleteVoice: (id: string) => request<{deleted: boolean}>('/api/voices/' + encodeURIComponent(id), {method:'DELETE'}),
  auditionVoice: (id: string, text: string) => request<Job>('/api/voices/' + encodeURIComponent(id) + '/audition', json('POST', {text})),
  speak: (voice: string, text: string) => request<Job>('/api/speech', json('POST', {voice, format: 'm4a', source: 'SpeechDock web', segments: [{id: 'say', text}]})),
  audioUrl: (id: string, segment: string) => jobPath(id) + '/audio/' + encodeURIComponent(segment),
  voiceSampleUrl: (id: string) => '/api/voices/' + encodeURIComponent(id) + '/anchor',
  submitJob: (file: File, task: Task, language: string, model?: string) => { const form = new FormData(); form.set('file', file); form.set('task', task); form.set('language', language); if(model) form.set('model', model); return request<Job>('/api/jobs', {method:'POST',body:form}); }
};
