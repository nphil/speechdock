<script lang="ts">
  import { onMount } from 'svelte';
  import { api, type Clip, type Job, type Model, type Settings, type Voice } from '../api';

  import ClipResult from './ClipResult.svelte';

  export let onNavigate: ((page: 'models') => void) | undefined = undefined;

  const SAMPLE = 'This is how I sound when I read to you.';
  const done = (job: Job) => ['completed', 'failed', 'cancelled'].includes(job.status);

  let voices: Voice[] = [];
  let models: Model[] = [];
  let settings: Settings | null = null;
  let loading = true;
  let error = '';
  let notice = '';
  let disposed = false;

  let sayVoice = '';
  let sayText = '';
  let clips: Record<string, Clip> = {};
  let auditionOpen = '';
  let auditionText = SAMPLE;
  let sampleOpen = '';
  let confirmDelete = '';
  let busy = '';

  let mode: 'describe' | 'import' = 'describe';
  let voiceName = '';
  let voiceDescription = '';
  let designClip: Clip | null = null;
  let designName = '';
  let designing = false;
  let importName = '';
  let importText = '';
  let importDescription = '';
  let importRights = false;
  let importFile: File | null = null;
  let importInput: HTMLInputElement | undefined;
  let importing = false;

  $: speechModel = models.find(model => model.kind === 'tts' && model.registered);
  $: ttsModels = models.filter(model => model.kind === 'tts');
  // A word-check model SpeechDock registered without "keep loaded" sits in a group that unloads the speech model every time it runs.
  $: checkerEvicts = !!speechModel && models.some(model => model.model_id === settings?.transcription_model && model.registered && model.keep_loaded === false);
  $: engineUnreachable = ttsModels.length > 0 && ttsModels.every(model => model.engine_reachable === false);
  $: readyVoices = voices.filter(voice => voice.ready);
  $: if (!sayVoice || !readyVoices.some(voice => voice.id === sayVoice)) sayVoice = readyVoices.find(voice => voice.id === settings?.speech_default_voice)?.id ?? readyVoices[0]?.id ?? '';
  $: sayWaiting = clips.say?.phase === 'waiting' || clips.say?.phase === 'working';

  const message = (reason: unknown) => reason instanceof Error ? reason.message : 'Something went wrong. Please try again.';
  const sleep = (ms: number) => new Promise(resolve => window.setTimeout(resolve, ms));

  function clipOf(job: Job): Clip {
    const first = job.result_json?.segments?.[0];
    const phase = job.status === 'queued' ? 'waiting' : job.status === 'completed' ? 'done' : job.status === 'failed' ? 'failed' : job.status === 'cancelled' ? 'cancelled' : 'working';
    return {
      phase, jobId: job.id, detail: job.status_detail ?? '', error: job.error ?? '', progress: job.progress,
      url: first ? api.audioUrl(job.id, first.id) : '', flagged: !!first?.flagged, heard: first?.flagged ? first.transcript ?? '' : '', seconds: first?.duration_s ?? job.speech?.audio_seconds ?? null
    };
  }

  async function follow(jobId: string, update: (clip: Clip, job: Job) => void) {
    let lost = 0;
    while (!disposed) {
      try {
        const job = await api.job(jobId);
        lost = 0;
        update(clipOf(job), job);
        if (done(job)) return;
      } catch (reason) {
        lost += 1;
        if (lost >= 5) { update({ phase: 'failed', jobId, detail: '', error: `Lost contact with SpeechDock: ${message(reason)} The job may still be running; see Activity.`, progress: null, url: '', flagged: false, heard: '', seconds: null }, null as unknown as Job); return; }
      }
      await sleep(1500);
    }
  }

  async function run(key: string, start: () => Promise<Job>) {
    error = ''; clips = { ...clips, [key]: { phase: 'waiting', jobId: '', detail: '', error: '', progress: null, url: '', flagged: false, heard: '', seconds: null } };
    try {
      const job = await start();
      clips = { ...clips, [key]: clipOf(job) };
      await follow(job.id, clip => { if (!disposed) clips = { ...clips, [key]: clip }; });
    } catch (reason) {
      const { [key]: _gone, ...rest } = clips; clips = rest; error = message(reason);
    }
  }

  const say = (event: SubmitEvent) => { event.preventDefault(); if (sayWaiting || !sayVoice || !sayText.trim()) return; void run('say', () => api.speak(sayVoice, sayText.trim())); };
  const audition = (voice: Voice) => { const text = auditionText.trim(); if (text) void run(voice.id, () => api.auditionVoice(voice.id, text)); };

  async function stop(key: string) {
    const id = clips[key]?.jobId;
    if (!id) return;
    try { await api.cancelJob(id); } catch (reason) { error = message(reason); }
  }

  async function load() {
    const [voiceResult, modelResult, settingsResult] = await Promise.allSettled([api.voices(), api.models(), api.settings()]);
    if (disposed) return;
    if (voiceResult.status === 'fulfilled') voices = voiceResult.value; else error = message(voiceResult.reason);
    if (modelResult.status === 'fulfilled') models = modelResult.value.items;
    if (settingsResult.status === 'fulfilled') settings = settingsResult.value;
    loading = false;
  }
  async function reloadVoices() { try { voices = await api.voices(); } catch (reason) { error = message(reason); } }

  async function design(event: SubmitEvent) {
    event.preventDefault();
    if (designing) return;
    designing = true; error = ''; notice = ''; designName = voiceName.trim();
    designClip = { phase: 'waiting', jobId: '', detail: '', error: '', progress: null, url: '', flagged: false, heard: '', seconds: null };
    try {
      const job = await api.designVoice({ name: designName, description: voiceDescription.trim() });
      designClip = clipOf(job);
      await follow(job.id, clip => { if (!disposed) designClip = clip; });
      if (designClip?.phase === 'done') { notice = `The voice “${designName}” is ready. Try it with “Hear it say something” below.`; voiceName = ''; voiceDescription = ''; designClip = null; await reloadVoices(); }
    } catch (reason) { designClip = null; error = message(reason); }
    finally { designing = false; }
  }

  async function importVoice(event: SubmitEvent) {
    event.preventDefault();
    if (importing || !importFile) return;
    importing = true; error = ''; notice = '';
    const form = new FormData();
    form.set('name', importName.trim()); form.set('anchor_text', importText.trim()); form.set('rights', 'true'); form.set('anchor', importFile);
    if (importDescription.trim()) form.set('description', importDescription.trim());
    try {
      const voice = await api.importVoice(form);
      notice = `The voice “${voice.name}” was added.`;
      importName = ''; importText = ''; importDescription = ''; importRights = false; importFile = null;
      if (importInput) importInput.value = '';
      await reloadVoices();
    } catch (reason) { error = message(reason); }
    finally { importing = false; }
  }

  async function remove(voice: Voice) {
    busy = voice.id; error = ''; notice = '';
    try { await api.deleteVoice(voice.id); notice = `The voice “${voice.name}” was deleted. Audio already made with it is kept.`; confirmDelete = ''; await reloadVoices(); if (settings?.speech_default_voice === voice.id) settings = await api.settings(); }
    catch (reason) { error = message(reason); }
    finally { busy = ''; }
  }

  async function makeDefault(voice: Voice) {
    busy = voice.id; error = ''; notice = '';
    try { settings = await api.saveSettings({ speech_default_voice: voice.id }); notice = `“${voice.name}” is now the default voice for jobs that do not name one.`; }
    catch (reason) { error = message(reason); }
    finally { busy = ''; }
  }

  onMount(() => { void load(); return () => { disposed = true; }; });
</script>

<section class="speech" aria-labelledby="speech-heading">
  <header><h1 id="speech-heading">Speech</h1><p>Turn written text into spoken audio, using a voice you describe in words.</p></header>
  {#if error}<p class="error" role="alert">{error}</p>{/if}
  {#if notice}<p class="notice" role="status">{notice}</p>{/if}
  {#if loading}<p class="muted" role="status">Loading…</p>{/if}
  {#if !loading && !speechModel && engineUnreachable}
    <p class="callout" role="status">SpeechDock cannot reach the speech engine (llama-swap) right now, so it cannot tell whether a speech model is registered. Nothing is wrong with your models; try again in a moment.</p>
  {:else if !loading && !speechModel}
    <p class="callout" role="status">No speech model is registered yet, so nothing can be spoken. Install and register one first{#if onNavigate} in <button type="button" class="link" onclick={() => onNavigate?.('models')}>Models</button>{/if}. Voices you already have are kept.</p>
  {/if}
  {#if !loading && checkerEvicts}
    <p class="callout" role="status">The word-check model ({settings?.transcription_model}) is not kept loaded, so every word check unloads the speech model and the next clip waits about a minute for it to load again. Narration still works but is much slower. Register the word-check model with “keep loaded” (the <code>keep_loaded</code> option of the register call), or put it in a persistent group in llama-swap's own file. SpeechDock only changes groups it wrote itself.</p>
  {/if}

  <section class="group" aria-labelledby="say-heading">
    <div class="group-intro"><h2 id="say-heading">Hear it say something</h2><p>A short test, up to 400 characters, in English. Longer texts are narration: other programs send those as a batch of clips, and they show up in Activity.</p></div>
    <form class="fields" onsubmit={say}>
      <label>Voice
        <select bind:value={sayVoice} disabled={!readyVoices.length || sayWaiting}>
          {#if !readyVoices.length}<option value="">No voice is ready</option>{/if}
          {#each readyVoices as voice (voice.id)}<option value={voice.id}>{voice.name}</option>{/each}
        </select>
      </label>
      <label>Text to say<textarea rows="4" maxlength="400" bind:value={sayText} disabled={sayWaiting} placeholder="Type or paste what the voice should say."></textarea><span>{sayText.length} of 400 characters</span></label>
      <div class="actions"><button class="primary" type="submit" disabled={sayWaiting || !speechModel || !sayVoice || !sayText.trim()}>{sayWaiting ? 'Working…' : 'Make speech'}</button>{#if !readyVoices.length && !loading}<span class="muted">Create a voice below first.</span>{/if}</div>
      {#if clips.say}<ClipResult clip={clips.say} name="your text" onCancel={() => stop('say')} />{/if}
    </form>
  </section>

  <section class="group" aria-labelledby="voices-heading">
    <div class="group-intro"><h2 id="voices-heading">Voices</h2><p>Every voice here was described in words or recorded with permission. SpeechDock never copies a real person's voice without their consent.</p></div>
    <div class="fields">
      {#if !voices.length && !loading}<p class="muted">There are no voices yet. Create one below.</p>{/if}
      <ul class="voices">
        {#each voices as voice (voice.id)}
          <li>
            <div class="voice-head"><div><h3>{voice.name}{#if settings?.speech_default_voice === voice.id} <span class="tag">Default</span>{/if}</h3><p>{voice.description || 'No description.'}</p></div>
              <span class="tag" class:muted-tag={!voice.ready}>{voice.ready ? 'Ready' : 'Its speech model is not registered'}</span></div>
            <div class="actions">
              <button class="secondary" type="button" aria-expanded={sampleOpen === voice.id} onclick={() => sampleOpen = sampleOpen === voice.id ? '' : voice.id}>Hear its sample</button>
              <button class="secondary" type="button" aria-expanded={auditionOpen === voice.id} onclick={() => auditionOpen = auditionOpen === voice.id ? '' : voice.id} disabled={!voice.ready}>Try a sentence</button>
              {#if settings?.speech_default_voice !== voice.id}<button class="secondary" type="button" onclick={() => makeDefault(voice)} disabled={busy === voice.id}>Use as default</button>{/if}
              <button class="danger" type="button" onclick={() => confirmDelete = voice.id} disabled={busy === voice.id}>Delete</button>
            </div>
            {#if sampleOpen === voice.id}<audio controls preload="none" src={api.voiceSampleUrl(voice.id)} aria-label={`Sample of ${voice.name}`}></audio>{/if}
            {#if auditionOpen === voice.id}
              <form class="audition" onsubmit={(event) => { event.preventDefault(); audition(voice); }}>
                <label>Sentence to hear<input maxlength="400" bind:value={auditionText} /></label>
                <button class="primary" type="submit" disabled={!auditionText.trim() || clips[voice.id]?.phase === 'waiting' || clips[voice.id]?.phase === 'working'}>Play it</button>
              </form>
              {#if clips[voice.id]}<ClipResult clip={clips[voice.id]} name={`the sentence in ${voice.name}`} onCancel={() => stop(voice.id)} />{/if}
            {/if}
            {#if confirmDelete === voice.id}
              <div class="confirm" role="group" aria-label={`Delete ${voice.name}`}>
                <p>Delete the voice “{voice.name}”? Audio already made with it is kept. A voice that is used by a queued or running job cannot be deleted.</p>
                <div class="actions"><button class="danger" type="button" onclick={() => remove(voice)} disabled={busy === voice.id}>Delete voice</button><button class="secondary" type="button" onclick={() => confirmDelete = ''}>Keep it</button></div>
              </div>
            {/if}
          </li>
        {/each}
      </ul>
    </div>
  </section>

  <section class="group" aria-labelledby="create-heading">
    <div class="group-intro"><h2 id="create-heading">Create a voice</h2><p>Describe how the voice should sound. Please do not describe or imitate a specific real person: the speech model's licence does not allow copying someone's voice without their consent.</p></div>
    <div class="fields">
      <fieldset class="mode"><legend>How do you want to make it?</legend>
        <label><input type="radio" name="voice-mode" value="describe" bind:group={mode} />Describe it in words</label>
        <label><input type="radio" name="voice-mode" value="import" bind:group={mode} />Add a recording I have permission to use</label>
      </fieldset>
      {#if mode === 'describe'}
        <form class="fields" onsubmit={design}>
          <label>Name<input required maxlength="60" bind:value={voiceName} disabled={designing} /></label>
          <label>What should it sound like?<textarea rows="4" required minlength="10" maxlength="600" bind:value={voiceDescription} disabled={designing} placeholder="A calm, warm woman in her forties, speaking slowly and clearly."></textarea><span>Mention age, tone, pace and accent. {voiceDescription.length} of 600 characters.</span></label>
          <p class="muted">This takes a few minutes. The speech model has to load, and SpeechDock listens to the result to check it said its sample sentence correctly. If it cannot get that right, no voice is saved and you see why.</p>
          <div class="actions"><button class="primary" type="submit" disabled={designing || !speechModel || voiceName.trim().length < 1 || voiceDescription.trim().length < 10}>{designing ? 'Making the voice…' : 'Make the voice'}</button></div>
          {#if designClip}<ClipResult clip={designClip} noun="voice" name={`the voice ${designName}`} onCancel={designClip.jobId ? () => { void api.cancelJob(designClip!.jobId).catch(reason => { error = message(reason); }); } : undefined} />{/if}
        </form>
      {:else}
        <form class="fields" onsubmit={importVoice}>
          <label>Name<input required maxlength="60" bind:value={importName} disabled={importing} /></label>
          <label>Recording<input bind:this={importInput} type="file" accept=".wav,.flac,audio/wav,audio/x-wav,audio/flac" required disabled={importing} onchange={(event) => { importFile = event.currentTarget.files?.[0] ?? null; }} /><span>A WAV or FLAC file with one clear speaker, between 1 and 30 seconds, in English, no music, up to 20 MB.</span></label>
          <label>What is said in the recording<textarea rows="3" required maxlength="500" bind:value={importText} disabled={importing}></textarea><span>Type the exact words. SpeechDock rejects a recording that is silent, clipped or distorted, or whose length does not fit those words. It does not listen to check the words themselves.</span></label>
          <label>Description <small>optional</small><input maxlength="600" bind:value={importDescription} disabled={importing} /></label>
          <label class="agree"><input type="checkbox" bind:checked={importRights} disabled={importing} /><span>This is my own voice, or I have the speaker's permission to use it. It is not a copy of someone else's voice made without their consent.</span></label>
          <div class="actions"><button class="primary" type="submit" disabled={importing || !importRights || !importFile || !importName.trim() || !importText.trim()}>{importing ? 'Checking the recording…' : 'Add the voice'}</button></div>
        </form>
      {/if}
    </div>
  </section>
</section>

<style>
  .speech, .fields, form { display: grid; gap: 1.25rem; min-width: 0; } h1, h2, h3, p { margin: 0; } h1 { font-size: clamp(1.6rem, 3vw, 2.2rem); letter-spacing: -.03em; } h2 { font-size: 1.05rem; } h3 { font-size: .98rem; }
  header p, .group-intro p, .voice-head p { color: var(--lu-ink-2); line-height: 1.5; margin-top: .4rem; }
  .group { display: grid; grid-template-columns: minmax(11rem, .8fr) minmax(0, 1.6fr); gap: 1.5rem; padding: 1.3rem; background: var(--lu-sheet); border: 1px solid var(--lu-edge); border-radius: var(--lu-radius-card); }
  .fields { gap: 1rem; } label { display: grid; gap: .4rem; font-size: .9rem; font-weight: 700; min-width: 0; } label span, label small { color: var(--lu-ink-2); font-size: .82rem; font-weight: 400; line-height: 1.45; }
  input:not([type=radio]):not([type=checkbox]), select, textarea { width: 100%; box-sizing: border-box; min-height: var(--lu-target); border: 1px solid var(--lu-edge); border-radius: var(--lu-radius-control); background: var(--lu-glass); color: var(--lu-ink); padding: .6rem .75rem; font: inherit; font-weight: 400; } textarea { resize: vertical; line-height: 1.5; }
  input:focus-visible, select:focus-visible, textarea:focus-visible, button:focus-visible { outline: 2px solid var(--lu-accent); outline-offset: 3px; }
  .mode { border: 0; padding: 0; margin: 0; display: grid; gap: .2rem; } .mode legend { font-size: .9rem; font-weight: 700; margin-bottom: .4rem; } .mode label { display: flex; align-items: center; gap: .55rem; min-height: var(--lu-target); font-weight: 400; } .mode input { min-height: 0; accent-color: var(--lu-accent); }
  .agree { display: flex; align-items: flex-start; gap: .65rem; font-weight: 400; } .agree input { flex: none; width: 1.25rem; height: 1.25rem; min-height: 0; margin: .15rem 0 0; accent-color: var(--lu-accent); } .agree span { color: var(--lu-ink); font-size: .9rem; }
  .voices { list-style: none; margin: 0; padding: 0; display: grid; } .voices li { display: grid; gap: .8rem; padding: 1rem 0; border-top: 1px solid var(--lu-edge); min-width: 0; } .voices li:first-child { border-top: 0; padding-top: 0; }
  .voice-head { display: flex; justify-content: space-between; gap: 1rem; align-items: start; } .voice-head > div { min-width: 0; overflow-wrap: anywhere; }
  .tag { display: inline-block; font-size: .78rem; font-weight: 700; color: var(--lu-positive); background: var(--lu-glass); border-radius: var(--lu-radius-control); padding: .25rem .55rem; } .tag.muted-tag { color: var(--lu-ink-2); }
  .audition { display: flex; flex-wrap: wrap; align-items: end; gap: .7rem; } .audition label { flex: 1 1 16rem; }
  .confirm { display: grid; gap: .7rem; padding: .9rem; border: 1px solid var(--lu-edge); border-radius: var(--lu-radius-control); background: var(--lu-glass); } .confirm p { font-size: .9rem; line-height: 1.5; }
  audio { width: min(100%, 26rem); }
  .actions { display: flex; flex-wrap: wrap; gap: .6rem; align-items: center; }
  button { min-height: var(--lu-target); border: 1px solid var(--lu-edge); border-radius: var(--lu-radius-control); padding: .55rem .9rem; font: inherit; font-weight: 700; cursor: pointer; } button:disabled { opacity: .55; cursor: not-allowed; }
  .primary { background: var(--lu-accent); color: var(--lu-accent-ink); } .secondary { background: var(--lu-glass); color: var(--lu-ink); } .danger { background: var(--lu-glass); color: var(--lu-danger); }
  .link { display: inline; min-height: 0; padding: 0; border: 0; background: none; color: var(--lu-ink); text-decoration: underline; }
  .callout, .notice { padding: 1rem; background: var(--lu-glass); border: 1px solid var(--lu-edge); border-radius: var(--lu-radius-card); line-height: 1.5; } .notice { color: var(--lu-positive); }
  .error { color: var(--lu-danger); overflow-wrap: anywhere; } .muted { color: var(--lu-ink-2); font-size: .88rem; line-height: 1.5; }
  @media (max-width: 650px) { .group { grid-template-columns: 1fr; gap: 1rem; } .voice-head { flex-wrap: wrap; } }
  @media (max-width: 400px) { .group { padding: 12px; } .actions button { max-width: 100%; overflow-wrap: anywhere; } }
</style>
