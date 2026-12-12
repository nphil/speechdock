<script lang="ts">
  import { type Clip } from '../api';

  export let clip: Clip;
  export let noun: 'speech' | 'voice' = 'speech';
  export let name = 'clip';
  export let onCancel: (() => void) | undefined = undefined;

  $: seconds = clip.seconds == null ? '' : `${clip.seconds.toFixed(1)} seconds`;
</script>

<div class="clip" aria-live="polite">
  {#if clip.phase === 'waiting'}
    <p>In line. It starts when the jobs already running have finished.{clip.detail ? ` ${clip.detail}.` : ''}</p>
  {:else if clip.phase === 'working'}
    <p>{clip.detail ? `${clip.detail}.` : noun === 'voice' ? 'Making the voice. The speech model loads first if it is not already running.' : 'Making the speech. The speech model loads first if it is not already running.'}</p>
    {#if clip.progress != null}<progress max="1" value={clip.progress} aria-label={`Progress of ${name}`}></progress>{:else}<progress aria-label={`Progress of ${name}`}></progress>{/if}
  {:else if clip.phase === 'done' && noun === 'speech'}
    <audio controls preload="metadata" src={clip.url} aria-label={`Play ${name}`}></audio>
    <p class="meta">{seconds}{seconds ? ' · ' : ''}<a href={clip.url} download>Download</a></p>
    {#if clip.flagged}<p class="warn">SpeechDock listened back and some words did not match what you typed{clip.heard ? `. It heard: “${clip.heard}”` : ''}. This is the closest of its tries.</p>{/if}
  {:else if clip.phase === 'done'}
    <p class="ok">Done.</p>
  {:else if clip.phase === 'failed'}
    <p class="error" role="alert">{clip.error || 'This did not work. Please try again.'}</p>
  {:else}
    <p>Stopped before it finished.</p>
  {/if}
  {#if (clip.phase === 'waiting' || clip.phase === 'working') && onCancel}<button type="button" class="secondary" onclick={onCancel}>Stop</button>{/if}
</div>

<style>
  .clip { display: grid; gap: .6rem; justify-items: start; min-width: 0; margin-top: .9rem; } p { margin: 0; line-height: 1.5; font-size: .9rem; overflow-wrap: anywhere; }
  audio { width: min(100%, 26rem); } progress { width: min(100%, 26rem); height: .6rem; accent-color: var(--lu-accent); }
  .meta { color: var(--lu-ink-2); } .ok { color: var(--lu-positive); } .error { color: var(--lu-danger); } .warn { color: var(--lu-ink-2); padding: .6rem .75rem; background: var(--lu-glass); border-radius: var(--lu-radius-control); }
  a { color: var(--lu-ink); font-weight: 700; } a:focus-visible, button:focus-visible { outline: 2px solid var(--lu-accent); outline-offset: 3px; }
  button { min-height: var(--lu-target); border: 1px solid var(--lu-edge); border-radius: var(--lu-radius-control); padding: .55rem .9rem; font: inherit; font-weight: 700; cursor: pointer; background: var(--lu-glass); color: var(--lu-ink); }
</style>
