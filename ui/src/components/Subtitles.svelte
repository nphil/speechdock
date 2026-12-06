<script lang="ts">
  import { onMount } from 'svelte';
  import { api, type SyncItem, type SyncOverview, type SyncStatus, type SyncWording, type WordingState } from '../api';

  const labels: Record<SyncStatus, string> = {
    in_sync: 'In sync', fixed: 'Fixed', replaced: 'Replaced from Bazarr', generated: 'Generated', out_of_sync: 'Out of sync',
    attention: 'Needs attention', review: 'Needs review', pending: 'Not checked yet', undone: 'Undone'
  };
  const order: SyncStatus[] = ['attention', 'out_of_sync', 'review', 'in_sync', 'fixed', 'replaced', 'generated', 'pending', 'undone'];
  const undoable: SyncStatus[] = ['fixed', 'replaced', 'generated'];
  const pageSize = 25;

  let overview: SyncOverview | null = null;
  let items: SyncItem[] = [];
  let total = 0;
  let filter: SyncStatus | '' = '';
  let edited = false;
  let search = '';
  let offset = 0;
  let loading = true;
  let error = '';
  let notice = '';
  let busy = '';
  let disposed = false;
  let chosen = false;
  let requests = 0;

  const message = (reason: unknown) => reason instanceof Error ? reason.message : 'Something went wrong. Please try again.';
  const name = (path: string) => (path.split('/').pop() ?? path).replace(/\.en(\.cc)?\.srt$/, '').replace(/\.[^.]+$/, '');
  const folder = (path: string) => path.split('/').slice(-4, -1).join(' / ');
  const clock = (seconds: number) => { const s = Math.round(seconds); const h = Math.floor(s / 3600); const m = Math.floor((s % 3600) / 60); return (h ? `${h}:${String(m).padStart(2, '0')}` : String(m)) + ':' + String(s % 60).padStart(2, '0'); };
  const percent = (share: number) => `${Math.round(share * 100)}%`;
  const wordingLabels: Record<WordingState, string> = { ok: 'Matches the speech', edited: 'Edited wording', matched: 'Matched to the speech', unchanged: 'Wording kept', partial: 'Partly matched' };
  const wordingOf = (item: SyncItem): { state: WordingState; info: SyncWording } | null => item.wording_state && item.wording ? { state: item.wording_state, info: item.wording } : null;
  const mergeable = (item: SyncItem) => (item.status === 'in_sync' || item.status === 'fixed') && !!item.wording_state && item.wording_state !== 'ok' && item.wording_state !== 'matched';
  const spotResult = (status: string) => status === 'ok' ? 'matches' : status === 'nospeech' ? 'no speech here' : status === 'nomatch' ? 'does not match' : 'unclear';
  $: counts = overview?.counts;
  $: shown = order.filter(status => status !== 'undone' || (counts?.undone ?? 0) > 0);
  $: working = (overview?.queue.queued ?? 0) + (overview?.queue.running ?? 0);

  async function load(quiet = false) {
    const mine = ++requests;
    if (!quiet) loading = true;
    try {
      const status = await api.syncStatus();
      if (!chosen) { chosen = true; filter = status.counts.attention > 0 ? 'attention' : ''; }
      const list = await api.syncList(filter, search.trim(), pageSize, offset, edited ? 'edited' : '');
      if (disposed || mine !== requests) return;
      overview = status; items = list.items; total = list.total; error = '';
    } catch (reason) {
      if (!disposed && mine === requests) error = message(reason);
    } finally { if (!disposed && mine === requests) loading = false; }
  }
  function choose(status: SyncStatus | '') { filter = status; edited = false; offset = 0; void load(); }
  function chooseEdited() { filter = ''; edited = true; offset = 0; void load(); }
  function find() { offset = 0; void load(); }
  function page(next: number) { offset = Math.max(0, next); void load(); }

  async function act(key: string, work: () => Promise<string>) {
    busy = key; notice = ''; error = '';
    try { notice = await work(); } catch (reason) { error = message(reason); } finally { busy = ''; void load(true); }
  }
  const queued = (result: { queued: unknown[]; already_queued: unknown[] }) => result.queued.length ? 'Queued. The result appears here when it has been checked.' : 'Already waiting in the queue.';
  const check = (item: SyncItem) => act('check' + item.subtitle, async () => queued(await api.syncCheck(item.video, item.subtitle)));
  const fix = (item: SyncItem) => act('fix' + item.subtitle, async () => queued(await api.syncFix(item.video, item.subtitle)));
  const wording = (item: SyncItem) => act('wording' + item.subtitle, async () => queued(await api.syncWording(item.video, item.subtitle)));
  function undo(item: SyncItem) {
    if (!confirm(`Put back the subtitle as it was before SpeechDock changed it?\n\n${name(item.video)}`)) return;
    void act('undo' + item.subtitle, async () => { await api.syncUndo(item.subtitle); return 'Put back as it was.'; });
  }
  const mostWatched = () => act('watched', async () => {
    const result = await api.syncMostWatched();
    const top = result.titles.filter(title => title.queued).map(title => title.title).slice(0, 3).join(', ');
    return result.queued ? `Queued ${result.queued} video${result.queued === 1 ? '' : 's'} from ${top}.` : 'Nothing left to check in the most-watched titles.';
  });
  const scan = () => act('scan', async () => { const result = await api.syncScan(); return `Found ${result.subtitles} subtitles; ${result.pending} still to check.`; });

  onMount(() => {
    void load();
    const timer = window.setInterval(() => void load(true), 15000);
    return () => { disposed = true; window.clearInterval(timer); };
  });
</script>

<section class="subtitles" aria-labelledby="subtitles-heading">
  <header>
    <h1 id="subtitles-heading">Subtitles</h1>
    <p>Whether each English subtitle matches what is said in the video.
      {#if overview}{overview.mode === 'off' ? 'Checking is off.' : overview.mode === 'fix' ? 'Out-of-sync subtitles are fixed automatically.' : 'Problems are reported; nothing is changed.'}
        {#if overview.mode !== 'off'}The library is checked between {overview.window[0]} and {overview.window[1]}{overview.in_window ? ' (now)' : ''}, most-watched titles first.{/if}{/if}</p>
  </header>

  {#if error}<p class="error" role="alert">{error} <button type="button" class="quiet" onclick={() => load()}>Try again</button></p>{/if}
  {#if notice}<p class="notice" role="status">{notice}</p>{/if}

  {#if loading && !overview}<p class="muted" role="status">Loading…</p>
  {:else if overview}
    <div class="counts" role="group" aria-label="Filter by result">
      <button type="button" class:selected={filter === '' && !edited} aria-pressed={filter === '' && !edited} onclick={() => choose('')}><strong>{overview.total}</strong><span>All subtitles</span></button>
      {#if overview.wording.mode !== 'off'}
        <button type="button" class:selected={edited} aria-pressed={edited} onclick={chooseEdited}><strong>{overview.wording.counts.edited + overview.wording.counts.partial}</strong><span>Edited wording</span></button>
      {/if}
      {#each shown as status (status)}
        <button type="button" class:selected={filter === status && !edited} class:alert={status === 'attention' && (counts?.[status] ?? 0) > 0} aria-pressed={filter === status && !edited} onclick={() => choose(status)}><strong>{counts?.[status] ?? 0}</strong><span>{labels[status]}</span></button>
      {/each}
    </div>
    <div class="toolbar">
      <button type="button" class="primary" onclick={mostWatched} disabled={!!busy || overview.mode === 'off' || !overview.plex}>{busy === 'watched' ? 'Queuing…' : 'Check most-watched now'}</button>
      <button type="button" class="secondary" onclick={scan} disabled={!!busy || overview.mode === 'off'}>{busy === 'scan' ? 'Looking…' : 'Look for new subtitles'}</button>
      <span class="muted">{working ? `${working} check${working === 1 ? '' : 's'} waiting or running. ` : ''}{overview.plex ? '' : 'Connect Plex to rank by what you watch. '}{overview.mode === 'fix' ? `Bazarr downloads today: ${overview.bazarr_downloads_today} of ${overview.bazarr_daily_cap}.` : ''}</span>
    </div>
    <form class="search" role="search" onsubmit={(event) => { event.preventDefault(); find(); }}>
      <label>Search by name<input type="search" bind:value={search} placeholder="Show or film" /></label>
      <button type="submit" class="secondary">Search</button>
    </form>

    <div class="list" aria-live="polite">
      {#if items.length === 0}
        <p class="empty">{filter || search ? 'Nothing matches.' : overview.mode === 'off' ? 'Subtitle checking is off. Turn it on in Settings.' : 'No subtitles have been found yet. They appear after the next look at the library.'}</p>
      {/if}
      {#each items as item (item.subtitle)}
        <article class="row">
          <div class="row-head">
            <div class="row-main"><strong>{name(item.video)}</strong><span class="where">{folder(item.video)}{item.kind === 'cc' ? ' · dub captions' : ''}</span></div>
            <span class="status s-{item.status}">{labels[item.status]}</span>
          </div>
          {#if item.detail}<p class="detail">{item.detail}</p>{/if}
          {#if wordingOf(item)}
            {@const w = wordingOf(item)!}
            <p class="wording"><strong>{wordingLabels[w.state]}.</strong> {percent(w.info.heard)} of the spoken words are in the subtitle{w.info.extra >= 0.02 ? `; ${percent(w.info.extra)} of its words were not heard` : ''}.
              {#if w.info.detail && (w.state === 'matched' || w.state === 'partial' || w.state === 'unchanged' || w.state === 'edited')}{w.info.detail}{/if}</p>
          {/if}
          {#if item.actions.length}<ul class="actions-list">{#each item.actions as action}<li>{action}</li>{/each}</ul>{/if}
          {#if item.verdict?.spots?.length}
            <details>
              <summary>What was measured ({item.verdict.spots.length} spots)</summary>
              <div class="table"><table>
                <thead><tr><th scope="col">At</th><th scope="col">Result</th><th scope="col">Subtitle is</th><th scope="col">Note</th></tr></thead>
                <tbody>{#each item.verdict.spots as spot}<tr><th scope="row">{clock(spot.t)}</th><td>{spotResult(spot.status)}</td><td>{spot.offset == null ? '—' : `${spot.offset > 0 ? 'late' : 'early'} by ${Math.abs(spot.offset).toFixed(1)} s`}</td><td>{spot.note}</td></tr>{/each}</tbody>
              </table></div>
            </details>
          {/if}
          <div class="row-actions">
            <button type="button" class="secondary" onclick={() => check(item)} disabled={!!busy}>Check</button>
            {#if item.status !== 'in_sync' && item.status !== 'pending' && item.status !== 'review'}<button type="button" class="secondary" onclick={() => fix(item)} disabled={!!busy}>Fix</button>{/if}
            {#if mergeable(item)}<button type="button" class="secondary" onclick={() => wording(item)} disabled={!!busy}>Match wording to speech</button>{/if}
            {#if undoable.includes(item.status) || item.wording_state === 'matched' || item.wording_state === 'partial'}<button type="button" class="secondary danger" onclick={() => undo(item)} disabled={!!busy}>Undo</button>{/if}
            {#if item.job_id}<span class="muted">Changed by job {item.job_id.slice(0, 8)}</span>{/if}
          </div>
        </article>
      {/each}
    </div>
    {#if total > pageSize}
      <nav class="pager" aria-label="Pages">
        <button type="button" class="secondary" onclick={() => page(offset - pageSize)} disabled={offset === 0}>Previous</button>
        <span class="muted">{offset + 1}–{Math.min(offset + pageSize, total)} of {total}</span>
        <button type="button" class="secondary" onclick={() => page(offset + pageSize)} disabled={offset + pageSize >= total}>Next</button>
      </nav>
    {/if}
  {/if}
</section>

<style>
  .subtitles { display: grid; gap: 1.25rem; min-width: 0; } h1, p { margin: 0; } h1 { font-size: clamp(1.6rem, 3vw, 2.2rem); letter-spacing: -.03em; }
  header p, .muted { color: var(--lu-ink-2); line-height: 1.5; font-size: .9rem; } header p { margin-top: .4rem; }
  .counts { display: grid; grid-template-columns: repeat(auto-fill, minmax(9.5rem, 1fr)); gap: .6rem; }
  .counts button { display: grid; gap: .15rem; text-align: left; padding: .75rem .9rem; background: var(--lu-sheet); color: var(--lu-ink); border: 1px solid var(--lu-edge); border-radius: var(--lu-radius-control); min-width: 0; }
  .counts strong { font-size: 1.35rem; letter-spacing: -.02em; } .counts span { color: var(--lu-ink-2); font-size: .82rem; overflow-wrap: anywhere; }
  .counts button.selected { box-shadow: inset 0 0 0 2px var(--lu-accent); } .counts button.alert strong { color: var(--lu-danger); }
  .toolbar, .search, .pager, .row-actions { display: flex; flex-wrap: wrap; align-items: center; gap: .7rem; }
  .search label { display: grid; gap: .3rem; font-size: .85rem; font-weight: 700; flex: 1 1 14rem; max-width: 24rem; }
  input { width: 100%; box-sizing: border-box; min-height: var(--lu-target); border: 1px solid var(--lu-edge); border-radius: var(--lu-radius-control); background: var(--lu-glass); color: var(--lu-ink); padding: .55rem .8rem; }
  button { min-height: var(--lu-target); border: 1px solid var(--lu-edge); border-radius: var(--lu-radius-control); padding: .55rem .9rem; font: inherit; font-weight: 700; cursor: pointer; } button:disabled { opacity: .55; cursor: not-allowed; }
  input:focus-visible, button:focus-visible, summary:focus-visible { outline: 2px solid var(--lu-accent); outline-offset: 3px; }
  .primary { background: var(--lu-accent); color: var(--lu-accent-ink); } .secondary { background: var(--lu-glass); color: var(--lu-ink); } .danger { color: var(--lu-danger); } .quiet { background: transparent; color: var(--lu-ink); }
  .list { background: var(--lu-sheet); border: 1px solid var(--lu-edge); border-radius: var(--lu-radius-card); overflow: hidden; }
  .row { display: grid; gap: .6rem; padding: 1rem 1.1rem; } .row + .row { border-top: 1px solid var(--lu-edge); }
  .row-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; } .row-main { display: grid; gap: .15rem; min-width: 0; } .row-main strong { overflow-wrap: anywhere; }
  .where { color: var(--lu-ink-2); font-size: .8rem; overflow-wrap: anywhere; }
  .status { flex: none; font-size: .8rem; font-weight: 700; padding: .2rem .6rem; border-radius: 999px; border: 1px solid var(--lu-edge); color: var(--lu-ink); }
  .s-in_sync, .s-fixed, .s-replaced, .s-generated { color: var(--lu-positive); } .s-attention, .s-out_of_sync { color: var(--lu-danger); }
  .wording { overflow-wrap: anywhere; line-height: 1.5; font-size: .88rem; color: var(--lu-ink-2); } .wording strong { color: var(--lu-ink); }
  .detail { overflow-wrap: anywhere; line-height: 1.5; font-size: .92rem; } .actions-list { margin: 0; padding-left: 1.1rem; color: var(--lu-ink-2); font-size: .85rem; overflow-wrap: anywhere; }
  summary { cursor: pointer; font-size: .85rem; font-weight: 700; } .table { overflow-x: auto; margin-top: .6rem; }
  table { border-collapse: collapse; width: 100%; font-size: .82rem; } th, td { text-align: left; padding: .35rem .6rem .35rem 0; border-bottom: 1px solid var(--lu-edge); vertical-align: top; } thead th { color: var(--lu-ink-2); font-weight: 600; }
  .empty, .error, .notice { padding: 1rem; } .error { color: var(--lu-danger); overflow-wrap: anywhere; padding: 0; } .notice { color: var(--lu-positive); padding: 0; }
  .pager { justify-content: space-between; }
  @media (max-width: 520px) { .row-head { flex-direction: column; } .row-actions button { flex: 1 1 auto; } }
  @media (max-width: 400px) { .row { padding: 12px; } .counts { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
