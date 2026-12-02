<script lang="ts">
  import { onMount } from 'svelte';
  import { api, TYPE_COLORS, TYPE_LABELS, fmt } from '$lib/api';

  let records: any[] = [];
  let fields: string[] = [];
  let fieldFilter = '';
  let typeFilter = '';
  let error = '';
  let loading = true;
  let feedbackId = 0;
  let feedbackText = '';

  const TYPES = ['spectral_anomaly', 'temporal_growth_anomaly', 'spatial_anomaly', 'persistent_anomaly', 'uncertain_observation'];

  onMount(load);
  async function load() {
    loading = true;
    try {
      const [mem, fl] = await Promise.all([
        api.memory({ limit: 200 }),
        api.fields()
      ]);
      records = mem.records;
      fields = fl.fields.map((f: any) => f.id);
    } catch (e: any) {
      error = e.message;
    } finally {
      loading = false;
    }
  }

  async function applyFilters() {
    loading = true;
    try {
      const res = await api.memory({
        field_id: fieldFilter || undefined,
        anomaly_type: typeFilter || undefined,
        limit: 200
      });
      records = res.records;
    } catch (e: any) {
      error = e.message;
    } finally {
      loading = false;
    }
  }

  async function sendFeedback(id: number) {
    if (!feedbackText.trim()) return;
    try {
      await api.feedback(id, feedbackText.trim());
      const r = records.find((x) => x.id === id);
      if (r) r.user_feedback = feedbackText.trim();
      feedbackText = ''; feedbackId = 0;
    } catch (e: any) {
      alert(e.message);
    }
  }
</script>

<div class="p-4 md:p-6 max-w-[1500px] mx-auto space-y-4">
  <div class="flex items-end justify-between flex-wrap gap-3">
    <div>
      <h1 class="text-xl font-semibold tracking-tight">Spatial Memory</h1>
      <p class="text-sm text-dim mt-1">
        Persistent SQLite GeoMemory — retrieve by field, spatial intersection or time range; compare with history.
      </p>
    </div>
    <div class="text-xs font-mono text-dim">{records.length} records</div>
  </div>

  <div class="panel p-3 flex gap-3 flex-wrap items-end">
    <div>
      <label class="label">Field</label>
      <select class="input font-mono text-xs" bind:value={fieldFilter} on:change={applyFilters}>
        <option value="">all fields</option>
        {#each fields as f}<option value={f}>{f}</option>{/each}
      </select>
    </div>
    <div>
      <label class="label">Anomaly type</label>
      <select class="input text-xs" bind:value={typeFilter} on:change={applyFilters}>
        <option value="">all types</option>
        {#each TYPES as t}<option value={t}>{TYPE_LABELS[t]}</option>{/each}
      </select>
    </div>
    <button class="btn-ghost" on:click={() => { fieldFilter = ''; typeFilter = ''; applyFilters(); }}>reset</button>
    <div class="ml-auto text-[11px] text-dim max-w-md leading-snug">
      Records are written by every investigation: field, geometry, date, type, score, confidence, evidence, notes, sources.
    </div>
  </div>

  {#if error}
    <div class="panel p-4 text-danger text-sm">{error}</div>
  {:else if loading}
    <div class="panel p-6 text-dim text-sm animate-pulse">Querying memory…</div>
  {:else}
    <div class="panel overflow-x-auto">
      <table class="w-full text-xs">
        <thead class="text-dim text-left bg-panel2">
          <tr>
            <th class="px-3 py-2.5">ID</th><th>Date</th><th>Field</th><th>Type</th>
            <th class="text-right">Score</th><th class="text-right">Conf</th><th class="text-right">Persist</th>
            <th>Investigation</th><th>Feedback</th><th></th>
          </tr>
        </thead>
        <tbody class="font-mono">
          {#each records as r}
            <tr class="border-t border-border/60 hover:bg-panel2/60">
              <td class="px-3 py-2 text-dim">{r.region_id || `#${r.id}`}</td>
              <td>{r.observation_date}</td>
              <td class="text-accent">{r.field_id || '—'}</td>
              <td style="color:{TYPE_COLORS[r.anomaly_type]}">{TYPE_LABELS[r.anomaly_type] || r.anomaly_type}</td>
              <td class="text-right">{fmt(r.score, 3)}</td>
              <td class="text-right">{fmt(r.confidence, 2)}</td>
              <td class="text-right text-dim">{fmt(r.persistence, 2)}</td>
              <td class="text-dim">{r.investigation_id || '—'}</td>
              <td>
                {#if r.user_feedback}
                  <span class="chip bg-accent/10 text-accent border border-accent/30">{r.user_feedback}</span>
                {:else if feedbackId === r.id}
                  <span class="flex gap-1">
                    <input class="input !px-2 !py-1 !text-[11px] w-28" placeholder="note…" bind:value={feedbackText} />
                    <button class="btn-primary !px-2 !py-1 !text-[11px]" on:click={() => sendFeedback(r.id)}>✓</button>
                    <button class="btn-ghost !px-2 !py-1 !text-[11px]" on:click={() => (feedbackId = 0)}>✕</button>
                  </span>
                {:else}
                  <button class="text-dim hover:text-accent text-[11px]" on:click={() => { feedbackId = r.id; feedbackText = ''; }}>+ feedback</button>
                {/if}
              </td>
              <td class="pr-3 text-dim max-w-[260px] truncate" title={r.evidence_summary}>{r.evidence_summary}</td>
            </tr>
          {:else}
            <tr><td colspan="10" class="px-3 py-6 text-center text-dim font-sans">No memory records yet — run an investigation from the Agent Console.</td></tr>
          {/each}
        </tbody>
      </table>
    </div>
  {/if}
</div>
