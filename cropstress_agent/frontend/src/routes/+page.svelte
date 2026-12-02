<script lang="ts">
  import { onMount } from 'svelte';
  import { api, TYPE_COLORS, TYPE_LABELS, fmt } from '$lib/api';

  let overview: any = null;
  let health: any = null;
  let error = '';
  let loading = true;

  onMount(async () => {
    try {
      [overview, health] = await Promise.all([api.overview(), api.health()]);
    } catch (e: any) {
      error = e.message;
    } finally {
      loading = false;
    }
  });

  function spark(values: number[], w = 220, h = 44): string {
    if (!values.length) return '';
    const max = Math.max(...values, 1);
    const min = 0;
    const pts = values
      .map((v, i) => {
        const x = (i / Math.max(1, values.length - 1)) * w;
        const y = h - ((v - min) / Math.max(1e-6, max - min)) * (h - 6) - 3;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
    const area = `0,${h} ${pts} ${w},${h}`;
    return `<svg viewBox="0 0 ${w} ${h}" class="w-full h-11"><polyline points="${area}" fill="rgba(53,208,165,0.12)" stroke="none"/><polyline points="${pts}" fill="none" stroke="#35d0a5" stroke-width="1.6"/></svg>`;
  }
</script>

<div class="p-4 md:p-6 space-y-5 max-w-[1500px] mx-auto">
  <div class="flex items-end justify-between gap-4 flex-wrap">
    <div>
      <h1 class="text-xl font-semibold tracking-tight">Overview</h1>
      <p class="text-sm text-dim mt-1">
        Autonomous anomaly survey over the deterministic demo dataset.
      </p>
    </div>
    {#if overview}
      <div class="text-xs font-mono text-dim">
        coverage {overview.coverage?.start} → {overview.coverage?.end}
      </div>
    {/if}
  </div>

  {#if loading}
    <div class="panel p-8 text-dim text-sm animate-pulse">Loading metrics from demo data provider…</div>
  {:else if error}
    <div class="panel p-6 border-danger/50 text-danger text-sm">Backend unreachable: {error}</div>
  {:else if overview}
    <!-- KPI cards -->
    <div class="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3">
      <div class="panel p-4">
        <div class="text-[11px] uppercase tracking-wider text-dim">Scenes</div>
        <div class="text-3xl font-semibold mt-1 font-mono">{overview.scenes}</div>
        <div class="text-[11px] text-dim mt-1">{overview.scene_dates?.[0]} … {overview.scene_dates?.at(-1)}</div>
      </div>
      <div class="panel p-4">
        <div class="text-[11px] uppercase tracking-wider text-dim">Fields</div>
        <div class="text-3xl font-semibold mt-1 font-mono">{overview.fields}</div>
        <div class="text-[11px] text-dim mt-1">{fmt(overview.total_area_ha, 0)} ha mapped</div>
      </div>
      <div class="panel p-4">
        <div class="text-[11px] uppercase tracking-wider text-dim">Anomaly regions</div>
        <div class="text-3xl font-semibold mt-1 font-mono text-warn">{overview.anomaly_regions}</div>
        <div class="text-[11px] text-dim mt-1">{overview.tracks} temporal tracks</div>
      </div>
      <div class="panel p-4">
        <div class="text-[11px] uppercase tracking-wider text-dim">Persistent tracks</div>
        <div class="text-3xl font-semibold mt-1 font-mono text-danger">{overview.persistent_tracks}</div>
        <div class="text-[11px] text-dim mt-1">≥ 75% of acquisitions</div>
      </div>
      <div class="panel p-4">
        <div class="text-[11px] uppercase tracking-wider text-dim">Investigations</div>
        <div class="text-3xl font-semibold mt-1 font-mono">{overview.investigations}</div>
        <div class="text-[11px] text-dim mt-1">{overview.memory_records} memory records</div>
      </div>
      <div class="panel p-4">
        <div class="text-[11px] uppercase tracking-wider text-dim">Provider</div>
        <div class="text-2xl font-semibold mt-1 font-mono">{overview.provider?.name}</div>
        <div class="text-[11px] mt-1">
          <span class="chip bg-warn/10 text-warn border border-warn/30">synthetic</span>
        </div>
      </div>
    </div>

    <div class="grid lg:grid-cols-3 gap-4">
      <!-- anomaly type breakdown -->
      <div class="panel p-4">
        <h2 class="text-sm font-medium mb-3">Anomaly types</h2>
        <div class="space-y-2.5">
          {#each Object.entries(overview.anomaly_by_type || {}) as [type, n]}
            {@const total = overview.anomaly_regions || 1}
            <div>
              <div class="flex justify-between text-xs mb-1">
                <span class="flex items-center gap-2">
                  <span class="w-2.5 h-2.5 rounded-sm" style="background:{TYPE_COLORS[type] || '#888'}"></span>
                  {TYPE_LABELS[type] || type}
                </span>
                <span class="font-mono text-dim">{n}</span>
              </div>
              <div class="h-1.5 bg-bg rounded overflow-hidden">
                <div class="h-full rounded" style="width:{(100 * Number(n)) / total}%; background:{TYPE_COLORS[type] || '#888'}"></div>
              </div>
            </div>
          {/each}
        </div>
        <div class="mt-4 text-[11px] text-dim leading-relaxed border-t border-border pt-3">
          Types are assigned by the local classifier from persistence, trend and method dominance —
          never from assumed causes.
        </div>
      </div>

      <!-- flagged by date -->
      <div class="panel p-4 lg:col-span-2">
        <div class="flex justify-between items-center mb-2">
          <h2 class="text-sm font-medium">Flagged regions by acquisition</h2>
          <span class="text-[11px] text-dim font-mono">ensemble · local CPU</span>
        </div>
        {@html spark(Object.values(overview.flagged_by_date || {}))}
        <div class="flex justify-between text-[10px] text-dim font-mono mt-1">
          {#each Object.keys(overview.flagged_by_date || {}) as d, i}
            {#if i % 2 === 0}<span>{d.slice(5)}</span>{/if}
          {/each}
        </div>
        <div class="grid grid-cols-2 md:grid-cols-4 gap-2 mt-4">
          {#each Object.entries(overview.flagged_by_date || {}) as [d, n]}
            <div class="bg-bg rounded border border-border px-2.5 py-2 flex justify-between text-xs">
              <span class="text-dim font-mono">{d}</span>
              <span class="font-mono">{n}</span>
            </div>
          {/each}
        </div>
      </div>
    </div>

    <!-- quality flags -->
    <div class="grid md:grid-cols-2 gap-4">
      <div class="panel p-4">
        <h2 class="text-sm font-medium mb-3">Scene quality flags</h2>
        {#if (overview.quality_flags || []).length === 0}
          <div class="text-xs text-dim">All acquisitions clear.</div>
        {/if}
        <div class="space-y-2">
          {#each overview.quality_flags || [] as q}
            <div class="flex items-center justify-between bg-bg border border-border rounded px-3 py-2 text-xs">
              <span class="font-mono">{q.date}</span>
              <span class="chip {q.flag === 'good' ? 'bg-accent/10 text-accent' : 'bg-warn/10 text-warn'} border border-current/30">{q.flag}</span>
              <span class="text-dim">
                {#if q.cloud_fraction}cloud {(q.cloud_fraction * 100).toFixed(1)}%{/if}
                {#if q.missing_fields?.length} · missing {q.missing_fields.join(', ')}{/if}
              </span>
            </div>
          {/each}
        </div>
      </div>
      <div class="panel p-4">
        <h2 class="text-sm font-medium mb-3">How to read this dashboard</h2>
        <ul class="text-xs text-dim space-y-2 leading-relaxed list-disc pl-4">
          <li>Every number originates from the <span class="text-warn">demo data provider</span> (seeded synthetic scenes).</li>
          <li>Detection runs locally: robust z-score, isolation forest, LOF, Mahalanobis, temporal &amp; spatial deviation.</li>
          <li>Open <span class="text-accent">Discovery Workspace</span> to explore layers on the map, or the <span class="text-accent">Agent Console</span> to run an autonomous investigation.</li>
          <li>No API keys are required — the LLM and vision integrations are optional.</li>
        </ul>
      </div>
    </div>
  {/if}
</div>
