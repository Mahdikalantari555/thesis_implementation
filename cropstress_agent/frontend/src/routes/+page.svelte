<script lang="ts">
  import { onMount } from 'svelte';
  import { api, TYPE_COLORS, fmt, typeKey } from '$lib/api';
  import { t, dynamicKey } from '$lib/i18n';
  import { health, providerProvenance } from '$lib/provider';
  import { sparklineAxisTicks } from '$lib/expertUtils';

  let overview: any = null;
  let error = '';
  let loading = true;
  let showAllFlagged = false;
  let showAllQuality = false;

  onMount(async () => {
    try {
      overview = await api.overview();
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
      <h1 class="text-xl font-semibold tracking-tight">{$t('overview.title')}</h1>
      <p class="text-sm text-dim mt-1">
        {#if $providerProvenance === 'synthetic'}
          {$t('overview.subtitleSynthetic')}
        {:else if $providerProvenance === 'real'}
          {$t('overview.subtitleReal')}
        {:else}
          {$t('overview.subtitleUnknown')}
        {/if}
      </p>
    </div>
    {#if overview}
      <div class="text-xs font-mono text-dim">
        {$t('overview.coverage', { start: overview.coverage?.start ?? '—', end: overview.coverage?.end ?? '—' })}
      </div>
    {/if}
  </div>

  {#if loading}
    <div class="panel p-8 text-dim text-sm animate-pulse">{$t('overview.loading')}</div>
  {:else if error}
    <div class="panel p-6 border-danger/50 text-danger text-sm">{$t('overview.backendUnreachable', { error })}</div>
  {:else if overview}
    {#if overview.configured === false}
      <div class="panel p-5 border-border space-y-2">
        <div class="flex items-center justify-between gap-3 flex-wrap">
          <div>
            <h2 class="text-sm font-semibold">{$t('overview.unconfiguredTitle')}</h2>
            <p class="text-xs text-dim mt-1">{$t('overview.unconfiguredBody')}</p>
          </div>
          <a class="btn-primary text-xs" href="/settings">{$t('overview.openSettings')}</a>
        </div>
      </div>
    {/if}

    <!-- KPI cards -->
    <div class="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3">
      <div class="panel p-4">
        <div class="text-[11px] uppercase tracking-wider text-dim">{$t('overview.scenes')}</div>
        <div class="text-3xl font-semibold mt-1 font-mono">{overview.scenes}</div>
        <div class="text-[11px] text-dim mt-1">
          {overview.scene_dates?.length ? `${overview.scene_dates[0]} … ${overview.scene_dates.at(-1)}` : '—'}
        </div>
      </div>
      <div class="panel p-4">
        <div class="text-[11px] uppercase tracking-wider text-dim">{$t('overview.fields')}</div>
        <div class="text-3xl font-semibold mt-1 font-mono">{overview.fields}</div>
        <div class="text-[11px] text-dim mt-1">{$t('overview.fieldsMapped', { area: fmt(overview.total_area_ha, 0) })}</div>
      </div>
      <div class="panel p-4">
        <div class="text-[11px] uppercase tracking-wider text-dim">{$t('overview.anomalyRegions')}</div>
        <div class="text-3xl font-semibold mt-1 font-mono text-warn">{overview.anomaly_regions}</div>
        <div class="text-[11px] text-dim mt-1">{$t('overview.temporalTracks', { count: overview.tracks })}</div>
      </div>
      <div class="panel p-4">
        <div class="text-[11px] uppercase tracking-wider text-dim">{$t('overview.persistentTracks')}</div>
        <div class="text-3xl font-semibold mt-1 font-mono text-danger">{overview.persistent_tracks}</div>
        <div class="text-[11px] text-dim mt-1">{$t('overview.persistentNote')}</div>
      </div>
      <div class="panel p-4">
        <div class="text-[11px] uppercase tracking-wider text-dim">{$t('overview.investigations')}</div>
        <div class="text-3xl font-semibold mt-1 font-mono">{overview.investigations}</div>
        <div class="text-[11px] text-dim mt-1">{$t('overview.memoryRecords', { count: overview.memory_records })}</div>
      </div>
      <div class="panel p-4">
        <div class="text-[11px] uppercase tracking-wider text-dim">{$t('overview.provider')}</div>
        <div class="text-2xl font-semibold mt-1 font-mono">{$health?.provider?.name ?? overview.provider?.name ?? '—'}</div>
        <div class="text-[11px] mt-1">
          {#if $providerProvenance === 'unconfigured'}
            <span class="chip bg-panel2 text-dim border border-border">{$t('provenance.unconfiguredBadge')}</span>
          {:else if $providerProvenance === 'synthetic'}
            <span class="chip bg-warn/10 text-warn border border-warn/30">{$t('provenance.syntheticBadge')}</span>
          {:else if $providerProvenance === 'real'}
            <span class="chip bg-accent/10 text-accent border border-accent/30">{$t('provenance.realBadge')}</span>
          {:else}
            <span class="chip bg-panel2 text-dim border border-border">{$t('provenance.unknownBadge')}</span>
          {/if}
        </div>
      </div>
    </div>

    <div class="grid lg:grid-cols-3 gap-4">
      <!-- anomaly type breakdown -->
      <div class="panel p-4">
        <h2 class="text-sm font-medium mb-3">{$t('overview.anomalyTypes')}</h2>
        <div class="space-y-2.5">
          {#each Object.entries(overview.anomaly_by_type || {}) as [type, n]}
            {@const total = overview.anomaly_regions || 1}
            <div>
              <div class="flex justify-between text-xs mb-1">
                <span class="flex items-center gap-2">
                  <span class="w-2.5 h-2.5 rounded-sm" style="background:{TYPE_COLORS[type] || '#888'}"></span>
                  {$t(dynamicKey(typeKey(type)))}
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
          {$t('overview.typesNote')}
        </div>
      </div>

      <!-- flagged by date -->
      {@const flaggedEntries = Object.entries(overview.flagged_by_date || {})}
      {@const visibleFlagged = showAllFlagged ? flaggedEntries : flaggedEntries.slice(-8)}
      <div class="panel p-4 lg:col-span-2">
        <div class="flex justify-between items-center mb-2 gap-2 flex-wrap">
          <h2 class="text-sm font-medium">{$t('overview.flaggedByDate')}</h2>
          <div class="flex items-center gap-2">
            <span class="text-[11px] text-dim font-mono">{$t('overview.ensembleLocal')}</span>
            {#if flaggedEntries.length > 8}
              <button class="btn-ghost !px-2 !py-0.5 text-[11px]" on:click={() => (showAllFlagged = !showAllFlagged)}>
                {showAllFlagged ? $t('common.showRecent') : $t('common.showAllCount', { count: flaggedEntries.length })}
              </button>
            {/if}
          </div>
        </div>
        {@html spark(Object.values(overview.flagged_by_date || {}))}
        <div class="flex justify-between text-[10px] text-dim font-mono mt-1">
          {#each sparklineAxisTicks(Object.keys(overview.flagged_by_date || {})) as tick}
            <span>{tick}</span>
          {/each}
        </div>
        <div class="grid grid-cols-2 md:grid-cols-4 gap-2 mt-4">
          {#each visibleFlagged as [d, n]}
            <div class="bg-bg rounded border border-border px-2.5 py-2 flex justify-between text-xs">
              <span class="text-dim font-mono">{d}</span>
              <span class="font-mono">{n}</span>
            </div>
          {/each}
        </div>
      </div>
    </div>

    <!-- quality flags -->
    {@const allQualityFlags = overview.quality_flags || []}
    {@const visibleQualityFlags = showAllQuality ? allQualityFlags : allQualityFlags.slice(-8)}
    <div class="grid md:grid-cols-2 gap-4">
      <div class="panel p-4">
        <div class="flex items-center justify-between gap-2 mb-3">
          <h2 class="text-sm font-medium">{$t('overview.sceneQuality')}</h2>
          {#if allQualityFlags.length > 8}
            <button class="btn-ghost !px-2 !py-0.5 text-[11px]" on:click={() => (showAllQuality = !showAllQuality)}>
              {showAllQuality ? $t('common.showRecent') : $t('common.showAllCount', { count: allQualityFlags.length })}
            </button>
          {/if}
        </div>
        {#if allQualityFlags.length === 0}
          <div class="text-xs text-dim">{$t('overview.allClear')}</div>
        {/if}
        <div class="space-y-2 max-h-80 overflow-y-auto">
          {#each visibleQualityFlags as q}
            <div class="flex items-center justify-between bg-bg border border-border rounded px-3 py-2 text-xs gap-2">
              <span class="font-mono">{q.date}</span>
              <span class="chip {q.validity_state === 'clear' && !q.missing_fields?.length ? 'bg-accent/10 text-accent' : 'bg-warn/10 text-warn'} border border-current/30">{q.flag}</span>
              <span class="text-dim">
                {#if q.cloud_fraction !== null && q.cloud_fraction !== undefined}{$t('overview.cloud', { value: (q.cloud_fraction * 100).toFixed(1) })}{/if}
                {#if q.missing_fields?.length} · {$t('overview.missing', { fields: q.missing_fields.join(', ') })}{/if}
              </span>
            </div>
          {/each}
        </div>
      </div>
      <div class="panel p-4">
        <h2 class="text-sm font-medium mb-3">{$t('overview.howToRead')}</h2>
        <ul class="text-xs text-dim space-y-2 leading-relaxed list-disc ps-4">
          <li>
            {#if $providerProvenance === 'synthetic'}
              {$t('overview.read1Synthetic')}
            {:else if $providerProvenance === 'real'}
              {$t('overview.read1Real')}
            {:else}
              {$t('overview.read1Unknown')}
            {/if}
          </li>
          <li>{$t('overview.read2')}</li>
          <li>
            {$t('overview.read3Prefix')} <span class="text-accent">{$t('overview.read3Workspace')}</span>
            {$t('overview.read3Middle')} <span class="text-accent">{$t('overview.read3Console')}</span>
            {$t('overview.read3Suffix')}
          </li>
          <li>{$t('overview.read4')}</li>
        </ul>
      </div>
    </div>
  {/if}
</div>
