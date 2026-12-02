<script lang="ts">
  /** Data Sources — provenance overview: what every number is derived from. */
  import { onMount } from 'svelte';
  import { api, fmt } from '$lib/api';

  let ds: any = null;
  let error = '';

  onMount(async () => {
    try { ds = await api.dataSources(); }
    catch (e: any) { error = e.message; }
  });

  function indexDefs(): Array<[string, any]> {
    return Object.entries(ds?.indices?.definitions || {});
  }
  function qaScenes(): Array<[string, any]> {
    return Object.entries(ds?.qa?.convention_by_scene || {});
  }
</script>

<div class="p-4 space-y-3 max-w-[1200px] mx-auto">
  <div>
    <h1 class="text-lg font-semibold">Data Sources &amp; Provenance</h1>
    <p class="text-xs text-dim mt-0.5">
      Every output is traceable: raw → calibrated → derived → detection → annotation.
      This page reports what the platform is actually serving right now.
    </p>
  </div>
  {#if error}<div class="panel p-2 text-xs text-warn">{error}</div>{/if}

  {#if ds}
    <div class="grid md:grid-cols-2 gap-3">
      <!-- provider -->
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">raster provider</div>
        <div class="text-sm font-semibold">
          {ds.provider?.name}
          {#if ds.synthetic}
            <span class="chip bg-warn/10 text-warn border border-warn/30 ml-1">synthetic</span>
          {:else}
            <span class="chip bg-accent/10 text-accent border border-accent/30 ml-1">real observations</span>
          {/if}
        </div>
        <div class="text-[11px] font-mono text-dim mt-1 space-y-0.5">
          <div>scenes: {ds.provider?.scene_count} · fields: {ds.provider?.field_count}</div>
          {#if ds.provider?.root}<div>root: {ds.provider.root}</div>{/if}
          {#if ds.provider?.product}<div>product: {ds.provider.product}</div>{/if}
          <div>dataset version: {ds.dataset_version}</div>
          <div>feature version: {ds.feature_version}</div>
        </div>
      </div>

      <!-- QA -->
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">QA conventions</div>
        <div class="text-[11px] font-mono text-dim mb-1">
          known: {Object.keys(ds.qa?.known_conventions || {}).join(', ')}
        </div>
        <div class="max-h-40 overflow-y-auto text-[11px] font-mono">
          {#each qaScenes() as [date, conv]}
            <div class="flex justify-between border-t border-border/40 py-0.5">
              <span>{date}</span><span class="text-txt">{conv}</span>
            </div>
          {/each}
        </div>
        <div class="text-[10px] text-dim mt-1">
          Landsat C2 QA_PIXEL is decoded bitwise (fill/cloud/cirrus/shadow/snow/water + confidence);
          masking is configurable and never bit-guessed across sensors.
        </div>
      </div>

      <!-- indices -->
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">
          spectral index registry · v{ds.indices?.registry_version}
        </div>
        <table class="w-full text-[11px] font-mono">
          <thead><tr class="text-dim text-left"><th>index</th><th>version</th><th>formula</th></tr></thead>
          <tbody>
            {#each indexDefs() as [name, def]}
              <tr class="border-t border-border/40">
                <td class="py-0.5 pr-2 uppercase">{name}</td>
                <td class="py-0.5 pr-2 text-dim">{def.version}</td>
                <td class="py-0.5 text-dim">{def.formula}</td>
              </tr>
            {/each}
          </tbody>
        </table>
        <div class="text-[10px] text-dim mt-1">
          Invalid inputs propagate as NaN — never fabricated values. Calibration: nodata→NaN first,
          scale/offset applied once to unscaled DN only (Landsat C2: SR 2.75e-5/−0.2, ST 0.00341802/+149 K).
        </div>
      </div>

      <!-- detection -->
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">anomaly detection</div>
        <div class="text-[11px] font-mono text-dim mb-1">{ds.detection?.engine}</div>
        <div class="flex flex-wrap gap-1 mb-1.5">
          {#each ds.detection?.methods || [] as m}
            <span class="chip border border-border text-dim">{m.replace(/_/g, ' ')}</span>
          {/each}
        </div>
        <div class="text-[11px] text-warn/90">
          clustering used: <b>{String(ds.detection?.clustering_used)}</b> — {ds.detection?.note}
        </div>
      </div>

      <!-- weather -->
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">weather overlay</div>
        {#if ds.weather?.enabled === false}
          <div class="text-[11px] text-dim">disabled (WEATHER_ENABLED=false) — observations are shown without meteorological context; nothing is interpolated.</div>
        {:else}
          <div class="text-sm font-semibold">{ds.weather?.name}</div>
          <div class="text-[11px] font-mono text-dim mt-0.5">
            {ds.weather?.archive_url || ''}<br />
            kind: {ds.weather?.source_kind || 'reanalysis'} · cache: {ds.weather?.cache || '—'}
          </div>
          <div class="text-[11px] text-warn/90 mt-1">{ds.weather?.disclaimer || ''}</div>
        {/if}
      </div>

      <!-- annotations -->
      <div class="panel p-3">
        <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">annotation taxonomy</div>
        <div class="flex flex-wrap gap-1 mb-1.5">
          {#each ds.annotations?.labels || [] as l}
            <span class="chip border border-border text-txt">{l.replace(/_/g, ' ')}</span>
          {/each}
        </div>
        <div class="text-[11px] font-mono text-dim">
          causes (optional): {(ds.annotations?.causes || []).map((c) => c.replace(/_/g, ' ')).join(', ') || '—'}
        </div>
        <div class="text-[10px] text-dim mt-1">{ds.annotations?.note || ''}</div>
      </div>
    </div>
  {:else if !error}
    <div class="text-xs text-dim animate-pulse">loading…</div>
  {/if}
</div>
