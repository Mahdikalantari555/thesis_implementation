<script lang="ts">
  /**
   * Interactive Map — browse calibrated imagery / index / QA / anomaly layers
   * across dates; click for a single-date readout and deep-link into the
   * Expert Inspection workspace for the full timeline.
   */
  import { onMount } from 'svelte';
  import MapView from '$lib/components/MapView.svelte';
  import { api, fmt } from '$lib/api';

  const LAYERS = [
    { id: 'rgb', label: 'True colour (RGB)' },
    { id: 'false_color', label: 'False colour (CIR)' },
    { id: 'ndvi', label: 'NDVI' },
    { id: 'savi', label: 'SAVI (L=0.5)' },
    { id: 'ndmi', label: 'NDMI (moisture)' },
    { id: 'ndwi', label: 'NDWI (water)' },
    { id: 'lst', label: 'LST (thermal, K)' },
    { id: 'anomaly', label: 'Anomaly heatmap (scores — not labels)' }
  ];

  let scenes: any[] = [];
  let fields: any[] = [];
  let fieldsGeo: any = null;
  let anomaliesGeo: any = null;
  let date = '';
  let layer = 'ndvi';
  let selectedField: string | null = null;
  let inspect: any = null;
  let inspecting = false;
  let sceneBounds: [number, number, number, number] | null = null;
  let error = '';

  onMount(async () => {
    try {
      const [sc, fl] = await Promise.all([api.scenes(), api.fields()]);
      scenes = sc.scenes;
      fields = fl.fields;
      date = scenes[scenes.length - 1]?.date || '';
      const first = scenes[0];
      if (first?.raster?.bounds) sceneBounds = first.raster.bounds;
      fieldsGeo = {
        type: 'FeatureCollection',
        features: fields.map((f) => ({
          type: 'Feature', properties: { id: f.id, area_ha: f.area_ha }, geometry: f.geometry
        }))
      };
      await refreshAnomalies();
    } catch (e: any) { error = e.message; }
  });

  async function refreshAnomalies() {
    if (!date) return;
    try {
      const res = await api.anomalies({ date });
      anomaliesGeo = {
        type: 'FeatureCollection',
        features: (res.anomalies || [])
          .filter((a: any) => a.geometry)
          .map((a: any) => ({
            type: 'Feature',
            properties: {
              id: a.id, anomaly_type: a.anomaly_type, score: a.score,
              confidence: a.confidence, field_id: a.field_id, persistence: a.persistence
            },
            geometry: a.geometry
          }))
      };
    } catch { anomaliesGeo = null; }
  }

  $: if (date) refreshAnomalies();

  async function onInspect(ev: CustomEvent) {
    if (!date) return;
    inspecting = true;
    try {
      inspect = { lon: ev.detail.lon, lat: ev.detail.lat, data: await api.inspect(date, ev.detail.lon, ev.detail.lat) };
    } catch (e: any) {
      inspect = { lon: ev.detail.lon, lat: ev.detail.lat, error: e.message };
    } finally { inspecting = false; }
  }

  function onSelectField(ev: CustomEvent) {
    selectedField = ev.detail;
  }
</script>

<div class="h-[calc(100vh_-_7.5rem)] flex flex-col">
  <div class="flex items-center gap-3 px-3 py-2 border-b border-border flex-wrap">
    <select class="input text-xs py-1.5" bind:value={layer}>
      {#each LAYERS as l}<option value={l.id}>{l.label}</option>{/each}
    </select>
    <select class="input text-xs py-1.5" bind:value={date}>
      {#each scenes as s}<option value={s.date}>{s.date}{s.quality?.flag && s.quality.flag !== 'good' ? ` (${s.quality.flag})` : ''}</option>{/each}
    </select>
    <span class="text-[11px] text-dim">
      click = single-date pixel readout · open the full timeline in
      <a class="text-accent" href="/expert">Expert Inspection</a>
    </span>
    {#if error}<span class="text-[11px] text-warn">{error}</span>{/if}
  </div>

  <div class="flex-1 flex min-h-0">
    <div class="flex-1 relative p-2">
      <MapView
        {date} {layer} {fieldsGeo} {anomaliesGeo} {sceneBounds}
        selectedField={selectedField}
        on:inspect={onInspect}
        on:selectField={onSelectField}
      />
    </div>

    <div class="w-[320px] shrink-0 overflow-y-auto p-3 border-l border-border space-y-2">
      {#if selectedField}
        {@const f = fields.find((x) => x.id === selectedField)}
        <div class="panel p-2.5">
          <div class="text-xs font-semibold">Field {selectedField}</div>
          <div class="text-[11px] text-dim font-mono">
            {f ? `${fmt(f.area_ha, 1)} ha · crop ${f.crop || '—'}` : ''}
          </div>
          <div class="flex gap-2 mt-1.5">
            <a class="btn-ghost text-[11px]" href="/expert?field_id={selectedField}">full timeline →</a>
            <a class="btn-ghost text-[11px]" href="/workspace">anomalies →</a>
          </div>
        </div>
      {/if}

      {#if inspecting}<div class="text-xs text-dim animate-pulse">reading pixel…</div>{/if}
      {#if inspect?.error}
        <div class="panel p-2.5 text-[11px] text-warn">{inspect.error}</div>
      {:else if inspect?.data}
        {@const d = inspect.data}
        <div class="panel p-2.5 space-y-1.5">
          <div class="text-xs font-semibold">Pixel readout · {date}</div>
          <div class="text-[10px] font-mono text-dim">
            row {d.row} · col {d.col} · x {fmt(d.x, 1)} y {fmt(d.y, 1)} · {d.crs}<br />
            lon {inspect.lon.toFixed(5)} lat {inspect.lat.toFixed(5)}
            {d.field_id ? `· field ${d.field_id}` : '· outside fields'}
          </div>
          <table class="w-full text-[11px] font-mono">
            {#each Object.entries(d.values || {}) as [k, v]}
              <tr class="border-t border-border/50">
                <td class="py-0.5 text-dim">{k}</td>
                <td class="py-0.5 text-right">{fmt(v, k === 'lst' ? 2 : 4)}</td>
              </tr>
            {/each}
          </table>
          <div class="text-[10px] font-mono {d.qa?.valid ? 'text-accent' : 'text-warn'}">
            QA ({d.qa?.convention}): {d.qa?.valid ? 'valid observation' : 'invalid / masked'}
            {#if d.qa?.raw != null} · raw {d.qa.raw}{/if}
            {#if d.qa?.flags}
              <br />{Object.entries(d.qa.flags).filter(([, on]) => on).map(([k]) => k).join(', ') || 'no flags'}
            {/if}
          </div>
          <div class="text-[10px] text-dim">
            values are calibrated (scale/offset applied once); missing bands show —, never 0.
          </div>
          <a class="btn-ghost text-[11px] w-full justify-center"
             href="/expert?lon={inspect.lon}&lat={inspect.lat}">open pixel timeline →</a>
        </div>
      {:else}
        <div class="panel p-2.5 text-[11px] text-dim">
          Click the map for a calibrated single-date pixel readout (exact pixel via inverse
          affine transform, QA decode, index values). Anomaly polygons are statistical
          deviation evidence — not verified stress labels.
        </div>
      {/if}
    </div>
  </div>
</div>
