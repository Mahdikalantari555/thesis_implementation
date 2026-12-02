<script lang="ts">
  import { onMount } from 'svelte';
  import MapView from '$lib/components/MapView.svelte';
  import { api, TYPE_COLORS, TYPE_LABELS, fmt } from '$lib/api';

  const LAYERS = [
    { id: 'rgb', label: 'True colour (RGB)' },
    { id: 'false_color', label: 'False colour (CIR)' },
    { id: 'ndvi', label: 'NDVI' },
    { id: 'ndmi', label: 'NDMI (moisture)' },
    { id: 'lst', label: 'LST (thermal)' },
    { id: 'anomaly', label: 'Anomaly heatmap' }
  ];

  let scenes: any[] = [];
  let fields: any[] = [];
  let fieldsGeo: any = null;
  let anomaliesGeo: any = null;
  let date = '';
  let layer = 'ndvi';
  let selectedField: string | null = null;
  let fieldInfo: any = null;
  let inspect: any = null;
  let inspecting = false;
  let anomalies: any[] = [];
  let selectedAnomaly: any = null;
  let sceneBounds: [number, number, number, number] | null = null;
  let compareDate = '';
  let showCompare = false;
  let running = false;
  let runMsg = '';
  let error = '';
  let mapComp: MapView;

  onMount(async () => {
    try {
      const [sc, fl, an] = await Promise.all([api.scenes(), api.fields(), api.anomalies()]);
      scenes = sc.scenes;
      fields = fl.fields;
      anomalies = an.anomalies;
      date = scenes[scenes.length - 1]?.date || '';
      compareDate = scenes[Math.max(0, scenes.length - 2)]?.date || '';
      const first = scenes[0];
      if (first?.raster?.bounds) sceneBounds = first.raster.bounds;
      fieldsGeo = {
        type: 'FeatureCollection',
        features: fields.map((f) => ({ type: 'Feature', properties: { id: f.id, area_ha: f.area_ha }, geometry: f.geometry }))
      };
      refreshAnomalies();
    } catch (e: any) {
      error = e.message;
    }
  });

  async function refreshAnomalies() {
    if (!date) return;
    const res = await api.anomalies({ date });
    anomalies = res.anomalies;
    anomaliesGeo = {
      type: 'FeatureCollection',
      features: anomalies
        .filter((a) => a.geometry)
        .map((a) => ({
          type: 'Feature',
          properties: {
            id: a.id, anomaly_type: a.anomaly_type, score: a.score,
            confidence: a.confidence, field_id: a.field_id, persistence: a.persistence
          },
          geometry: a.geometry
        }))
    };
    selectedAnomaly = null;
  }

  async function onSelectField(id: string) {
    selectedField = id;
    fieldInfo = fields.find((f) => f.id === id) || null;
    try {
      const res = await api.anomalies({ date, field_id: id });
      selectedAnomaly = null;
    } catch { /* noop */ }
  }

  async function onInspect(ev: CustomEvent) {
    if (!date) return;
    inspecting = true;
    try {
      inspect = await api.inspect(date, ev.detail.lon, ev.detail.lat);
    } catch (e: any) {
      inspect = { error: e.message };
    } finally {
      inspecting = false;
    }
  }

  async function runInvestigation() {
    if (!selectedField && !selectedAnomaly) {
      runMsg = 'Select a field (or an anomaly region) first.';
      return;
    }
    running = true;
    runMsg = '';
    const req = selectedAnomaly
      ? `Explain the flagged region ${selectedAnomaly.id} in field ${selectedAnomaly.field_id || selectedField}`
      : `Investigate field ${selectedField} for anomalies`;
    try {
      const res = await api.investigate(req, true);
      runMsg = `Job ${res.job_id} queued — open Agent Console to watch progress.`;
    } catch (e: any) {
      runMsg = `Failed: ${e.message}`;
    } finally {
      running = false;
    }
  }

  $: fieldAnomalies = anomalies.filter((a) => !selectedField || a.field_id === selectedField);
</script>

<div class="h-[calc(100vh_-_7.5rem)] flex flex-col">
  <div class="flex-1 flex min-h-0">
    <!-- LEFT: layer panel -->
    <aside class="w-56 shrink-0 border-r border-border bg-panel/60 p-3 space-y-4 overflow-y-auto">
      <div>
        <div class="label">Acquisition date</div>
        <select class="input w-full font-mono text-xs" bind:value={date} on:change={refreshAnomalies}>
          {#each scenes as s}
            <option value={s.date}>
              {s.date}{s.quality?.flag !== 'good' ? ` ⚠ ${s.quality?.flag}` : ''}
            </option>
          {/each}
        </select>
      </div>

      <div>
        <div class="label">Layers</div>
        <div class="space-y-1">
          {#each LAYERS as l}
            <label class="flex items-center gap-2 px-2 py-1.5 rounded text-xs cursor-pointer
              {layer === l.id ? 'bg-accent/12 text-accent' : 'text-dim hover:bg-panel2'}">
              <input type="radio" name="layer" value={l.id} bind:group={layer} class="accent-accent" />
              {l.label}
            </label>
          {/each}
        </div>
      </div>

      <div>
        <div class="label">Anomaly legend</div>
        <div class="space-y-1.5">
          {#each Object.entries(TYPE_LABELS) as [k, v]}
            <div class="flex items-center gap-2 text-[11px] text-dim">
              <span class="w-3 h-3 rounded-sm border" style="background:{TYPE_COLORS[k]}55; border-color:{TYPE_COLORS[k]}"></span>
              {v}
            </div>
          {/each}
        </div>
      </div>

      <div class="border-t border-border pt-3 space-y-2">
        <div class="label">Compare</div>
        <label class="flex items-center gap-2 text-xs text-dim cursor-pointer">
          <input type="checkbox" bind:checked={showCompare} class="accent-accent" />
          Before / after NDVI
        </label>
        {#if showCompare}
          <select class="input w-full font-mono text-xs" bind:value={compareDate}>
            {#each scenes as s}
              <option value={s.date}>{s.date}</option>
            {/each}
          </select>
          <div class="text-[10px] text-dim">before = {compareDate} · after = {date}</div>
        {/if}
      </div>

      <div class="border-t border-border pt-3">
        <div class="label">Regions on date</div>
        <div class="space-y-1">
          {#each fieldAnomalies.slice(0, 8) as a}
            <button
              class="w-full text-left px-2 py-1.5 rounded text-[11px] border transition-colors
                {selectedAnomaly?.id === a.id ? 'border-accent bg-accent/10' : 'border-border hover:border-dim/50'}"
              on:click={() => (selectedAnomaly = a)}
            >
              <span class="inline-block w-2 h-2 rounded-sm mr-1.5" style="background:{TYPE_COLORS[a.anomaly_type]}"></span>
              <span class="font-mono">{a.id}</span>
              <span class="text-dim"> · {a.field_id || 'scene'}</span>
            </button>
          {:else}
            <div class="text-[11px] text-dim">No regions on this date.</div>
          {/each}
        </div>
      </div>
    </aside>

    <!-- CENTER: map -->
    <div class="flex-1 relative min-w-0">
      {#if error}
        <div class="absolute inset-0 flex items-center justify-center text-danger text-sm p-6 text-center">
          {error}
        </div>
      {:else}
        <MapView
          bind:this={mapComp}
          {date} {layer} {fieldsGeo} {anomaliesGeo} {sceneBounds} {selectedField}
          on:selectField={(e) => onSelectField(e.detail)}
          on:inspect={onInspect}
          on:selectAnomaly={(e) => (selectedAnomaly = e.detail)}
          on:hoverAnomaly={() => {}}
        />
      {/if}

      <!-- top-right floating status -->
      <div class="absolute top-3 left-3 panel px-3 py-2 text-[11px] font-mono bg-bg/85 backdrop-blur">
        {date} · {LAYERS.find((l) => l.id === layer)?.label} · {anomalies.length} regions
      </div>

      <!-- compare mini maps -->
      {#if showCompare}
        <div class="absolute bottom-4 right-4 flex gap-2 pointer-events-auto">
          {#each [compareDate, date] as cd, i}
            <div class="panel overflow-hidden w-40">
              <div class="px-2 py-1 text-[10px] font-mono bg-bg/80 border-b border-border flex justify-between">
                <span>{i === 0 ? 'before' : 'after'}</span><span>{cd}</span>
              </div>
              <div class="relative h-32 bg-bg">
                <img
                  src="/api/preview/ndvi/{cd}.png"
                  alt="NDVI {cd}"
                  class="absolute inset-0 w-full h-full object-cover"
                />
              </div>
            </div>
          {/each}
        </div>
      {/if}
    </div>

    <!-- RIGHT: inspector -->
    <aside class="w-80 shrink-0 border-l border-border bg-panel/60 overflow-y-auto">
      <!-- field card -->
      {#if fieldInfo}
        <div class="p-4 border-b border-border">
          <div class="flex items-center justify-between">
            <h3 class="font-semibold text-sm">{fieldInfo.id}</h3>
            <button class="text-dim hover:text-txt text-xs" on:click={() => { selectedField = null; fieldInfo = null; }}>✕</button>
          </div>
          <div class="grid grid-cols-2 gap-2 mt-3 text-xs">
            <div class="bg-bg rounded border border-border p-2">
              <div class="text-dim text-[10px] uppercase">Area</div>
              <div class="font-mono">{fmt(fieldInfo.area_ha, 1)} ha</div>
            </div>
            <div class="bg-bg rounded border border-border p-2">
              <div class="text-dim text-[10px] uppercase">Regions @ {date}</div>
              <div class="font-mono">{anomalies.filter((a) => a.field_id === fieldInfo.id).length}</div>
            </div>
          </div>
          <button class="btn-primary w-full justify-center mt-3" disabled={running} on:click={runInvestigation}>
            {running ? 'Queuing…' : '▶ Run autonomous investigation'}
          </button>
          {#if runMsg}<div class="text-[11px] text-accent mt-2">{runMsg}</div>{/if}
        </div>
      {/if}

      <!-- selected anomaly -->
      {#if selectedAnomaly}
        <div class="p-4 border-b border-border">
          <div class="flex items-center justify-between">
            <h3 class="font-semibold text-sm font-mono">{selectedAnomaly.id}</h3>
            <span class="chip border" style="color:{TYPE_COLORS[selectedAnomaly.anomaly_type]}; border-color:{TYPE_COLORS[selectedAnomaly.anomaly_type]}66; background:{TYPE_COLORS[selectedAnomaly.anomaly_type]}18">
              {TYPE_LABELS[selectedAnomaly.anomaly_type]}
            </span>
          </div>
          <div class="grid grid-cols-2 gap-2 mt-3 text-xs">
            <div class="bg-bg rounded border border-border p-2"><div class="text-dim text-[10px]">score</div><div class="font-mono">{fmt(selectedAnomaly.score, 3)}</div></div>
            <div class="bg-bg rounded border border-border p-2"><div class="text-dim text-[10px]">confidence</div><div class="font-mono">{fmt(selectedAnomaly.confidence, 2)}</div></div>
            <div class="bg-bg rounded border border-border p-2"><div class="text-dim text-[10px]">persistence</div><div class="font-mono">{fmt(selectedAnomaly.persistence, 2)} ({selectedAnomaly.n_dates} dates)</div></div>
            <div class="bg-bg rounded border border-border p-2"><div class="text-dim text-[10px]">area</div><div class="font-mono">{fmt(selectedAnomaly.area_ha, 1)} ha</div></div>
          </div>
          {#if selectedAnomaly.notes}
            <div class="text-[11px] text-dim mt-2 leading-relaxed">{selectedAnomaly.notes}</div>
          {/if}
          <button class="btn-primary w-full justify-center mt-3" disabled={running} on:click={runInvestigation}>
            {running ? 'Queuing…' : '❯ Investigate this region'}
          </button>
        </div>
      {/if}

      <!-- pixel inspection -->
      <div class="p-4 border-b border-border">
        <h3 class="font-semibold text-sm mb-1">Pixel inspector</h3>
        <p class="text-[11px] text-dim mb-2">Click anywhere on the map.</p>
        {#if inspecting}
          <div class="text-[11px] text-dim animate-pulse">reading window…</div>
        {:else if inspect}
          {#if inspect.error}
            <div class="text-[11px] text-danger">{inspect.error}</div>
          {:else}
            <div class="text-[11px] text-dim font-mono mb-1.5">
              {inspect.lat.toFixed(5)}, {inspect.lon.toFixed(5)} · r{inspect.row} c{inspect.col}
              {#if inspect.field_id} · <span class="text-accent">{inspect.field_id}</span>{/if}
            </div>
            <div class="grid grid-cols-2 gap-1 text-[11px] font-mono">
              {#each Object.entries(inspect.values || {}) as [k, v]}
                <div class="flex justify-between bg-bg border border-border rounded px-2 py-1">
                  <span class="text-dim">{k}</span>
                  <span>{v === null ? 'nodata' : v}</span>
                </div>
              {/each}
            </div>
            {#if inspect.nearby_anomalies?.length}
              <div class="mt-2 text-[11px]">
                <span class="text-warn">nearby:</span>
                {#each inspect.nearby_anomalies as n}
                  <button class="underline text-dim hover:text-txt" on:click={() => (selectedAnomaly = n)}>{n.id}</button>
                {/each}
              </div>
            {/if}
          {/if}
        {/if}
      </div>

      <!-- date summary -->
      <div class="p-4">
        <h3 class="font-semibold text-sm mb-2">Scene summary</h3>
        <div class="space-y-1.5 text-[11px]">
          {#each anomalies.slice(0, 6) as a}
            <div class="flex items-center justify-between bg-bg border border-border rounded px-2 py-1.5">
              <span class="flex items-center gap-1.5">
                <span class="w-2 h-2 rounded-sm" style="background:{TYPE_COLORS[a.anomaly_type]}"></span>
                <span class="font-mono">{a.field_id || '—'}</span>
              </span>
              <span class="text-dim font-mono">{fmt(a.score, 3)}</span>
            </div>
          {:else}
            <div class="text-dim">No flagged regions.</div>
          {/each}
        </div>
        <div class="text-[10px] text-dim mt-3 leading-relaxed border-t border-border pt-2">
          Regions are unsupervised statistical findings on synthetic data — not diagnosed causes.
        </div>
      </div>
    </aside>
  </div>
</div>
