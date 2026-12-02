<script lang="ts">
  /**
   * Expert Inspection — the primary manual-review workspace (design D8).
   *
   * Pixel/field click modes, full temporal evidence (bands + indices + LST +
   * QA + weather), detection evidence at declared granularity, and in-context
   * expert annotation. Anomaly scores are NEVER presented as labels; missing
   * observations are explicit gaps — never interpolated.
   */
  import { onMount } from 'svelte';
  import { page } from '$app/stores';
  import MapView from '$lib/components/MapView.svelte';
  import SeriesChart from '$lib/components/SeriesChart.svelte';
  import { api, fmt, LABEL_COLORS, LABEL_TEXT, STATUS_COLORS } from '$lib/api';

  const LAYERS = [
    { id: 'rgb', label: 'True colour (RGB)' },
    { id: 'false_color', label: 'False colour (CIR)' },
    { id: 'ndvi', label: 'NDVI' },
    { id: 'ndmi', label: 'NDMI (moisture)' },
    { id: 'lst', label: 'LST (thermal)' },
    { id: 'anomaly', label: 'Anomaly heatmap' }
  ];

  const BAND_VARS = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'lst'];
  const INDEX_VARS = ['ndvi', 'savi', 'ndmi', 'ndwi', 'evi', 'msi'];
  const VAR_COLORS: Record<string, string> = {
    blue: '#60a5fa', green: '#4ade80', red: '#f87171', nir: '#c084fc',
    swir1: '#fbbf24', swir2: '#fb923c', lst: '#f472b6',
    ndvi: '#35d0a5', savi: '#2dd4bf', ndmi: '#38bdf8', ndwi: '#818cf8',
    evi: '#a3e635', msi: '#fca5a5'
  };
  const WX_VARS = ['temperature_2m_mean', 'precipitation_sum', 'relative_humidity_2m_mean',
                   'vpd_kpa', 'et0_fao_evapotranspiration', 'wind_speed_10m_max'];

  let mode: 'pixel' | 'field' = 'pixel';
  let scenes: any[] = [];
  let fields: any[] = [];
  let fieldsGeo: any = null;
  let date = '';
  let layer = 'ndvi';
  let sceneBounds: [number, number, number, number] | null = null;
  let selectedField: string | null = null;

  let hist: any = null;          // pixel or field history response
  let loading = false;
  let error = '';
  let activeVars: string[] = ['ndvi', 'ndmi', 'red', 'nir', 'lst'];
  let wxWindow = '7';
  let includeWeather = true;
  let includeDetection = true;

  // annotation form
  let taxonomy: any = { labels: [], causes: [] };
  let form = {
    label: 'uncertain', cause: '', confidence: 0.7, notes: '',
    annotator: 'expert-1', scope: 'single' as 'single' | 'interval' | 'full',
    dateStart: '', dateEnd: ''
  };
  let formMsg = '';
  let expandedAnnot: string | null = null;
  let annotDetail: any = null;
  let exporting = false;
  let exportMsg = '';

  onMount(async () => {
    try {
      const [sc, fl, tax] = await Promise.all([api.scenes(), api.fields(), api.annotationTaxonomy()]);
      scenes = sc.scenes;
      fields = fl.fields;
      taxonomy = tax;
      date = scenes[scenes.length - 1]?.date || '';
      const first = scenes[0];
      if (first?.raster?.bounds) sceneBounds = first.raster.bounds;
      fieldsGeo = {
        type: 'FeatureCollection',
        features: fields.map((f) => ({
          type: 'Feature',
          properties: { id: f.id, area_ha: f.area_ha },
          geometry: f.geometry
        }))
      };
      // deep links: /expert?lon=..&lat=.. or ?field_id=..
      const lon = $page.url.searchParams.get('lon');
      const lat = $page.url.searchParams.get('lat');
      const fid = $page.url.searchParams.get('field_id');
      if (lon && lat) {
        mode = 'pixel';
        await loadPixel(parseFloat(lon), parseFloat(lat));
      } else if (fid) {
        mode = 'field';
        selectedField = fid;
        await loadField(fid);
      }
    } catch (e: any) {
      error = e.message;
    }
  });

  async function reload() {
    if (!hist) return;
    if (hist.entity?.type === 'pixel') await loadPixel(hist.entity.lon, hist.entity.lat);
    else if (hist.entity?.field_id) await loadField(hist.entity.field_id);
  }

  async function loadPixel(lon: number, lat: number) {
    loading = true; error = '';
    try {
      hist = await api.pixelHistory({
        lon, lat, variables: [...BAND_VARS, ...INDEX_VARS].join(','),
        include_weather: includeWeather, include_detection: includeDetection
      });
      selectedField = lastFieldId(hist) || selectedField;
      form.dateStart = form.dateEnd = latestInSceneDate(hist) || '';
    } catch (e: any) {
      hist = null; error = e.message;
    } finally { loading = false; }
  }

  async function loadField(fieldId: string) {
    loading = true; error = '';
    try {
      hist = await api.fieldHistory({
        field_id: fieldId, variables: [...BAND_VARS, ...INDEX_VARS].join(','),
        include_weather: includeWeather, include_detection: includeDetection
      });
      form.dateStart = form.dateEnd = latestInSceneDate(hist) || '';
    } catch (e: any) {
      hist = null; error = e.message;
    } finally { loading = false; }
  }

  function lastFieldId(h: any): string | null {
    if (!h) return null;
    if (h.entity?.type === 'field') return h.entity.field_id;
    const obs = (h.observations || []).filter((o: any) => o.field_id);
    return obs.length ? obs[obs.length - 1].field_id : null;
  }
  function latestInSceneDate(h: any): string | null {
    if (!h) return null;
    const obs = h.observations || h.dates || [];
    const inScene = obs.filter((o: any) => o.in_scene !== false);
    return inScene.length ? inScene[inScene.length - 1].date : null;
  }

  function onMapInspect(ev: CustomEvent) {
    if (mode === 'pixel') loadPixel(ev.detail.lon, ev.detail.lat);
  }
  function onSelectField(ev: CustomEvent) {
    selectedField = ev.detail;
    if (mode === 'field') loadField(ev.detail);
  }

  function toggleVar(v: string) {
    activeVars = activeVars.includes(v) ? activeVars.filter((x) => x !== v) : [...activeVars, v];
  }

  // --- chart series assembly ------------------------------------------- //
  function pixelPoints(v: string) {
    if (!hist || hist.entity?.type !== 'pixel') return [];
    return (hist.observations || []).map((o: any) => {
      const qaFlags: string[] = [];
      if (o.qa?.flags) for (const [k, on] of Object.entries(o.qa.flags)) if (on) qaFlags.push(k);
      if (o.qa?.class !== undefined && o.qa?.class !== null) qaFlags.push(`class ${o.qa.class}`);
      return {
        date: o.date,
        value: o.in_scene === false ? null : (o.values?.[v] ?? null),
        valid: o.in_scene !== false && o.observation_valid !== false,
        flags: qaFlags,
        extra: o.in_scene === false ? 'pixel outside scene' :
          `row ${o.row}, col ${o.col}` + (o.observation_valid === false ? ' · QA-invalid' : '')
      };
    });
  }
  function fieldPoints(v: string) {
    if (!hist || hist.entity?.type !== 'field') return [];
    return (hist.series?.[v] || []).map((p: any) => ({
      date: p.date,
      value: p.stats ? p.stats.mean : null,
      valid: true,
      extra: p.stats
        ? `mean of ${p.stats.n} valid px · p10 ${fmt(p.stats.p10, 3)} · p90 ${fmt(p.stats.p90, 3)}`
        : (p.reason || 'no valid observations')
    }));
  }
  function pointsFor(v: string) {
    return hist?.entity?.type === 'field' ? fieldPoints(v) : pixelPoints(v);
  }
  function unitFor(v: string): string {
    const meta = hist?.variables?.[v];
    if (!meta) return '';
    return meta.unit === 'reflectance' ? 'ρ' : meta.unit === 'kelvin' ? 'K' : meta.unit === 'index' ? '' : meta.unit;
  }
  function fieldStat(v: string, date: string): any {
    return (hist?.series?.[v] || []).find((x: any) => x.date === date) || null;
  }

  // --- weather ------------------------------------------------------------ //
  $: wx = hist?.weather;
  $: wxRows = wx?.available
    ? Object.entries(wx.aggregates_by_date || {}).map(([d, agg]: [string, any]) => ({
        date: d,
        cells: WX_VARS.map((v) => agg?.windows?.[wxWindow]?.aggregates?.[v] || null)
      }))
    : [];

  // --- detection evidence --------------------------------------------------- //
  $: detRows = hist?.entity?.type === 'pixel'
    ? (hist.observations || []).filter((o: any) => o.detection?.patch_valid)
    : [];
  $: fieldRegions = hist?.entity?.type === 'field'
    ? (hist.dates || []).flatMap((d: any) => (d.anomaly_regions || []).map((r: any) => ({ ...r, date: d.date })))
    : [];

  // --- annotations ---------------------------------------------------------- //
  async function toggleAnnot(a: any) {
    if (expandedAnnot === a.id) { expandedAnnot = null; annotDetail = null; return; }
    expandedAnnot = a.id;
    try { annotDetail = await api.annotation(a.id, true); }
    catch { annotDetail = null; }
  }

  async function submitAnnotation() {
    if (!hist) { formMsg = 'Select a pixel or field first.'; return; }
    formMsg = '';
    const payload: Record<string, any> = {
      label: form.label,
      annotator: form.annotator || 'anonymous',
      confidence: form.confidence,
      notes: form.notes || undefined
    };
    if (form.cause) payload.cause = form.cause;   // optional, never mandatory
    if (form.scope === 'single') {
      payload.date_start = form.dateStart || undefined;
      payload.date_end = form.dateStart || undefined;
    } else if (form.scope === 'interval') {
      payload.date_start = form.dateStart || undefined;
      payload.date_end = form.dateEnd || undefined;
    }
    if (hist.entity?.type === 'pixel') {
      payload.entity_type = 'pixel';
      payload.lon = hist.entity.lon;
      payload.lat = hist.entity.lat;
      const obs = (hist.observations || []).filter((o: any) => o.in_scene !== false);
      const last = obs[obs.length - 1];
      if (last) {
        payload.pixel_row = last.row; payload.pixel_col = last.col;
        payload.field_id = last.field_id || undefined;
      }
    } else {
      payload.entity_type = 'field';
      payload.field_id = hist.entity.field_id;
    }
    try {
      const created = await api.createAnnotation(payload);
      formMsg = `Annotation ${created.id} saved (revision ${created.current_revision}).`;
      await reload();
    } catch (e: any) {
      formMsg = `Failed: ${e.message}`;
    }
  }

  async function exportPixels() {
    if (!hist) return;
    exporting = true; exportMsg = '';
    try {
      const d = latestInSceneDate(hist);
      if (!d) { exportMsg = 'No in-scene date to export.'; return; }
      const res = await api.exportPixels({
        date: d,
        field_id: hist.entity?.type === 'field' ? hist.entity.field_id : (selectedField || undefined),
        max_pixels: 20000
      });
      exportMsg = `${res.exported_rows} rows exported${res.truncated ? ' (TRUNCATED at max_pixels)' : ''} — labels only where expert annotations exist.`;
      window.open(res.download_url, '_blank');
    } catch (e: any) {
      exportMsg = `Export failed: ${e.message}`;
    } finally { exporting = false; }
  }

  function scopeText(a: any): string {
    if (!a.date_start && !a.date_end) return 'full history';
    if (a.date_start === a.date_end) return a.date_start;
    return `${a.date_start || '…'} → ${a.date_end || '…'}`;
  }
</script>

<div class="h-[calc(100vh_-_7.5rem)] flex flex-col">
  <!-- toolbar -->
  <div class="flex items-center gap-3 px-3 py-2 border-b border-border flex-wrap">
    <div class="flex rounded-md overflow-hidden border border-border">
      <button class="px-3 py-1.5 text-xs {mode === 'pixel' ? 'bg-accent/20 text-accent' : 'bg-panel text-dim'}"
              on:click={() => (mode = 'pixel')}>◎ pixel click</button>
      <button class="px-3 py-1.5 text-xs {mode === 'field' ? 'bg-accent/20 text-accent' : 'bg-panel text-dim'}"
              on:click={() => (mode = 'field')}>⬡ field select</button>
    </div>
    <select class="input text-xs py-1.5" bind:value={layer}>
      {#each LAYERS as l}<option value={l.id}>{l.label}</option>{/each}
    </select>
    <select class="input text-xs py-1.5" bind:value={date}>
      {#each scenes as s}<option value={s.date}>{s.date}</option>{/each}
    </select>
    <label class="text-xs text-dim flex items-center gap-1">
      <input type="checkbox" bind:checked={includeWeather} on:change={reload} /> weather
    </label>
    <label class="text-xs text-dim flex items-center gap-1">
      <input type="checkbox" bind:checked={includeDetection} on:change={reload} /> detection evidence
    </label>
    <span class="text-[11px] text-dim">
      {mode === 'pixel' ? 'Click any point — exact pixel via inverse affine.' : 'Click a field polygon — valid pixels only.'}
    </span>
  </div>

  <div class="flex-1 flex min-h-0">
    <!-- map -->
    <div class="w-[46%] min-w-[340px] relative p-2">
      <MapView
        {date} {layer} {fieldsGeo} {sceneBounds}
        selectedField={selectedField}
        on:inspect={onMapInspect}
        on:selectField={onSelectField}
      />
      {#if hist?.entity?.type === 'pixel'}
        <div class="absolute bottom-4 left-4 chip bg-bg/90 border border-border text-[10px] font-mono">
          pixel lon {hist.entity.lon.toFixed(5)} lat {hist.entity.lat.toFixed(5)}
        </div>
      {/if}
    </div>

    <!-- evidence panel -->
    <div class="flex-1 overflow-y-auto p-3 space-y-3 min-w-0">
      {#if error}<div class="panel border-warn/40 text-warn text-xs p-2">{error}</div>{/if}
      {#if loading}<div class="text-xs text-dim animate-pulse">loading full timeline…</div>{/if}

      {#if !hist && !loading}
        <div class="panel p-4 text-sm text-dim">
          <div class="font-semibold text-txt mb-1">Expert Inspection</div>
          Select a <span class="text-accent">pixel</span> or a <span class="text-accent">field</span> on the map.
          The panel then shows every observation across the historical timeline — spectral bands,
          derived indices, LST, QA validity, weather (reanalysis) and detection evidence —
          with explicit gaps for missing data. Nothing is interpolated; anomaly scores are
          statistical deviations, <span class="text-warn">not verified stress labels</span>.
        </div>
      {:else if hist}
        <!-- entity header -->
        <div class="panel p-3">
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <div>
              <div class="font-semibold text-sm">
                {#if hist.entity.type === 'pixel'}
                  Pixel @ ({hist.entity.lon.toFixed(5)}, {hist.entity.lat.toFixed(5)})
                  {#if selectedField}<span class="text-dim">· field {selectedField}</span>{/if}
                {:else}
                  Field {hist.entity.field_id}
                  <span class="text-dim">· {fmt(hist.entity.area_ha, 1)} ha</span>
                {/if}
              </div>
              <div class="text-[11px] text-dim font-mono mt-0.5">
                {hist.n_dates} dates · {hist.entity.type === 'pixel' ? `${hist.n_in_scene} in scene` : 'valid-pixel aggregates'}
                · {hist.provenance.coordinate_method || hist.provenance.aggregation}
                · dataset {hist.provenance.dataset_version} · features {hist.provenance.feature_version}
              </div>
            </div>
            <button class="btn text-xs" on:click={exportPixels} disabled={exporting}>
              {exporting ? 'exporting…' : '⭳ export pixels CSV'}
            </button>
          </div>
          {#if exportMsg}<div class="text-[11px] text-dim mt-1">{exportMsg}</div>{/if}
          <div class="text-[11px] text-warn/90 mt-1">{hist.note}</div>
        </div>

        <!-- variable toggles -->
        <div class="panel p-2.5">
          <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">spectral bands (calibrated)</div>
          <div class="flex flex-wrap gap-1 mb-2">
            {#each BAND_VARS as v}
              <button class="chip text-[11px] {activeVars.includes(v) ? 'border-accent/50 text-accent bg-accent/10' : 'border-border text-dim'}"
                      on:click={() => toggleVar(v)}>{v.toUpperCase()}</button>
            {/each}
          </div>
          <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">derived indices (registry v{hist.variables?.ndvi?.version || '2'})</div>
          <div class="flex flex-wrap gap-1">
            {#each INDEX_VARS as v}
              <button class="chip text-[11px] {activeVars.includes(v) ? 'border-accent/50 text-accent bg-accent/10' : 'border-border text-dim'}"
                      on:click={() => toggleVar(v)}
                      title={hist.variables?.[v]?.formula || ''}>{v.toUpperCase()}</button>
            {/each}
          </div>
        </div>

        <!-- charts -->
        <div class="grid grid-cols-1 xl:grid-cols-2 gap-2">
          {#each activeVars as v}
            <SeriesChart
              label={v.toUpperCase() + (hist.variables?.[v]?.kind === 'derived_index' ? ` · ${hist.variables[v].formula || ''}` : '')}
              unit={unitFor(v)}
              color={VAR_COLORS[v] || '#35d0a5'}
              points={pointsFor(v)}
            />
          {/each}
        </div>

        <!-- per-date observation table (QA + validity) -->
        <div class="panel p-2.5 overflow-x-auto">
          <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">
            observations per date {hist.entity.type === 'field' ? '(valid pixels only)' : '(raw + QA)'}
          </div>
          <table class="w-full text-[11px] font-mono">
            <thead>
              <tr class="text-dim text-left">
                <th class="pr-2">date</th>
                {#if hist.entity.type === 'pixel'}
                  <th class="pr-2">row/col</th><th class="pr-2">QA</th><th class="pr-2">valid</th>
                {:else}
                  <th class="pr-2">field px</th><th class="pr-2">valid px</th><th class="pr-2">fraction</th>
                {/if}
                {#each activeVars.slice(0, 4) as v}<th class="pr-2">{v}</th>{/each}
              </tr>
            </thead>
            <tbody>
              {#if hist.entity.type === 'pixel'}
                {#each hist.observations as o}
                  <tr class="border-t border-border/60 {o.observation_valid === false ? 'text-warn/80' : ''}">
                    <td class="pr-2">{o.date}</td>
                    <td class="pr-2">{o.in_scene === false ? '—' : `${o.row}/${o.col}`}</td>
                    <td class="pr-2" title={JSON.stringify(o.qa?.flags || o.qa?.class || '')}>
                      {o.in_scene === false ? 'out' : (o.qa?.convention === 'demo_categorical' || o.qa?.convention === 'sentinel2_scl'
                        ? `cls ${o.qa?.class ?? '—'}` : (o.qa?.raw ?? '—'))}
                    </td>
                    <td class="pr-2">{o.in_scene === false ? '—' : (o.observation_valid ? '✓' : '✗')}</td>
                    {#each activeVars.slice(0, 4) as v}
                      <td class="pr-2">{o.in_scene === false ? '—' : fmt(o.values?.[v], 4)}</td>
                    {/each}
                  </tr>
                {/each}
              {:else}
                {#each hist.dates as d}
                  <tr class="border-t border-border/60">
                    <td class="pr-2">{d.date}</td>
                    <td class="pr-2">{d.n_field_pixels}</td>
                    <td class="pr-2">{d.n_valid_pixels}</td>
                    <td class="pr-2">{fmt(d.valid_fraction, 3)}</td>
                    {#each activeVars.slice(0, 4) as v}
                      {@const p = fieldStat(v, d.date)}
                      <td class="pr-2" title={p?.reason || ''}>{p?.stats ? fmt(p.stats.mean, 4) : '—'}</td>
                    {/each}
                  </tr>
                {/each}
              {/if}
            </tbody>
          </table>
        </div>

        <!-- weather strip -->
        <div class="panel p-2.5">
          <div class="flex items-center justify-between mb-1.5">
            <div class="text-[10px] uppercase tracking-wider text-dim">weather (Open-Meteo)</div>
            {#if wx?.available}
              <div class="flex gap-1">
                {#each Object.keys(wx.aggregates_by_date?.[Object.keys(wx.aggregates_by_date)[0]]?.windows || { '0': 1, '7': 1 }) as w}
                  <button class="chip text-[10px] {wxWindow === w ? 'border-accent/50 text-accent' : 'border-border text-dim'}"
                          on:click={() => (wxWindow = w)}> antecedent {w}d</button>
                {/each}
              </div>
            {/if}
          </div>
          {#if wx?.available}
            <div class="text-[10px] text-warn/80 mb-1.5">
              ⚠ reanalysis (model-derived) — not field measurements. {wx.disclaimer || ''}
            </div>
            <table class="w-full text-[11px] font-mono">
              <thead>
                <tr class="text-dim text-left">
                  <th class="pr-2">acq. date</th>
                  {#each WX_VARS as v}<th class="pr-2" title={`rule per variable; window ${wxWindow}d`}>{v.replace('_2m', '').replace('et0_fao_', 'ET0 ')}</th>{/each}
                </tr>
              </thead>
              <tbody>
                {#each wxRows as row}
                  <tr class="border-t border-border/60">
                    <td class="pr-2">{row.date}</td>
                    {#each row.cells as c}
                      <td class="pr-2" title={c ? `${c.rule}, ${c.n_obs}/${c.n_dates} obs` : 'unavailable'}>
                        {c?.value != null ? fmt(c.value, c.rule === 'sum' ? 1 : 2) : '—'}
                        {#if c && c.n_obs < c.n_dates}<span class="text-warn/70">*</span>{/if}
                      </td>
                    {/each}
                  </tr>
                {/each}
              </tbody>
            </table>
            <div class="text-[10px] text-dim mt-1">* partial window (n_obs &lt; n_dates) — never padded or interpolated.</div>
          {:else}
            <div class="text-[11px] text-dim">
              weather unavailable ({wx?.reason || 'unknown'}) — observations shown without meteorological context.
            </div>
          {/if}
        </div>

        <!-- detection evidence -->
        <div class="panel p-2.5">
          <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">
            anomaly evidence {hist.detection ? `· ${hist.detection.granularity || ''} · ${hist.detection.engine}` : ''}
          </div>
          <div class="text-[11px] text-warn/90 mb-2">
            Statistical deviation scores — NOT verified stress labels and NOT causal explanations.
            Granularity: pixel observations vs. patch-level method scores as declared per row.
          </div>
          {#if hist.entity.type === 'pixel'}
            {#if detRows.length === 0}
              <div class="text-[11px] text-dim">no patch evidence for this pixel {includeDetection ? '' : '(detection evidence toggled off)'}</div>
            {:else}
              <table class="w-full text-[11px] font-mono">
                <thead><tr class="text-dim text-left">
                  <th class="pr-2">date</th><th class="pr-2">granularity</th><th class="pr-2">ensemble rank</th>
                  <th class="pr-2">support</th><th class="pr-2">agreement</th><th class="pr-2">flagged</th><th>method ranks</th>
                </tr></thead>
                <tbody>
                  {#each detRows as o}
                    <tr class="border-t border-border/60">
                      <td class="pr-2">{o.date}</td>
                      <td class="pr-2">{o.detection.granularity}</td>
                      <td class="pr-2">{fmt(o.detection.ensemble_rank, 3)}</td>
                      <td class="pr-2">{fmt(o.detection.support_rank, 3)}</td>
                      <td class="pr-2">{o.detection.method_agreement}/{Object.keys(o.detection.method_ranks || {}).length}</td>
                      <td class="pr-2">{o.detection.flagged ? '⚑' : '·'}</td>
                      <td class="text-dim">
                        {#each Object.entries(o.detection.method_ranks || {}) as [m, r]}
                          <span class="mr-2">{m.replace('_', ' ')}: {fmt(r, 3)}</span>
                        {/each}
                      </td>
                    </tr>
                  {/each}
                </tbody>
              </table>
            {/if}
          {:else}
            {#if fieldRegions.length === 0}
              <div class="text-[11px] text-dim">no anomaly regions intersect this field {includeDetection ? '' : '(detection evidence toggled off)'}</div>
            {:else}
              <table class="w-full text-[11px] font-mono">
                <thead><tr class="text-dim text-left">
                  <th class="pr-2">date</th><th class="pr-2">type</th><th class="pr-2">score</th>
                  <th class="pr-2">confidence</th><th class="pr-2">persistence</th><th>note</th>
                </tr></thead>
                <tbody>
                  {#each fieldRegions as r}
                    <tr class="border-t border-border/60">
                      <td class="pr-2">{r.date}</td>
                      <td class="pr-2">{(r.anomaly_type || '').replace(/_/g, ' ')}</td>
                      <td class="pr-2">{fmt(r.score, 3)}</td>
                      <td class="pr-2">{fmt(r.confidence, 2)}</td>
                      <td class="pr-2">{r.persistence ?? '—'}</td>
                      <td class="text-dim">region-level statistical evidence</td>
                    </tr>
                  {/each}
                </tbody>
              </table>
            {/if}
            {#if hist.tracklets?.length}
              <div class="text-[11px] text-dim mt-1.5">
                {hist.tracklets.length} tracked region(s) with multi-date persistence for this field.
              </div>
            {/if}
          {/if}
        </div>

        <!-- annotations -->
        <div class="panel p-2.5">
          <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">
            expert annotations for this {hist.entity.type} ({hist.annotations?.length || 0})
          </div>
          {#if hist.annotations?.length}
            <div class="space-y-1 mb-3">
              {#each hist.annotations as a}
                <div class="border border-border rounded-md p-2">
                  <button class="w-full text-left flex items-center gap-2 text-[11px] flex-wrap" on:click={() => toggleAnnot(a)}>
                    <span class="chip" style="background:{LABEL_COLORS[a.label] || '#475569'}22; color:{LABEL_COLORS[a.label] || '#94a3b8'}; border-color:{LABEL_COLORS[a.label] || '#475569'}55">
                      {LABEL_TEXT[a.label] || a.label}
                    </span>
                    {#if a.cause}<span class="text-dim">cause: {a.cause.replace(/_/g, ' ')}</span>{/if}
                    <span class="text-dim">{a.entity_type} · {scopeText(a)} · conf {fmt(a.confidence, 2)}</span>
                    <span style="color:{STATUS_COLORS[a.status] || '#94a3b8'}">● {a.status}</span>
                    <span class="text-dim">by {a.annotator} · rev {a.current_revision}</span>
                    <span class="text-dim ml-auto">{expandedAnnot === a.id ? '▾' : '▸'}</span>
                  </button>
                  {#if a.notes}<div class="text-[11px] text-dim mt-1">“{a.notes}”</div>{/if}
                  {#if expandedAnnot === a.id && annotDetail}
                    <div class="mt-2 border-t border-border/60 pt-1.5 text-[10px] font-mono text-dim space-y-0.5">
                      <div>id {annotDetail.id} · created {annotDetail.created_at} · updated {annotDetail.updated_at}</div>
                      <div>dataset {annotDetail.dataset_version} · features {annotDetail.feature_version}
                        {#if annotDetail.pixel_row != null}· pixel {annotDetail.pixel_row}/{annotDetail.pixel_col}{/if}
                        {#if annotDetail.field_id}· field {annotDetail.field_id}{/if}</div>
                      {#each annotDetail.revisions || [] as rev}
                        <div class="pt-0.5">rev {rev.revision} · {rev.created_at} · {rev.editor}
                          {#if rev.comment}· “{rev.comment}”{/if}
                          · label {rev.payload?.label}{#if rev.payload?.cause} · cause {rev.payload.cause}{/if}</div>
                      {/each}
                      <a class="text-accent" href="/annotations">open in Annotation Management →</a>
                    </div>
                  {/if}
                </div>
              {/each}
            </div>
          {:else}
            <div class="text-[11px] text-dim mb-3">
              No expert annotations yet — pixel/field labels exist ONLY when created here by an expert
              (detection never produces labels).
            </div>
          {/if}

          <!-- annotation form -->
          <div class="border border-border rounded-md p-2.5 space-y-2">
            <div class="text-[10px] uppercase tracking-wider text-dim">annotate this {hist.entity?.type}</div>
            <div class="flex flex-wrap gap-2 items-center">
              <select class="input text-xs py-1" bind:value={form.label}>
                {#each taxonomy.labels as l}<option value={l}>{LABEL_TEXT[l] || l}</option>{/each}
              </select>
              <select class="input text-xs py-1" bind:value={form.cause}>
                <option value="">cause (optional)</option>
                {#each taxonomy.causes as c}<option value={c}>{c.replace(/_/g, ' ')}</option>{/each}
              </select>
              <label class="text-[11px] text-dim flex items-center gap-1">
                confidence <input type="number" min="0" max="1" step="0.05" class="input w-16 text-xs py-1" bind:value={form.confidence} />
              </label>
              <input class="input text-xs py-1 w-28" placeholder="annotator id" bind:value={form.annotator} />
            </div>
            <div class="flex flex-wrap gap-2 items-center">
              <select class="input text-xs py-1" bind:value={form.scope}>
                <option value="single">single acquisition date</option>
                <option value="interval">date interval</option>
                <option value="full">entire history</option>
              </select>
              {#if form.scope !== 'full'}
                <input type="date" class="input text-xs py-1" bind:value={form.dateStart} />
                {#if form.scope === 'interval'}
                  <span class="text-dim text-xs">→</span>
                  <input type="date" class="input text-xs py-1" bind:value={form.dateEnd} />
                {/if}
              {/if}
            </div>
            <textarea class="input text-xs w-full" rows="2" placeholder="notes / evidence references (optional)" bind:value={form.notes}></textarea>
            <div class="flex items-center gap-3">
              <button class="btn text-xs" on:click={submitAnnotation}>save annotation</button>
              {#if formMsg}<span class="text-[11px] text-dim">{formMsg}</span>{/if}
            </div>
            <div class="text-[10px] text-dim">
              Labels are observational interpretations, never causal diagnoses; the cause field is optional
              and stored separately. Field annotations do NOT propagate to pixels (scope is always declared).
            </div>
          </div>
        </div>
      {/if}
    </div>
  </div>
</div>
