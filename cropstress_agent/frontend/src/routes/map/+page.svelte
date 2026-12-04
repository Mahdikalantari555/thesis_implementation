<script lang="ts">
  /**
   * Interactive Map — browse calibrated imagery / index / QA / anomaly layers
   * across dates; click for a single-date readout and deep-link into the
   * Expert Inspection workspace for the full timeline.
   *
   * Geographic rule: MapLibre only ever receives `raster.bounds_wgs84`
   * (EPSG:4326). Projected `raster.bounds`/`raster.crs` stay visible as
   * provenance text and are never passed to the camera or raster source.
   */
  import { onMount } from 'svelte';
  import MapView from '$lib/components/MapView.svelte';
  import { api, fmt } from '$lib/api';
  import { locale, t, msg } from '$lib/i18n';

  const LAYERS = [
    { id: 'rgb', key: 'layers.rgb' },
    { id: 'false_color', key: 'layers.falseColor' },
    { id: 'ndvi', key: 'layers.ndvi' },
    { id: 'savi', key: 'layers.savi' },
    { id: 'ndmi', key: 'layers.ndmi' },
    { id: 'ndwi', key: 'layers.ndwi' },
    { id: 'ndre', key: 'layers.ndre' },
    { id: 'lst', key: 'layers.lst' },
    { id: 'fmask', key: 'layers.fmask' },
    { id: 'vv', key: 'layers.vv' },
    { id: 'vh', key: 'layers.vh' },
    { id: 'vh_vv', key: 'layers.vhVv' },
    { id: 's1_rgb', key: 'layers.s1Rgb' },
    { id: 'anomaly', key: 'layers.anomaly' }
  ] as const;

  const QA_MODES = ['flags_only', 'strict_cloud', 'spatial_outlier_cloud'] as const;

  let scenes: any[] = [];
  let fields: any[] = [];
  let configured = true;
  let fieldsGeo: any = null;
  let anomaliesGeo: any = null;
  let date = '';
  let layer = 'ndvi';
  let qaMode = 'flags_only';
  let selectedField: string | null = null;
  let inspect: any = null;
  let inspecting = false;
  /** WGS84 only — never the projected raster.bounds. */
  let sceneBounds: [number, number, number, number] | null = null;
  let sceneProvenance: { crs: string | null; projected: string | null; wgs84: string | null; error?: string } = {
    crs: null, projected: null, wgs84: null
  };
  let boundsNotice = '';
  let mapNotice = '';
  let error = '';

  const round = (v: number) => Math.round(v * 1e6) / 1e6;

  function applySceneExtent(scene: any) {
    const raster = scene?.raster || {};
    const wgs = raster.bounds_wgs84;
    const validWgs =
      Array.isArray(wgs) && wgs.length === 4 && wgs.every((n: any) => Number.isFinite(Number(n)));
    sceneBounds = validWgs ? (wgs.map(Number) as [number, number, number, number]) : null;
    sceneProvenance = {
      crs: raster.crs || null,
      projected: Array.isArray(raster.bounds) ? `[${raster.bounds.map(round).join(', ')}]` : null,
      wgs84: validWgs ? `[${wgs.map(round).join(', ')}]` : null,
      ...(raster.bounds_wgs84_error ? { error: String(raster.bounds_wgs84_error) } : {})
    };
    // Never invent coordinates: state the absence and let MapView fall back to
    // field/anomaly extents or the neutral world view.
    boundsNotice = validWgs ? '' : msg('map.boundsUnavailable');
    // The scene-level failure reason is provenance, not prose: show the code.
    if (!validWgs && raster.bounds_wgs84_error) {
      boundsNotice += ` (${raster.bounds_wgs84_error})`;
    }
  }

  onMount(async () => {
    try {
      const [sc, fl] = await Promise.all([api.scenes(), api.fields()]);
      configured = sc.configured !== false;
      scenes = sc.scenes || [];
      fields = fl.fields || [];
      date = scenes[scenes.length - 1]?.date || '';
      applySceneExtent(scenes.find((s) => s.date === date) || scenes[0]);
      fieldsGeo = {
        type: 'FeatureCollection',
        features: fields.map((f) => ({
          type: 'Feature', properties: { id: f.id, area_ha: f.area_ha }, geometry: f.geometry
        }))
      };
      await refreshAnomalies();
    } catch (e: any) { error = e.message; }
  });

  // Locale switch must not reload tiles or reset the viewport: only labels
  // recompute (the MapView instance is untouched).
  $: if ($locale) boundsNotice = sceneBounds ? '' : msg('map.boundsUnavailable');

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
      inspect = {
        lon: ev.detail.lon,
        lat: ev.detail.lat,
        data: await api.inspect(date, ev.detail.lon, ev.detail.lat, { qa_mode: qaMode })
      };
    } catch (e: any) {
      inspect = { lon: ev.detail.lon, lat: ev.detail.lat, error: e.message };
    } finally { inspecting = false; }
  }

  function onSelectField(ev: CustomEvent) {
    selectedField = ev.detail;
  }

  function onMapError(ev: CustomEvent) {
    mapNotice = ev.detail?.message ? msg('map.mapError', { message: ev.detail.message }) : '';
  }

  // Localized MapLibre chrome strings (zoom/scale/attribution only; tile math
  // stays LTR and unchanged).
  $: mapLocale = $locale === 'fa'
    ? {
        'NavigationControl.ZoomIn': 'بزرگ‌نمایی',
        'NavigationControl.ZoomOut': 'کوچک‌نمایی',
        'NavigationControl.ResetBearing': 'بازنشانی جهت',
        'ScaleControl.Meters': 'متر',
        'ScaleControl.Kilometers': 'کیلومتر',
        'AttributionControl.ToggleAttribution': 'نمایش یا پنهان‌کردن ارجاع',
        'Map.Title': 'نقشهٔ تعاملی CropStress'
      }
    : {
        'NavigationControl.ZoomIn': 'Zoom in',
        'NavigationControl.ZoomOut': 'Zoom out',
        'NavigationControl.ResetBearing': 'Reset bearing',
        'ScaleControl.Meters': 'm',
        'ScaleControl.Kilometers': 'km',
        'AttributionControl.ToggleAttribution': 'Toggle attribution',
        'Map.Title': 'CropStress interactive map'
      };

  $: field = selectedField ? fields.find((x) => x.id === selectedField) : null;
</script>

<div class="min-h-[calc(100vh_-_7.5rem)] lg:h-[calc(100vh_-_7.5rem)] flex flex-col">
  <div class="flex items-center gap-3 px-3 py-2 border-b border-border flex-wrap">
    <label class="flex items-center gap-1.5">
      <span class="sr-only">{$t('map.layersLabel')}</span>
      <select class="input text-xs py-1.5" bind:value={layer} aria-label={$t('map.layersLabel')}>
        {#each LAYERS as l}<option value={l.id}>{$t(l.key)}</option>{/each}
      </select>
    </label>
    <label class="flex items-center gap-1.5">
      <span class="sr-only">{$t('workspace.acquisitionDate')}</span>
      <select class="input text-xs py-1.5 font-mono" bind:value={date} aria-label={$t('workspace.acquisitionDate')}>
        {#each scenes as s}
          <option value={s.date}>
            {s.date}{s.sensor ? ` [${s.sensor}]` : ''}{s.quality?.flag && s.quality.flag !== 'good' && s.quality.flag !== 'clear' ? ` ⚠ ${s.quality.flag}` : ''}
          </option>
        {/each}
      </select>
    </label>
    <label class="flex items-center gap-1.5">
      <span class="text-[11px] text-dim">{$t('map.qaModeLabel')}</span>
      <select class="input text-xs py-1.5 font-mono" bind:value={qaMode} aria-label={$t('map.qaModeLabel')}>
        {#each QA_MODES as qm}
          <option value={qm}>{$t(`qaModes.${qm}`)}</option>
        {/each}
      </select>
    </label>
    <span class="text-[11px] text-dim">
      {$t('map.clickHint')}
      <a class="text-accent" href="/expert">{$t('map.expertLink')}</a>
    </span>
    {#if error}<span class="text-[11px] text-warn">{error}</span>{/if}
    {#if mapNotice}<span class="text-[11px] text-warn">{mapNotice}</span>{/if}
  </div>

  {#if !configured && scenes.length === 0}
    <div class="mx-3 mt-2 panel p-3 text-xs text-dim flex items-center justify-between gap-3 flex-wrap">
      <span>{$t('map.unconfiguredHint')}</span>
      <a class="btn-primary text-xs" href="/settings">{$t('overview.openSettings')}</a>
    </div>
  {/if}

  <div class="flex-1 flex flex-col lg:flex-row min-h-0">
    <!-- The map keeps a usable height on narrow screens; the inspector stacks
         below it instead of squeezing the canvas to a sliver. -->
    <div class="relative p-2 min-w-0 flex-1 min-h-[340px] lg:min-h-0">
      <MapView
        {date} {layer} {qaMode} {fieldsGeo} {anomaliesGeo} {sceneBounds} {mapLocale}
        selectedField={selectedField}
        on:inspect={onInspect}
        on:selectField={onSelectField}
        on:mapError={onMapError}
      />
    </div>

    <aside class="w-full lg:w-[320px] shrink-0 overflow-y-auto p-3 border-t lg:border-t-0 lg:border-s border-border space-y-2">
      {#if boundsNotice}
        <div class="panel p-2 text-[11px] text-warn">{boundsNotice}</div>
      {/if}

      {#if fieldsGeo}
        <div class="panel p-2.5 space-y-1">
          <div class="text-[10px] uppercase tracking-wider text-dim">{$t('map.sceneBoundsLabel')}</div>
          <div class="text-[10px] font-mono text-dim break-all" dir="ltr">
            {sceneProvenance.crs ? $t('map.provenance', { crs: sceneProvenance.crs, bounds: sceneProvenance.projected || '—' }) : '—'}
          </div>
          <div class="text-[10px] font-mono text-dim break-all" dir="ltr">
            {sceneProvenance.wgs84 ? $t('map.provenanceWgs84', { bounds: sceneProvenance.wgs84 }) : $t('map.worldFallback')}
          </div>
        </div>
      {/if}

      {#if selectedField}
        <div class="panel p-2.5">
          <div class="text-xs font-semibold">{$t('map.fieldTitle', { id: selectedField })}</div>
          <div class="text-[11px] text-dim font-mono">
            {field ? $t('map.fieldMeta', { area: fmt(field.area_ha, 1), crop: field.crop || $t('map.cropUnknown') }) : ''}
          </div>
          <div class="flex gap-2 mt-1.5">
            <a class="btn-ghost text-[11px]" href="/expert?field_id={selectedField}">{$t('map.fullTimeline')}</a>
            <a class="btn-ghost text-[11px]" href="/workspace">{$t('map.anomaliesLink')}</a>
          </div>
        </div>
      {/if}

      {#if inspecting}<div class="text-xs text-dim animate-pulse">{$t('map.readingPixel')}</div>{/if}
      {#if inspect?.error}
        <div class="panel p-2.5 text-[11px] text-warn">{inspect.error}</div>
      {:else if inspect?.data}
        {@const d = inspect.data}
        {@const derivedSet = new Set(d.derived_bands || [])}
        {@const quarantinedKeys = Object.keys(d.quarantined_bands || {})}
        <div class="panel p-2.5 space-y-1.5">
          <div class="flex items-center justify-between gap-2">
            <span class="text-xs font-semibold">{$t('map.pixelReadout', { date })}</span>
            {#if d.sensor}<span class="chip text-[10px] border border-border text-dim font-mono">{d.sensor}</span>{/if}
          </div>
          <div class="text-[10px] font-mono text-dim" dir="ltr">
            {$t('map.rowCol', { row: d.row, col: d.col })} · {$t('map.xy', { x: fmt(d.x, 1), y: fmt(d.y, 1) })} · {d.crs}<br />
            {$t('map.lonLat', { lon: inspect.lon.toFixed(5), lat: inspect.lat.toFixed(5) })}
            {#if d.field_id}{$t('map.fieldInline', { id: d.field_id })}{:else}{$t('map.outsideFields')}{/if}
          </div>
          {#if quarantinedKeys.length}
            <div class="text-[10px] text-warn border border-warn/30 bg-warn/5 rounded px-2 py-1">
              {$t('map.quarantinedNotice', { bands: quarantinedKeys.join(', ') })}
            </div>
          {/if}
          <table class="w-full text-[11px] font-mono">
            {#each Object.entries(d.values || {}) as [k, v]}
              <tr class="border-t border-border/50">
                <td class="py-0.5 text-dim">
                  {k}
                  {#if derivedSet.has(k)}<span class="text-[9px] text-dim/70 ms-1">({$t('map.derivedTag')})</span>{/if}
                </td>
                <td class="py-0.5 text-end">{fmt(v, k === 'lst' || k === 'vv' || k === 'vh' || k === 'vh_vv' ? 2 : 4)}</td>
              </tr>
            {/each}
          </table>
          <div class="text-[10px] font-mono {d.qa?.valid ? 'text-accent' : 'text-warn'}" dir="ltr">
            {$t('map.qa', { convention: d.qa?.convention ?? '—' })} {d.qa?.valid ? $t('map.validObservation') : $t('map.invalidMasked')}
            {#if d.qa?.raw != null} · {$t('map.raw', { value: d.qa.raw })}{/if}
            {#if d.qa?.flags}
              <br />{Object.entries(d.qa.flags).filter(([, on]) => on).map(([k]) => k).join(', ') || $t('map.noFlags')}
            {/if}
          </div>
          <div class="text-[10px] text-dim">{$t('map.calibratedNote')}</div>
          <a class="btn-ghost text-[11px] w-full justify-center"
             href="/expert?lon={inspect.lon}&lat={inspect.lat}">{$t('map.openPixelTimeline')}</a>
        </div>
      {:else}
        <div class="panel p-2.5 text-[11px] text-dim">{$t('map.clickPrompt')}</div>
      {/if}
    </aside>
  </div>
</div>
