<script lang="ts">
  import { onMount } from 'svelte';
  import MapView from '$lib/components/MapView.svelte';
  import PaginationBar from '$lib/components/PaginationBar.svelte';
  import { api, TYPE_COLORS, fmt, typeKey } from '$lib/api';
  import { locale, t, msg, dynamicKey } from '$lib/i18n';
  import { providerProvenance } from '$lib/provider';
  import { extractYears, formatMapErrorNotice, matchesYearAndSearch, paginateSlice } from '$lib/expertUtils';

  const LAYERS = [
    { id: 'rgb', key: 'layers.rgb' },
    { id: 'false_color', key: 'layers.falseColor' },
    { id: 'ndvi', key: 'layers.ndvi' },
    { id: 'ndmi', key: 'layers.ndmi' },
    { id: 'ndre', key: 'layers.ndre' },
    { id: 'lst', key: 'layers.lstShort' },
    { id: 'fmask', key: 'layers.fmask' },
    { id: 'vv', key: 'layers.vv' },
    { id: 'vh', key: 'layers.vh' },
    { id: 'vh_vv', key: 'layers.vhVv' },
    { id: 's1_rgb', key: 'layers.s1Rgb' },
    { id: 'anomaly', key: 'layers.anomalyShort' }
  ] as const;

  const TYPES = ['spectral_anomaly', 'ndvi_trend_deviation', 'spatial_anomaly', 'persistent_anomaly', 'uncertain_observation'];

  let configured = true;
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
  let allAnomalies: any[] = [];
  let crossDateLoaded = false;
  let crossDateLoadFailed = false;
  let selectedAnomaly: any = null;
  /** WGS84 only — the projected raster.bounds never reaches MapLibre. */
  let sceneBounds: [number, number, number, number] | null = null;
  let boundsNotice = '';
  let mapNotice = '';
  let compareDate = '';
  let showCompare = false;
  let running = false;
  let runMsg = '';
  let error = '';
  let showEmptyDates = false;
  let crossYear = 'all';
  let crossSearch = '';
  let crossPage = 1;

  onMount(async () => {
    try {
      const [sc, fl, an] = await Promise.all([api.scenes(), api.fields(), api.anomalies()]);
      configured = sc.configured !== false;
      scenes = sc.scenes || [];
      fields = fl.fields || [];
      anomalies = an.anomalies || [];
      allAnomalies = an.anomalies || [];
      crossDateLoaded = true;
      const latestWithRegions = [...scenes].reverse().find((s) => allAnomalies.some((a) => a.date === s.date));
      date = latestWithRegions?.date || scenes[scenes.length - 1]?.date || '';
      compareDate = scenes[Math.max(0, scenes.length - 2)]?.date || '';
      const wgs = scenes[0]?.raster?.bounds_wgs84;
      sceneBounds = Array.isArray(wgs) && wgs.length === 4 && wgs.every((n: any) => Number.isFinite(Number(n)))
        ? (wgs.map(Number) as [number, number, number, number])
        : null;
      boundsNotice = sceneBounds ? '' : msg('map.boundsUnavailable');
      fieldsGeo = {
        type: 'FeatureCollection',
        features: fields.map((f) => ({ type: 'Feature', properties: { id: f.id, area_ha: f.area_ha }, geometry: f.geometry }))
      };
      refreshAnomalies();
    } catch (e: any) {
      error = e.message;
      crossDateLoadFailed = true;
      crossDateLoaded = true;
    }
  });

  $: if ($locale) boundsNotice = sceneBounds ? '' : msg('map.boundsUnavailable');

  async function refreshAnomalies() {
    if (!date) return;
    try {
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
    } catch { /* keep the previous collection rather than showing stale labels */ }
  }

  async function selectDate() {
    selectedAnomaly = null;
    await refreshAnomalies();
  }

  async function inspectCrossDateRegion(region: any) {
    date = region.date;
    selectedAnomaly = region;
    selectedField = region.field_id || null;
    fieldInfo = selectedField ? fields.find((f) => f.id === selectedField) || null : null;
    await refreshAnomalies();
  }

  async function onSelectField(id: string) {
    selectedField = id;
    fieldInfo = fields.find((f) => f.id === id) || null;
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
      runMsg = msg('workspace.selectFieldFirst');
      return;
    }
    running = true;
    runMsg = '';
    // The agent request text is the user's investigation intent; it is sent
    // verbatim in English (the tool contract is English) and never translated.
    const req = selectedAnomaly
      ? `Explain the flagged region ${selectedAnomaly.id} in field ${selectedAnomaly.field_id || selectedField}`
      : `Investigate field ${selectedField} for anomalies`;
    try {
      const res = await api.investigate(req, true);
      runMsg = msg('workspace.jobQueued', { id: res.job_id });
    } catch (e: any) {
      runMsg = msg('workspace.failed', { error: e.message });
    } finally {
      running = false;
    }
  }

  function onMapError(ev: CustomEvent) {
    mapNotice = formatMapErrorNotice(ev.detail, msg);
  }

  $: fieldAnomalies = anomalies.filter((a) => !selectedField || a.field_id === selectedField);
  $: allCrossDateGroups = scenes.map((scene) => ({
    date: scene.date,
    regions: allAnomalies.filter((region) => region.date === scene.date)
  }));
  $: crossYears = extractYears(scenes);
  $: nonEmptyCrossCount = allCrossDateGroups.filter((g) => g.regions.length > 0).length;
  $: emptyCrossCount = allCrossDateGroups.length - nonEmptyCrossCount;
  $: filteredCrossDateGroups = allCrossDateGroups.filter((g) => {
    if (!showEmptyDates && g.regions.length === 0) return false;
    return matchesYearAndSearch(g.date, crossYear, crossSearch);
  });
  $: pagedCrossDateGroups = paginateSlice(filteredCrossDateGroups, crossPage, 8);
  $: layerLabel = msg(LAYERS.find((l) => l.id === layer)?.key || 'layers.ndvi');

  $: mapLocale = $locale === 'fa'
    ? { 'NavigationControl.ZoomIn': 'بزرگ‌نمایی', 'NavigationControl.ZoomOut': 'کوچک‌نمایی', 'ScaleControl.Meters': 'متر', 'ScaleControl.Kilometers': 'کیلومتر' }
    : { 'NavigationControl.ZoomIn': 'Zoom in', 'NavigationControl.ZoomOut': 'Zoom out', 'ScaleControl.Meters': 'm', 'ScaleControl.Kilometers': 'km' };
</script>

<div class="min-h-[calc(100vh_-_7.5rem)] lg:h-[calc(100vh_-_7.5rem)] flex flex-col">
  <div class="flex-1 flex flex-col lg:flex-row min-h-0">
    <!-- start panel: layer controls -->
    <aside class="w-full lg:w-64 shrink-0 border-b lg:border-b-0 lg:border-e border-border bg-panel/60 p-3 space-y-4 overflow-y-auto">
      <div>
        <div class="label">{$t('workspace.acquisitionDate')}</div>
        <select class="input w-full font-mono text-xs" bind:value={date} on:change={selectDate}>
          {#each scenes as s}
            <option value={s.date}>
              {s.date}{s.sensor ? ` [${s.sensor}]` : ''}{s.quality?.flag && s.quality.flag !== 'good' && s.quality.flag !== 'clear' ? ` ⚠ ${s.quality.flag}` : ''}
            </option>
          {/each}
        </select>
      </div>

      <div>
        <div class="label">{$t('workspace.layers')}</div>
        <div class="space-y-1">
          {#each LAYERS as l}
            <label class="flex items-center gap-2 px-2 py-1.5 rounded text-xs cursor-pointer
              {layer === l.id ? 'bg-accent/12 text-accent' : 'text-dim hover:bg-panel2'}">
              <input type="radio" name="layer" value={l.id} bind:group={layer} class="accent-accent" />
              {$t(l.key)}
            </label>
          {/each}
        </div>
      </div>

      <div>
        <div class="label">{$t('workspace.anomalyLegend')}</div>
        <div class="space-y-1.5">
          {#each TYPES as k}
            <div class="flex items-center gap-2 text-[11px] text-dim">
              <span class="w-3 h-3 rounded-sm border" style="background:{TYPE_COLORS[k]}55; border-color:{TYPE_COLORS[k]}"></span>
              {$t(dynamicKey(typeKey(k)))}
            </div>
          {/each}
        </div>
      </div>

      <div class="border-t border-border pt-3 space-y-2">
        <div class="label">{$t('workspace.compare')}</div>
        <label class="flex items-center gap-2 text-xs text-dim cursor-pointer">
          <input type="checkbox" bind:checked={showCompare} class="accent-accent" />
          {$t('workspace.beforeAfter')}
        </label>
        {#if showCompare}
          <select class="input w-full font-mono text-xs" bind:value={compareDate}>
            {#each scenes as s}
              <option value={s.date}>{s.date}</option>
            {/each}
          </select>
          <div class="text-[10px] text-dim" dir="ltr">
            {$t('workspace.beforeDate', { date: compareDate })} · {$t('workspace.afterDate', { date })}
          </div>
        {/if}
      </div>

      <div class="border-t border-border pt-3 space-y-2">
        <div class="flex items-center justify-between gap-1">
          <div class="label mb-0">{$t('workspace.crossDateRegions')}</div>
          {#if emptyCrossCount > 0}
            <button
              class="text-[10px] text-accent hover:underline"
              on:click={() => { showEmptyDates = !showEmptyDates; crossPage = 1; }}
            >
              {showEmptyDates ? $t('workspace.hideEmptyDates', { count: nonEmptyCrossCount }) : $t('workspace.showEmptyDates', { count: emptyCrossCount })}
            </button>
          {/if}
        </div>
        <div class="text-[10px] text-dim">{$t('workspace.crossDateHint')}</div>
        {#if crossDateLoaded && !crossDateLoadFailed && allCrossDateGroups.length > 0}
          <div class="flex gap-1">
            {#if crossYears.length > 1}
              <select class="input text-[10px] py-1 px-1.5" bind:value={crossYear} on:change={() => (crossPage = 1)} aria-label={$t('common.yearLabel')}>
                <option value="all">{$t('common.allYears')}</option>
                {#each crossYears as y}<option value={y}>{y}</option>{/each}
              </select>
            {/if}
            <input
              class="input text-[10px] py-1 px-2 flex-1 min-w-0"
              placeholder={$t('common.searchDatePlaceholder')}
              bind:value={crossSearch}
              on:input={() => (crossPage = 1)}
            />
          </div>
        {/if}
        {#if !crossDateLoaded}
          <div class="text-[11px] text-dim animate-pulse">{$t('workspace.crossDateLoading')}</div>
        {:else if crossDateLoadFailed}
          <div class="text-[11px] text-warn">{$t('workspace.crossDateUnavailable')}</div>
        {:else}
          <div class="space-y-1.5">
            {#each pagedCrossDateGroups.rows as group (group.date)}
              <div class="rounded border border-border bg-bg/60">
                <button class="w-full flex items-center justify-between px-2 py-1 text-[11px] hover:text-accent"
                        aria-label={$t('workspace.crossDateSelect', { date: group.date })}
                        on:click={() => { date = group.date; selectDate(); }}>
                  <span class="font-mono">{group.date}</span>
                  <span class="text-dim">{group.regions.length}</span>
                </button>
                {#if group.regions.length}
                  <div class="border-t border-border/60 p-1 space-y-1">
                    {#each group.regions as region (region.id)}
                      <button class="w-full text-start px-1.5 py-1 rounded text-[10px] hover:bg-panel2
                                      {selectedAnomaly?.id === region.id ? 'bg-accent/10 text-accent' : 'text-dim'}"
                              on:click={() => inspectCrossDateRegion(region)}>
                        <span class="inline-block w-2 h-2 rounded-sm me-1" style="background:{TYPE_COLORS[region.anomaly_type] || '#94a3b8'}"></span>
                        <span class="font-mono">{region.id}</span>
                        <span> · {region.field_id || '—'}</span>
                      </button>
                    {/each}
                  </div>
                {:else}
                  <div class="border-t border-border/60 px-2 py-1 text-[10px] text-dim">{$t('workspace.crossDateNoRegions')}</div>
                {/if}
              </div>
            {:else}
              <div class="text-[11px] text-dim">{$t('workspace.noFlagged')}</div>
            {/each}
          </div>
          <PaginationBar
            page={pagedCrossDateGroups.page}
            totalPages={pagedCrossDateGroups.totalPages}
            startIdx={pagedCrossDateGroups.startIdx}
            endIdx={pagedCrossDateGroups.endIdx}
            total={pagedCrossDateGroups.total}
            on:change={(e) => (crossPage = e.detail)}
          />
        {/if}
      </div>

      <div class="border-t border-border pt-3">
        <div class="label">{$t('workspace.regionsOnDate')}</div>
        <div class="space-y-1">
          {#each fieldAnomalies.slice(0, 8) as a}
            <button
              class="w-full text-start px-2 py-1.5 rounded text-[11px] border transition-colors
                {selectedAnomaly?.id === a.id ? 'border-accent bg-accent/10' : 'border-border hover:border-dim/50'}"
              on:click={() => (selectedAnomaly = a)}
            >
              <span class="inline-block w-2 h-2 rounded-sm me-1.5" style="background:{TYPE_COLORS[a.anomaly_type]}"></span>
              <span class="font-mono">{a.id}</span>
              <span class="text-dim"> · {a.field_id || '—'}</span>
            </button>
          {:else}
            <div class="text-[11px] text-dim">{$t('workspace.noRegionsDate')}</div>
          {/each}
        </div>
      </div>
    </aside>

    <!-- center: map -->
    <div class="flex-1 relative min-w-0 min-h-[340px] lg:min-h-0">
      {#if error}
        <div class="absolute inset-0 flex items-center justify-center text-danger text-sm p-6 text-center">
          {error}
        </div>
      {:else}
        <MapView
          {date} {layer} {fieldsGeo} {anomaliesGeo} {sceneBounds} {selectedField} {mapLocale}
          baselineDate={showCompare ? compareDate : ''}
          on:selectField={(e) => onSelectField(e.detail)}
          on:inspect={onInspect}
          on:selectAnomaly={(e) => (selectedAnomaly = e.detail)}
          on:hoverAnomaly={() => {}}
          on:mapError={onMapError}
        />
      {/if}

      {#if !configured && scenes.length === 0}
        <div class="absolute top-14 start-3 panel px-3 py-2 text-[11px] text-dim bg-bg/90 backdrop-blur max-w-sm flex items-center gap-2">
          <span>{$t('map.unconfiguredHint')}</span>
          <a class="text-accent underline shrink-0" href="/settings">{$t('overview.openSettings')}</a>
        </div>
      {/if}

      {#if boundsNotice}
        <div class="absolute bottom-3 start-3 panel px-3 py-2 text-[11px] text-warn bg-bg/85 backdrop-blur max-w-xs">
          {boundsNotice}
        </div>
      {/if}
      {#if mapNotice}
        <div class="absolute top-14 start-3 panel px-3 py-2 text-[11px] text-warn bg-bg/85 backdrop-blur max-w-sm">
          {mapNotice}
        </div>
      {/if}

      <!-- floating status -->
      <div class="absolute top-3 start-3 panel px-3 py-2 text-[11px] font-mono bg-bg/85 backdrop-blur" dir="ltr">
        {$t('workspace.statusLine', { date, layer: layerLabel, count: anomalies.length })}
      </div>

      <!-- compare previews -->
      {#if showCompare}
        <div class="absolute bottom-4 end-4 flex gap-2 pointer-events-auto">
          {#each [compareDate, date] as cd, i}
            <div class="panel overflow-hidden w-40">
              <div class="px-2 py-1 text-[10px] font-mono bg-bg/80 border-b border-border flex justify-between">
                <span>{i === 0 ? $t('workspace.before') : $t('workspace.after')}</span><span>{cd}</span>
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

    <!-- end panel: inspector -->
    <aside class="w-full lg:w-80 shrink-0 border-t lg:border-t-0 lg:border-s border-border bg-panel/60 overflow-y-auto">
      {#if fieldInfo}
        <div class="p-4 border-b border-border">
          <div class="flex items-center justify-between">
            <h3 class="font-semibold text-sm">{fieldInfo.id}</h3>
            <button class="text-dim hover:text-txt text-xs" aria-label={$t('common.close')} on:click={() => { selectedField = null; fieldInfo = null; }}>✕</button>
          </div>
          <div class="grid grid-cols-2 gap-2 mt-3 text-xs">
            <div class="bg-bg rounded border border-border p-2">
              <div class="text-dim text-[10px] uppercase">{$t('workspace.area')}</div>
              <div class="font-mono">{fmt(fieldInfo.area_ha, 1)} {$t('units.ha')}</div>
            </div>
            <div class="bg-bg rounded border border-border p-2">
              <div class="text-dim text-[10px] uppercase">{$t('workspace.regionsAt', { date })}</div>
              <div class="font-mono">{anomalies.filter((a) => a.field_id === fieldInfo.id).length}</div>
            </div>
          </div>
          <button class="btn-primary w-full justify-center mt-3" disabled={running} on:click={runInvestigation}>
            {running ? $t('workspace.queueing') : $t('workspace.runInvestigation')}
          </button>
          {#if runMsg}<div class="text-[11px] text-accent mt-2">{runMsg}</div>{/if}
        </div>
      {/if}

      {#if selectedAnomaly}
        <div class="p-4 border-b border-border">
          <div class="flex items-center justify-between">
            <h3 class="font-semibold text-sm font-mono">{selectedAnomaly.id}</h3>
            <span class="chip border" style="color:{TYPE_COLORS[selectedAnomaly.anomaly_type]}; border-color:{TYPE_COLORS[selectedAnomaly.anomaly_type]}66; background:{TYPE_COLORS[selectedAnomaly.anomaly_type]}18">
              {$t(dynamicKey(typeKey(selectedAnomaly.anomaly_type)))}
            </span>
          </div>
          <div class="grid grid-cols-2 gap-2 mt-3 text-xs">
            <div class="bg-bg rounded border border-border p-2"><div class="text-dim text-[10px]">{$t('workspace.score')}</div><div class="font-mono">{fmt(selectedAnomaly.score, 3)}</div></div>
            <div class="bg-bg rounded border border-border p-2"><div class="text-dim text-[10px]">{$t('workspace.confidence')}</div><div class="font-mono">{fmt(selectedAnomaly.confidence, 2)}</div></div>
            <div class="bg-bg rounded border border-border p-2"><div class="text-dim text-[10px]">{$t('workspace.persistence')}</div><div class="font-mono">{$t('workspace.persistenceDates', { value: fmt(selectedAnomaly.persistence, 2), count: selectedAnomaly.n_dates })}</div></div>
            <div class="bg-bg rounded border border-border p-2"><div class="text-dim text-[10px]">{$t('workspace.area')}</div><div class="font-mono">{$t('workspace.areaHa', { area: fmt(selectedAnomaly.area_ha, 1) })}</div></div>
          </div>
          {#if selectedAnomaly.notes}
            <!-- Expert/LLM prose is shown verbatim, never translated. -->
            <div class="text-[11px] text-dim mt-2 leading-relaxed">{selectedAnomaly.notes}</div>
          {/if}
          <button class="btn-primary w-full justify-center mt-3" disabled={running} on:click={runInvestigation}>
            {running ? $t('workspace.queueing') : $t('workspace.investigateRegion')}
          </button>
        </div>
      {/if}

      <div class="p-4 border-b border-border">
        <h3 class="font-semibold text-sm mb-1">{$t('workspace.pixelInspector')}</h3>
        <p class="text-[11px] text-dim mb-2">{$t('workspace.clickAnywhere')}</p>
        {#if inspecting}
          <div class="text-[11px] text-dim animate-pulse">{$t('workspace.readingWindow')}</div>
        {:else if inspect}
          {#if inspect.error}
            <div class="text-[11px] text-danger">{inspect.error}</div>
          {:else}
            <div class="text-[11px] text-dim font-mono mb-1.5" dir="ltr">
              {inspect.lat.toFixed(5)}, {inspect.lon.toFixed(5)} · r{inspect.row} c{inspect.col}
              {#if inspect.field_id} · <span class="text-accent">{inspect.field_id}</span>{/if}
            </div>
            <div class="grid grid-cols-2 gap-1 text-[11px] font-mono">
              {#each Object.entries(inspect.values || {}) as [k, v]}
                <div class="flex justify-between bg-bg border border-border rounded px-2 py-1">
                  <span class="text-dim">{k}</span>
                  <span>{v === null ? $t('workspace.nodata') : v}</span>
                </div>
              {/each}
            </div>
            {#if inspect.nearby_anomalies?.length}
              <div class="mt-2 text-[11px]">
                <span class="text-warn">{$t('workspace.nearby')}</span>
                {#each inspect.nearby_anomalies as n}
                  <button class="underline text-dim hover:text-txt" on:click={() => (selectedAnomaly = n)}>{n.id}</button>
                {/each}
              </div>
            {/if}
          {/if}
        {/if}
      </div>

      <div class="p-4">
        <h3 class="font-semibold text-sm mb-2">{$t('workspace.sceneSummary')}</h3>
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
            <div class="text-dim">{$t('workspace.noFlagged')}</div>
          {/each}
        </div>
        <div class="text-[10px] text-dim mt-3 leading-relaxed border-t border-border pt-2">
          {#if $providerProvenance === 'synthetic'}
            {$t('workspace.syntheticDataNote')}
          {:else if $providerProvenance === 'real'}
            {$t('workspace.realDataNote')}
          {:else}
            {$t('workspace.unknownDataNote')}
          {/if}
          {$t('workspace.unsupervisedNote')}
        </div>
      </div>
    </aside>
  </div>
</div>
