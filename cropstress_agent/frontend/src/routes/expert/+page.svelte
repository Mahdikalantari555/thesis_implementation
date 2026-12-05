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
  import PaginationBar from '$lib/components/PaginationBar.svelte';
  import { api, fmt, LABEL_COLORS, STATUS_COLORS, labelKey, statusKey, typeKey } from '$lib/api';
  import { locale, t, msg, dynamicKey } from '$lib/i18n';
  import {
    OPTICAL_LAYERS,
    SAR_LAYERS,
    SAR_VARS,
    sceneCategory,
    extractSceneWgs84Bounds,
    extractYears,
    filterFieldSeriesForVar,
    filterObservationsForVar,
    filterVisibleLayers,
    matchesYearAndSearch,
    paginateSlice,
    resolveLayerForState,
    expandPatchGrid,
    primaryBannerVar,
    formatMapErrorNotice,
    yearOfDate,
    type DataCategory,
    type PatchFootprint,
    type SelectedPixel
  } from '$lib/expertUtils';

  const LAYERS = [
    { id: 'rgb', key: 'layers.rgb' },
    { id: 'false_color', key: 'layers.falseColor' },
    { id: 'ndvi', key: 'layers.ndvi' },
    { id: 'savi', key: 'layers.savi' },
    { id: 'ndmi', key: 'layers.ndmi' },
    { id: 'ndwi', key: 'layers.ndwi' },
    { id: 'ndre', key: 'layers.ndre' },
    { id: 'lst', key: 'layers.lstShort' },
    { id: 'fmask', key: 'layers.fmask' },
    { id: 'vv', key: 'layers.vv' },
    { id: 'vh', key: 'layers.vh' },
    { id: 'vh_vv', key: 'layers.vhVv' },
    { id: 's1_rgb', key: 'layers.s1Rgb' },
    { id: 'anomaly', key: 'layers.anomalyShort' }
  ] as const;

  const QA_MODES = ['flags_only', 'strict_cloud', 'spatial_outlier_cloud'] as const;
  const CROPS = ['sugarcane', 'wheat', 'rice'] as const;

  const OPTICAL_BAND_VARS = [
    'blue', 'green', 'red', 'nir', 'nir_narrow',
    'rededge1', 'rededge2', 'rededge3', 'swir1', 'swir2', 'lst'
  ];
  const OPTICAL_INDEX_VARS = ['ndvi', 'savi', 'ndmi', 'ndwi', 'evi', 'msi', 'ndre'];
  const ALL_VARS = [...OPTICAL_BAND_VARS, ...OPTICAL_INDEX_VARS, ...SAR_VARS];

  const VAR_COLORS: Record<string, string> = {
    blue: '#60a5fa', green: '#4ade80', red: '#f87171', nir: '#c084fc',
    nir_narrow: '#d8b4fe', rededge1: '#fb7185', rededge2: '#f43f5e', rededge3: '#e11d48',
    swir1: '#fbbf24', swir2: '#fb923c', lst: '#f472b6',
    ndvi: '#35d0a5', savi: '#2dd4bf', ndmi: '#38bdf8', ndwi: '#818cf8',
    evi: '#a3e635', msi: '#fca5a5', ndre: '#10b981',
    vv: '#38bdf8', vh: '#a78bfa', vh_vv: '#f59e0b'
  };
  const WX_VARS = ['temperature_2m_mean', 'precipitation_sum', 'relative_humidity_2m_mean',
                   'vpd_kpa', 'et0_fao_evapotranspiration', 'wind_speed_10m_max'];

  let mode: 'pixel' | 'patch' | 'field' = 'pixel';
  let dataCategory: DataCategory = 'all';
  let yearFilter = 'all';
  let configured = true;
  let scenes: any[] = [];
  let allAnomalies: any[] = [];
  let anomaliesLoaded = false;
  let anomaliesLoadFailed = false;
  let fields: any[] = [];
  let fieldsGeo: any = null;
  let date = '';
  let layer = 'ndvi';
  let qaMode = 'flags_only';
  let blind = false;
  /** WGS84 only — projected raster.bounds never reaches MapLibre. */
  let sceneBounds: [number, number, number, number] | null = null;
  let boundsNotice = '';
  let mapNotice = '';
  let selectedField: string | null = null;

  // Progressive disclosure & pagination state (avoid unbounded long data dumps)
  let crossDateOpen = false;
  let sceneSearch = '';
  let sceneFlaggedOnly = false;
  let crossDatePage = 1;
  let obsTableOpen = false;
  let obsFlaggedOnly = false;
  let obsPage = 1;
  let wxTableOpen = false;
  let wxPage = 1;
  let detTableOpen = false;
  let detFlaggedOnly = false;
  let detPage = 1;
  let boundariesShowAll = false;
  let annotPage = 1;

  $: opticalScenes = scenes.filter((s) => sceneCategory(s) === 'optical');
  $: sarScenes = scenes.filter((s) => sceneCategory(s) === 'sar');
  $: availableYears = extractYears(scenes);
  $: filteredScenes = scenes.filter(
    (s) => (dataCategory === 'all' || sceneCategory(s) === dataCategory) && matchesYearAndSearch(s, yearFilter)
  );
  $: activeSceneObj = scenes.find((s) => s.date === date) || null;
  $: visibleLayers = filterVisibleLayers(LAYERS, dataCategory, blind);
  $: layer = resolveLayerForState(layer, dataCategory, activeSceneObj, blind);

  function applySceneExtent(scene: any) {
    if (!scene) {
      sceneBounds = null;
      boundsNotice = '';
      return;
    }
    const { bounds, errorCode } = extractSceneWgs84Bounds(scene);
    sceneBounds = bounds;
    if (bounds) {
      boundsNotice = '';
    } else {
      boundsNotice = msg('map.boundsUnavailable') + (errorCode ? ` (${errorCode})` : '');
    }
  }

  function selectSceneDate(s: any) {
    if (!s) {
      date = '';
      applySceneExtent(null);
      return;
    }
    date = s.date;
    layer = resolveLayerForState(layer, dataCategory, s, blind);
    applySceneExtent(s);
    if (form.scope === 'single') form.dateStart = form.dateEnd = s.date;
  }

  function selectDateKey(targetDate: string) {
    if (!targetDate) {
      date = '';
      applySceneExtent(null);
      return;
    }
    const found = scenes.find((s) => s.date === targetDate);
    if (found) {
      selectSceneDate(found);
    } else {
      date = targetDate;
      if (form.scope === 'single') form.dateStart = form.dateEnd = targetDate;
    }
  }

  function selectDataCategory(cat: DataCategory) {
    dataCategory = cat;
    crossDatePage = 1;
    obsPage = 1;
    const nextScenes = scenes.filter(
      (s) => (cat === 'all' || sceneCategory(s) === cat) && matchesYearAndSearch(s, yearFilter)
    );
    if (nextScenes.length === 0) {
      date = '';
      applySceneExtent(null);
    } else if (!nextScenes.some((s) => s.date === date)) {
      selectSceneDate(nextScenes[nextScenes.length - 1]);
    } else {
      applySceneExtent(nextScenes.find((s) => s.date === date) || null);
    }
    if (cat === 'sar') {
      activeVars = [...SAR_VARS];
    } else if (cat === 'optical') {
      const keptOptical = activeVars.filter((v) => !SAR_VARS.includes(v));
      activeVars = keptOptical.length ? keptOptical : ['ndvi', 'ndmi', 'ndre'];
    } else {
      const hasOpt = activeVars.some((v) => !SAR_VARS.includes(v));
      const hasSar = activeVars.some((v) => SAR_VARS.includes(v));
      if (!hasOpt || !hasSar) {
        activeVars = ['ndvi', 'ndmi', 'ndre', 'vv', 'vh'];
      }
    }
    layer = resolveLayerForState(
      layer,
      cat,
      nextScenes.find((s) => s.date === date) || null,
      blind
    );
  }

  function onYearFilterChange() {
    crossDatePage = 1;
    obsPage = 1;
    wxPage = 1;
    detPage = 1;
    const nextScenes = scenes.filter(
      (s) => (dataCategory === 'all' || sceneCategory(s) === dataCategory) && matchesYearAndSearch(s, yearFilter)
    );
    if (nextScenes.length > 0 && !nextScenes.some((s) => s.date === date)) {
      selectSceneDate(nextScenes[nextScenes.length - 1]);
    }
  }

  function onMapError(ev: CustomEvent) {
    mapNotice = formatMapErrorNotice(ev.detail, msg);
  }

  function onBlindToggle() {
    if (blind) {
      layer = resolveLayerForState(layer, dataCategory, activeSceneObj, true);
    }
    reload();
    if (queueOpen) loadSamplingQueue();
  }

  function jumpToLabelForm() {
    if (typeof document !== 'undefined') {
      document.getElementById('expert-label-panel')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }

  let hist: any = null;          // pixel or field history response
  let loading = false;
  let error = '';
  let activeVars: string[] = ['ndvi', 'ndmi', 'ndre', 'vv', 'vh'];
  let wxWindow = '7';
  let includeWeather = true;
  let includeDetection = true;

  // Cycle extraction & QA ablation & persistent summary
  let cycleCrop: 'sugarcane' | 'wheat' | 'rice' = 'sugarcane';
  let cyclesRes: any = null;
  let cyclesLoading = false;
  let ablationRes: any = null;
  let ablationLoading = false;
  let persistentRes: any = null;
  let persistentLoading = false;

  // Multi-pixel patch batch selection & stratified blind sampling queue
  let patchSize: PatchFootprint = '1x1';
  let selectedPixels: SelectedPixel[] = [];

  function expandPatch(lon: number, lat: number, size: PatchFootprint, fieldId?: string | null): SelectedPixel[] {
    return expandPatchGrid(lon, lat, size, fieldId, activeSceneObj);
  }
  let batchMsg = '';
  let batchSubmitting = false;
  let queueOpen = false;
  let queueLoading = false;
  let queueCandidates: any[] = [];
  let queueError = '';

  // annotation form (legacy + two-axis)
  let taxonomy: any = {
    labels: [], causes: [],
    observed_statuses: [], agronomic_interpretations: [], evidence_sources: []
  };
  let form = {
    label: 'uncertain', cause: '',
    observed_status: '', agronomic_interpretation: '', evidence_source: '',
    confidence: 0.7, notes: '',
    annotator: 'expert-1', scope: 'single' as 'single' | 'interval' | 'full',
    dateStart: '', dateEnd: ''
  };
  let formMsg = '';
  let expandedAnnot: string | null = null;
  let annotDetail: any = null;
  let exporting = false;
  let exportMsg = '';
  let exportDownloadUrl = '';

  onMount(async () => {
    try {
      const [sc, fl, tax, an] = await Promise.all([
        api.scenes(), api.fields(), api.annotationTaxonomy(), api.anomalies()
      ]);
      configured = sc.configured !== false;
      scenes = sc.scenes || [];
      fields = fl.fields || [];
      taxonomy = tax;
      allAnomalies = an.anomalies || [];
      anomaliesLoaded = true;
      const latestScene = scenes[scenes.length - 1] || null;
      selectSceneDate(latestScene);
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
      anomaliesLoadFailed = true;
      anomaliesLoaded = true;
    }
  });

  async function reload() {
    if (!hist) return;
    if (hist.entity?.type === 'pixel') await loadPixel(hist.entity.lon, hist.entity.lat);
    else if (hist.entity?.field_id) await loadField(hist.entity.field_id);
  }

  async function loadPixel(lon: number, lat: number) {
    loading = true; error = ''; cyclesRes = null; ablationRes = null;
    obsPage = 1; wxPage = 1; detPage = 1; annotPage = 1;
    try {
      hist = await api.pixelHistory({
        lon, lat, variables: ALL_VARS.join(','),
        include_weather: includeWeather,
        include_detection: blind ? false : includeDetection,
        blind,
        qa_mode: qaMode
      });
      selectedField = lastFieldId(hist) || selectedField;
      form.dateStart = form.dateEnd = latestInSceneDate(hist) || '';
    } catch (e: any) {
      hist = null; error = e.message;
    } finally { loading = false; }
  }

  async function loadField(fieldId: string) {
    loading = true; error = ''; ablationRes = null; persistentRes = null;
    obsPage = 1; wxPage = 1; detPage = 1; annotPage = 1; boundariesShowAll = false;
    try {
      hist = await api.fieldHistory({
        field_id: fieldId, variables: ALL_VARS.join(','),
        include_weather: includeWeather,
        include_detection: blind ? false : includeDetection,
        blind,
        qa_mode: qaMode
      });
      form.dateStart = form.dateEnd = latestInSceneDate(hist) || '';
      await Promise.all([
        loadCycles(fieldId),
        blind ? Promise.resolve() : loadPersistentField(fieldId)
      ]);
    } catch (e: any) {
      hist = null; error = e.message;
    } finally { loading = false; }
  }

  async function loadCycles(fieldId: string) {
    cyclesLoading = true;
    try {
      cyclesRes = await api.extractCycles({ field_id: fieldId, crop: cycleCrop, qa_mode: qaMode });
    } catch {
      cyclesRes = null;
    } finally { cyclesLoading = false; }
  }

  async function loadPersistentField(fieldId: string) {
    persistentLoading = true;
    try {
      persistentRes = await api.fieldPersistentAnomalies(fieldId, { qa_mode: qaMode, crop_type: cycleCrop });
    } catch {
      persistentRes = null;
    } finally { persistentLoading = false; }
  }

  async function loadSamplingQueue() {
    queueLoading = true; queueError = '';
    try {
      const res = await api.samplingQueue({
        n: 24,
        blind,
        qa_mode: qaMode,
        crop_type: cycleCrop
      });
      queueCandidates = res?.candidates || [];
    } catch (e: any) {
      queueCandidates = [];
      queueError = e.message;
    } finally { queueLoading = false; }
  }

  function addPixelToBatch(pt: SelectedPixel) {
    const dup = selectedPixels.some(
      (p) => Math.abs(p.lon - pt.lon) < 1e-6 && Math.abs(p.lat - pt.lat) < 1e-6
    );
    if (!dup) selectedPixels = [...selectedPixels, pt];
    batchMsg = '';
  }

  function removeBatchPixel(idx: number) {
    selectedPixels = selectedPixels.filter((_, i) => i !== idx);
  }

  async function submitBatchAnnotations() {
    if (!selectedPixels.length) { batchMsg = msg('expert.selectFirst'); return; }
    batchSubmitting = true; batchMsg = '';
    const payload: Record<string, any> = {
      pixels: selectedPixels.map((p) => ({
        lon: p.lon,
        lat: p.lat,
        pixel_row: p.pixel_row ?? undefined,
        pixel_col: p.pixel_col ?? undefined,
        field_id: p.field_id ?? (selectedField || undefined)
      })),
      label: form.label,
      annotator: form.annotator || 'anonymous',
      confidence: form.confidence,
      blind_review: blind,
      notes: form.notes || undefined
    };
    if (form.cause) payload.cause = form.cause;
    if (form.observed_status) payload.observed_status = form.observed_status;
    if (form.agronomic_interpretation) payload.agronomic_interpretation = form.agronomic_interpretation;
    if (form.evidence_source) payload.evidence_source = form.evidence_source;
    if (form.scope === 'single') {
      payload.date_start = form.dateStart || date || undefined;
      payload.date_end = form.dateStart || date || undefined;
    } else if (form.scope === 'interval') {
      payload.date_start = form.dateStart || undefined;
      payload.date_end = form.dateEnd || undefined;
    }
    try {
      const res = await api.createAnnotationBatch(payload);
      batchMsg = msg('expert.batchAnnotationSaved', { count: res.count ?? res.created?.length ?? selectedPixels.length });
      selectedPixels = [];
      if (hist) await reload();
    } catch (e: any) {
      batchMsg = msg('expert.annotationFailed', { error: e.message });
    } finally { batchSubmitting = false; }
  }

  function stratumLabel(s: string): string {
    if (s === 'high_anomaly') return msg('expert.stratumHigh');
    if (s === 'model_disagreement') return msg('expert.stratumDisagreement');
    if (s === 'moderate_candidate') return msg('expert.stratumModerate');
    return msg('expert.stratumControl');
  }

  async function triggerQaAblation() {
    if (!hist || hist.entity?.type !== 'field') return;
    ablationLoading = true;
    try {
      ablationRes = await api.qaAblation({ field_id: hist.entity.field_id, crop: cycleCrop });
    } catch (e: any) {
      error = e.message;
    } finally { ablationLoading = false; }
  }

  function ablationRows(): Array<[string, any]> {
    return Object.entries(ablationRes?.results || {});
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
    if (mode === 'pixel') {
      loadPixel(ev.detail.lon, ev.detail.lat);
    } else if (mode === 'patch') {
      const patch = expandPatch(ev.detail.lon, ev.detail.lat, patchSize, selectedField);
      patch.forEach(addPixelToBatch);
    }
  }
  function onAddBatchPixel(ev: CustomEvent) {
    const patch = expandPatch(ev.detail.lon, ev.detail.lat, patchSize, selectedField);
    patch.forEach(addPixelToBatch);
    if (mode === 'pixel') loadPixel(ev.detail.lon, ev.detail.lat);
  }
  function onSelectField(ev: CustomEvent) {
    selectedField = ev.detail;
    if (mode === 'field') loadField(ev.detail);
  }

  $: activeObsAtDate = hist?.entity?.type === 'pixel'
    ? (hist.observations || []).find((o: any) => o.date === date)
    : null;
  $: filteredObservations = hist?.entity?.type === 'pixel'
    ? (hist.observations || []).filter(
        (o: any) =>
          (dataCategory === 'all' || sceneCategory(o) === dataCategory) &&
          (yearFilter === 'all' || yearOfDate(o.acquisition_date || o.date) === yearFilter)
      )
    : [];
  $: filteredFieldDates = hist?.entity?.type === 'field'
    ? (hist.dates || []).filter(
        (d: any) =>
          (dataCategory === 'all' || sceneCategory(d) === dataCategory) &&
          (yearFilter === 'all' || yearOfDate(d.acquisition_date || d.date) === yearFilter)
      )
    : [];
  $: obsTableRows = hist?.entity?.type === 'pixel'
    ? filteredObservations.filter((o: any) => !obsFlaggedOnly || o.observation_valid === false)
    : filteredFieldDates.filter((d: any) => !obsFlaggedOnly || (d.valid_fraction != null && d.valid_fraction < 0.8));
  $: pagedObsRows = paginateSlice(obsTableRows, obsPage, 10);

  $: crossDateRows = filteredScenes.filter(
    (s) =>
      matchesYearAndSearch(s, 'all', sceneSearch) &&
      (!sceneFlaggedOnly || blind || anomalyCountFor(s.date) > 0)
  );
  $: pagedCrossDate = paginateSlice(crossDateRows, crossDatePage, 10);

  $: histOpticalCount = hist
    ? (hist.entity?.type === 'pixel'
      ? (hist.observations || []).filter((o: any) => o.in_scene !== false && sceneCategory(o) === 'optical').length
      : (hist.dates || []).filter((d: any) => d.in_scene !== false && sceneCategory(d) === 'optical').length)
    : 0;
  $: histSarCount = hist
    ? (hist.entity?.type === 'pixel'
      ? (hist.observations || []).filter((o: any) => o.in_scene !== false && sceneCategory(o) === 'sar').length
      : (hist.dates || []).filter((d: any) => d.in_scene !== false && sceneCategory(d) === 'sar').length)
    : 0;

  function baseline30dStats(varName: string, targetDate: string) {
    if (!hist || !targetDate) return null;
    const obs = (hist.observations || []).filter(
      (o: any) => o.in_scene !== false && o.observation_valid !== false && o.values?.[varName] != null
    );
    const targetTime = new Date(targetDate).getTime();
    if (isNaN(targetTime)) return null;
    const windowMs = 30 * 24 * 3600 * 1000;
    const nearby = obs.filter((o: any) => {
      const t = new Date(o.date).getTime();
      return !isNaN(t) && Math.abs(t - targetTime) <= windowMs && o.date !== targetDate;
    });
    if (!nearby.length) return null;
    const vals = nearby.map((o: any) => Number(o.values[varName])).sort((a: number, b: number) => a - b);
    const median = vals[Math.floor(vals.length / 2)];
    return { median, n: vals.length };
  }

  function toggleVar(v: string) {
    activeVars = activeVars.includes(v) ? activeVars.filter((x) => x !== v) : [...activeVars, v];
  }

  // --- chart series assembly (strictly sensor-isolated & year-scoped) --- //
  function pixelPoints(v: string, yr: string) {
    if (!hist || hist.entity?.type !== 'pixel') return [];
    return filterObservationsForVar(hist.observations || [], v, yr).map((o: any) => {
      const qaFlags: string[] = [];
      if (o.qa?.flags) for (const [k, on] of Object.entries(o.qa.flags)) if (on) qaFlags.push(k);
      if (o.qa?.class !== undefined && o.qa?.class !== null) qaFlags.push(`class ${o.qa.class}`);
      return {
        date: o.date,
        value: o.in_scene === false ? null : (o.values?.[v] ?? null),
        valid: o.in_scene !== false && o.observation_valid !== false,
        flags: qaFlags,
        extra: o.in_scene === false
          ? msg('expert.pixelOutside')
          : msg('expert.rowColInline', { row: o.row, col: o.col }) +
            (o.observation_valid === false ? ` · ${msg('expert.qaInvalid')}` : '')
      };
    });
  }
  function fieldPoints(v: string, yr: string) {
    if (!hist || hist.entity?.type !== 'field') return [];
    return filterFieldSeriesForVar(hist.series?.[v] || [], hist.dates || [], v, yr).map((p: any) => ({
      date: p.date,
      value: p.stats ? p.stats.mean : null,
      valid: true,
      extra: p.stats
        ? msg('expert.meanValid', { count: p.stats.n, p10: fmt(p.stats.p10, 3), p90: fmt(p.stats.p90, 3) })
        : (p.reason || msg('expert.noValidObs'))
    }));
  }
  function pointsFor(v: string, yr: string) {
    return hist?.entity?.type === 'field' ? fieldPoints(v, yr) : pixelPoints(v, yr);
  }
  function unitFor(v: string): string {
    const meta = hist?.variables?.[v];
    if (!meta) return '';
    return meta.unit === 'reflectance' ? 'ρ' : meta.unit === 'kelvin' ? 'K' : meta.unit === 'index' ? '' : meta.unit;
  }
  function fieldStat(v: string, date: string): any {
    return (hist?.series?.[v] || []).find((x: any) => x.date === date) || null;
  }
  function smoothedPoints(yr: string) {
    if (!cyclesRes?.timeline) return [];
    return (cyclesRes.timeline || [])
      .filter((r: any) => yr === 'all' || yearOfDate(r.date) === yr)
      .map((r: any) => ({
        date: r.date,
        value: r.ndvi_smoothed ?? null,
        valid: true,
        extra: msg('expert.cycleTau', { index: r.cycle_index, tau: fmt(r.tau, 2), days: r.elapsed_days })
      }));
  }
  function cloudPercent(scene: any): string {
    const fraction = scene?.quality?.cloud_fraction;
    return fraction == null || !Number.isFinite(Number(fraction))
      ? msg('expert.crossDateGap')
      : `${fmt(Number(fraction) * 100, 1)}%`;
  }
  function anomalyCountFor(date: string): number {
    return allAnomalies.filter((region) => region.date === date).length;
  }

  // --- weather ------------------------------------------------------------ //
  $: wx = hist?.weather;
  $: wxRows = wx?.available
    ? Object.entries(wx.aggregates_by_date || {})
        .filter(([d]) => yearFilter === 'all' || yearOfDate(d) === yearFilter)
        .map(([d, agg]: [string, any]) => ({
          date: d,
          cells: WX_VARS.map((v) => agg?.windows?.[wxWindow]?.aggregates?.[v] || null)
        }))
    : [];
  $: pagedWxRows = paginateSlice(wxRows, wxPage, 10);

  // --- detection evidence --------------------------------------------------- //
  $: detRows = hist?.entity?.type === 'pixel'
    ? (hist.observations || []).filter(
        (o: any) =>
          o.detection?.patch_valid &&
          (yearFilter === 'all' || yearOfDate(o.acquisition_date || o.date) === yearFilter) &&
          (!detFlaggedOnly || o.detection?.flagged)
      )
    : [];
  $: pagedDetRows = paginateSlice(detRows, detPage, 10);
  $: fieldRegions = hist?.entity?.type === 'field'
    ? (hist.dates || [])
        .filter((d: any) => yearFilter === 'all' || yearOfDate(d.acquisition_date || d.date) === yearFilter)
        .flatMap((d: any) => (d.anomaly_regions || []).map((r: any) => ({ ...r, date: d.date })))
    : [];
  $: pagedFieldRegions = paginateSlice(fieldRegions, detPage, 10);
  $: pagedAnnotations = paginateSlice(hist?.annotations || [], annotPage, 8);

  // --- annotations ---------------------------------------------------------- //
  async function toggleAnnot(a: any) {
    if (expandedAnnot === a.id) { expandedAnnot = null; annotDetail = null; return; }
    expandedAnnot = a.id;
    try { annotDetail = await api.annotation(a.id, true); }
    catch { annotDetail = null; }
  }

  async function submitAnnotation() {
    if (!hist) { formMsg = msg('expert.selectFirst'); return; }
    formMsg = '';
    const payload: Record<string, any> = {
      label: form.label,
      annotator: form.annotator || 'anonymous',
      confidence: form.confidence,
      blind_review: blind,
      notes: form.notes || undefined
    };
    if (form.cause) payload.cause = form.cause;   // optional, never mandatory
    if (form.observed_status) payload.observed_status = form.observed_status;
    if (form.agronomic_interpretation) payload.agronomic_interpretation = form.agronomic_interpretation;
    if (form.evidence_source) payload.evidence_source = form.evidence_source;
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
      formMsg = msg('expert.annotationSaved', { id: created.id, revision: created.current_revision });
      await reload();
    } catch (e: any) {
      formMsg = msg('expert.annotationFailed', { error: e.message });
    }
  }

  async function exportPixels() {
    if (!hist) return;
    exporting = true; exportMsg = ''; exportDownloadUrl = '';
    try {
      const d = latestInSceneDate(hist);
      if (!d) { exportMsg = msg('expert.noExportDate'); return; }
      const res = await api.exportPixels({
        date: d,
        field_id: hist.entity?.type === 'field' ? hist.entity.field_id : (selectedField || undefined),
        max_pixels: 20000,
        include_detection: !blind,
        qa_mode: qaMode
      });
      exportMsg =
        msg('expert.exportRows', { count: res.exported_rows }) +
        (res.truncated ? msg('expert.exportTruncated') : '') +
        ' ' + msg('expert.exportLabelsNote');
      exportDownloadUrl = res.download_url;
      if (typeof document !== 'undefined' && res.download_url) {
        const a = document.createElement('a');
        a.href = res.download_url;
        a.download = res.filename || 'pixels.csv';
        document.body.appendChild(a);
        a.click();
        a.remove();
      }
    } catch (e: any) {
      exportMsg = msg('expert.exportFailed', { error: e.message });
    } finally { exporting = false; }
  }

  $: if ($locale && activeSceneObj) applySceneExtent(activeSceneObj);
  $: entityWord = hist?.entity?.type === 'field' ? msg('expert.fieldWord') : msg('expert.pixelWord');
  $: mapLocale = $locale === 'fa'
    ? { 'NavigationControl.ZoomIn': 'بزرگ‌نمایی', 'NavigationControl.ZoomOut': 'کوچک‌نمایی', 'ScaleControl.Meters': 'متر', 'ScaleControl.Kilometers': 'کیلومتر' }
    : { 'NavigationControl.ZoomIn': 'Zoom in', 'NavigationControl.ZoomOut': 'Zoom out', 'ScaleControl.Meters': 'm', 'ScaleControl.Kilometers': 'km' };

  function scopeText(a: any): string {
    if (!a.date_start && !a.date_end) return msg('expert.scopeFull');
    if (a.date_start === a.date_end) return a.date_start;
    return `${a.date_start || '…'} → ${a.date_end || '…'}`;
  }
</script>

<div class="min-h-[calc(100vh_-_7.5rem)] lg:h-[calc(100vh_-_7.5rem)] flex flex-col">
  <!-- toolbar -->
  <div class="flex items-center gap-3 px-3 py-2 border-b border-border flex-wrap">
    <div class="flex rounded-md overflow-hidden border border-border">
      <button class="px-3 py-1.5 text-xs {mode === 'pixel' ? 'bg-accent/20 text-accent' : 'bg-panel text-dim'}"
              on:click={() => (mode = 'pixel')}>{$t('expert.pixelMode')}</button>
      <button class="px-3 py-1.5 text-xs {mode === 'patch' ? 'bg-accent/20 text-accent' : 'bg-panel text-dim'}"
              on:click={() => (mode = 'patch')}>{$t('expert.patchMode')}</button>
      <button class="px-3 py-1.5 text-xs {mode === 'field' ? 'bg-accent/20 text-accent' : 'bg-panel text-dim'}"
              on:click={() => (mode = 'field')}>{$t('expert.fieldMode')}</button>
    </div>
    {#if mode === 'patch'}
      <div class="flex items-center gap-1 bg-panel border border-border rounded-md px-1.5 py-0.5">
        <span class="text-[10px] text-dim uppercase">{$t('expert.patchSizeLabel')}</span>
        <button
          class="px-2 py-0.5 text-xs rounded {patchSize === '1x1' ? 'bg-accent/20 text-accent font-semibold' : 'text-dim hover:text-txt'}"
          on:click={() => (patchSize = '1x1')}
        >{$t('expert.patch1x1')}</button>
        <button
          class="px-2 py-0.5 text-xs rounded {patchSize === '3x3' ? 'bg-accent/20 text-accent font-semibold' : 'text-dim hover:text-txt'}"
          on:click={() => (patchSize = '3x3')}
        >{$t('expert.patch3x3')}</button>
        <button
          class="px-2 py-0.5 text-xs rounded {patchSize === '5x5' ? 'bg-accent/20 text-accent font-semibold' : 'text-dim hover:text-txt'}"
          on:click={() => (patchSize = '5x5')}
        >{$t('expert.patch5x5')}</button>
      </div>
    {/if}
    <div class="flex rounded-md overflow-hidden border border-border" role="group" aria-label={$t('expert.dataCategoryLabel')}>
      <button
        class="px-2.5 py-1.5 text-xs {dataCategory === 'all' ? 'bg-accent/20 text-accent font-medium' : 'bg-panel text-dim'}"
        on:click={() => selectDataCategory('all')}
      >{$t('expert.catAll', { count: scenes.length })}</button>
      <button
        class="px-2.5 py-1.5 text-xs {dataCategory === 'optical' ? 'bg-accent/20 text-accent font-medium' : 'bg-panel text-dim'}"
        on:click={() => selectDataCategory('optical')}
      >{$t('expert.catOptical', { count: opticalScenes.length })}</button>
      <button
        class="px-2.5 py-1.5 text-xs {dataCategory === 'sar' ? 'bg-accent/20 text-accent font-medium' : 'bg-panel text-dim'}"
        on:click={() => selectDataCategory('sar')}
      >{$t('expert.catSar', { count: sarScenes.length })}</button>
    </div>
    {#if availableYears.length > 1}
      <select class="input text-xs py-1.5 font-mono" bind:value={yearFilter} on:change={onYearFilterChange} aria-label={$t('common.yearLabel')}>
        <option value="all">{$t('common.allYears')}</option>
        {#each availableYears as y}<option value={y}>{y}</option>{/each}
      </select>
    {/if}
    <select class="input text-xs py-1.5" bind:value={layer}>
      {#each visibleLayers as l}<option value={l.id}>{$t(l.key)}</option>{/each}
    </select>
    <select class="input text-xs py-1.5 font-mono" bind:value={date} on:change={() => selectDateKey(date)} disabled={!filteredScenes.length} aria-label={$t('workspace.acquisitionDate')}>
      {#each filteredScenes as s}
        <option value={s.date}>
          {s.date} [{sceneCategory(s) === 'sar' ? $t('expert.badgeSar') : $t('expert.badgeOptical')}{s.sensor ? ` · ${s.sensor}` : ''}]
        </option>
      {:else}
        <option value="" disabled>{$t('expert.noScenesInCategory')}</option>
      {/each}
    </select>
    <select class="input text-xs py-1.5 font-mono" bind:value={qaMode} on:change={reload} aria-label={$t('expert.qaModeLabel')}>
      {#each QA_MODES as qm}<option value={qm}>{$t(`qaModes.${qm}`)}</option>{/each}
    </select>
    <label class="text-xs flex items-center gap-1 {blind ? 'text-accent font-medium' : 'text-dim'}">
      <input type="checkbox" bind:checked={blind} on:change={onBlindToggle} /> {$t('expert.blindMode')}
    </label>
    <label class="text-xs text-dim flex items-center gap-1">
      <input type="checkbox" bind:checked={includeWeather} on:change={reload} /> {$t('expert.weather')}
    </label>
    {#if !blind}
      <label class="text-xs text-dim flex items-center gap-1">
        <input type="checkbox" bind:checked={includeDetection} on:change={reload} /> {$t('expert.detectionEvidence')}
      </label>
    {/if}
    <span class="text-[11px] text-dim">
      {mode === 'pixel' ? $t('expert.pixelHint') : mode === 'patch' ? $t('expert.patchHint') : $t('expert.fieldHint')}
    </span>
  </div>

  {#if !configured && scenes.length === 0}
    <div class="mx-3 mt-2 panel p-3 text-xs text-dim flex items-center justify-between gap-3 flex-wrap">
      <span>{$t('expert.unconfiguredHint')}</span>
      <a class="btn-primary text-xs" href="/settings">{$t('overview.openSettings')}</a>
    </div>
  {/if}

  <div class="flex-1 flex flex-col lg:flex-row min-h-0">
    <!-- map -->
    <div class="w-full h-[360px] sm:h-[420px] lg:h-auto lg:w-[46%] lg:min-w-[340px] shrink-0 relative p-2">
      <MapView
        {date} {layer} {qaMode} {fieldsGeo} {sceneBounds} {mapLocale}
        selectedField={selectedField}
        batchMode={mode === 'patch'}
        selectedPixels={selectedPixels}
        inspectedPixel={hist?.entity?.type === 'pixel' ? { lon: hist.entity.lon, lat: hist.entity.lat } : null}
        on:inspect={onMapInspect}
        on:addBatchPixel={onAddBatchPixel}
        on:selectField={onSelectField}
        on:mapError={onMapError}
      />
      {#if boundsNotice}
        <div class="absolute top-3 start-3 chip bg-bg/90 border border-warn/40 text-warn text-[10px] max-w-[90%]">
          {boundsNotice}
        </div>
      {/if}
      {#if mapNotice}
        <div class="absolute top-10 start-3 chip bg-bg/90 border border-warn/40 text-warn text-[10px] max-w-[90%]">
          {mapNotice}
        </div>
      {/if}
      {#if hist?.entity?.type === 'pixel'}
        <div class="absolute bottom-4 start-4 chip bg-bg/90 border border-border text-[10px] font-mono" dir="ltr">
          {$t('expert.pixelAt', { lon: hist.entity.lon.toFixed(5), lat: hist.entity.lat.toFixed(5) })}
        </div>
      {/if}
    </div>

    <!-- evidence panel -->
    <div class="flex-1 lg:overflow-y-auto p-3 space-y-3 min-w-0 border-t lg:border-t-0 lg:border-s border-border">
      {#if error}<div class="panel border-warn/40 text-warn text-xs p-2">{error}</div>{/if}
      {#if blind}
        <div class="panel border-accent/40 bg-accent/5 text-accent text-xs p-2.5">{$t('expert.blindNotice')}</div>
      {/if}
      <section class="panel p-3" aria-labelledby="cross-date-review-title">
        <div class="flex items-center justify-between gap-3 flex-wrap">
          <div class="min-w-0">
            <div class="flex items-center gap-2 flex-wrap">
              <h2 id="cross-date-review-title" class="font-semibold text-sm">{$t('expert.crossDateTitle')}</h2>
              <span class="text-[11px] font-mono text-dim">
                {$t('expert.crossDateSummary', { count: filteredScenes.length, date: date || '—' })}
              </span>
              {#if !anomaliesLoaded}<span class="text-[11px] text-dim animate-pulse">{$t('expert.crossDateLoading')}</span>
              {:else if anomaliesLoadFailed}<span class="text-[11px] text-warn">{$t('expert.crossDateUnavailable')}</span>{/if}
            </div>
            {#if crossDateOpen}
              <p class="text-[11px] text-dim mt-1">{$t('expert.crossDateGuidance')}</p>
            {/if}
          </div>
          <button
            class="btn-ghost text-xs shrink-0"
            on:click={() => (crossDateOpen = !crossDateOpen)}
          >{crossDateOpen ? $t('common.hideDetails') : $t('common.showDetails')}</button>
        </div>

        {#if crossDateOpen}
          <div class="flex flex-wrap items-center gap-2 mt-3">
            <input
              class="input text-xs py-1 px-2 w-48"
              placeholder={$t('common.searchDatePlaceholder')}
              bind:value={sceneSearch}
              on:input={() => (crossDatePage = 1)}
            />
            {#if !blind}
              <label class="text-[11px] text-dim flex items-center gap-1 cursor-pointer">
                <input type="checkbox" bind:checked={sceneFlaggedOnly} on:change={() => (crossDatePage = 1)} />
                {$t('common.flaggedOnly')}
              </label>
            {/if}
          </div>
          <div class="overflow-x-auto mt-2">
            <table class="w-full text-[11px] text-start">
              <thead class="text-dim border-b border-border">
                <tr>
                  <th class="text-start py-1 pe-3">{$t('expert.date')}</th>
                  <th class="text-start py-1 pe-3">{$t('expert.crossDateCat')}</th>
                  <th class="text-start py-1 pe-3">{$t('expert.crossDateQa')}</th>
                  <th class="text-start py-1 pe-3">{$t('expert.crossDateCloud')}</th>
                  {#if !blind}<th class="text-start py-1">{$t('expert.crossDateRegions')}</th>{/if}
                </tr>
              </thead>
              <tbody>
                {#each pagedCrossDate.rows as s (s.date)}
                  <tr class="border-b border-border/60 last:border-0 {s.date === date ? 'bg-accent/5' : ''}">
                    <td class="py-1.5 pe-3">
                      <button class="font-mono text-accent hover:underline" aria-label={$t('expert.crossDateSelect', { date: s.date })} on:click={() => selectSceneDate(s)}>{s.date}</button>
                      {#if s.sensor}<span class="text-[10px] text-dim ms-1 font-mono">{s.sensor}</span>{/if}
                    </td>
                    <td class="py-1.5 pe-3">
                      <span class="chip text-[10px] {sceneCategory(s) === 'sar' ? 'border-sky-500/40 text-sky-300' : 'border-emerald-500/40 text-emerald-300'}">
                        {sceneCategory(s) === 'sar' ? $t('expert.badgeSar') : $t('expert.badgeOptical')}
                      </span>
                    </td>
                    <td class="py-1.5 pe-3 font-mono">{s.quality?.flag || '—'}</td>
                    <td class="py-1.5 pe-3 font-mono">{cloudPercent(s)}</td>
                    {#if !blind}
                      <td class="py-1.5 font-mono">
                        {anomaliesLoaded && !anomaliesLoadFailed ? anomalyCountFor(s.date) : $t('expert.crossDateGap')}
                      </td>
                    {/if}
                  </tr>
                {:else}
                  <tr><td colspan={blind ? 4 : 5} class="py-2 text-dim">{$t('expert.crossDateGap')}</td></tr>
                {/each}
              </tbody>
            </table>
          </div>
          <PaginationBar
            page={pagedCrossDate.page}
            totalPages={pagedCrossDate.totalPages}
            startIdx={pagedCrossDate.startIdx}
            endIdx={pagedCrossDate.endIdx}
            total={pagedCrossDate.total}
            on:change={(e) => (crossDatePage = e.detail)}
          />
        {/if}
      </section>

      <!-- Stratified blind labeling queue & multi-pixel batch box -->
      <section class="panel p-3 space-y-2">
        <div class="flex items-center justify-between gap-2 flex-wrap">
          <div>
            <div class="font-semibold text-sm">{$t('expert.samplingQueueTitle')}</div>
            <div class="text-[11px] text-dim">{$t('expert.samplingQueueGuidance')}</div>
          </div>
          <button
            class="btn-ghost text-xs"
            on:click={() => { queueOpen = !queueOpen; if (queueOpen && !queueCandidates.length) loadSamplingQueue(); }}
          >
            {queueCandidates.length ? $t('expert.refreshSamplingQueue') : $t('expert.loadSamplingQueue')}
          </button>
        </div>
        {#if queueOpen}
          {#if queueLoading}
            <div class="text-xs text-dim animate-pulse">{$t('common.loadingShort')}</div>
          {:else if queueError}
            <div class="text-xs text-warn">{queueError}</div>
          {:else if !queueCandidates.length}
            <div class="text-xs text-dim">{$t('expert.samplingQueueEmpty')}</div>
          {:else}
            <div class="grid grid-cols-1 md:grid-cols-2 gap-1.5 max-h-56 overflow-y-auto">
              {#each queueCandidates as cand}
                <div class="border border-border rounded px-2 py-1.5 text-[11px] flex items-center justify-between gap-2">
                  <div class="min-w-0 font-mono">
                    <div class="truncate">
                      <span class="text-accent">{cand.date}</span> · {cand.field_id || '—'} · τ={fmt(cand.tau, 2)}
                    </div>
                    <div class="text-[10px] text-dim">
                      {stratumLabel(cand.stratum)} · {cand.row}/{cand.col}
                    </div>
                  </div>
                  <div class="flex shrink-0 gap-1">
                    <button
                      class="btn-ghost text-[10px] px-1.5 py-0.5"
                      on:click={() => {
                        selectDateKey(cand.date);
                        mode = 'pixel';
                        loadPixel(cand.lon, cand.lat);
                      }}
                    >{$t('expert.inspectCandidate')}</button>
                    <button
                      class="btn-ghost text-[10px] px-1.5 py-0.5"
                      on:click={() => addPixelToBatch({
                        lon: cand.lon, lat: cand.lat,
                        pixel_row: cand.row, pixel_col: cand.col,
                        field_id: cand.field_id
                      })}
                    >{$t('expert.addToBatch')}</button>
                  </div>
                </div>
              {/each}
            </div>
          {/if}
        {/if}

        {#if selectedPixels.length > 0}
          <div class="border-t border-border pt-2 space-y-2">
            <div class="flex items-center justify-between gap-2 flex-wrap">
              <span class="text-xs font-medium text-accent">
                {$t('expert.selectedPixelsCount', { count: selectedPixels.length })}
              </span>
              <button class="btn-ghost text-[11px]" on:click={() => (selectedPixels = [])}>
                {$t('expert.clearSelectedPixels')}
              </button>
            </div>
            <div class="flex flex-wrap gap-1 max-h-24 overflow-y-auto">
              {#each selectedPixels as px, idx}
                <span class="chip border border-border text-[10px] font-mono flex items-center gap-1" dir="ltr">
                  {px.lon.toFixed(4)},{px.lat.toFixed(4)}
                  <button
                    class="text-warn hover:underline"
                    aria-label={$t('expert.removePixel')}
                    on:click={() => removeBatchPixel(idx)}
                  >×</button>
                </span>
              {/each}
            </div>
            <div class="flex flex-wrap gap-2 items-center">
              <select class="input text-xs py-1" bind:value={form.label}>
                {#each taxonomy.labels as l}<option value={l}>{$t(dynamicKey(labelKey(l)))}</option>{/each}
              </select>
              <select class="input text-xs py-1" bind:value={form.cause}>
                <option value="">{$t('expert.causeOptional')}</option>
                {#each taxonomy.causes as c}<option value={c}>{c.replace(/_/g, ' ')}</option>{/each}
              </select>
              <label class="text-[11px] text-dim flex items-center gap-1">
                {$t('expert.confidenceInput')} <input type="number" min="0" max="1" step="0.05" class="input w-16 text-xs py-1" bind:value={form.confidence} />
              </label>
              <input class="input text-xs py-1 w-24" placeholder={$t('expert.annotatorId')} bind:value={form.annotator} />
            </div>
            {#if (taxonomy.observed_statuses?.length || taxonomy.agronomic_interpretations?.length || taxonomy.evidence_sources?.length)}
              <div class="flex flex-wrap gap-2 items-center">
                {#if taxonomy.observed_statuses?.length}
                  <select class="input text-xs py-1" bind:value={form.observed_status}>
                    <option value="">{$t('expert.observedStatusLabel')}</option>
                    {#each taxonomy.observed_statuses as os}<option value={os}>{os.replace(/_/g, ' ')}</option>{/each}
                  </select>
                {/if}
                {#if taxonomy.agronomic_interpretations?.length}
                  <select class="input text-xs py-1" bind:value={form.agronomic_interpretation}>
                    <option value="">{$t('expert.agronomicInterpLabel')}</option>
                    {#each taxonomy.agronomic_interpretations as ai}<option value={ai}>{ai.replace(/_/g, ' ')}</option>{/each}
                  </select>
                {/if}
                {#if taxonomy.evidence_sources?.length}
                  <select class="input text-xs py-1" bind:value={form.evidence_source}>
                    <option value="">{$t('expert.evidenceSourceLabel')}</option>
                    {#each taxonomy.evidence_sources as es}<option value={es}>{es.replace(/_/g, ' ')}</option>{/each}
                  </select>
                {/if}
              </div>
            {/if}
            <div class="flex flex-wrap gap-2 items-center">
              <select class="input text-xs py-1" bind:value={form.scope}>
                <option value="single">{$t('expert.singleDate')}</option>
                <option value="interval">{$t('expert.dateInterval')}</option>
                <option value="full">{$t('expert.entireHistory')}</option>
              </select>
              {#if form.scope !== 'full'}
                <input type="date" class="input text-xs py-1" bind:value={form.dateStart} />
                {#if form.scope === 'interval'}
                  <span class="text-dim text-xs">→</span>
                  <input type="date" class="input text-xs py-1" bind:value={form.dateEnd} />
                {/if}
              {/if}
              <input class="input text-xs py-1 flex-1 min-w-[140px]" placeholder={$t('expert.notesPlaceholder')} bind:value={form.notes} />
              <button class="btn text-xs" on:click={submitBatchAnnotations} disabled={batchSubmitting}>
                {$t('expert.submitBatchAnnotation', { count: selectedPixels.length })}
              </button>
            </div>
            {#if batchMsg}<div class="text-[11px] text-dim">{batchMsg}</div>{/if}
          </div>
        {/if}
      </section>
      {#if loading}<div class="text-xs text-dim animate-pulse">{$t('expert.loadingTimeline')}</div>{/if}

      {#if !hist && !loading}
        <div class="panel p-4 text-sm text-dim">
          <div class="font-semibold text-txt mb-1">{$t('expert.title')}</div>
          {$t('expert.intro')}
        </div>
      {:else if hist}
        {@const opticalActive = activeVars.filter((v) => !SAR_VARS.includes(v))}
        {@const sarActive = activeVars.filter((v) => SAR_VARS.includes(v))}
        <!-- entity header -->
        <div class="panel p-3">
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <div>
              <div class="font-semibold text-sm">
                {#if hist.entity.type === 'pixel'}
                  {$t('expert.pixelAt', { lon: hist.entity.lon.toFixed(5), lat: hist.entity.lat.toFixed(5) })}
                  {#if selectedField}<span class="text-dim">{$t('expert.fieldInline', { id: selectedField })}</span>{/if}
                {:else}
                  {$t('expert.fieldTitle', { id: hist.entity.field_id })}
                  <span class="text-dim">· {$t('expert.areaHa', { area: fmt(hist.entity.area_ha, 1) })}</span>
                {/if}
              </div>
              <div class="text-[11px] text-dim font-mono mt-0.5">
                {$t('expert.datesCount', { count: hist.n_dates })} ·
                {hist.entity.type === 'pixel'
                  ? $t('expert.inSceneCount', { count: hist.n_in_scene })
                  : $t('expert.validAggregates')}
                · {hist.provenance.coordinate_method || hist.provenance.aggregation}
                · {$t('expert.dataset', { version: hist.provenance.dataset_version })} ·
                {$t('expert.features', { version: hist.provenance.feature_version })}
                · {hist.qa_mode || qaMode}
                · {$t('expert.catBreakdown', { optical: histOpticalCount, sar: histSarCount })}
              </div>
            </div>
            <div class="flex items-center gap-2 flex-wrap">
              <button class="btn-primary text-xs" on:click={jumpToLabelForm}>
                {$t('expert.jumpToLabel')}
              </button>
              <button class="btn text-xs" on:click={exportPixels} disabled={exporting}>
                {exporting ? $t('expert.exporting') : $t('expert.exportCsv')}
              </button>
              {#if exportDownloadUrl}
                <a class="btn-ghost text-xs" href={exportDownloadUrl} download>{$t('common.download')}</a>
              {/if}
            </div>
          </div>
          {#if exportMsg}<div class="text-[11px] text-dim mt-1">{exportMsg}</div>{/if}
          <div class="text-[11px] text-warn/90 mt-1">{hist.note}</div>
        </div>

        <!-- at-a-glance date metrics banner (inspected pixel) -->
        {#if hist.entity.type === 'pixel'}
          {@const primaryVar = primaryBannerVar(activeVars, activeSceneObj, dataCategory)}
          {@const currentVal = activeObsAtDate?.values?.[primaryVar]}
          {@const b30 = baseline30dStats(primaryVar, date)}
          {@const delta = (currentVal != null && b30?.median != null) ? (currentVal - b30.median) : null}
          <div class="panel p-2.5 border-border flex items-center justify-between gap-3 flex-wrap text-xs font-mono">
            <div class="flex items-center gap-2">
              <span class="text-accent font-semibold">📅 {date || '—'}</span>
              <span class="text-dim">({$t('expert.pixelAtDateStats')})</span>
            </div>
            <div class="flex items-center gap-3 flex-wrap">
              <div>
                <span class="text-dim uppercase">{primaryVar}:</span>
                <span class="font-semibold text-txt">{currentVal != null ? fmt(currentVal, 4) : '—'}</span>
              </div>
              {#if b30}
                <div>
                  <span class="text-dim">{$t('expert.baseline30d')}:</span>
                  <span class="text-txt">{fmt(b30.median, 4)}</span>
                </div>
                <div>
                  <span class="text-dim">{$t('expert.deltaBaseline')}:</span>
                  <span class="{delta != null && delta < -0.1 ? 'text-warn font-semibold' : 'text-txt'}">
                    {delta != null ? (delta > 0 ? `+${fmt(delta, 4)}` : fmt(delta, 4)) : '—'}
                  </span>
                </div>
              {/if}
              <div>
                <span class="text-dim">QA:</span>
                <span class="{activeObsAtDate?.observation_valid ? 'text-emerald-400' : 'text-warn'}">
                  {activeObsAtDate ? (activeObsAtDate.observation_valid ? $t('expert.qaValidShort') : $t('expert.qaFlaggedShort')) : $t('expert.qaNoneShort')}
                </span>
              </div>
            </div>
          </div>
        {/if}

        <!-- variable toggles (Optical & Red-Edge vs SAR Backscatter) -->
        <div class="panel p-2.5 space-y-2">
          {#if dataCategory !== 'sar'}
            <div>
              <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">{$t('expert.opticalGroup')} · {$t('expert.spectralBands')}</div>
              <div class="flex flex-wrap gap-1 mb-2">
                {#each OPTICAL_BAND_VARS as v}
                  <button class="chip text-[11px] {activeVars.includes(v) ? 'border-accent/50 text-accent bg-accent/10' : 'border-border text-dim'}"
                          on:click={() => toggleVar(v)}>{v.toUpperCase()}</button>
                {/each}
              </div>
              <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">
                {$t('expert.derivedIndices', { version: hist.variables?.ndvi?.version || '2.1.0' })}
              </div>
              <div class="flex flex-wrap gap-1">
                {#each OPTICAL_INDEX_VARS as v}
                  <button class="chip text-[11px] {activeVars.includes(v) ? 'border-accent/50 text-accent bg-accent/10' : 'border-border text-dim'}"
                          on:click={() => toggleVar(v)}
                          title={hist.variables?.[v]?.formula || ''}>{v.toUpperCase()}</button>
                {/each}
              </div>
            </div>
          {/if}
          {#if dataCategory !== 'optical'}
            <div class="{dataCategory === 'all' ? 'border-t border-border/60 pt-2' : ''}">
              <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">{$t('expert.sarGroup')}</div>
              <div class="flex flex-wrap gap-1">
                {#each SAR_VARS as v}
                  <button class="chip text-[11px] {activeVars.includes(v) ? 'border-accent/50 text-accent bg-accent/10' : 'border-border text-dim'}"
                          on:click={() => toggleVar(v)}
                          title={hist.variables?.[v]?.formula || ''}>{v.toUpperCase()}</button>
                {/each}
              </div>
            </div>
          {/if}
        </div>

        <!-- Optical & Red-Edge charts -->
        {#if opticalActive.length}
          <div class="space-y-1.5">
            <div class="text-[10px] uppercase tracking-wider text-dim px-1">{$t('expert.opticalGroup')}</div>
            <div class="grid grid-cols-1 xl:grid-cols-2 gap-2">
              {#each opticalActive as v}
                <SeriesChart
                  label={v.toUpperCase() + (hist.variables?.[v]?.kind === 'derived_index' ? ` · ${hist.variables[v].formula || ''}` : '')}
                  unit={unitFor(v)}
                  color={VAR_COLORS[v] || '#35d0a5'}
                  points={pointsFor(v, yearFilter)}
                  currentDate={date}
                  on:selectDate={(e) => selectDateKey(e.detail)}
                />
              {/each}
            </div>
          </div>
        {/if}

        <!-- Sentinel-1 SAR charts -->
        {#if sarActive.length}
          <div class="space-y-1.5">
            <div class="text-[10px] uppercase tracking-wider text-dim px-1">{$t('expert.sarGroup')}</div>
            <div class="grid grid-cols-1 xl:grid-cols-2 gap-2">
              {#each sarActive as v}
                <SeriesChart
                  label={v.toUpperCase() + (hist.variables?.[v]?.formula ? ` · ${hist.variables[v].formula}` : '')}
                  unit={unitFor(v)}
                  color={VAR_COLORS[v] || '#38bdf8'}
                  points={pointsFor(v, yearFilter)}
                  currentDate={date}
                  on:selectDate={(e) => selectDateKey(e.detail)}
                />
              {/each}
            </div>
          </div>
        {/if}

        <!-- Causal cycle extraction & QA ablation (field mode) -->
        {#if hist.entity.type === 'field'}
          <div class="panel p-3 space-y-2.5">
            <div class="flex items-center justify-between gap-2 flex-wrap">
              <div class="text-[10px] uppercase tracking-wider text-dim">{$t('expert.cyclesTitle')}</div>
              <div class="flex items-center gap-2 flex-wrap">
                <label class="text-[11px] text-dim flex items-center gap-1">
                  {$t('expert.cycleCrop')}
                  <select class="input text-xs py-1" bind:value={cycleCrop} on:change={() => loadCycles(hist.entity.field_id)}>
                    {#each CROPS as c}
                      <option value={c}>
                        {c === 'sugarcane' ? $t('expert.cropSugarcane') : c === 'wheat' ? $t('expert.cropWheat') : $t('expert.cropRice')}
                      </option>
                    {/each}
                  </select>
                </label>
                <button class="btn-ghost text-xs" on:click={triggerQaAblation} disabled={ablationLoading}>
                  {ablationLoading ? $t('expert.runningQaAblation') : $t('expert.runQaAblation')}
                </button>
              </div>
            </div>
            {#if cyclesLoading}
              <div class="text-xs text-dim animate-pulse">{$t('common.loadingShort')}</div>
            {:else if cyclesRes}
              <SeriesChart
                label={`NDVI (Whittaker · ${cyclesRes.crop})`}
                unit=""
                color="#a3e635"
                points={smoothedPoints(yearFilter)}
                currentDate={date}
                on:selectDate={(e) => selectDateKey(e.detail)}
              />
              <div class="flex flex-wrap gap-1.5 text-[11px] font-mono">
                {#each cyclesRes.cycles || [] as c}
                  <span class="chip border border-border text-dim">
                    {$t('expert.cycleTau', { index: c.cycle_index, tau: fmt(c.max_tau, 2), days: c.observed_span_days })}
                    {#if c.overlong}<span class="text-warn ms-1">({$t('expert.cycleOverlong')})</span>{/if}
                  </span>
                {/each}
              </div>
              {@const allBoundaries = cyclesRes.boundaries || []}
              {@const visibleBoundaries = boundariesShowAll ? allBoundaries : allBoundaries.slice(-6)}
              <div class="flex items-center justify-between gap-2 flex-wrap">
                <div class="text-[11px] text-dim">{$t('expert.cycleBoundariesCount', { count: allBoundaries.length })}</div>
                {#if allBoundaries.length > 6}
                  <button class="btn-ghost !px-2 !py-0.5 text-[10px]" on:click={() => (boundariesShowAll = !boundariesShowAll)}>
                    {boundariesShowAll ? $t('common.showRecent') : $t('common.showAllCount', { count: allBoundaries.length })}
                  </button>
                {/if}
              </div>
              {#if allBoundaries.length === 0}
                <div class="text-[11px] text-dim">{$t('expert.cycleNoBoundaries')}</div>
              {:else}
                <div class="space-y-1.5">
                  {#each visibleBoundaries as b}
                    <div class="border border-border rounded px-2.5 py-1.5 text-[11px] font-mono space-y-0.5">
                      <div class="flex items-center justify-between gap-2 flex-wrap">
                        <span>{b.date} · ΔNDVI {fmt(b.drop_ndvi, 3)}</span>
                        <span class="chip text-[10px] {b.status === 'final' ? 'border-accent/40 text-accent' : 'border-warn/40 text-warn'}">
                          {b.status === 'final' ? $t('expert.cycleFinal') : $t('expert.cycleProvisional')}
                        </span>
                      </div>
                      {#if b.disambiguation}
                        <div class="text-[10px] text-dim">
                          {$t('expert.cycleDisambig', {
                            label: b.disambiguation.disambiguation_label,
                            dvh: b.disambiguation.delta_vh_db ?? '—',
                            dndmi: b.disambiguation.delta_ndmi ?? '—'
                          })}
                        </div>
                      {/if}
                    </div>
                  {/each}
                </div>
              {/if}
            {/if}

            {#if ablationRes}
              <div class="border-t border-border pt-2 space-y-1.5">
                <div class="text-[10px] uppercase tracking-wider text-dim">{$t('expert.qaAblationTitle')}</div>
                <table class="w-full text-[11px] font-mono">
                  <thead>
                    <tr class="text-dim text-start border-b border-border/60">
                      <th class="py-1 pe-2">{$t('expert.qaAblationMode')}</th>
                      <th class="py-1 pe-2">{$t('expert.qaAblationRetained')}</th>
                      <th class="py-1 pe-2">{$t('expert.qaAblationMeanValid')}</th>
                      <th class="py-1">{$t('expert.qaAblationMedianStd')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {#each ablationRows() as [qm, r]}
                      <tr class="border-t border-border/40">
                        <td class="py-1 pe-2">{qm}</td>
                        <td class="py-1 pe-2">{r.retained_field_dates}/{r.total_field_dates}</td>
                        <td class="py-1 pe-2">{fmt(r.mean_valid_pixel_fraction, 3)}</td>
                        <td class="py-1">{fmt(r.median_within_field_ndvi_std, 4)}</td>
                      </tr>
                    {/each}
                  </tbody>
                </table>
              </div>
            {/if}
          </div>
        {/if}

        <!-- per-date observation table (collapsible + paginated) -->
        <div class="panel p-2.5 overflow-x-auto">
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <div class="flex items-center gap-2 flex-wrap">
              <span class="text-[10px] uppercase tracking-wider text-dim">
                {$t('expert.observationsPerDate')}
                {hist.entity.type === 'field' ? $t('expert.validPixelsOnly') : $t('expert.rawQa')}
              </span>
              <span class="text-[11px] font-mono text-dim">
                {$t('expert.collapsedRowsSummary', { count: obsTableRows.length })}
              </span>
            </div>
            <div class="flex items-center gap-2">
              {#if obsTableOpen}
                <label class="text-[11px] text-dim flex items-center gap-1 cursor-pointer">
                  <input type="checkbox" bind:checked={obsFlaggedOnly} on:change={() => (obsPage = 1)} />
                  {$t('common.flaggedOnly')}
                </label>
              {/if}
              <button class="btn-ghost text-xs" on:click={() => (obsTableOpen = !obsTableOpen)}>
                {obsTableOpen ? $t('common.hideDetails') : $t('common.showDetails')}
              </button>
            </div>
          </div>

          {#if obsTableOpen}
            <table class="w-full text-[11px] font-mono mt-2">
              <thead>
                <tr class="text-dim text-start">
                  <th class="pe-2">{$t('expert.date')}</th>
                  <th class="pe-2">{$t('expert.crossDateCat')}</th>
                  {#if hist.entity.type === 'pixel'}
                    <th class="pe-2">{$t('expert.rowCol')}</th><th class="pe-2">{$t('expert.qa')}</th><th class="pe-2">{$t('expert.valid')}</th>
                  {:else}
                    <th class="pe-2">{$t('expert.fieldPx')}</th><th class="pe-2">{$t('expert.validPx')}</th><th class="pe-2">{$t('expert.fraction')}</th>
                  {/if}
                  {#each activeVars.slice(0, 4) as v}<th class="pe-2">{v}</th>{/each}
                </tr>
              </thead>
              <tbody>
                {#if hist.entity.type === 'pixel'}
                  {#each pagedObsRows.rows as o}
                    <tr class="border-t border-border/60 {o.observation_valid === false ? 'text-warn/80' : ''}">
                      <td class="pe-2">{o.date}</td>
                      <td class="pe-2">
                        <span class="chip text-[10px] {sceneCategory(o) === 'sar' ? 'border-sky-500/40 text-sky-300' : 'border-emerald-500/40 text-emerald-300'}">
                          {sceneCategory(o) === 'sar' ? $t('expert.badgeSar') : $t('expert.badgeOptical')}
                        </span>
                      </td>
                      <td class="pe-2">{o.in_scene === false ? '—' : `${o.row}/${o.col}`}</td>
                      <td class="pe-2" title={JSON.stringify(o.qa?.flags || o.qa?.class || '')}>
                        {o.in_scene === false ? $t('expert.out') : (o.qa?.convention === 'demo_categorical' || o.qa?.convention === 'sentinel2_scl'
                          ? $t('expert.cls', { value: o.qa?.class ?? '—' }) : (o.qa?.raw ?? '—'))}
                      </td>
                      <td class="pe-2">{o.in_scene === false ? '—' : (o.observation_valid ? '✓' : '✗')}</td>
                      {#each activeVars.slice(0, 4) as v}
                        <td class="pe-2">{o.in_scene === false ? '—' : fmt(o.values?.[v], 4)}</td>
                      {/each}
                    </tr>
                  {:else}
                    <tr><td colspan={5 + Math.min(4, activeVars.length)} class="py-2 text-dim">{$t('expert.noYearsMatch')}</td></tr>
                  {/each}
                {:else}
                  {#each pagedObsRows.rows as d}
                    <tr class="border-t border-border/60">
                      <td class="pe-2">{d.date}</td>
                      <td class="pe-2">
                        <span class="chip text-[10px] {sceneCategory(d) === 'sar' ? 'border-sky-500/40 text-sky-300' : 'border-emerald-500/40 text-emerald-300'}">
                          {sceneCategory(d) === 'sar' ? $t('expert.badgeSar') : $t('expert.badgeOptical')}
                        </span>
                      </td>
                      <td class="pe-2">{d.n_field_pixels}</td>
                      <td class="pe-2">{d.n_valid_pixels}</td>
                      <td class="pe-2">{fmt(d.valid_fraction, 3)}</td>
                      {#each activeVars.slice(0, 4) as v}
                        {@const p = fieldStat(v, d.date)}
                        <td class="pe-2" title={p?.reason || ''}>{p?.stats ? fmt(p.stats.mean, 4) : '—'}</td>
                      {/each}
                    </tr>
                  {:else}
                    <tr><td colspan={5 + Math.min(4, activeVars.length)} class="py-2 text-dim">{$t('expert.noYearsMatch')}</td></tr>
                  {/each}
                {/if}
              </tbody>
            </table>
            <PaginationBar
              page={pagedObsRows.page}
              totalPages={pagedObsRows.totalPages}
              startIdx={pagedObsRows.startIdx}
              endIdx={pagedObsRows.endIdx}
              total={pagedObsRows.total}
              on:change={(e) => (obsPage = e.detail)}
            />
          {/if}
        </div>

        <!-- weather strip (collapsible + paginated) -->
        <div class="panel p-2.5">
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <div class="flex items-center gap-2 flex-wrap">
              <span class="text-[10px] uppercase tracking-wider text-dim">{$t('expert.weatherTitle')}</span>
              {#if wx?.available}
                <span class="text-[11px] font-mono text-dim">{$t('expert.collapsedRowsSummary', { count: wxRows.length })}</span>
              {/if}
            </div>
            <div class="flex items-center gap-2 flex-wrap">
              {#if wx?.available && wxTableOpen}
                <div class="flex gap-1">
                  {#each Object.keys(wx.aggregates_by_date?.[Object.keys(wx.aggregates_by_date)[0]]?.windows || { '0': 1, '7': 1 }) as w}
                    <button class="chip text-[10px] {wxWindow === w ? 'border-accent/50 text-accent' : 'border-border text-dim'}"
                            on:click={() => (wxWindow = w)}> {$t('expert.antecedent', { days: w })}</button>
                  {/each}
                </div>
              {/if}
              {#if wx?.available}
                <button class="btn-ghost text-xs" on:click={() => (wxTableOpen = !wxTableOpen)}>
                  {wxTableOpen ? $t('common.hideDetails') : $t('common.showDetails')}
                </button>
              {/if}
            </div>
          </div>
          {#if wx?.available}
            {#if wxTableOpen}
              <div class="text-[10px] text-warn/80 my-1.5">
                {$t('expert.reanalysis')} {wx.disclaimer || ''}
              </div>
              <div class="overflow-x-auto">
                <table class="w-full text-[11px] font-mono">
                  <thead>
                    <tr class="text-dim text-start">
                      <th class="pe-2">{$t('expert.acqDate')}</th>
                      {#each WX_VARS as v}<th class="pe-2" title={$t('expert.ruleWindow', { days: wxWindow })}>{v.replace('_2m', '').replace('et0_fao_', 'ET0 ')}</th>{/each}
                    </tr>
                  </thead>
                  <tbody>
                    {#each pagedWxRows.rows as row}
                      <tr class="border-t border-border/60">
                        <td class="pe-2">{row.date}</td>
                        {#each row.cells as c}
                          <td class="pe-2" title={c ? `${c.rule}, ${c.n_obs}/${c.n_dates} obs` : $t('expert.unavailable')}>
                            {c?.value != null ? fmt(c.value, c.rule === 'sum' ? 1 : 2) : '—'}
                            {#if c && c.n_obs < c.n_dates}<span class="text-warn/70">*</span>{/if}
                          </td>
                        {/each}
                      </tr>
                    {/each}
                  </tbody>
                </table>
              </div>
              <PaginationBar
                page={pagedWxRows.page}
                totalPages={pagedWxRows.totalPages}
                startIdx={pagedWxRows.startIdx}
                endIdx={pagedWxRows.endIdx}
                total={pagedWxRows.total}
                on:change={(e) => (wxPage = e.detail)}
              />
              <div class="text-[10px] text-dim mt-1">{$t('expert.partialWindow')}</div>
            {/if}
          {:else}
            <div class="text-[11px] text-dim mt-1">
              {$t('expert.weatherUnavailable', { reason: wx?.reason || $t('common.unknown') })}
            </div>
          {/if}
        </div>

        <!-- detection evidence (hidden in blind review mode; collapsible + paginated) -->
        {#if !blind}
          <div class="panel p-2.5">
            <div class="flex items-center justify-between gap-2 flex-wrap">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="text-[10px] uppercase tracking-wider text-dim">
                  {$t('expert.anomalyEvidence')} {hist.detection ? `· ${hist.detection.granularity || ''} · ${hist.detection.engine}` : ''}
                </span>
                <span class="text-[11px] font-mono text-dim">
                  {$t('expert.collapsedRowsSummary', { count: hist.entity.type === 'pixel' ? detRows.length : fieldRegions.length })}
                </span>
              </div>
              <div class="flex items-center gap-2">
                {#if detTableOpen && hist.entity.type === 'pixel'}
                  <label class="text-[11px] text-dim flex items-center gap-1 cursor-pointer">
                    <input type="checkbox" bind:checked={detFlaggedOnly} on:change={() => (detPage = 1)} />
                    {$t('common.flaggedOnly')}
                  </label>
                {/if}
                <button class="btn-ghost text-xs" on:click={() => (detTableOpen = !detTableOpen)}>
                  {detTableOpen ? $t('common.hideDetails') : $t('common.showDetails')}
                </button>
              </div>
            </div>
            {#if detTableOpen}
              <div class="text-[11px] text-warn/90 my-2">
                {$t('expert.anomalyWarning')}
              </div>
              {#if hist.entity.type === 'pixel'}
                {#if detRows.length === 0}
                  <div class="text-[11px] text-dim">{$t('expert.noPatchEvidence')} {includeDetection ? '' : $t('expert.detectionOff')}</div>
                {:else}
                  <div class="overflow-x-auto">
                    <table class="w-full text-[11px] font-mono">
                      <thead><tr class="text-dim text-start">
                        <th class="pe-2">{$t('expert.date')}</th><th class="pe-2">{$t('expert.granularity')}</th><th class="pe-2">{$t('expert.ensembleRank')}</th>
                        <th class="pe-2">{$t('expert.support')}</th><th class="pe-2">{$t('expert.agreement')}</th><th class="pe-2">{$t('expert.flagged')}</th><th>{$t('expert.methodRanks')}</th>
                      </tr></thead>
                      <tbody>
                        {#each pagedDetRows.rows as o}
                          <tr class="border-t border-border/60">
                            <td class="pe-2">{o.date}</td>
                            <td class="pe-2">{o.detection.granularity}</td>
                            <td class="pe-2">{fmt(o.detection.ensemble_rank, 3)}</td>
                            <td class="pe-2">{fmt(o.detection.support_rank, 3)}</td>
                            <td class="pe-2">{o.detection.method_agreement}/{Object.keys(o.detection.method_ranks || {}).length}</td>
                            <td class="pe-2">{o.detection.flagged ? '⚑' : '·'}</td>
                            <td class="text-dim">
                              {#each Object.entries(o.detection.method_ranks || {}) as [m, r]}
                                <span class="me-2">{m.replace('_', ' ')}: {fmt(r, 3)}</span>
                              {/each}
                            </td>
                          </tr>
                        {/each}
                      </tbody>
                    </table>
                  </div>
                  <PaginationBar
                    page={pagedDetRows.page}
                    totalPages={pagedDetRows.totalPages}
                    startIdx={pagedDetRows.startIdx}
                    endIdx={pagedDetRows.endIdx}
                    total={pagedDetRows.total}
                    on:change={(e) => (detPage = e.detail)}
                  />
                {/if}
              {:else}
                {#if fieldRegions.length === 0}
                  <div class="text-[11px] text-dim">{$t('expert.noFieldRegions')} {includeDetection ? '' : $t('expert.detectionOff')}</div>
                {:else}
                  <div class="overflow-x-auto">
                    <table class="w-full text-[11px] font-mono">
                      <thead><tr class="text-dim text-start">
                        <th class="pe-2">{$t('expert.date')}</th><th class="pe-2">{$t('common.type_label')}</th><th class="pe-2">{$t('common.score_label')}</th>
                        <th class="pe-2">{$t('common.confidence_label')}</th><th class="pe-2">{$t('common.persistence_label')}</th><th>{$t('common.note')}</th>
                      </tr></thead>
                      <tbody>
                        {#each pagedFieldRegions.rows as r}
                          <tr class="border-t border-border/60">
                            <td class="pe-2">{r.date}</td>
                            <td class="pe-2">{r.anomaly_type ? $t(dynamicKey(typeKey(r.anomaly_type))) : '—'}</td>
                            <td class="pe-2">{fmt(r.score, 3)}</td>
                            <td class="pe-2">{fmt(r.confidence, 2)}</td>
                            <td class="pe-2">{r.persistence ?? '—'}</td>
                            <td class="text-dim">{$t('expert.regionEvidence')}</td>
                          </tr>
                        {/each}
                      </tbody>
                    </table>
                  </div>
                  <PaginationBar
                    page={pagedFieldRegions.page}
                    totalPages={pagedFieldRegions.totalPages}
                    startIdx={pagedFieldRegions.startIdx}
                    endIdx={pagedFieldRegions.endIdx}
                    total={pagedFieldRegions.total}
                    on:change={(e) => (detPage = e.detail)}
                  />
                {/if}
                {#if hist.tracklets?.length}
                  <div class="text-[11px] text-dim mt-1.5">
                    {$t('expert.trackedRegions', { count: hist.tracklets.length })}
                  </div>
                {/if}
              {/if}
            {/if}

            {#if hist.entity.type === 'field'}
              <div class="border-t border-border/60 mt-2.5 pt-2">
                <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">
                  {$t('expert.persistentSummaryTitle')}
                </div>
                {#if persistentLoading}
                  <div class="text-[11px] text-dim animate-pulse">{$t('common.loadingShort')}</div>
                {:else if persistentRes?.summary}
                  <div class="grid grid-cols-2 md:grid-cols-4 gap-2 text-[11px] font-mono">
                    <div class="border border-border rounded p-1.5">
                      <div class="text-dim">{$t('expert.persistentRate')}</div>
                      <div class="font-semibold">{fmt((persistentRes.summary.persistent_anomaly_rate ?? 0) * 100, 1)}%</div>
                    </div>
                    <div class="border border-border rounded p-1.5">
                      <div class="text-dim">{$t('expert.persistentMaxStreak')}</div>
                      <div class="font-semibold">{persistentRes.summary.max_consecutive_flagged ?? 0}</div>
                    </div>
                    <div class="border border-border rounded p-1.5">
                      <div class="text-dim">{$t('expert.persistentScoreMean')}</div>
                      <div class="font-semibold">{fmt(persistentRes.summary.mean_ensemble_score, 3)}</div>
                    </div>
                    <div class="border border-border rounded p-1.5">
                      <div class="text-dim">{$t('expert.persistentPixelHotspots')}</div>
                      <div class="font-semibold">{persistentRes.summary.persistent_hotspot_pixel_count ?? 0}</div>
                    </div>
                  </div>
                {:else}
                  <div class="text-[11px] text-dim">{$t('expert.persistentUnavailable')}</div>
                {/if}
              </div>
            {/if}
          </div>
        {/if}

        <!-- annotations -->
        <div class="panel p-2.5">
          <div class="text-[10px] uppercase tracking-wider text-dim mb-1.5">
            {$t('expert.annotationsTitle', { entity: entityWord, count: hist.annotations?.length || 0 })}
          </div>
          {#if hist.annotations?.length}
            <div class="space-y-1 mb-3">
              {#each pagedAnnotations.rows as a}
                <div class="border border-border rounded-md p-2">
                  <button class="w-full text-start flex items-center gap-2 text-[11px] flex-wrap" on:click={() => toggleAnnot(a)}>
                    <span class="chip" style="background:{LABEL_COLORS[a.label] || '#475569'}22; color:{LABEL_COLORS[a.label] || '#94a3b8'}; border-color:{LABEL_COLORS[a.label] || '#475569'}55">
                      {$t(dynamicKey(labelKey(a.label)))}
                    </span>
                    {#if a.observed_status}<span class="chip border border-border text-[10px] text-dim">{a.observed_status.replace(/_/g, ' ')}</span>{/if}
                    {#if a.agronomic_interpretation}<span class="chip border border-border text-[10px] text-dim">{a.agronomic_interpretation.replace(/_/g, ' ')}</span>{/if}
                    {#if a.blind_review}<span class="chip border border-accent/40 text-[10px] text-accent">{$t('expert.blindReviewTag')}</span>{/if}
                    {#if a.cause}<span class="text-dim">{$t('expert.cause', { cause: a.cause.replace(/_/g, ' ') })}</span>{/if}
                    <span class="text-dim">
                      {$t('expert.entityScopeConf', {
                        entity: a.entity_type === 'field' ? $t('expert.fieldWord') : $t('expert.pixelWord'),
                        scope: scopeText(a),
                        confidence: fmt(a.confidence, 2)
                      })}
                    </span>
                    <span style="color:{STATUS_COLORS[a.status] || '#94a3b8'}">● {$t(dynamicKey(statusKey(a.status)))}</span>
                    <span class="text-dim">{$t('expert.byRevision', { annotator: a.annotator, revision: a.current_revision })}</span>
                    <span class="text-dim ms-auto">{expandedAnnot === a.id ? '▾' : '▸'}</span>
                  </button>
                  {#if a.notes}<div class="text-[11px] text-dim mt-1">“{a.notes}”</div>{/if}
                  {#if expandedAnnot === a.id && annotDetail}
                    <div class="mt-2 border-t border-border/60 pt-1.5 text-[10px] font-mono text-dim space-y-0.5">
                      <div>
                        {$t('expert.annotationId', { id: annotDetail.id })} ·
                        {$t('expert.created', { date: annotDetail.created_at })} ·
                        {$t('expert.updated', { date: annotDetail.updated_at })}
                      </div>
                      <div>{$t('expert.dataset', { version: annotDetail.dataset_version })} ·
                        {$t('expert.features', { version: annotDetail.feature_version })}
                        {#if annotDetail.pixel_row != null}· {$t('expert.pixel', { row: annotDetail.pixel_row, col: annotDetail.pixel_col })}{/if}
                        {#if annotDetail.field_id}· {$t('expert.fieldInline', { id: annotDetail.field_id })}{/if}</div>
                      {#each annotDetail.revisions || [] as rev}
                        <div class="pt-0.5">
                          {$t('expert.revisionLine', { revision: rev.revision, date: rev.created_at, editor: rev.editor })}
                          {#if rev.comment}· «{rev.comment}»{/if}
                          · {$t('expert.labelInline', { label: rev.payload?.label })}{#if rev.payload?.cause} · {$t('expert.causeInline', { cause: rev.payload.cause })}{/if}
                        </div>
                      {/each}
                      <a class="text-accent" href="/annotations">{$t('expert.openAnnotations')}</a>
                    </div>
                  {/if}
                </div>
              {/each}
              <PaginationBar
                page={pagedAnnotations.page}
                totalPages={pagedAnnotations.totalPages}
                startIdx={pagedAnnotations.startIdx}
                endIdx={pagedAnnotations.endIdx}
                total={pagedAnnotations.total}
                on:change={(e) => (annotPage = e.detail)}
              />
            </div>
          {:else}
            <div class="text-[11px] text-dim mb-3">
              {$t('expert.noAnnotations')}
            </div>
          {/if}

          <!-- annotation form -->
          <div id="expert-label-panel" class="border border-border rounded-md p-2.5 space-y-2">
            <div class="text-[10px] uppercase tracking-wider text-dim">{$t('expert.annotateThis', { entity: entityWord })}</div>
            <div class="flex flex-wrap gap-2 items-center">
              <select class="input text-xs py-1" bind:value={form.label}>
                {#each taxonomy.labels as l}<option value={l}>{$t(dynamicKey(labelKey(l)))}</option>{/each}
              </select>
              <select class="input text-xs py-1" bind:value={form.cause}>
                <option value="">{$t('expert.causeOptional')}</option>
                {#each taxonomy.causes as c}<option value={c}>{c.replace(/_/g, ' ')}</option>{/each}
              </select>
              <label class="text-[11px] text-dim flex items-center gap-1">
                {$t('expert.confidenceInput')} <input type="number" min="0" max="1" step="0.05" class="input w-16 text-xs py-1" bind:value={form.confidence} />
              </label>
              <input class="input text-xs py-1 w-28" placeholder={$t('expert.annotatorId')} bind:value={form.annotator} />
            </div>
            {#if (taxonomy.observed_statuses?.length || taxonomy.agronomic_interpretations?.length || taxonomy.evidence_sources?.length)}
              <div class="flex flex-wrap gap-2 items-center">
                {#if taxonomy.observed_statuses?.length}
                  <select class="input text-xs py-1" bind:value={form.observed_status}>
                    <option value="">{$t('expert.observedStatusLabel')}</option>
                    {#each taxonomy.observed_statuses as os}<option value={os}>{os.replace(/_/g, ' ')}</option>{/each}
                  </select>
                {/if}
                {#if taxonomy.agronomic_interpretations?.length}
                  <select class="input text-xs py-1" bind:value={form.agronomic_interpretation}>
                    <option value="">{$t('expert.agronomicInterpLabel')}</option>
                    {#each taxonomy.agronomic_interpretations as ai}<option value={ai}>{ai.replace(/_/g, ' ')}</option>{/each}
                  </select>
                {/if}
                {#if taxonomy.evidence_sources?.length}
                  <select class="input text-xs py-1" bind:value={form.evidence_source}>
                    <option value="">{$t('expert.evidenceSourceLabel')}</option>
                    {#each taxonomy.evidence_sources as es}<option value={es}>{es.replace(/_/g, ' ')}</option>{/each}
                  </select>
                {/if}
              </div>
            {/if}
            <div class="flex flex-wrap gap-2 items-center">
              <select class="input text-xs py-1" bind:value={form.scope}>
                <option value="single">{$t('expert.singleDate')}</option>
                <option value="interval">{$t('expert.dateInterval')}</option>
                <option value="full">{$t('expert.entireHistory')}</option>
              </select>
              {#if form.scope !== 'full'}
                <input type="date" class="input text-xs py-1" bind:value={form.dateStart} />
                {#if form.scope === 'interval'}
                  <span class="text-dim text-xs">→</span>
                  <input type="date" class="input text-xs py-1" bind:value={form.dateEnd} />
                {/if}
              {/if}
            </div>
            <textarea class="input text-xs w-full" rows="2" placeholder={$t('expert.notesPlaceholder')} bind:value={form.notes}></textarea>
            <div class="flex items-center gap-3">
              <button class="btn text-xs" on:click={submitAnnotation}>{$t('expert.saveAnnotation')}</button>
              {#if formMsg}<span class="text-[11px] text-dim">{formMsg}</span>{/if}
            </div>
            <div class="text-[10px] text-dim">
              {$t('expert.labelsNote')}
            </div>
          </div>
        </div>
      {/if}
    </div>
  </div>
</div>
