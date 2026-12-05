import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  computePatchStepDeg,
  expandPatchGrid,
  extractSceneWgs84Bounds,
  extractYears,
  filterFieldSeriesForVar,
  filterObservationsForVar,
  filterVisibleLayers,
  formatMapErrorNotice,
  matchesYearAndSearch,
  paginateSlice,
  primaryBannerVar,
  resolveLayerForState,
  sceneCategory,
  sensorFilterForVar,
  sparklineAxisTicks
} from '../src/lib/expertUtils.ts';

const SAMPLE_LAYERS = [
  { id: 'rgb' },
  { id: 'ndvi' },
  { id: 'vv' },
  { id: 'vh' },
  { id: 'anomaly' }
] as const;

test('sceneCategory distinguishes SAR from optical scenes', () => {
  assert.equal(sceneCategory({ date: '2024-05-01__S1', sensor: 'S1', is_sar: true }), 'sar');
  assert.equal(sceneCategory({ date: '2024-05-01', sensor_group: 'sar' }), 'sar');
  assert.equal(sceneCategory({ date: '2024-05-01__S30', sensor: 'S30' }), 'optical');
});

test('filterVisibleLayers strips anomaly layer during blind review and isolates sensor group', () => {
  const blindAll = filterVisibleLayers(SAMPLE_LAYERS, 'all', true).map((l) => l.id);
  assert.ok(!blindAll.includes('anomaly'));
  assert.deepEqual(blindAll, ['rgb', 'ndvi', 'vv', 'vh']);

  const sarOpen = filterVisibleLayers(SAMPLE_LAYERS, 'sar', false).map((l) => l.id);
  assert.deepEqual(sarOpen, ['vv', 'vh', 'anomaly']);

  const sarBlind = filterVisibleLayers(SAMPLE_LAYERS, 'sar', true).map((l) => l.id);
  assert.deepEqual(sarBlind, ['vv', 'vh']);
});

test('resolveLayerForState exits anomaly when blind=true and swaps Optical<->SAR cleanly', () => {
  const sarScene = { date: '2024-06-01__S1', sensor_group: 'sar', is_sar: true };
  const optScene = { date: '2024-06-05__L30', sensor_group: 'optical', is_sar: false };

  assert.equal(resolveLayerForState('anomaly', 'optical', optScene, true), 'ndvi');
  assert.equal(resolveLayerForState('anomaly', 'sar', sarScene, true), 'vv');
  assert.equal(resolveLayerForState('anomaly', 'all', sarScene, true), 'vv');
  assert.equal(resolveLayerForState('ndvi', 'all', sarScene, false), 'vv');
  assert.equal(resolveLayerForState('vv', 'all', optScene, false), 'ndvi');
  assert.equal(resolveLayerForState('vh_vv', 'all', sarScene, false), 'vh_vv');
});

test('extractSceneWgs84Bounds validates bounds_wgs84 without falling back to projected coords', () => {
  const ok = extractSceneWgs84Bounds({
    raster: {
      bounds: [233010, 3428850, 247890, 3443010],
      bounds_wgs84: [48.1, 30.9, 48.3, 31.1]
    }
  });
  assert.deepEqual(ok.bounds, [48.1, 30.9, 48.3, 31.1]);
  assert.equal(ok.errorCode, '');

  const missing = extractSceneWgs84Bounds({
    raster: { bounds: [233010, 3428850, 247890, 3443010], bounds_wgs84: null, bounds_wgs84_error: 'missing_crs' }
  });
  assert.equal(missing.bounds, null);
  assert.equal(missing.errorCode, 'missing_crs');
});

test('computePatchStepDeg and expandPatchGrid derive resolution from scene raster', () => {
  const sarScene = {
    sensor_group: 'sar',
    raster: { width: 1000, height: 1000, bounds_wgs84: [48.1, 31.0, 48.2, 31.1] }
  };
  const step = computePatchStepDeg(sarScene);
  assert.ok(Math.abs(step.stepLon - 0.0001) < 1e-9);
  assert.ok(Math.abs(step.stepLat - 0.0001) < 1e-9);

  const pts = expandPatchGrid(48.15, 31.05, '3x3', 'F-01', sarScene);
  assert.equal(pts.length, 9);
  assert.equal(pts[0].lon, 48.1499);
  assert.equal(pts[8].lon, 48.1501);
  assert.equal(pts[4].field_id, 'F-01');

  const sarFallback = computePatchStepDeg({ sensor_group: 'sar' });
  const optFallback = computePatchStepDeg({ sensor_group: 'optical' });
  assert.ok(sarFallback.stepLon < optFallback.stepLon);
});

test('primaryBannerVar picks VV/VH on SAR dates even in dataCategory=all', () => {
  const sarScene = { date: '2024-06-01__S1', sensor_group: 'sar', is_sar: true };
  const optScene = { date: '2024-06-05__L30', sensor_group: 'optical', is_sar: false };
  assert.equal(primaryBannerVar(['ndvi', 'vv', 'vh'], sarScene, 'all'), 'vv');
  assert.equal(primaryBannerVar(['ndvi', 'vh'], sarScene, 'all'), 'vh');
  assert.equal(primaryBannerVar(['ndvi', 'vv'], optScene, 'all'), 'ndvi');
});

test('formatMapErrorNotice handles basemap unavailable and HTTP error payloads', () => {
  const dict: Record<string, string> = {
    'map.basemapUnavailable': 'basemap offline',
    'map.mapError': 'Map notice: {message}'
  };
  const tr = (k: string, vars?: Record<string, string | number>) => {
    let out = dict[k] || k;
    if (vars) for (const [vk, vv] of Object.entries(vars)) out = out.replace(`{${vk}}`, String(vv));
    return out;
  };
  assert.equal(formatMapErrorNotice({ source: 'basemap', code: 'unavailable' }, tr), 'basemap offline');
  assert.equal(
    formatMapErrorNotice({ source: 'overlay', code: 'http_error', detail: '404 Not Found' }, tr),
    'Map notice: 404 Not Found'
  );
  assert.equal(formatMapErrorNotice({ source: 'map', code: 'unavailable' }, tr), 'Map notice: unavailable');
});

test('filterObservationsForVar and filterFieldSeriesForVar prevent cross-sensor curve shattering', () => {
  assert.equal(sensorFilterForVar('ndvi'), 'optical');
  assert.equal(sensorFilterForVar('vv'), 'sar');
  assert.equal(sensorFilterForVar('vh_vv'), 'sar');

  const obs = [
    { date: '2023-05-01__S30', sensor_group: 'optical', values: { ndvi: 0.62, vv: null } },
    { date: '2024-05-01__S30', sensor_group: 'optical', values: { ndvi: 0.68, vv: null } },
    { date: '2024-05-04__S1', sensor_group: 'sar', values: { ndvi: null, vv: -11.2 } },
    { date: '2024-05-10__S30', sensor_group: 'optical', values: { ndvi: null, vv: null } }, // real optical gap
    { date: '2024-05-16__S1', sensor_group: 'sar', values: { ndvi: null, vv: -10.8 } }
  ];

  // Optical chart keeps ONLY optical scenes (including real optical gap), never S1 dates
  assert.deepEqual(
    filterObservationsForVar(obs, 'ndvi', 'all').map((o) => o.date),
    ['2023-05-01__S30', '2024-05-01__S30', '2024-05-10__S30']
  );
  // Year scoping narrows further without cross-sensor leakage
  assert.deepEqual(
    filterObservationsForVar(obs, 'ndvi', '2024').map((o) => o.date),
    ['2024-05-01__S30', '2024-05-10__S30']
  );
  // SAR chart keeps ONLY S1 dates
  assert.deepEqual(
    filterObservationsForVar(obs, 'vv', 'all').map((o) => o.date),
    ['2024-05-04__S1', '2024-05-16__S1']
  );

  // Field series uses dateMetaRows for sensor identification
  const metaRows = obs.map(({ date, sensor_group }) => ({ date, sensor_group }));
  const ndviSeries = obs.map((o) => ({ date: o.date, stats: o.values.ndvi != null ? { mean: o.values.ndvi } : null }));
  const vvSeries = obs.map((o) => ({ date: o.date, stats: o.values.vv != null ? { mean: o.values.vv } : null }));
  assert.deepEqual(
    filterFieldSeriesForVar(ndviSeries, metaRows, 'ndvi', '2024').map((p) => p.date),
    ['2024-05-01__S30', '2024-05-10__S30']
  );
  assert.deepEqual(
    filterFieldSeriesForVar(vvSeries, metaRows, 'vv', 'all').map((p) => p.date),
    ['2024-05-04__S1', '2024-05-16__S1']
  );
});

test('extractYears, matchesYearAndSearch, paginateSlice, and sparklineAxisTicks handle long archives', () => {
  const scenes = [
    { date: '2022-03-01__L30', sensor: 'L30', field_id: 'F-01' },
    { date: '2024-06-15__S1', sensor: 'S1', field_id: 'F-02' },
    { date: '2023-09-10__S30', sensor: 'S30', field_id: 'F-03' },
    { date: '2024-06-20__S30', sensor: 'S30', field_id: 'F-02' }
  ];
  assert.deepEqual(extractYears(scenes), ['2024', '2023', '2022']);
  assert.equal(matchesYearAndSearch(scenes[1], '2024', 's1'), true);
  assert.equal(matchesYearAndSearch(scenes[1], '2023', 's1'), false);
  assert.equal(matchesYearAndSearch(scenes[3], '2024', 'f-02'), true);

  const items = Array.from({ length: 25 }, (_, i) => i + 1);
  const p2 = paginateSlice(items, 2, 10);
  assert.equal(p2.page, 2);
  assert.equal(p2.totalPages, 3);
  assert.equal(p2.startIdx, 11);
  assert.equal(p2.endIdx, 20);
  assert.deepEqual(p2.rows, [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]);

  const clamped = paginateSlice(items, 99, 10);
  assert.equal(clamped.page, 3);
  assert.equal(clamped.startIdx, 21);
  assert.equal(clamped.endIdx, 25);

  const empty = paginateSlice([], 2, 10);
  assert.equal(empty.total, 0);
  assert.equal(empty.totalPages, 1);
  assert.equal(empty.startIdx, 0);

  assert.deepEqual(
    sparklineAxisTicks(['2020-01-01', '2021-01-01', '2022-01-01', '2023-01-01', '2024-01-01']),
    ['2020-01-01', '2022-01-01', '2024-01-01']
  );
  assert.deepEqual(sparklineAxisTicks(['2024-01-01']), ['2024-01-01']);
});
