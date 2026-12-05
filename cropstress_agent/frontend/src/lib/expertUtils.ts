/**
 * Pure UI/state helpers for the Expert Inspection workspace (/expert).
 *
 * Kept framework-agnostic so state transitions (Optical/SAR filtering,
 * blind-mode layer masking, dynamic patch footprint geometry, WGS84 extent
 * extraction, and MapLibre error mapping) can be unit-tested cleanly.
 */

export type DataCategory = 'all' | 'optical' | 'sar';
export type PatchFootprint = '1x1' | '3x3' | '5x5';

export interface SelectedPixel {
  lon: number;
  lat: number;
  pixel_row?: number | null;
  pixel_col?: number | null;
  field_id?: string | null;
}

export const OPTICAL_LAYERS = new Set([
  'rgb',
  'false_color',
  'ndvi',
  'savi',
  'ndmi',
  'ndwi',
  'ndre',
  'lst',
  'fmask'
]);

export const SAR_LAYERS = new Set(['vv', 'vh', 'vh_vv', 's1_rgb']);
export const SAR_VARS = ['vv', 'vh', 'vh_vv'];

export function sceneCategory(s: any): 'optical' | 'sar' {
  return s?.sensor_group === 'sar' || s?.is_sar === true || s?.sensor === 'S1'
    ? 'sar'
    : 'optical';
}

export function extractSceneWgs84Bounds(scene: any): {
  bounds: [number, number, number, number] | null;
  errorCode: string;
} {
  if (!scene) return { bounds: null, errorCode: '' };
  const raster = scene?.raster || {};
  const wgs = raster.bounds_wgs84;
  const validWgs =
    Array.isArray(wgs) &&
    wgs.length === 4 &&
    wgs.every((n: any) => Number.isFinite(Number(n)));
  if (validWgs) {
    return {
      bounds: wgs.map(Number) as [number, number, number, number],
      errorCode: ''
    };
  }
  return {
    bounds: null,
    errorCode: raster.bounds_wgs84_error ? String(raster.bounds_wgs84_error) : ''
  };
}

export function filterVisibleLayers<T extends { id: string }>(
  layers: readonly T[],
  dataCategory: DataCategory,
  blind: boolean
): T[] {
  return layers.filter((l) => {
    if (blind && l.id === 'anomaly') return false;
    if (dataCategory === 'optical') return OPTICAL_LAYERS.has(l.id) || l.id === 'anomaly';
    if (dataCategory === 'sar') return SAR_LAYERS.has(l.id) || l.id === 'anomaly';
    return true;
  });
}

export function resolveLayerForState(
  currentLayer: string,
  dataCategory: DataCategory,
  activeScene: any,
  blind: boolean
): string {
  const isSarContext =
    dataCategory === 'sar' ||
    (dataCategory === 'all' && activeScene != null && sceneCategory(activeScene) === 'sar');

  let next = currentLayer;
  if (blind && next === 'anomaly') {
    next = isSarContext ? 'vv' : 'ndvi';
  }
  if (isSarContext && OPTICAL_LAYERS.has(next)) {
    next = 'vv';
  } else if (!isSarContext && dataCategory === 'optical' && SAR_LAYERS.has(next)) {
    next = 'ndvi';
  } else if (dataCategory === 'all' && activeScene != null) {
    const cat = sceneCategory(activeScene);
    if (cat === 'optical' && SAR_LAYERS.has(next)) next = 'ndvi';
  }
  return next;
}

export function computePatchStepDeg(scene: any): { stepLon: number; stepLat: number } {
  const isSar = scene != null && sceneCategory(scene) === 'sar';
  const fallback = isSar ? 0.00009 : 0.00027; // ~10m S1 SAR vs ~30m HLS/Landsat
  const raster = scene?.raster;
  const wgs = raster?.bounds_wgs84;
  const width = Number(raster?.width);
  const height = Number(raster?.height);
  if (
    Array.isArray(wgs) &&
    wgs.length === 4 &&
    wgs.every((n: any) => Number.isFinite(Number(n))) &&
    Number.isFinite(width) &&
    width > 0 &&
    Number.isFinite(height) &&
    height > 0
  ) {
    const [w, s, e, n] = wgs.map(Number);
    const dx = Math.abs(e - w) / width;
    const dy = Math.abs(n - s) / height;
    if (dx >= 1e-5 && dx <= 0.02 && dy >= 1e-5 && dy <= 0.02) {
      return { stepLon: dx, stepLat: dy };
    }
  }
  return { stepLon: fallback, stepLat: fallback };
}

export function expandPatchGrid(
  lon: number,
  lat: number,
  size: PatchFootprint,
  fieldId?: string | null,
  scene?: any
): SelectedPixel[] {
  const half = size === '5x5' ? 2 : size === '3x3' ? 1 : 0;
  const { stepLon, stepLat } = computePatchStepDeg(scene);
  const pts: SelectedPixel[] = [];
  for (let dy = -half; dy <= half; dy++) {
    for (let dx = -half; dx <= half; dx++) {
      pts.push({
        lon: Number((lon + dx * stepLon).toFixed(6)),
        lat: Number((lat + dy * stepLat).toFixed(6)),
        field_id: fieldId ?? undefined
      });
    }
  }
  return pts;
}

export function primaryBannerVar(
  activeVars: readonly string[],
  activeScene: any,
  dataCategory: DataCategory
): string {
  const isSar =
    dataCategory === 'sar' ||
    (activeScene != null && sceneCategory(activeScene) === 'sar');
  if (isSar) {
    for (const cand of SAR_VARS) {
      if (activeVars.includes(cand)) return cand;
    }
    return 'vv';
  }
  if (activeVars.includes('ndvi')) return 'ndvi';
  const optActive = activeVars.find((v) => !SAR_VARS.includes(v));
  return optActive || activeVars[0] || 'ndvi';
}

export function formatMapErrorNotice(
  detailObj: { code?: string; source?: string; detail?: string; message?: string } | null | undefined,
  translate: (key: any, vars?: Record<string, string | number>) => string
): string {
  if (!detailObj) return '';
  if (detailObj.source === 'basemap') {
    return translate('map.basemapUnavailable');
  }
  const msgText = detailObj.detail || detailObj.message || detailObj.code || '';
  return msgText ? translate('map.mapError', { message: msgText }) : '';
}

export function sensorFilterForVar(varName: string): 'optical' | 'sar' {
  return SAR_VARS.includes(varName) ? 'sar' : 'optical';
}

export function yearOfDate(value: string | null | undefined): string {
  if (!value) return '';
  const m = String(value).trim().match(/^(\d{4})-/);
  return m ? m[1] : '';
}

export function extractYears(
  items: ReadonlyArray<string | { date?: string; acquisition_date?: string } | null | undefined>
): string[] {
  const years = new Set<string>();
  for (const it of items) {
    if (!it) continue;
    const raw = typeof it === 'string' ? it : (it.acquisition_date || it.date || '');
    const y = yearOfDate(raw);
    if (y) years.add(y);
  }
  return [...years].sort((a, b) => b.localeCompare(a));
}

export function matchesYearAndSearch(
  item: any,
  year: string,
  search = ''
): boolean {
  if (year && year !== 'all') {
    const raw = typeof item === 'string' ? item : (item?.acquisition_date || item?.date || '');
    if (yearOfDate(raw) !== year) return false;
  }
  const q = search.trim().toLowerCase();
  if (!q) return true;
  if (typeof item === 'string') return item.toLowerCase().includes(q);
  const fields = [item?.date, item?.sensor, item?.field_id, item?.id, item?.label, item?.quality?.flag];
  return fields.some((f) => f != null && String(f).toLowerCase().includes(q));
}

export function filterObservationsForVar(
  observations: readonly any[],
  varName: string,
  year = 'all'
): any[] {
  const target = sensorFilterForVar(varName);
  return (observations || []).filter((o) => {
    if (sceneCategory(o) !== target) return false;
    if (year && year !== 'all') {
      const y = yearOfDate(o?.acquisition_date || o?.date);
      if (y !== year) return false;
    }
    return true;
  });
}

export function filterFieldSeriesForVar(
  seriesPoints: readonly any[],
  dateMetaRows: readonly any[],
  varName: string,
  year = 'all'
): any[] {
  const target = sensorFilterForVar(varName);
  const byDate = new Map<string, any>();
  for (const row of dateMetaRows || []) {
    if (row?.date) byDate.set(row.date, row);
  }
  return (seriesPoints || []).filter((pt) => {
    const d = pt?.date || '';
    const meta = byDate.get(d);
    const cat: 'optical' | 'sar' = meta
      ? sceneCategory(meta)
      : (String(d).toUpperCase().endsWith('__S1') ? 'sar' : 'optical');
    if (cat !== target) return false;
    if (year && year !== 'all') {
      const y = yearOfDate(meta?.acquisition_date || d);
      if (y !== year) return false;
    }
    return true;
  });
}

export interface PaginatedResult<T> {
  rows: T[];
  page: number;
  totalPages: number;
  startIdx: number;
  endIdx: number;
  total: number;
}

export function paginateSlice<T>(
  items: readonly T[],
  page: number,
  pageSize: number
): PaginatedResult<T> {
  const safeSize = Math.max(1, Math.floor(pageSize || 10));
  const total = items?.length ?? 0;
  const totalPages = Math.max(1, Math.ceil(total / safeSize));
  const clampedPage = Math.min(Math.max(1, Math.floor(page || 1)), totalPages);
  if (total === 0) {
    return { rows: [], page: 1, totalPages: 1, startIdx: 0, endIdx: 0, total: 0 };
  }
  const offset = (clampedPage - 1) * safeSize;
  const rows = items.slice(offset, offset + safeSize);
  return {
    rows,
    page: clampedPage,
    totalPages,
    startIdx: offset + 1,
    endIdx: offset + rows.length,
    total
  };
}

export function sparklineAxisTicks(dates: readonly string[]): string[] {
  const list = (dates || []).filter(Boolean);
  if (!list.length) return [];
  if (list.length === 1) return [list[0]];
  if (list.length === 2) return [list[0], list[1]];
  const mid = list[Math.floor((list.length - 1) / 2)];
  const out = [list[0], mid, list[list.length - 1]];
  return out.filter((v, idx) => out.indexOf(v) === idx);
}

