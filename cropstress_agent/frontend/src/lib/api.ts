// Typed API client for the CropStress Agent backend.
// All calls are same-origin (vite proxy -> 127.0.0.1:8000).

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch { /* keep statusText */ }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => req<any>('/api/health'),
  overview: () => req<any>('/api/overview'),
  fields: () => req<{ fields: any[]; count: number; configured?: boolean }>('/api/fields'),
  scenes: () => req<{ scenes: any[]; count: number; configured?: boolean }>('/api/scenes'),
  anomalies: (params: { date?: string; field_id?: string; min_confidence?: number } = {}) => {
    const q = new URLSearchParams();
    if (params.date) q.set('date', params.date);
    if (params.field_id) q.set('field_id', params.field_id);
    if (params.min_confidence) q.set('min_confidence', String(params.min_confidence));
    return req<{ anomalies: any[]; count: number; engine: any }>(`/api/anomalies?${q}`);
  },
  tracks: () => req<{ tracks: any[]; count: number }>('/api/anomaly-tracks'),
  inspect: (date: string, lon: number, lat: number, params: { blind?: boolean; qa_mode?: string } = {}) =>
    req<any>(`/api/inspect?${qs({ date, lon, lat, ...params })}`),
  detectionRun: (date?: string) =>
    req<any>('/api/detection/run', { method: 'POST', body: JSON.stringify(date ? { date } : {}) }),
  investigate: (request: string, background = true) =>
    req<any>(`/api/agent/investigate?background=${background}`, {
      method: 'POST',
      body: JSON.stringify({ request })
    }),
  job: (id: string) => req<any>(`/api/agent/jobs/${id}`),
  jobs: () => req<{ jobs: any[] }>('/api/agent/jobs'),
  tools: () => req<{ tools: any[] }>('/api/agent/tools'),
  investigations: (limit = 50) => req<{ investigations: any[]; count: number }>(`/api/investigations?limit=${limit}`),
  investigation: (id: string) => req<any>(`/api/investigations/${id}`),
  deleteInvestigation: (id: string) => req<any>(`/api/investigations/${id}`, { method: 'DELETE' }),
  memory: (params: { field_id?: string; anomaly_type?: string; limit?: number } = {}) => {
    const q = new URLSearchParams();
    if (params.field_id) q.set('field_id', params.field_id);
    if (params.anomaly_type) q.set('anomaly_type', params.anomaly_type);
    if (params.limit) q.set('limit', String(params.limit));
    return req<{ records: any[]; count: number }>(`/api/memory?${q}`);
  },
  feedback: (record_id: number, feedback: string) =>
    req<any>('/api/memory/feedback', { method: 'POST', body: JSON.stringify({ record_id, feedback }) }),
  settings: () => req<any>('/api/settings'),
  saveSettings: (values: Record<string, any>) =>
    req<any>('/api/settings', { method: 'PUT', body: JSON.stringify({ values }) }),
  testLlm: (values: Record<string, any> = {}) =>
    req<any>('/api/settings/test-llm', { method: 'POST', body: JSON.stringify({ values }) }),
  evidenceMeta: (id: string) => req<any>(`/api/evidence/${id}`),
  tileUrl: (layer: string, date: string, z: number, x: number, y: number, qaMode?: string) =>
    `/api/tiles/${layer}/${date}/${z}/${x}/${y}.png${qaMode ? `?qa_mode=${encodeURIComponent(qaMode)}` : ''}`,
  evidenceFile: (bundle: string, file: string) => `/api/evidence/${bundle}/${file}`,
  exportUrl: (id: string, fmt: 'json' | 'md') => `/api/investigations/${id}/export/${fmt}`,

  // --- scientific inspection (expert workspace) ---
  pixelHistory: (params: {
    lon: number; lat: number; variables?: string; date_from?: string; date_to?: string;
    include_weather?: boolean; include_detection?: boolean; weather_windows?: string;
    blind?: boolean; qa_mode?: string;
  }) => req<any>(`/api/inspect/pixel/history?${qs(params)}`),
  fieldHistory: (params: {
    field_id: string; variables?: string; date_from?: string; date_to?: string;
    include_weather?: boolean; include_detection?: boolean; weather_windows?: string;
    blind?: boolean; qa_mode?: string;
  }) => req<any>(`/api/inspect/field/history?${qs(params)}`),
  fieldTimeseries: (fieldId: string, params: {
    date_from?: string; date_to?: string; blind?: boolean; qa_mode?: string;
  } = {}) => req<any>(`/api/fields/${encodeURIComponent(fieldId)}/timeseries?${qs(params)}`),
  extractCycles: (params: { field_id: string; crop?: string; qa_mode?: string }) =>
    req<any>(`/api/cycles/extract?${qs(params)}`),
  qaAblation: (params: { crop?: string; field_id?: string } = {}) =>
    req<any>(`/api/qa/ablation?${qs(params)}`),
  weatherAtDate: (params: {
    date: string; lon?: number; lat?: number; field_id?: string; windows?: string;
  }) => req<any>(`/api/weather/at-date?${qs(params)}`),

  // --- annotations ---
  annotationTaxonomy: () => req<any>('/api/annotations/taxonomy'),
  annotations: (params: {
    field_id?: string; label?: string; annotator?: string; status?: string;
    entity_type?: string; date_from?: string; date_to?: string; limit?: number;
  } = {}) => req<any>(`/api/annotations?${qs(params)}`),
  annotation: (id: string, revisions = true) =>
    req<any>(`/api/annotations/${id}?revisions=${revisions}`),
  createAnnotation: (payload: Record<string, any>) =>
    req<any>('/api/annotations', { method: 'POST', body: JSON.stringify(payload) }),
  createAnnotationBatch: (payload: Record<string, any>) =>
    req<{ created: any[]; count: number }>('/api/annotations/batch', { method: 'POST', body: JSON.stringify(payload) }),
  samplingQueue: (params: {
    n?: number; blind?: boolean; qa_mode?: string; crop_type?: string;
  } = {}) => req<any>(`/api/annotations/sampling-queue?${qs(params)}`),
  reviseAnnotation: (id: string, payload: Record<string, any>) =>
    req<any>(`/api/annotations/${id}`, { method: 'PUT', body: JSON.stringify(payload) }),
  reviewAnnotation: (id: string, payload: Record<string, any>) =>
    req<any>(`/api/annotations/${id}/review`, { method: 'POST', body: JSON.stringify(payload) }),
  annotationsCsvUrl: (params: Record<string, any> = {}) => `/api/annotations/export/csv?${qs(params)}`,
  annotationsGeoJsonUrl: (params: Record<string, any> = {}) => `/api/annotations/export/geojson?${qs(params)}`,

  // --- multi-method benchmark & persistent anomalies ---
  benchmarkMethods: () => req<any>('/api/benchmark/methods'),
  benchmarkPixelAnomalies: (params: {
    date?: string; field_id?: string; qa_mode?: string; crop_type?: string; max_dates?: number; limit?: number;
  } = {}) => req<any>(`/api/benchmark/pixel-anomalies?${qs(params)}`),
  benchmarkPersistentFarms: (params: {
    qa_mode?: string; crop_type?: string; max_dates?: number;
  } = {}) => req<any>(`/api/benchmark/persistent-farms?${qs(params)}`),
  fieldPersistentAnomalies: (fieldId: string, params: {
    qa_mode?: string; crop_type?: string;
  } = {}) => req<any>(`/api/fields/${encodeURIComponent(fieldId)}/persistent-anomalies?${qs(params)}`),
  benchmarkCalibrate: (payload: {
    qa_mode?: string; crop_type?: string; cal_fraction?: number; cal_fields?: string[]; max_dates?: number;
  } = {}) => req<any>('/api/benchmark/calibrate', { method: 'POST', body: JSON.stringify(payload) }),
  benchmarkEvaluate: (params: {
    qa_mode?: string; crop_type?: string; cal_fraction?: number; blind_only?: boolean; max_dates?: number;
  } = {}) => req<any>(`/api/benchmark/evaluate?${qs(params)}`),
  exportPixelAnomaliesUrl: (params: {
    field_id?: string; qa_mode?: string; crop_type?: string;
  } = {}) => `/api/export/pixel-anomalies?${qs(params)}`,

  // --- provenance / exports / validation ---
  dataSources: () => req<any>('/api/data-sources'),
  validation: () => req<any>('/api/validation'),
  exportPixels: (params: {
    date: string; field_id?: string; scope?: string; max_pixels?: number;
    include_detection?: boolean; include_unannotated?: boolean; valid_only?: boolean;
    qa_mode?: string;
  }) => req<any>(`/api/export/pixels?${qs(params)}`)
};

function qs(params: Record<string, any>): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') q.set(k, String(v));
  }
  return q.toString();
}

export const LABEL_COLORS: Record<string, string> = {
  normal: '#35d0a5',
  growth_anomaly: '#fbbf24',
  low_vegetation_activity: '#fb923c',
  moisture_related_anomaly: '#38bdf8',
  possible_vegetation_stress: '#fb923c',
  severe_growth_anomaly: '#fb7185',
  uncertain: '#94a3b8',
  nodata: '#64748b',
  not_assessable: '#64748b'
};

// English fallback labels. Routes with a locale store must prefer
// `labelText(key)` / `typeText(key)` / `statusText(key)` from lib/i18n so the
// UI can mirror them in Persian.
export const LABEL_TEXT: Record<string, string> = {
  normal: 'Normal',
  growth_anomaly: 'Growth anomaly',
  low_vegetation_activity: 'Low vegetation activity',
  moisture_related_anomaly: 'Moisture-related anomaly',
  possible_vegetation_stress: 'Possible vegetation stress',
  severe_growth_anomaly: 'Severe growth anomaly',
  uncertain: 'Uncertain',
  nodata: 'NoData',
  not_assessable: 'Not assessable'
};

export const STATUS_COLORS: Record<string, string> = {
  draft: '#94a3b8',
  submitted: '#60a5fa',
  reviewed: '#35d0a5',
  revoked: '#fb7185'
};

export const TYPE_COLORS: Record<string, string> = {
  spectral_anomaly: '#fbbf24',
  ndvi_trend_deviation: '#f472b6',
  temporal_growth_anomaly: '#f472b6', // deprecated report alias
  spatial_anomaly: '#a78bfa',
  persistent_anomaly: '#fb7185',
  uncertain_observation: '#94a3b8'
};

export const TYPE_LABELS: Record<string, string> = {
  spectral_anomaly: 'Spectral',
  ndvi_trend_deviation: 'NDVI trend deviation',
  temporal_growth_anomaly: 'NDVI trend deviation', // deprecated report alias
  spatial_anomaly: 'Spatial',
  persistent_anomaly: 'Persistent',
  uncertain_observation: 'Uncertain'
};

export function fmt(n: any, d = 2): string {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  return typeof n === 'number' ? n.toFixed(d) : String(n);
}


/** Locale-aware anomaly type label (`types.*` key), English fallback. */
export function typeKey(type: string): string {
  return `types.${type}`;
}

/** Locale-aware annotation label key (`labels.*`), English fallback. */
export function labelKey(label: string): string {
  return `labels.${label}`;
}

/** Locale-aware annotation status key (`statuses.*`). */
export function statusKey(status: string): string {
  return `statuses.${status}`;
}
