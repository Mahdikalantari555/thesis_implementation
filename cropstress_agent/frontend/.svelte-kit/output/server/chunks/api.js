async function req(path, init) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...init?.headers || {} },
    ...init
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json();
}
const api = {
  health: () => req("/api/health"),
  overview: () => req("/api/overview"),
  fields: () => req("/api/fields"),
  scenes: () => req("/api/scenes"),
  anomalies: (params = {}) => {
    const q = new URLSearchParams();
    if (params.date) q.set("date", params.date);
    if (params.field_id) q.set("field_id", params.field_id);
    if (params.min_confidence) q.set("min_confidence", String(params.min_confidence));
    return req(`/api/anomalies?${q}`);
  },
  tracks: () => req("/api/anomaly-tracks"),
  inspect: (date, lon, lat, params = {}) => req(`/api/inspect?${qs({ date, lon, lat, ...params })}`),
  detectionRun: (date) => req("/api/detection/run", { method: "POST", body: JSON.stringify(date ? { date } : {}) }),
  investigate: (request, background = true) => req(`/api/agent/investigate?background=${background}`, {
    method: "POST",
    body: JSON.stringify({ request })
  }),
  job: (id) => req(`/api/agent/jobs/${id}`),
  jobs: () => req("/api/agent/jobs"),
  tools: () => req("/api/agent/tools"),
  investigations: (limit = 50) => req(`/api/investigations?limit=${limit}`),
  investigation: (id) => req(`/api/investigations/${id}`),
  deleteInvestigation: (id) => req(`/api/investigations/${id}`, { method: "DELETE" }),
  memory: (params = {}) => {
    const q = new URLSearchParams();
    if (params.field_id) q.set("field_id", params.field_id);
    if (params.anomaly_type) q.set("anomaly_type", params.anomaly_type);
    if (params.limit) q.set("limit", String(params.limit));
    return req(`/api/memory?${q}`);
  },
  feedback: (record_id, feedback) => req("/api/memory/feedback", { method: "POST", body: JSON.stringify({ record_id, feedback }) }),
  settings: () => req("/api/settings"),
  saveSettings: (values) => req("/api/settings", { method: "PUT", body: JSON.stringify({ values }) }),
  testLlm: (values = {}) => req("/api/settings/test-llm", { method: "POST", body: JSON.stringify({ values }) }),
  evidenceMeta: (id) => req(`/api/evidence/${id}`),
  tileUrl: (layer, date, z, x, y, qaMode) => `/api/tiles/${layer}/${date}/${z}/${x}/${y}.png${qaMode ? `?qa_mode=${encodeURIComponent(qaMode)}` : ""}`,
  evidenceFile: (bundle, file) => `/api/evidence/${bundle}/${file}`,
  exportUrl: (id, fmt2) => `/api/investigations/${id}/export/${fmt2}`,
  // --- scientific inspection (expert workspace) ---
  pixelHistory: (params) => req(`/api/inspect/pixel/history?${qs(params)}`),
  fieldHistory: (params) => req(`/api/inspect/field/history?${qs(params)}`),
  fieldTimeseries: (fieldId, params = {}) => req(`/api/fields/${encodeURIComponent(fieldId)}/timeseries?${qs(params)}`),
  extractCycles: (params) => req(`/api/cycles/extract?${qs(params)}`),
  qaAblation: (params = {}) => req(`/api/qa/ablation?${qs(params)}`),
  weatherAtDate: (params) => req(`/api/weather/at-date?${qs(params)}`),
  // --- annotations ---
  annotationTaxonomy: () => req("/api/annotations/taxonomy"),
  annotations: (params = {}) => req(`/api/annotations?${qs(params)}`),
  annotation: (id, revisions = true) => req(`/api/annotations/${id}?revisions=${revisions}`),
  createAnnotation: (payload) => req("/api/annotations", { method: "POST", body: JSON.stringify(payload) }),
  reviseAnnotation: (id, payload) => req(`/api/annotations/${id}`, { method: "PUT", body: JSON.stringify(payload) }),
  reviewAnnotation: (id, payload) => req(`/api/annotations/${id}/review`, { method: "POST", body: JSON.stringify(payload) }),
  annotationsCsvUrl: (params = {}) => `/api/annotations/export/csv?${qs(params)}`,
  annotationsGeoJsonUrl: (params = {}) => `/api/annotations/export/geojson?${qs(params)}`,
  // --- provenance / exports / validation ---
  dataSources: () => req("/api/data-sources"),
  validation: () => req("/api/validation"),
  exportPixels: (params) => req(`/api/export/pixels?${qs(params)}`)
};
function qs(params) {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== void 0 && v !== null && v !== "") q.set(k, String(v));
  }
  return q.toString();
}
const LABEL_COLORS = {
  normal: "#35d0a5",
  growth_anomaly: "#fbbf24",
  possible_vegetation_stress: "#fb923c",
  severe_growth_anomaly: "#fb7185",
  uncertain: "#94a3b8",
  not_assessable: "#64748b"
};
const STATUS_COLORS = {
  draft: "#94a3b8",
  submitted: "#60a5fa",
  reviewed: "#35d0a5",
  revoked: "#fb7185"
};
const TYPE_COLORS = {
  spectral_anomaly: "#fbbf24",
  ndvi_trend_deviation: "#f472b6",
  temporal_growth_anomaly: "#f472b6",
  // deprecated report alias
  spatial_anomaly: "#a78bfa",
  persistent_anomaly: "#fb7185",
  uncertain_observation: "#94a3b8"
};
function fmt(n, d = 2) {
  if (n === null || n === void 0 || Number.isNaN(n)) return "—";
  return typeof n === "number" ? n.toFixed(d) : String(n);
}
function typeKey(type) {
  return `types.${type}`;
}
function labelKey(label) {
  return `labels.${label}`;
}
function statusKey(status) {
  return `statuses.${status}`;
}
export {
  LABEL_COLORS as L,
  STATUS_COLORS as S,
  TYPE_COLORS as T,
  api as a,
  fmt as f,
  labelKey as l,
  statusKey as s,
  typeKey as t
};
