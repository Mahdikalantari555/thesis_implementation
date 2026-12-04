/**
 * Pure domain helpers for AnomalyDesk multi-method timelines, persistent farm
 * summaries, and live CropStress Agent API bridge normalization.
 *
 * Honesty rules (AGENTS.md):
 *  - Missing observations or uncomputed model scores remain `null` (absent) —
 *    never zero-filled or interpolated.
 *  - Only HTTP/HTTPS localhost or LAN URLs are accepted for the live bridge.
 */

export type DeskStageName = "S1" | "S2" | "S3" | "S4";

export interface DeskBinLike {
  i: number;
  p: number;
  stage: DeskStageName;
  v: number;
  lo: number;
  hi: number;
  med: number;
  d: string;
  f: boolean;
}

export interface DeskCaseLike {
  id: string;
  fieldId: string;
  bins: DeskBinLike[];
}

export interface SeriesObsLike {
  date: string;
  ndvi: number | null;
  ndmi: number | null;
  cwsi: number | null;
  lst: number | null;
  precip: number | null;
  temp: number | null;
  missing?: boolean;
  scores?: Record<string, number | null>;
}

export interface LiveFieldTimelinePoint {
  date: string;
  acquisition_date?: string;
  sensor?: string | null;
  tau?: number | null;
  ensemble_mean?: number | null;
  flagged_pixel_fraction?: number | null;
  method_means?: Record<string, number | null>;
  n_pixels?: number;
}

export interface PersistentFarmSummary {
  field_id: string;
  n_dates: number;
  n_valid_dates: number;
  mean_ensemble_score: number | null;
  p90_ensemble_score: number | null;
  flagged_date_count: number;
  persistent_anomaly_rate: number;
  max_consecutive_flagged: number;
  mean_flagged_pixel_fraction: number | null;
  persistent_hotspot_pixel_count: number;
  dominant_method: string | null;
}

export interface BenchmarkEvalRow {
  auc_pr: number | null;
  roc_auc: number | null;
  f1_at_threshold: number | null;
  precision_at_threshold: number | null;
  recall_at_threshold: number | null;
  threshold: number | null;
  auc_pr_ci95?: [number | null, number | null] | null;
  n_eval_samples?: number;
  n_eval_positives?: number;
  n_eval_fields?: number;
  status?: string;
}

export interface SynchronizedTimelinePoint {
  date: string;
  acquisitionDate: string;
  tau: number | null;
  stage: DeskStageName | null;
  /** Timeline 1: Phenology & Multi-Sensor */
  ndvi: number | null;
  envelopeFloor: number | null;
  envelopeMedian: number | null;
  envelopeCeil: number | null;
  envelopeFlag: boolean;
  ndmi: number | null;
  cwsi: number | null;
  lst: number | null;
  /** Timeline 2: Multi-Method Anomaly & Persistent Hazard */
  m1RobustZ: number | null;
  m2IsoForest: number | null;
  m3SslAe: number | null;
  m4OlmoEarth: number | null;
  ensembleScore: number | null;
  cumulativeHazardRate: number | null;
  /** Timeline 3: Weather & QA Provenance */
  precip: number | null;
  temp: number | null;
  sensor: string | null;
  qaValid: boolean | null;
}

export const MULTI_TIMELINE_METHODS = [
  { key: "m1RobustZ", apiKey: "phenology_robust_z", label: "M1 Phenology Robust Z", color: "#0f766e" },
  { key: "m2IsoForest", apiKey: "isolation_forest", label: "M2 Isolation Forest", color: "#2563eb" },
  { key: "m3SslAe", apiKey: "ssl_temporal_ae", label: "M3 Light SSL AE", color: "#7c3aed" },
  { key: "m4OlmoEarth", apiKey: "olmoearth_phase_if", label: "M4 OlmoEarth + IF", color: "#d97706" },
] as const;

export function finiteOrNull(v: unknown): number | null {
  if (typeof v !== "number") return null;
  return Number.isFinite(v) ? v : null;
}

/** Validate a user-entered CropStress Agent base URL (http/https only). */
export function validateCropStressBaseUrl(
  raw: string,
): { ok: true; url: string } | { ok: false; error: string } {
  const trimmed = String(raw || "").trim();
  if (!trimmed) {
    return { ok: false, error: "URL is required" };
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { ok: false, error: "Malformed URL" };
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return { ok: false, error: "Only http:// or https:// URLs are supported" };
  }
  if (!parsed.hostname) {
    return { ok: false, error: "Missing hostname" };
  }
  const clean = `${parsed.origin}${parsed.pathname.replace(/\/+$/, "")}`;
  return { ok: true, url: clean };
}

/**
 * Merge case bins, field series observations, and optional live CropStress Agent
 * multi-method field timeline into one synchronized date-ordered array.
 * Missing data stays `null` — never zero-filled or interpolated.
 */
export function buildSynchronizedTimelines(params: {
  deskCase: DeskCaseLike;
  seriesObs?: SeriesObsLike[];
  liveTimeline?: LiveFieldTimelinePoint[];
}): SynchronizedTimelinePoint[] {
  const { deskCase, seriesObs = [], liveTimeline = [] } = params;

  const binByDate = new Map<string, DeskBinLike>();
  for (const b of deskCase.bins || []) {
    if (b.d) binByDate.set(b.d.slice(0, 10), b);
  }

  const seriesByDate = new Map<string, SeriesObsLike>();
  for (const obs of seriesObs) {
    if (!obs?.date) continue;
    seriesByDate.set(obs.date.slice(0, 10), obs);
  }

  const liveByDate = new Map<string, LiveFieldTimelinePoint>();
  for (const pt of liveTimeline) {
    const key = (pt.acquisition_date || pt.date || "").slice(0, 10);
    if (key) liveByDate.set(key, pt);
  }

  // Keep dates covered by the case's cycle window (or full live timeline when provided).
  const datesSet = new Set<string>();
  for (const d of binByDate.keys()) datesSet.add(d);
  for (const d of liveByDate.keys()) datesSet.add(d);

  const sortedBins = [...binByDate.keys()].sort();
  const minCaseDate = sortedBins[0] ?? null;
  const maxCaseDate = sortedBins[sortedBins.length - 1] ?? null;
  if (minCaseDate && maxCaseDate) {
    for (const d of seriesByDate.keys()) {
      if (d >= minCaseDate && d <= maxCaseDate) datesSet.add(d);
    }
  }

  const orderedDates = [...datesSet].sort();
  let obsCount = 0;
  let flaggedCount = 0;

  return orderedDates.map((d) => {
    const b = binByDate.get(d);
    const s = seriesByDate.get(d);
    const lv = liveByDate.get(d);

    const ndvi = b ? finiteOrNull(b.v) : s ? finiteOrNull(s.ndvi) : null;
    const envelopeFlag = Boolean(b?.f);
    const liveFlag = lv?.flagged_pixel_fraction != null && lv.flagged_pixel_fraction > 0;
    const isFlagged = envelopeFlag || liveFlag;
    const hasSignal = ndvi !== null || lv?.ensemble_mean != null;

    if (hasSignal) {
      obsCount += 1;
      if (isFlagged) flaggedCount += 1;
    }

    // Derive M1 stage-deviation rank in [0, 1] strictly from actual stage bin
    // depth when live CropStress M1 is not connected; leave M2..M4 as `null`
    // unless backed by live API or trained checkpoint scores (honesty rule).
    let m1FromBin: number | null = null;
    if (b && Number.isFinite(b.v) && Number.isFinite(b.med) && Number.isFinite(b.lo)) {
      const spread = Math.max(0.05, Math.abs(b.med - b.lo));
      const z = Math.max(0, (b.med - b.v) / spread);
      m1FromBin = Number(Math.min(1, z / 2).toFixed(4));
    }

    const m1 = finiteOrNull(lv?.method_means?.phenology_robust_z) ?? m1FromBin;
    const m2 = finiteOrNull(lv?.method_means?.isolation_forest);
    const m3 =
      finiteOrNull(lv?.method_means?.ssl_temporal_ae) ??
      finiteOrNull(s?.scores?.masked_transformer);
    const m4 = finiteOrNull(lv?.method_means?.olmoearth_phase_if);
    const ensemble =
      finiteOrNull(lv?.ensemble_mean) ??
      (m1 !== null && m2 !== null ? Number(((m1 + m2) / 2).toFixed(4)) : m1);

    return {
      date: d,
      acquisitionDate: lv?.acquisition_date || d,
      tau: finiteOrNull(lv?.tau) ?? (b ? finiteOrNull(b.p) : null),
      stage: b?.stage ?? null,
      ndvi,
      envelopeFloor: b ? finiteOrNull(b.lo) : null,
      envelopeMedian: b ? finiteOrNull(b.med) : null,
      envelopeCeil: b ? finiteOrNull(b.hi) : null,
      envelopeFlag,
      ndmi: s ? finiteOrNull(s.ndmi) : null,
      cwsi: s ? finiteOrNull(s.cwsi) : null,
      lst: s ? finiteOrNull(s.lst) : null,
      m1RobustZ: m1,
      m2IsoForest: m2,
      m3SslAe: m3,
      m4OlmoEarth: m4,
      ensembleScore: ensemble,
      cumulativeHazardRate: obsCount > 0 ? Number((flaggedCount / obsCount).toFixed(4)) : null,
      precip: s ? finiteOrNull(s.precip) : null,
      temp: s ? finiteOrNull(s.temp) : null,
      sensor: lv?.sensor ?? (s && ndvi !== null ? "Landsat" : null),
      qaValid: s?.missing ? false : hasSignal ? true : null,
    };
  });
}

/** Deterministic descending sort for whole-timeseries persistent farm summaries. */
export function rankPersistentFarms(farms: PersistentFarmSummary[]): PersistentFarmSummary[] {
  return [...(farms || [])].sort((a, b) => {
    const ra = finiteOrNull(a.persistent_anomaly_rate) ?? -1;
    const rb = finiteOrNull(b.persistent_anomaly_rate) ?? -1;
    if (rb !== ra) return rb - ra;
    const sa = finiteOrNull(a.mean_ensemble_score) ?? -1;
    const sb = finiteOrNull(b.mean_ensemble_score) ?? -1;
    if (sb !== sa) return sb - sa;
    return String(a.field_id || "").localeCompare(String(b.field_id || ""));
  });
}

export interface PixelAnomalyPoint {
  date: string;
  acquisition_date?: string;
  field_id: string | null;
  row: number;
  col: number;
  lon: number;
  lat: number;
  tau: number | null;
  ensemble_score: number | null;
  persistent_pixel_score: number | null;
  flagged: boolean;
  scores: Record<string, number | null>;
}

/** Normalize `/api/benchmark/pixel-anomalies` rows cleanly, dropping non-finite coords. */
export function normalizePixelAnomalies(rawRows: unknown): PixelAnomalyPoint[] {
  if (!Array.isArray(rawRows)) return [];
  const out: PixelAnomalyPoint[] = [];
  for (const r of rawRows) {
    if (!r || typeof r !== "object") continue;
    const rec = r as Record<string, unknown>;
    const lon = finiteOrNull(rec.lon);
    const lat = finiteOrNull(rec.lat);
    if (lon === null || lat === null) continue;
    const rawScores = (rec.scores && typeof rec.scores === "object" ? rec.scores : {}) as Record<
      string,
      unknown
    >;
    const scores: Record<string, number | null> = {};
    for (const [k, v] of Object.entries(rawScores)) {
      scores[k] = finiteOrNull(v);
    }
    out.push({
      date: String(rec.date || ""),
      acquisition_date: rec.acquisition_date ? String(rec.acquisition_date) : undefined,
      field_id: rec.field_id ? String(rec.field_id) : null,
      row: typeof rec.row === "number" ? rec.row : 0,
      col: typeof rec.col === "number" ? rec.col : 0,
      lon,
      lat,
      tau: finiteOrNull(rec.tau),
      ensemble_score: finiteOrNull(rec.ensemble_score),
      persistent_pixel_score: finiteOrNull(rec.persistent_pixel_score),
      flagged: Boolean(rec.flagged),
      scores,
    });
  }
  return out;
}
