/**
 * datasetLoader.ts — Pure, deterministic parsers and adapters for making the
 * platform field-registry and benchmark dataset flexible across archives
 * (e.g., 32-field MPC GeoJSON subset, custom wheat/rice ROIs, live
 * cropstress_agent backend, or legacy fallback registry).
 *
 * Strictly zero data fabrication: absent channels/scores stay `null` with
 * `"absent"` provenance.
 */
import type { Field, ModelId, Obs, ObsProvenance } from "../data/data";
import type { ScoreProvenanceState } from "../data/channels";

const CHANNEL_KEYS = [
  "ndvi",
  "evi",
  "savi",
  "ndmi",
  "tvdi",
  "cwsi",
  "eta",
  "lst",
  "precip",
  "temp",
] as const;

export interface GeoJsonFeature {
  type?: string;
  id?: string | number;
  properties?: Record<string, unknown> | null;
  geometry?: {
    type?: string;
    coordinates?: unknown;
  } | null;
}

export interface AgentFieldItem {
  id: string;
  name?: string;
  crop?: string;
  area_ha?: number | null;
  block?: string | null;
  variety?: string | null;
  municipality?: string | null;
  geometry?: {
    type?: string;
    coordinates?: unknown;
  } | null;
}

export interface AgentSceneItem {
  date: string;
  acquisition_date?: string;
  sensor?: string;
}

export interface AgentTimelineRow {
  date: string;
  acquisition_date?: string;
  sensor?: string;
  tau?: number | null;
  ndvi?: number | null;
  ndmi?: number | null;
  scores?: Record<string, number | null>;
  ensemble_score?: number | null;
}

const MODEL_IDS: ModelId[] = [
  "phenology_robust_z",
  "isolation_forest",
  "ssl_temporal_ae",
  "olmoearth_phase_if",
  "hitl_calibrated_meta",
];

function isFiniteNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

/** Convert a GeoJSON `[lon, lat]` exterior ring into Leaflet `[lat, lon]` points. */
export function extractLatLonRing(geometry: { type?: string; coordinates?: unknown } | null | undefined): [number, number][] {
  if (!geometry || !geometry.coordinates) return [];
  let rawRing: unknown = null;
  if (geometry.type === "Polygon" && Array.isArray(geometry.coordinates)) {
    rawRing = geometry.coordinates[0];
  } else if (geometry.type === "MultiPolygon" && Array.isArray(geometry.coordinates)) {
    // Pick largest outer ring by vertex count for overview rendering
    let best: unknown[] = [];
    for (const poly of geometry.coordinates) {
      if (Array.isArray(poly) && Array.isArray(poly[0]) && poly[0].length > best.length) {
        best = poly[0];
      }
    }
    rawRing = best;
  }
  if (!Array.isArray(rawRing)) return [];

  const pts: [number, number][] = [];
  for (const pt of rawRing) {
    if (Array.isArray(pt) && pt.length >= 2 && isFiniteNum(pt[0]) && isFiniteNum(pt[1])) {
      pts.push([pt[1], pt[0]]);
    }
  }
  return pts;
}

/** Approximate geodesic polygon area in hectares from `[lat, lon]` ring. */
export function computeRingAreaHa(ring: [number, number][]): number | null {
  if (ring.length < 3) return null;
  const R = 6371008.8;
  const toRad = (deg: number) => (deg * Math.PI) / 180;
  let area = 0;
  for (let i = 0; i < ring.length; i++) {
    const [lat1, lon1] = ring[i];
    const [lat2, lon2] = ring[(i + 1) % ring.length];
    area += toRad(lon2 - lon1) * (2 + Math.sin(toRad(lat1)) + Math.sin(toRad(lat2)));
  }
  const sqMeters = Math.abs((area * R * R) / 2.0);
  if (!Number.isFinite(sqMeters) || sqMeters <= 0) return null;
  return Math.round((sqMeters / 10_000) * 100) / 100;
}

export function computeRingCentroid(ring: [number, number][]): [number, number] {
  if (!ring.length) return [31.0217, 48.2794];
  let sumLat = 0;
  let sumLon = 0;
  for (const [lat, lon] of ring) {
    sumLat += lat;
    sumLon += lon;
  }
  return [
    Math.round((sumLat / ring.length) * 1e6) / 1e6,
    Math.round((sumLon / ring.length) * 1e6) / 1e6,
  ];
}

/** Populate `neighbors` (k=4 nearest by Euclidean degree distance) for spatial ops. */
export function attachCentroidNeighbors(fields: Field[], k = 4): Field[] {
  if (fields.length <= 1) return fields;
  return fields.map(f => {
    const dists = fields
      .filter(other => other.id !== f.id)
      .map(other => ({
        id: other.id,
        d: Math.hypot(other.centroid[0] - f.centroid[0], other.centroid[1] - f.centroid[1]),
      }))
      .sort((a, b) => a.d - b.d)
      .slice(0, Math.min(k, fields.length - 1))
      .map(x => x.id);
    return { ...f, neighbors: dists };
  });
}

function pickStr(props: Record<string, unknown>, keys: string[]): string {
  for (const k of keys) {
    const v = props[k];
    if (typeof v === "string" && v.trim()) return v.trim();
    if (typeof v === "number" && Number.isFinite(v)) return String(v);
  }
  return "";
}

function pickNum(props: Record<string, unknown>, keys: string[]): number | null {
  for (const k of keys) {
    const v = props[k];
    if (typeof v === "number" && Number.isFinite(v)) return v;
    if (typeof v === "string" && v.trim()) {
      const parsed = Number(v);
      if (Number.isFinite(parsed)) return parsed;
    }
  }
  return null;
}

/**
 * Parse a GeoJSON FeatureCollection (e.g., `Farms_subset.geojson` with 32 fields)
 * into platform `Field[]`. Throws descriptive Error on malformed input.
 */
export function parseGeoJsonFields(raw: unknown): Field[] {
  if (!raw || typeof raw !== "object") {
    throw new Error("GeoJSON must be a JSON object");
  }
  const obj = raw as { type?: string; features?: GeoJsonFeature[] };
  if (obj.type !== "FeatureCollection" || !Array.isArray(obj.features)) {
    throw new Error("Expected GeoJSON FeatureCollection with a features array");
  }

  const parsed: Field[] = [];
  const seenIds = new Set<string>();

  obj.features.forEach((feat, idx) => {
    const props = (feat?.properties && typeof feat.properties === "object" ? feat.properties : {}) as Record<string, unknown>;
    const ring = extractLatLonRing(feat?.geometry);
    if (!ring.length) return;

    let fid = pickStr(props, ["field_id", "Field_ID", "id", "ID", "code", "Code", "name", "Name"]);
    if (!fid && feat?.id != null) fid = String(feat.id);
    if (!fid) fid = `F-${String(idx + 1).padStart(3, "0")}`;
    if (seenIds.has(fid)) {
      fid = `${fid}_${idx + 1}`;
    }
    seenIds.add(fid);

    const code = pickStr(props, ["code", "Code", "field_id", "Field_ID", "id"]) || fid;
    const name = pickStr(props, ["name", "Name", "farm_name", "label"]) || code;
    const crop = pickStr(props, ["crop", "Crop", "crop_type", "variety", "Variety"]);
    const farm = pickStr(props, ["farm", "Farm", "agro_industry", "unit", "estate"]) || "—";
    const municipality = pickStr(props, ["municipality", "region", "district", "block"]) || "—";
    const block = pickStr(props, ["block", "Block", "section"]) || null;
    const variety = pickStr(props, ["variety", "Variety"]) || crop || null;
    const areaHa = pickNum(props, ["area_ha", "areaHa", "Area_Ha", "hectares", "area"]) ?? computeRingAreaHa(ring);

    parsed.push({
      id: fid,
      code,
      name,
      farm,
      municipality,
      block,
      areaHa: areaHa != null ? Math.round(areaHa * 100) / 100 : null,
      variety,
      planted: pickStr(props, ["planted", "planting_date"]) || null,
      harvest: pickStr(props, ["harvest", "harvest_date"]) || null,
      centroid: computeRingCentroid(ring),
      polygon: ring,
      baselineHealth: null,
      neighbors: [],
      contractVersion: 5,
    });
  });

  if (!parsed.length) {
    throw new Error("GeoJSON contained no valid Polygon or MultiPolygon features");
  }
  return attachCentroidNeighbors(parsed);
}

/** Convert `/api/fields` records from cropstress_agent into platform `Field[]`. */
export function convertAgentFieldsToFields(rawFields: AgentFieldItem[]): Field[] {
  const out: Field[] = [];
  for (const item of rawFields || []) {
    if (!item?.id) continue;
    const ring = extractLatLonRing(item.geometry);
    if (!ring.length) continue;
    out.push({
      id: item.id,
      code: item.id,
      name: item.name || item.id,
      farm: item.crop ? item.crop : "—",
      municipality: item.municipality || item.block || "—",
      block: item.block || null,
      areaHa: isFiniteNum(item.area_ha) ? Math.round(item.area_ha * 100) / 100 : computeRingAreaHa(ring),
      variety: item.variety || item.crop || null,
      planted: null,
      harvest: null,
      centroid: computeRingCentroid(ring),
      polygon: ring,
      baselineHealth: null,
      neighbors: [],
      contractVersion: 5,
    });
  }
  return attachCentroidNeighbors(out);
}

/**
 * Assemble sparse, honest `Obs[]` series per field from live `cropstress_agent`
 * scenes and `/api/fields/{fid}/persistent-anomalies` timelines. Missing
 * channels/scores stay `null` (`provenance: "absent"`).
 */
export function buildLiveSeriesByField(params: {
  fields: Field[];
  scenes: AgentSceneItem[];
  timelinesByField: Record<string, AgentTimelineRow[]>;
}): { axis: string[]; seriesByField: Record<string, Obs[]> } {
  const { fields, scenes, timelinesByField } = params;
  const dateSet = new Set<string>();
  for (const s of scenes) {
    if (s?.date) dateSet.add(s.date);
  }
  for (const rows of Object.values(timelinesByField)) {
    for (const r of rows || []) {
      if (r?.date) dateSet.add(r.date);
    }
  }
  const axis = Array.from(dateSet).sort();

  const absentProv = {} as ObsProvenance;
  for (const c of CHANNEL_KEYS) {
    (absentProv as unknown as Record<string, string>)[c] = "absent";
  }

  const seriesByField: Record<string, Obs[]> = {};
  for (const f of fields) {
    const byDate = new Map<string, AgentTimelineRow>();
    for (const row of timelinesByField[f.id] || []) {
      if (row?.date) byDate.set(row.date, row);
    }

    seriesByField[f.id] = axis.map((d, idx) => {
      const row = byDate.get(d);
      const scores = {} as Record<ModelId, number | null>;
      const scoreProv = {} as Record<ModelId, ScoreProvenanceState>;
      const scoreFormula = {} as Record<ModelId, string | null>;

      for (const mid of MODEL_IDS) {
        const rawVal = mid === "hitl_calibrated_meta" ? row?.ensemble_score : row?.scores?.[mid];
        const finite = isFiniteNum(rawVal) ? rawVal : null;
        scores[mid] = finite;
        scoreProv[mid] = finite != null ? "model" : "absent";
        scoreFormula[mid] = finite != null ? `${mid}:live_bridge` : null;
      }

      const ndvi = isFiniteNum(row?.ndvi) ? row.ndvi : null;
      const ndmi = isFiniteNum(row?.ndmi) ? row.ndmi : null;
      const prov: ObsProvenance = {
        ...absentProv,
        ndvi: ndvi != null ? "observed" : "absent",
        ndmi: ndmi != null ? "observed" : "absent",
      };

      const hasAnyScore = MODEL_IDS.some(m => scores[m] != null);
      const missing = ndvi == null && ndmi == null && !hasAnyScore;

      return {
        date: d,
        sampleDate: d,
        idx,
        acquisitionDate: row?.acquisition_date || d.slice(0, 10),
        missing,
        stalenessReason: missing ? "no live observation" : null,
        ndvi,
        evi: null,
        savi: null,
        ndmi,
        tvdi: null,
        cwsi: null,
        eta: null,
        lst: null,
        precip: null,
        temp: null,
        scores,
        scoreProvenance: scoreProv,
        scoreFormulaId: scoreFormula,
        provenance: prov,
        scoreCollinearity: null,
      };
    });
  }

  return { axis, seriesByField };
}

export function computeCoverage(dates: string[]): {
  first: string;
  last: string;
  yearStart: string;
  yearEnd: string;
} {
  if (!dates.length) {
    return { first: "—", last: "—", yearStart: "—", yearEnd: "—" };
  }
  const first = dates[0]?.slice(0, 7) ?? "—";
  const last = dates[dates.length - 1]?.slice(0, 7) ?? "—";
  return {
    first,
    last,
    yearStart: dates[0]?.slice(0, 4) || "—",
    yearEnd: dates[dates.length - 1]?.slice(0, 4) || "—",
  };
}
