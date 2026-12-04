/**
 * Storage, Export (CSV/GeoJSON), and Rule Evaluation Helpers for Labeling Studio
 */

import {
  type AnnotationRecord,
  type CriteriaRule,
  type PrimaryLabel,
} from "./labelingTypes";

const STORAGE_KEY = "agrianomaly_labeling_studio_annotations_v1";

/** Get stored annotations from browser localStorage */
export function getAnnotationsLocal(): AnnotationRecord[] {
  if (typeof window === "undefined" || !window.localStorage) return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

/** Save a new or updated annotation to localStorage */
export function saveAnnotationLocal(ann: AnnotationRecord): AnnotationRecord[] {
  if (typeof window === "undefined" || !window.localStorage) return [ann];
  const list = getAnnotationsLocal();
  const existingIdx = list.findIndex(a => a.id === ann.id);
  let updated: AnnotationRecord[];
  if (existingIdx >= 0) {
    updated = [...list];
    updated[existingIdx] = { ...ann, updated_at: new Date().toISOString() };
  } else {
    updated = [ann, ...list];
  }
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  } catch {
    // quota exceeded or private mode
  }
  return updated;
}

/** Batch save multiple annotations (e.g. from patch annotation) */
export function saveAnnotationsBatchLocal(anns: AnnotationRecord[]): AnnotationRecord[] {
  if (typeof window === "undefined" || !window.localStorage) return anns;
  const list = getAnnotationsLocal();
  const map = new Map<string, AnnotationRecord>();
  for (const item of list) map.set(item.id, item);
  for (const item of anns) map.set(item.id, item);
  const updated = Array.from(map.values()).sort(
    (a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime()
  );
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  } catch {
    // quota exceeded
  }
  return updated;
}

/** Delete an annotation from localStorage */
export function deleteAnnotationLocal(id: string): AnnotationRecord[] {
  if (typeof window === "undefined" || !window.localStorage) return [];
  const list = getAnnotationsLocal().filter(a => a.id !== id);
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
  } catch {
    // ignore
  }
  return list;
}

/** Delete all annotations from localStorage */
export function clearAnnotationsLocal(): void {
  if (typeof window === "undefined" || !window.localStorage) return;
  try {
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
}

/**
 * Generates patch pixel offsets around a center lon/lat.
 * Uses ~30m pixel spacing (approx 0.00027 degrees longitude, 0.00027 degrees latitude).
 */
export function computePatchPixels(
  centerLon: number,
  centerLat: number,
  centerRow: number | null,
  centerCol: number | null,
  patchSize: 1 | 3 | 5,
  fieldId: string
): Array<{
  lon: number;
  lat: number;
  row: number | null;
  col: number | null;
  fieldId: string;
}> {
  if (patchSize <= 1) {
    return [
      {
        lon: Number(centerLon.toFixed(6)),
        lat: Number(centerLat.toFixed(6)),
        row: centerRow,
        col: centerCol,
        fieldId,
      },
    ];
  }

  const radius = Math.floor(patchSize / 2);
  const degStep = 0.00027; // ~30m at 31 deg N latitude
  const pixels: Array<{
    lon: number;
    lat: number;
    row: number | null;
    col: number | null;
    fieldId: string;
  }> = [];

  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      pixels.push({
        lon: Number((centerLon + dx * degStep).toFixed(6)),
        lat: Number((centerLat - dy * degStep).toFixed(6)),
        row: centerRow != null ? centerRow + dy : null,
        col: centerCol != null ? centerCol + dx : null,
        fieldId,
      });
    }
  }

  return pixels;
}

/**
 * Rule evaluator: checks observed indicator values against criteria rule thresholds
 * and returns recommended label and triggered evidence tags.
 */
export function evaluateCriteriaRule(
  values: Record<string, number | null>,
  baseline: Record<string, number | null>,
  rule: CriteriaRule
): {
  recommendedLabel: PrimaryLabel;
  triggeredTags: string[];
  rationale: string;
} {
  const triggeredTags: string[] = [];
  const ndvi = values.ndvi;
  const savi = values.savi;
  const ndmi = values.ndmi;
  const lst = values.lst;

  const baseNdvi = baseline.ndvi;
  const baseLst = baseline.lst;

  // 1. Check NoData
  if (ndvi == null && ndmi == null && lst == null) {
    return {
      recommendedLabel: "nodata",
      triggeredTags: [],
      rationale: "No valid indicator observations available.",
    };
  }

  // 2. Check Vegetation Drop vs Baseline
  let vegStunted = false;
  if (ndvi != null && baseNdvi != null) {
    const deltaNdvi = ndvi - baseNdvi;
    if (deltaNdvi <= rule.thresholds.ndviDropVsBaseline) {
      vegStunted = true;
      triggeredTags.push("canopy_stunting");
      triggeredTags.push("historical_baseline_drop");
    }
  }

  if (savi != null && baseline.savi != null) {
    const deltaSavi = savi - baseline.savi;
    if (deltaSavi <= rule.thresholds.saviDropVsBaseline) {
      triggeredTags.push("chlorosis_yellowing");
    }
  }

  // 3. Check Moisture Deficit
  let moistureDeficit = false;
  if (ndmi != null && ndmi <= rule.thresholds.ndmiDeficitFloor) {
    moistureDeficit = true;
    triggeredTags.push("moisture_deficit");
  }

  // 4. Check Thermal Elevation
  let thermalElevated = false;
  if (lst != null && baseLst != null) {
    const deltaLst = lst - baseLst;
    if (deltaLst >= rule.thresholds.lstElevationDegC) {
      thermalElevated = true;
      triggeredTags.push("thermal_elevation");
    }
  }

  // Class assignment
  if (moistureDeficit && (vegStunted || thermalElevated)) {
    return {
      recommendedLabel: "moisture_related_anomaly",
      triggeredTags,
      rationale: `Moisture deficit (NDMI <= ${rule.thresholds.ndmiDeficitFloor}) co-occurring with canopy/thermal deviation.`,
    };
  }

  if (vegStunted) {
    return {
      recommendedLabel: "growth_anomaly",
      triggeredTags,
      rationale: `Canopy deviation below seasonal baseline (NDVI drop <= ${rule.thresholds.ndviDropVsBaseline}).`,
    };
  }

  if (ndvi != null && ndvi < 0.25) {
    triggeredTags.push("canopy_stunting");
    return {
      recommendedLabel: "low_vegetation_activity",
      triggeredTags,
      rationale: "Abnormally low absolute vegetation activity (NDVI < 0.25).",
    };
  }

  if (triggeredTags.length === 0 && ndvi != null && ndvi >= 0.35) {
    return {
      recommendedLabel: "normal",
      triggeredTags: [],
      rationale: "Trajectory within expected seasonal bounds; no anomalous deviations.",
    };
  }

  return {
    recommendedLabel: "uncertain",
    triggeredTags,
    rationale: "Observations present but insufficient conclusive divergence from baseline.",
  };
}

/** Export annotations to CSV with full criteria metadata */
export function exportAnnotationsToCsv(anns: AnnotationRecord[]): string {
  const headers = [
    "id",
    "entity_type",
    "field_id",
    "lon",
    "lat",
    "pixel_row",
    "pixel_col",
    "patch_size",
    "date_start",
    "date_end",
    "label",
    "evidence_tags",
    "evidence_indicators",
    "observed_status",
    "agronomic_interpretation",
    "ndvi",
    "savi",
    "evi",
    "ndmi",
    "msi",
    "lst",
    "tvdi",
    "eta",
    "baseline_median_ndvi",
    "delta_ndvi",
    "pheno_tau",
    "pheno_dsh",
    "criteria_rule_id",
    "criteria_rule_version",
    "blind_review",
    "confidence",
    "annotator",
    "notes",
    "created_at",
  ];

  const escapeCsv = (val: unknown): string => {
    if (val == null) return "";
    const str = String(val);
    if (str.includes(",") || str.includes('"') || str.includes("\n")) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  };

  const rows = anns.map(a => [
    escapeCsv(a.id),
    escapeCsv(a.entity_type),
    escapeCsv(a.field_id),
    escapeCsv(a.lon),
    escapeCsv(a.lat),
    escapeCsv(a.pixel_row),
    escapeCsv(a.pixel_col),
    escapeCsv(a.patch_size),
    escapeCsv(a.date_start),
    escapeCsv(a.date_end),
    escapeCsv(a.label),
    escapeCsv(a.evidence_tags.join(";")),
    escapeCsv(a.evidence_indicators.join(";")),
    escapeCsv(a.observed_status),
    escapeCsv(a.agronomic_interpretation),
    escapeCsv(a.indicator_values.ndvi),
    escapeCsv(a.indicator_values.savi),
    escapeCsv(a.indicator_values.evi),
    escapeCsv(a.indicator_values.ndmi),
    escapeCsv(a.indicator_values.msi),
    escapeCsv(a.indicator_values.lst),
    escapeCsv(a.indicator_values.tvdi),
    escapeCsv(a.indicator_values.eta),
    escapeCsv(a.temporal_statistics.baseline_median),
    escapeCsv(a.temporal_statistics.delta),
    escapeCsv(a.phenological_stage.tau),
    escapeCsv(a.phenological_stage.dsh),
    escapeCsv(a.criteria_rule.rule_id),
    escapeCsv(a.criteria_rule.rule_version),
    escapeCsv(a.blind_review),
    escapeCsv(a.confidence),
    escapeCsv(a.annotator),
    escapeCsv(a.notes),
    escapeCsv(a.created_at),
  ]);

  return [headers.join(","), ...rows.map(r => r.join(","))].join("\n");
}

/** Export annotations to GeoJSON FeatureCollection */
export function exportAnnotationsToGeoJson(anns: AnnotationRecord[]): {
  type: "FeatureCollection";
  features: Array<{
    type: "Feature";
    id: string;
    geometry: {
      type: "Point";
      coordinates: [number, number];
    };
    properties: Record<string, unknown>;
  }>;
} {
  return {
    type: "FeatureCollection",
    features: anns.map(a => ({
      type: "Feature",
      id: a.id,
      geometry: {
        type: "Point",
        coordinates: [a.lon, a.lat],
      },
      properties: {
        entity_type: a.entity_type,
        field_id: a.field_id,
        pixel_row: a.pixel_row,
        pixel_col: a.pixel_col,
        patch_size: a.patch_size,
        date_start: a.date_start,
        date_end: a.date_end,
        label: a.label,
        evidence_tags: a.evidence_tags,
        evidence_indicators: a.evidence_indicators,
        observed_status: a.observed_status,
        agronomic_interpretation: a.agronomic_interpretation,
        indicator_values: a.indicator_values,
        temporal_statistics: a.temporal_statistics,
        phenological_stage: a.phenological_stage,
        criteria_rule: a.criteria_rule,
        blind_review: a.blind_review,
        confidence: a.confidence,
        annotator: a.annotator,
        notes: a.notes,
        created_at: a.created_at,
      },
    })),
  };
}

/**
 * Triggers a browser download of a generated text/blob file.
 */
export function downloadFile(content: string, filename: string, mimeType: string): void {
  if (typeof document === "undefined") return;
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => {
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }, 100);
}
