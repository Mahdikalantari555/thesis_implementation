/**
 * Independent Evidence-Based Labeling Taxonomy, Criteria, and Schemas
 *
 * Requirements:
 * 1. Independent from anomaly model predictions (blind by default).
 * 2. Generated from predefined remote-sensing indicators, temporal behavior,
 *    and phenological context.
 * 3. Primary classes describe observable evidence, not confirmed causal diagnoses.
 * 4. Preserves uncertainty (uncertain, nodata).
 * 5. Full criteria snapshot recorded with every annotation.
 */

export type PrimaryLabel =
  | "normal"
  | "growth_anomaly"
  | "low_vegetation_activity"
  | "moisture_related_anomaly"
  | "uncertain"
  | "nodata";

export interface LabelTaxonomyItem {
  id: PrimaryLabel;
  nameKey: string;
  descKey: string;
  color: string;
  badgeBg: string;
  badgeBorder: string;
  badgeText: string;
}

export const PRIMARY_LABELS: LabelTaxonomyItem[] = [
  {
    id: "normal",
    nameKey: "labeling.taxonomy.normal.name",
    descKey: "labeling.taxonomy.normal.desc",
    color: "#059669", // emerald-600
    badgeBg: "bg-emerald-50 dark:bg-emerald-950/40",
    badgeBorder: "border-emerald-300 dark:border-emerald-800",
    badgeText: "text-emerald-800 dark:text-emerald-300",
  },
  {
    id: "growth_anomaly",
    nameKey: "labeling.taxonomy.growth_anomaly.name",
    descKey: "labeling.taxonomy.growth_anomaly.desc",
    color: "#e11d48", // rose-600
    badgeBg: "bg-rose-50 dark:bg-rose-950/40",
    badgeBorder: "border-rose-300 dark:border-rose-800",
    badgeText: "text-rose-800 dark:text-rose-300",
  },
  {
    id: "low_vegetation_activity",
    nameKey: "labeling.taxonomy.low_veg.name",
    descKey: "labeling.taxonomy.low_veg.desc",
    color: "#d97706", // amber-600
    badgeBg: "bg-amber-50 dark:bg-amber-950/40",
    badgeBorder: "border-amber-300 dark:border-amber-800",
    badgeText: "text-amber-800 dark:text-amber-300",
  },
  {
    id: "moisture_related_anomaly",
    nameKey: "labeling.taxonomy.moisture_anomaly.name",
    descKey: "labeling.taxonomy.moisture_anomaly.desc",
    color: "#0284c7", // sky-600
    badgeBg: "bg-sky-50 dark:bg-sky-950/40",
    badgeBorder: "border-sky-300 dark:border-sky-800",
    badgeText: "text-sky-800 dark:text-sky-300",
  },
  {
    id: "uncertain",
    nameKey: "labeling.taxonomy.uncertain.name",
    descKey: "labeling.taxonomy.uncertain.desc",
    color: "#8b5cf6", // violet-500
    badgeBg: "bg-violet-50 dark:bg-violet-950/40",
    badgeBorder: "border-violet-300 dark:border-violet-800",
    badgeText: "text-violet-800 dark:text-violet-300",
  },
  {
    id: "nodata",
    nameKey: "labeling.taxonomy.nodata.name",
    descKey: "labeling.taxonomy.nodata.desc",
    color: "#64748b", // slate-500
    badgeBg: "bg-slate-100 dark:bg-slate-800",
    badgeBorder: "border-slate-300 dark:border-slate-700",
    badgeText: "text-slate-700 dark:text-slate-300",
  },
];

export interface EvidenceTagItem {
  id: string;
  nameKey: string;
  category: "canopy" | "moisture" | "thermal" | "phenology" | "spatial";
}

export const EVIDENCE_TAGS: EvidenceTagItem[] = [
  { id: "canopy_stunting", nameKey: "labeling.tags.canopy_stunting", category: "canopy" },
  { id: "chlorosis_yellowing", nameKey: "labeling.tags.chlorosis_yellowing", category: "canopy" },
  { id: "delayed_canopy_closure", nameKey: "labeling.tags.delayed_canopy_closure", category: "canopy" },
  { id: "accelerated_senescence", nameKey: "labeling.tags.accelerated_senescence", category: "canopy" },
  { id: "moisture_deficit", nameKey: "labeling.tags.moisture_deficit", category: "moisture" },
  { id: "thermal_elevation", nameKey: "labeling.tags.thermal_elevation", category: "thermal" },
  { id: "sar_roughness_drop", nameKey: "labeling.tags.sar_roughness_drop", category: "canopy" },
  { id: "isolated_patch_drop", nameKey: "labeling.tags.isolated_patch_drop", category: "spatial" },
  { id: "uniform_field_drop", nameKey: "labeling.tags.uniform_field_drop", category: "spatial" },
  { id: "historical_baseline_drop", nameKey: "labeling.tags.historical_baseline_drop", category: "phenology" },
];

export type ObservedStatus =
  | "normal_trajectory"
  | "gradual_decline"
  | "abrupt_drop"
  | "harvest_or_cutoff"
  | "delayed_emergence"
  | "noisy_or_artefact"
  | "not_assessable";

export type AgronomicInterp =
  | "possible_water_deficit"
  | "possible_salinity_effect"
  | "lodging_or_canopy_damage"
  | "harvest_or_management"
  | "soil_or_cloud_artefact"
  | "unknown";

export interface CriteriaRule {
  id: string;
  nameKey: string;
  version: string;
  descriptionKey: string;
  thresholds: {
    ndviDropVsBaseline: number;
    ndmiDeficitFloor: number;
    saviDropVsBaseline: number;
    lstElevationDegC: number;
  };
}

export const CRITERIA_RULES: CriteriaRule[] = [
  {
    id: "rule_v1.2_standard",
    nameKey: "labeling.criteria.rule_v1_2.name",
    version: "1.2.0",
    descriptionKey: "labeling.criteria.rule_v1_2.desc",
    thresholds: {
      ndviDropVsBaseline: -0.15,
      ndmiDeficitFloor: 0.20,
      saviDropVsBaseline: -0.12,
      lstElevationDegC: 4.0,
    },
  },
  {
    id: "rule_v1.1_strict_moisture",
    nameKey: "labeling.criteria.rule_strict_moisture.name",
    version: "1.1.0",
    descriptionKey: "labeling.criteria.rule_strict_moisture.desc",
    thresholds: {
      ndviDropVsBaseline: -0.10,
      ndmiDeficitFloor: 0.15,
      saviDropVsBaseline: -0.08,
      lstElevationDegC: 5.5,
    },
  },
  {
    id: "rule_v1.0_custom",
    nameKey: "labeling.criteria.rule_custom.name",
    version: "1.0.0-custom",
    descriptionKey: "labeling.criteria.rule_custom.desc",
    thresholds: {
      ndviDropVsBaseline: -0.12,
      ndmiDeficitFloor: 0.18,
      saviDropVsBaseline: -0.10,
      lstElevationDegC: 3.5,
    },
  },
];

export interface AnnotationRecord {
  id: string;
  entity_type: "pixel" | "patch";
  field_id: string;
  pixel_row: number | null;
  pixel_col: number | null;
  lon: number;
  lat: number;
  patch_size: number; // 1 for single pixel, 9 for 3x3, 25 for 5x5
  date_start: string;
  date_end: string | null;
  label: PrimaryLabel;
  evidence_tags: string[];
  evidence_indicators: string[];
  observed_status: ObservedStatus | null;
  agronomic_interpretation: AgronomicInterp | null;
  indicator_values: Record<string, number | null>;
  temporal_statistics: {
    baseline_median: number | null;
    delta: number | null;
    trend_30d: number | null;
  };
  phenological_stage: {
    dsh: number | null;
    tau: number | null;
    stage_name: string;
  };
  criteria_rule: {
    rule_id: string;
    rule_version: string;
    thresholds: Record<string, number>;
  };
  blind_review: boolean;
  confidence: number;
  annotator: string;
  notes: string;
  status: "draft" | "submitted" | "reviewed";
  created_at: string;
  updated_at: string;
}

export type EvidenceLayerCategory = "vegetation" | "moisture" | "energy_water" | "phenology";

export interface EvidenceLayerMeta {
  id: string;
  label: string;
  category: EvidenceLayerCategory;
  unit?: string;
  validRange?: [number, number];
  descriptionKey: string;
}

export const EVIDENCE_LAYERS: EvidenceLayerMeta[] = [
  // 1. Vegetation indicators
  { id: "ndvi", label: "NDVI", category: "vegetation", unit: "[-1, 1]", validRange: [-0.2, 1.0], descriptionKey: "labeling.layer.ndvi.desc" },
  { id: "savi", label: "SAVI", category: "vegetation", unit: "[-1, 1]", validRange: [-0.2, 1.0], descriptionKey: "labeling.layer.savi.desc" },
  { id: "evi", label: "EVI", category: "vegetation", unit: "[-1, 2.5]", validRange: [-0.2, 2.0], descriptionKey: "labeling.layer.evi.desc" },

  // 2. Moisture and surface indicators
  { id: "ndmi", label: "NDMI", category: "moisture", unit: "[-1, 1]", validRange: [-0.5, 0.9], descriptionKey: "labeling.layer.ndmi.desc" },
  { id: "msi", label: "MSI", category: "moisture", unit: "[0, 4]", validRange: [0.0, 4.0], descriptionKey: "labeling.layer.msi.desc" },
  { id: "lst", label: "LST", category: "moisture", unit: "°C", validRange: [10, 60], descriptionKey: "labeling.layer.lst.desc" },
  { id: "tvdi", label: "TVDI", category: "moisture", unit: "[0, 1]", validRange: [0.0, 1.0], descriptionKey: "labeling.layer.tvdi.desc" },

  // 3. Energy and water-balance indicators
  { id: "eta", label: "ETa", category: "energy_water", unit: "mm/d", validRange: [0.0, 12.0], descriptionKey: "labeling.layer.eta.desc" },
  { id: "etrf", label: "ETrF", category: "energy_water", unit: "[0, 1.5]", validRange: [0.0, 1.5], descriptionKey: "labeling.layer.etrf.desc" },
  { id: "cwsi_et", label: "CWSI_ET", category: "energy_water", unit: "[0, 1]", validRange: [0.0, 1.0], descriptionKey: "labeling.layer.cwsi_et.desc" },
];
