import test from "node:test";
import assert from "node:assert/strict";
import {
  computePatchPixels,
  evaluateCriteriaRule,
  exportAnnotationsToCsv,
  exportAnnotationsToGeoJson,
} from "./labelingStorage";
import { CRITERIA_RULES, type AnnotationRecord } from "./labelingTypes";

test("computePatchPixels returns single pixel for patchSize 1", () => {
  const pts = computePatchPixels(48.25, 31.02, 10, 20, 1, "F-001");
  assert.equal(pts.length, 1);
  assert.equal(pts[0].lon, 48.25);
  assert.equal(pts[0].lat, 31.02);
  assert.equal(pts[0].row, 10);
  assert.equal(pts[0].col, 20);
});

test("computePatchPixels returns 9 pixels for 3x3 patch and 25 for 5x5", () => {
  const p3 = computePatchPixels(48.25, 31.02, 10, 20, 3, "F-001");
  assert.equal(p3.length, 9);
  assert.equal(p3.some(p => p.row === 9 && p.col === 19), true);
  assert.equal(p3.some(p => p.row === 11 && p.col === 21), true);

  const p5 = computePatchPixels(48.25, 31.02, 10, 20, 5, "F-001");
  assert.equal(p5.length, 25);
});

test("evaluateCriteriaRule flags nodata when all values are null", () => {
  const rule = CRITERIA_RULES[0];
  const res = evaluateCriteriaRule({ ndvi: null, ndmi: null, lst: null }, {}, rule);
  assert.equal(res.recommendedLabel, "nodata");
  assert.equal(res.triggeredTags.length, 0);
});

test("evaluateCriteriaRule flags growth_anomaly on severe NDVI baseline drop", () => {
  const rule = CRITERIA_RULES[0];
  const res = evaluateCriteriaRule(
    { ndvi: 0.35, savi: 0.28, ndmi: 0.30, lst: 28 },
    { ndvi: 0.58, savi: 0.45, lst: 28 },
    rule
  );
  assert.equal(res.recommendedLabel, "growth_anomaly");
  assert.ok(res.triggeredTags.includes("canopy_stunting"));
  assert.ok(res.triggeredTags.includes("historical_baseline_drop"));
});

test("evaluateCriteriaRule flags moisture_related_anomaly on moisture deficit + thermal elevation", () => {
  const rule = CRITERIA_RULES[0];
  const res = evaluateCriteriaRule(
    { ndvi: 0.38, savi: 0.30, ndmi: 0.14, lst: 37.0 },
    { ndvi: 0.42, savi: 0.35, lst: 30.0 },
    rule
  );
  assert.equal(res.recommendedLabel, "moisture_related_anomaly");
  assert.ok(res.triggeredTags.includes("moisture_deficit"));
  assert.ok(res.triggeredTags.includes("thermal_elevation"));
});

test("evaluateCriteriaRule assigns normal when within nominal bounds", () => {
  const rule = CRITERIA_RULES[0];
  const res = evaluateCriteriaRule(
    { ndvi: 0.62, savi: 0.50, ndmi: 0.38, lst: 29.0 },
    { ndvi: 0.60, savi: 0.48, lst: 29.5 },
    rule
  );
  assert.equal(res.recommendedLabel, "normal");
});

test("exportAnnotationsToCsv and exportAnnotationsToGeoJson output valid structured deliverables", () => {
  const sample: AnnotationRecord = {
    id: "ann-test-1",
    entity_type: "pixel",
    field_id: "F-001",
    pixel_row: 15,
    pixel_col: 22,
    lon: 48.256,
    lat: 31.018,
    patch_size: 1,
    date_start: "2020-04-15",
    date_end: null,
    label: "growth_anomaly",
    evidence_tags: ["canopy_stunting", "chlorosis_yellowing"],
    evidence_indicators: ["ndvi", "savi"],
    observed_status: "gradual_decline",
    agronomic_interpretation: "possible_water_deficit",
    indicator_values: { ndvi: 0.32, savi: 0.25, ndmi: null },
    temporal_statistics: { baseline_median: 0.54, delta: -0.22, trend_30d: -0.05 },
    phenological_stage: { dsh: 140, tau: 0.42, stage_name: "grand_growth" },
    criteria_rule: { rule_id: "rule_v1.2_standard", rule_version: "1.2.0", thresholds: { ndviDropVsBaseline: -0.15 } },
    blind_review: true,
    confidence: 0.85,
    annotator: "evaluator-1",
    notes: "Observable canopy thinning relative to ratoon cycle expectation.",
    status: "submitted",
    created_at: "2026-12-04T12:00:00Z",
    updated_at: "2026-12-04T12:00:00Z",
  };

  const csv = exportAnnotationsToCsv([sample]);
  assert.ok(csv.includes("ann-test-1"));
  assert.ok(csv.includes("growth_anomaly"));
  assert.ok(csv.includes("canopy_stunting;chlorosis_yellowing"));

  const gj = exportAnnotationsToGeoJson([sample]);
  assert.equal(gj.type, "FeatureCollection");
  assert.equal(gj.features.length, 1);
  assert.equal(gj.features[0].geometry.type, "Point");
  assert.equal(gj.features[0].geometry.coordinates[0], 48.256);
  assert.equal(gj.features[0].properties.label, "growth_anomaly");
  assert.equal(gj.features[0].properties.blind_review, true);
});
