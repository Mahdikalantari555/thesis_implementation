import assert from "node:assert/strict";
import { test } from "node:test";
import {
  buildSynchronizedTimelines,
  normalizePixelAnomalies,
  rankPersistentFarms,
  validateCropStressBaseUrl,
  type DeskCaseLike,
  type PersistentFarmSummary,
} from "./deskBenchmark.ts";

test("validateCropStressBaseUrl accepts localhost/https and rejects unsafe schemes", () => {
  assert.deepEqual(validateCropStressBaseUrl("http://127.0.0.1:8000/"), {
    ok: true,
    url: "http://127.0.0.1:8000",
  });
  assert.deepEqual(validateCropStressBaseUrl("https://lab.example.org/api/"), {
    ok: true,
    url: "https://lab.example.org/api",
  });
  assert.equal(validateCropStressBaseUrl("javascript:alert(1)").ok, false);
  assert.equal(validateCropStressBaseUrl("").ok, false);
  assert.equal(validateCropStressBaseUrl("not-a-url").ok, false);
});

test("buildSynchronizedTimelines merges case bins, series obs, and live timeline without inventing missing methods", () => {
  const deskCase: DeskCaseLike = {
    id: "F-01-c1",
    fieldId: "F-01",
    bins: [
      { i: 0, p: 0.15, stage: "S1", v: 0.31, lo: 0.2, hi: 0.45, med: 0.34, d: "2023-03-01", f: false },
      { i: 1, p: 0.42, stage: "S2", v: 0.41, lo: 0.52, hi: 0.78, med: 0.65, d: "2023-06-15", f: true },
    ],
  };

  const rows = buildSynchronizedTimelines({
    deskCase,
    seriesObs: [
      {
        date: "2023-03-01",
        ndvi: 0.31,
        ndmi: 0.12,
        cwsi: 0.25,
        lst: 298.4,
        precip: 2.1,
        temp: 19.3,
        scores: { masked_transformer: null },
      },
      {
        date: "2023-06-15",
        ndvi: 0.41,
        ndmi: -0.04,
        cwsi: 0.68,
        lst: 314.2,
        precip: 0,
        temp: 37.5,
        scores: { masked_transformer: 0.81 },
      },
    ],
  });

  assert.equal(rows.length, 2);
  assert.equal(rows[0].envelopeFlag, false);
  assert.equal(rows[0].cumulativeHazardRate, 0);
  // Offline M2 & M4 remain strictly null (absent), never zero-filled.
  assert.equal(rows[0].m2IsoForest, null);
  assert.equal(rows[0].m4OlmoEarth, null);
  assert.equal(rows[0].m3SslAe, null);

  assert.equal(rows[1].envelopeFlag, true);
  assert.equal(rows[1].cumulativeHazardRate, 0.5);
  assert.equal(rows[1].m3SslAe, 0.81);
  assert.equal(rows[1].m2IsoForest, null);
  assert.equal(rows[1].ndmi, -0.04);
});

test("buildSynchronizedTimelines prefers live CropStress multi-method means when bridge is active", () => {
  const deskCase: DeskCaseLike = {
    id: "F-02-c1",
    fieldId: "F-02",
    bins: [
      { i: 0, p: 0.5, stage: "S2", v: 0.45, lo: 0.55, hi: 0.78, med: 0.66, d: "2023-06-15", f: true },
    ],
  };

  const rows = buildSynchronizedTimelines({
    deskCase,
    liveTimeline: [
      {
        date: "2023-06-15__S30",
        acquisition_date: "2023-06-15",
        sensor: "S30",
        tau: 0.52,
        ensemble_mean: 0.86,
        flagged_pixel_fraction: 0.4,
        method_means: {
          phenology_robust_z: 0.82,
          isolation_forest: 0.88,
          ssl_temporal_ae: 0.79,
          olmoearth_phase_if: null,
        },
      },
    ],
  });

  assert.equal(rows.length, 1);
  assert.equal(rows[0].sensor, "S30");
  assert.equal(rows[0].m1RobustZ, 0.82);
  assert.equal(rows[0].m2IsoForest, 0.88);
  assert.equal(rows[0].m3SslAe, 0.79);
  assert.equal(rows[0].m4OlmoEarth, null);
  assert.equal(rows[0].ensembleScore, 0.86);
});

test("rankPersistentFarms sorts by persistent_anomaly_rate then mean_ensemble_score descending", () => {
  const input: PersistentFarmSummary[] = [
    {
      field_id: "F-B",
      n_dates: 10,
      n_valid_dates: 10,
      mean_ensemble_score: 0.5,
      p90_ensemble_score: 0.7,
      flagged_date_count: 2,
      persistent_anomaly_rate: 0.2,
      max_consecutive_flagged: 1,
      mean_flagged_pixel_fraction: 0.15,
      persistent_hotspot_pixel_count: 1,
      dominant_method: "phenology_robust_z",
    },
    {
      field_id: "F-A",
      n_dates: 10,
      n_valid_dates: 10,
      mean_ensemble_score: 0.78,
      p90_ensemble_score: 0.91,
      flagged_date_count: 6,
      persistent_anomaly_rate: 0.6,
      max_consecutive_flagged: 4,
      mean_flagged_pixel_fraction: 0.45,
      persistent_hotspot_pixel_count: 8,
      dominant_method: "isolation_forest",
    },
  ];
  const ranked = rankPersistentFarms(input);
  assert.equal(ranked[0].field_id, "F-A");
  assert.equal(ranked[1].field_id, "F-B");
});

test("normalizePixelAnomalies filters invalid coords and preserves finite scores", () => {
  const pts = normalizePixelAnomalies([
    {
      date: "2023-06-15__S30",
      field_id: "F-01",
      row: 12,
      col: 18,
      lon: 48.281,
      lat: 31.012,
      tau: 0.45,
      ensemble_score: 0.91,
      persistent_pixel_score: 0.65,
      flagged: true,
      scores: { phenology_robust_z: 0.9, isolation_forest: NaN },
    },
    { date: "bad", lon: "NaN", lat: 31.0 },
  ]);
  assert.equal(pts.length, 1);
  assert.equal(pts[0].scores.phenology_robust_z, 0.9);
  assert.equal(pts[0].scores.isolation_forest, null);
  assert.equal(pts[0].flagged, true);
});
