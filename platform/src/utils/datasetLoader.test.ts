import test from "node:test";
import assert from "node:assert/strict";
import {
  buildLiveSeriesByField,
  computeCoverage,
  convertAgentFieldsToFields,
  parseGeoJsonFields,
} from "./datasetLoader.ts";

test("parseGeoJsonFields parses a 32-field Polygon/MultiPolygon GeoJSON into Field[]", () => {
  const features = Array.from({ length: 32 }, (_, i) => ({
    type: "Feature",
    properties: {
      field_id: `F-${String(i + 1).padStart(2, "0")}`,
      name: `Block ${i + 1}`,
      crop: "sugarcane",
    },
    geometry: {
      type: i % 2 === 0 ? "Polygon" : "MultiPolygon",
      coordinates:
        i % 2 === 0
          ? [
              [
                [48.25 + i * 0.001, 31.0],
                [48.255 + i * 0.001, 31.0],
                [48.255 + i * 0.001, 31.005],
                [48.25 + i * 0.001, 31.005],
                [48.25 + i * 0.001, 31.0],
              ],
            ]
          : [
              [
                [
                  [48.25 + i * 0.001, 31.0],
                  [48.255 + i * 0.001, 31.0],
                  [48.255 + i * 0.001, 31.005],
                  [48.25 + i * 0.001, 31.005],
                  [48.25 + i * 0.001, 31.0],
                ],
              ],
            ],
    },
  }));

  const fields = parseGeoJsonFields({ type: "FeatureCollection", features });
  assert.equal(fields.length, 32);
  assert.equal(fields[0].id, "F-01");
  assert.equal(fields[0].variety, "sugarcane");
  assert.ok((fields[0].areaHa ?? 0) > 10);
  assert.equal(fields[0].neighbors.length, 4);
  // GeoJSON [lon, lat] flipped to Leaflet [lat, lon]
  assert.ok(fields[0].polygon[0][0] < 32 && fields[0].polygon[0][1] > 48);
});

test("parseGeoJsonFields rejects non-FeatureCollection or empty polygons", () => {
  assert.throws(() => parseGeoJsonFields({ type: "Feature", properties: {} }), /FeatureCollection/);
  assert.throws(
    () => parseGeoJsonFields({ type: "FeatureCollection", features: [] }),
    /no valid Polygon/,
  );
});

test("convertAgentFieldsToFields normalizes backend fields and attaches neighbors", () => {
  const fields = convertAgentFieldsToFields([
    {
      id: "R01-01",
      name: "Farm R01-01",
      crop: "sugarcane",
      area_ha: 24.5,
      geometry: {
        type: "Polygon",
        coordinates: [
          [
            [48.25, 31.0],
            [48.26, 31.0],
            [48.26, 31.01],
            [48.25, 31.01],
            [48.25, 31.0],
          ],
        ],
      },
    },
    {
      id: "R01-02",
      name: "Farm R01-02",
      crop: "wheat",
      geometry: {
        type: "Polygon",
        coordinates: [
          [
            [48.27, 31.0],
            [48.28, 31.0],
            [48.28, 31.01],
            [48.27, 31.01],
            [48.27, 31.0],
          ],
        ],
      },
    },
  ]);

  assert.equal(fields.length, 2);
  assert.equal(fields[0].areaHa, 24.5);
  assert.deepEqual(fields[0].neighbors, ["R01-02"]);
  assert.equal(fields[1].variety, "wheat");
});

test("buildLiveSeriesByField keeps uncomputed methods/channels null and absent", () => {
  const fields = convertAgentFieldsToFields([
    {
      id: "F-1",
      geometry: {
        type: "Polygon",
        coordinates: [[[48.25, 31.0], [48.26, 31.0], [48.26, 31.01], [48.25, 31.0]]],
      },
    },
  ]);
  const { axis, seriesByField } = buildLiveSeriesByField({
    fields,
    scenes: [{ date: "2020-01-16__S30", sensor: "S30" }, { date: "2020-01-18__S1", sensor: "S1" }],
    timelinesByField: {
      "F-1": [
        {
          date: "2020-01-16__S30",
          ndvi: 0.62,
          scores: {
            phenology_robust_z: 0.71,
            isolation_forest: 0.68,
            ssl_temporal_ae: 0.55,
            olmoearth_phase_if: null,
          },
          ensemble_score: 0.65,
        },
      ],
    },
  });

  assert.deepEqual(axis, ["2020-01-16__S30", "2020-01-18__S1"]);
  const obs0 = seriesByField["F-1"][0];
  assert.equal(obs0.scores.phenology_robust_z, 0.71);
  assert.equal(obs0.scores.olmoearth_phase_if, null);
  assert.equal(obs0.scoreProvenance?.olmoearth_phase_if, "absent");
  assert.equal(obs0.cwsi, null);
  assert.equal(obs0.provenance?.cwsi, "absent");

  const cov = computeCoverage(axis);
  assert.equal(cov.yearStart, "2020");
  assert.equal(cov.yearEnd, "2020");
});
