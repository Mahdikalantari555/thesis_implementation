// ── Channel registry (mirror of scripts/platform_channels.py) ─────────────────
// Single source of truth for the data contract between the exporter and the
// platform. Keep this in sync with scripts/platform_channels.py; parity is
// enforced by tests/unit/test_platform_data_contract.py.

export type ProvenanceState = 'observed' | 'modelled' | 'proxy' | 'absent' | 'legacy';

export type ChannelKind = 'spectral' | 'thermal' | 'water' | 'weather';

export interface ChannelSpec {
  name: string;
  unit: string;
  physicalRange: [number, number];
  provenanceDefault: ProvenanceState;
  required: boolean;
  kind: ChannelKind;
  derivedFrom?: string;
}

export const CHANNELS: ChannelSpec[] = [
  // Envelopes mirror scripts/platform_channels.py: observed 2013-2026 archive
  // envelope + margin (winter medians go slightly negative).
  { name: 'ndvi', unit: 'index', physicalRange: [-0.5, 1], provenanceDefault: 'observed', required: true, kind: 'spectral' },
  { name: 'evi', unit: 'index', physicalRange: [-0.3, 1], provenanceDefault: 'observed', required: true, kind: 'spectral' },
  { name: 'savi', unit: 'index', physicalRange: [-0.3, 1], provenanceDefault: 'observed', required: true, kind: 'spectral' },
  { name: 'ndmi', unit: 'index', physicalRange: [-1, 1], provenanceDefault: 'observed', required: true, kind: 'water' },
  { name: 'tvdi', unit: 'index', physicalRange: [0, 1], provenanceDefault: 'proxy', required: true, kind: 'thermal', derivedFrom: 'cwsi' },
  { name: 'cwsi', unit: 'index', physicalRange: [0, 1], provenanceDefault: 'observed', required: true, kind: 'thermal' },
  { name: 'eta', unit: 'mm/d', physicalRange: [0, 8], provenanceDefault: 'proxy', required: true, kind: 'water', derivedFrom: 'ndvi' },
  { name: 'lst', unit: '°C', physicalRange: [15, 55], provenanceDefault: 'observed', required: false, kind: 'thermal' },
  { name: 'precip', unit: 'mm', physicalRange: [0, 300], provenanceDefault: 'modelled', required: true, kind: 'weather' },
  { name: 'temp', unit: '°C', physicalRange: [0, 55], provenanceDefault: 'modelled', required: true, kind: 'weather' },
];

export const channelByName = (name: string): ChannelSpec | undefined =>
  CHANNELS.find(c => c.name === name);

export const CHANNEL_NAMES = CHANNELS.map(c => c.name);

export type ChannelId = (typeof CHANNELS)[number]['name'];

// ── Score registry (MPC Multi-Sensor Benchmark + HITL) ─────────────────────────
// Provenance of an anomaly score for one observation: "model" when computed by
// an active benchmark method or live cropstress_agent, "absent" when no score
// exists (offline / unmounted weights / masked observation).
export type ScoreProvenanceState = 'model' | 'proxy' | 'absent';

/** Contract version recorded on exported farm records. */
export const CONTRACT_VERSION = 5;

export interface ScoreSpec {
  name: string;
  provenanceDefault: ScoreProvenanceState;
  /** Method / artifact stem when backed by live pipeline or checkpoint. */
  checkpoint?: string;
}

// Order mirrors the platform MODELS list (data.ts) and CropStress benchmark.
export const SCORES: ScoreSpec[] = [
  { name: 'phenology_robust_z', provenanceDefault: 'proxy' },
  { name: 'isolation_forest', provenanceDefault: 'model', checkpoint: 'mpc_isolation_forest' },
  { name: 'ssl_temporal_ae', provenanceDefault: 'model', checkpoint: 'mpc_ssl_temporal_ae' },
  { name: 'olmoearth_phase_if', provenanceDefault: 'absent', checkpoint: 'olmoearth_v1_2_nano' },
  { name: 'hitl_calibrated_meta', provenanceDefault: 'model', checkpoint: 'hitl_logistic_meta' },
];

export const scoreByName = (name: string): ScoreSpec | undefined =>
  SCORES.find(s => s.name === name);

export const SCORE_NAMES = SCORES.map(s => s.name);
