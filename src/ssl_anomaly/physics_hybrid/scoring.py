"""E1 baselines, stage-conditioned uncertainty calibration, and anomaly scoring.

- ``E1_climatology``: Train-only 15-day Day-of-Year (DOY) median NDVI.
- ``E1_gdd_phase``: Train-only 120 °C·d cumulative-GDD bin median NDVI (non-censored cycles).
- ``StageSigmaCalibrator``: Fits stage-conditioned MAD residual scale ``sigma_stage[0..3]``
  and empirical ``95th``-percentile alarm threshold ``tau_95`` strictly on the
  calibration partition (never on training or evaluation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ssl_anomaly.physics_hybrid.data import StudyPanel

SIGMA_FLOOR = 0.025


@dataclass(frozen=True)
class ClimatologyBaseline:
    """E1a: 24-bin (15.2-day) seasonal DOY median baseline fitted on train-only."""

    bin_medians: np.ndarray  # (24,) float32
    global_median: float

    @classmethod
    def fit(cls, dates: np.ndarray, ndvi_train: np.ndarray) -> ClimatologyBaseline:
        doy = (dates - dates.astype("datetime64[Y]")).astype("timedelta64[D]").astype(int)
        bins = np.clip(doy // 16, 0, 23)
        g_med = float(np.nanmedian(ndvi_train))
        meds = np.full(24, g_med, dtype=np.float32)
        for b in range(24):
            sel = ndvi_train[:, bins == b]
            fin = sel[np.isfinite(sel)]
            if fin.size >= 5:
                meds[b] = float(np.median(fin))
        return cls(bin_medians=meds, global_median=g_med)

    def predict(self, dates: np.ndarray, n_fields: int) -> np.ndarray:
        doy = (dates - dates.astype("datetime64[Y]")).astype("timedelta64[D]").astype(int)
        bins = np.clip(doy // 16, 0, 23)
        row = self.bin_medians[bins]
        return np.broadcast_to(row[None, :], (n_fields, len(dates))).copy()


@dataclass(frozen=True)
class GDDPhaseBaseline:
    """E1b: Empirical thermal-time (GDD_cum) binned median baseline fitted on train-only."""

    bin_width: float
    bin_medians: np.ndarray  # (N_bins,) float32
    global_median: float

    @classmethod
    def fit(
        cls,
        gdd_train: np.ndarray,
        ndvi_train: np.ndarray,
        censored_train: np.ndarray,
        *,
        bin_width: float = 150.0,
        n_bins: int = 28,
    ) -> GDDPhaseBaseline:
        valid = np.isfinite(ndvi_train) & ~censored_train
        g_med = float(np.nanmedian(ndvi_train))
        meds = np.full(n_bins, g_med, dtype=np.float32)
        if not np.any(valid):
            return cls(bin_width=bin_width, bin_medians=meds, global_median=g_med)
        b_idx = np.clip((gdd_train[valid] / bin_width).astype(int), 0, n_bins - 1)
        y_val = ndvi_train[valid]
        for b in range(n_bins):
            sub = y_val[b_idx == b]
            if sub.size >= 5:
                meds[b] = float(np.median(sub))
        return cls(bin_width=bin_width, bin_medians=meds, global_median=g_med)

    def predict(self, gdd_cum: np.ndarray) -> np.ndarray:
        n_bins = len(self.bin_medians)
        b_idx = np.clip((gdd_cum / self.bin_width).astype(int), 0, n_bins - 1)
        return self.bin_medians[b_idx].astype(np.float32)


@dataclass(frozen=True)
class StageSigmaCalibrator:
    """Calibration-only heteroscedastic residual scale & alarm threshold."""

    sigma_by_stage: np.ndarray  # (4,) float32 for stages 0..3
    tau_95: float  # 95th percentile of calibration anomaly scores
    cal_alarm_rate: float
    cal_quantile_ece: float
    n_cal_obs: int

    @classmethod
    def fit(
        cls,
        obs_ndvi_cal: np.ndarray,
        pred_ndvi_cal: np.ndarray,
        stage_cal: np.ndarray,
    ) -> StageSigmaCalibrator:
        mask = np.isfinite(obs_ndvi_cal) & np.isfinite(pred_ndvi_cal)
        if int(mask.sum()) < 5:
            raise ValueError("Insufficient finite calibration observations to fit StageSigmaCalibrator")
        res = (obs_ndvi_cal - pred_ndvi_cal)[mask].astype(np.float64)
        st = stage_cal[mask]

        g_med = float(np.median(res))
        g_sigma = max(SIGMA_FLOOR, float(1.4826 * np.median(np.abs(res - g_med))))
        sigmas = np.full(4, g_sigma, dtype=np.float32)
        for s in range(4):
            sub = res[st == s]
            if sub.size >= 8:
                s_med = float(np.median(sub))
                sigmas[s] = max(SIGMA_FLOOR, float(1.4826 * np.median(np.abs(sub - s_med))))

        scores_cal = np.abs(res) / (sigmas[st] + 1e-6)
        tau_95 = float(np.percentile(scores_cal, 95.0))
        alarm_rate = float(np.mean(scores_cal > tau_95))

        # Half-normal quantile calibration error across [0.50, 0.75, 0.90, 0.95]
        # Under well-calibrated N(0, sigma^2), |r|/sigma follows half-normal quantiles:
        ref_z = np.array([0.6745, 1.1503, 1.6449, 1.9600], dtype=np.float64)
        nom_q = np.array([0.50, 0.75, 0.90, 0.95], dtype=np.float64)
        emp_q = np.array([np.mean(scores_cal <= z) for z in ref_z], dtype=np.float64)
        q_ece = float(np.mean(np.abs(emp_q - nom_q)))

        return cls(
            sigma_by_stage=sigmas,
            tau_95=tau_95,
            cal_alarm_rate=alarm_rate,
            cal_quantile_ece=q_ece,
            n_cal_obs=int(mask.sum()),
        )

    def score(
        self,
        obs_ndvi: np.ndarray,
        pred_ndvi: np.ndarray,
        stage_bin: np.ndarray,
    ) -> np.ndarray:
        """Return uncertainty-normalized anomaly score ``|y - y_hat| / (sigma_stage + 1e-6)``; NaN if unobserved."""
        valid = np.isfinite(obs_ndvi) & np.isfinite(pred_ndvi)
        sig = self.sigma_by_stage[np.clip(stage_bin, 0, 3)]
        out = np.full(obs_ndvi.shape, np.nan, dtype=np.float32)
        out[valid] = (np.abs(obs_ndvi[valid] - pred_ndvi[valid]) / (sig[valid] + 1e-6)).astype(np.float32)
        return out

    def to_dict(self) -> dict:
        return {
            "sigma_by_stage": [float(x) for x in self.sigma_by_stage],
            "tau_95": float(self.tau_95),
            "cal_alarm_rate": float(self.cal_alarm_rate),
            "cal_quantile_ece": float(self.cal_quantile_ece),
            "n_cal_obs": int(self.n_cal_obs),
        }


def aggregate_field_scores(
    acq_scores: np.ndarray,
    panel: StudyPanel,
    time_slice: slice,
    tau_95: float,
) -> list[dict]:
    """Aggregate acquisition-level scores to field-level summaries on ``time_slice``."""
    rows: list[dict] = []
    for fi, fid in enumerate(panel.fields):
        sc = acq_scores[fi]
        fin = sc[np.isfinite(sc)]
        if fin.size == 0:
            rows.append(
                {
                    "field_id": int(fid),
                    "n_observed": 0,
                    "max_score": None,
                    "p90_score": None,
                    "n_exceedances": 0,
                    "status": "absent",
                }
            )
        else:
            rows.append(
                {
                    "field_id": int(fid),
                    "n_observed": int(fin.size),
                    "max_score": float(np.max(fin)),
                    "p90_score": float(np.percentile(fin, 90.0)),
                    "n_exceedances": int(np.sum(fin > tau_95)),
                    "status": "scored",
                }
            )
    del time_slice
    return rows
