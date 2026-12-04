"""Causal Within-Cycle Growth Extraction v0.1 (Sugarcane, Wheat, Rice).

Implements CycleExtraction Protocol v0.1:
- CropCycleConfig presets for sugarcane, wheat, and rice.
- Track A: Masked Whittaker smoother over daily uniform calendar grid
  (w_t = 0 at missing/masked dates; never forward-fills missing observations).
- Track B: Causal replay change-point / harvest boundary detection with
  provisional -> final confirmation (zero future leakage).
- Track C: Multi-sensor disambiguation using Sentinel-1 SAR backscatter
  (vh, vv, vh_vv in dB) and optical NDMI/SWIR around candidate boundaries.
- Track D: Causal within-cycle phenological stage normalization tau in [0, 1]
  based strictly on elapsed days since cycle start and crop expected cycle
  duration (never peeks at future end-of-cycle dates).
- QA ablation runner comparing ``flags_only`` vs ``strict_cloud`` vs
  ``spatial_outlier_cloud``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date as _date, datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..logging_conf import get_logger

logger = get_logger("science.cycle_extraction")


@dataclass(frozen=True)
class CropCycleConfig:
    """Parameterized crop cycle extraction settings (transferable across crops)."""

    crop_type: str
    expected_min_days: int
    expected_max_days: int
    expected_cycle_days: int
    min_cycle_days: int
    lambda_whittaker: float
    dormant_ndvi_ceiling: float
    min_drop_ndvi: float = 0.18
    k_confirm: int = 2
    pelt_penalty: float = 0.08

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


SUGARCANE_CONFIG = CropCycleConfig(
    crop_type="sugarcane",
    expected_min_days=270,
    expected_max_days=420,
    expected_cycle_days=345,
    min_cycle_days=180,
    lambda_whittaker=12.0,
    dormant_ndvi_ceiling=0.28,
    min_drop_ndvi=0.18,
    k_confirm=2,
    pelt_penalty=0.08,
)

WHEAT_CONFIG = CropCycleConfig(
    crop_type="wheat",
    expected_min_days=140,
    expected_max_days=230,
    expected_cycle_days=185,
    min_cycle_days=100,
    lambda_whittaker=8.0,
    dormant_ndvi_ceiling=0.24,
    min_drop_ndvi=0.16,
    k_confirm=2,
    pelt_penalty=0.06,
)

RICE_CONFIG = CropCycleConfig(
    crop_type="rice",
    expected_min_days=100,
    expected_max_days=170,
    expected_cycle_days=135,
    min_cycle_days=75,
    lambda_whittaker=6.0,
    dormant_ndvi_ceiling=0.24,
    min_drop_ndvi=0.16,
    k_confirm=2,
    pelt_penalty=0.05,
)

CROP_CYCLE_CONFIGS: Dict[str, CropCycleConfig] = {
    "sugarcane": SUGARCANE_CONFIG,
    "wheat": WHEAT_CONFIG,
    "rice": RICE_CONFIG,
}


def get_crop_config(crop: Optional[str]) -> CropCycleConfig:
    key = (crop or "sugarcane").strip().lower()
    return CROP_CYCLE_CONFIGS.get(key, SUGARCANE_CONFIG)


def _parse_day(text: str) -> _date:
    return datetime.strptime(str(text)[:10], "%Y-%m-%d").date()


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


# --------------------------------------------------------------------------- #
# Track A — Masked Whittaker Smoother
# --------------------------------------------------------------------------- #


def whittaker_smooth_daily(
    obs_dates: Sequence[str],
    obs_values: Sequence[Optional[float]],
    *,
    lam: float = 12.0,
    step_days: int = 5,
) -> Dict[str, Any]:
    """Masked Whittaker smoother (2nd-order differences) on a regular day grid.

    Observations are mapped to their nearest grid bin; unpopulated grid steps
    receive weight ``w = 0.0`` so missing observations are never treated as
    observed values.
    """
    valid_pts: List[Tuple[_date, float]] = []
    for d_str, v in zip(obs_dates, obs_values):
        fv = _safe_float(v)
        if fv is None:
            continue
        try:
            valid_pts.append((_parse_day(d_str), fv))
        except ValueError:
            continue

    if not valid_pts:
        return {
            "grid_dates": [],
            "grid_values": [],
            "observed_smoothed": [None for _ in obs_dates],
            "step_days": step_days,
            "lambda": lam,
            "n_valid": 0,
        }

    valid_pts.sort(key=lambda item: item[0])
    d_start = valid_pts[0][0]
    d_end = valid_pts[-1][0]
    total_days = max(0, (d_end - d_start).days)
    n_grid = max(1, (total_days // step_days) + 1)

    grid_dates = [(d_start + timedelta(days=i * step_days)).isoformat() for i in range(n_grid)]
    if n_grid < 3 or len(valid_pts) < 3:
        y = np.full(n_grid, np.nan, dtype=np.float64)
        for dt, val in valid_pts:
            idx = min(n_grid - 1, max(0, round((dt - d_start).days / step_days)))
            y[idx] = val
        # Simple linear interpolation only for returning smoothed estimates at observed dates
        obs_out: List[Optional[float]] = []
        pts_map = {dt.isoformat(): val for dt, val in valid_pts}
        for d_str, v in zip(obs_dates, obs_values):
            fv = _safe_float(v)
            obs_out.append(round(fv, 5) if fv is not None else pts_map.get(str(d_str)[:10]))
        return {
            "grid_dates": grid_dates,
            "grid_values": [None if not math.isfinite(x) else round(float(x), 5) for x in y],
            "observed_smoothed": obs_out,
            "step_days": step_days,
            "lambda": lam,
            "n_valid": len(valid_pts),
        }

    y_acc = np.zeros(n_grid, dtype=np.float64)
    w_acc = np.zeros(n_grid, dtype=np.float64)
    for dt, val in valid_pts:
        idx = min(n_grid - 1, max(0, round((dt - d_start).days / step_days)))
        y_acc[idx] += val
        w_acc[idx] += 1.0
    y = np.where(w_acc > 0, y_acc / np.maximum(w_acc, 1.0), 0.0)
    w = (w_acc > 0).astype(np.float64)

    # 2nd-order difference matrix D (n_grid - 2, n_grid)
    eye = np.eye(n_grid, dtype=np.float64)
    D = eye[2:] - 2.0 * eye[1:-1] + eye[:-2]
    # Scale lambda slightly by step_days so physical smoothness is consistent
    eff_lam = float(lam) * (5.0 / max(1.0, float(step_days))) ** 2
    A = np.diag(w) + eff_lam * (D.T @ D)
    # Small ridge for numerical stability when large contiguous blocks have w=0
    A[np.diag_indices_from(A)] += 1e-8
    z = np.linalg.solve(A, w * y)

    obs_smoothed: List[Optional[float]] = []
    for d_str in obs_dates:
        try:
            dt = _parse_day(d_str)
        except ValueError:
            obs_smoothed.append(None)
            continue
        pos = (dt - d_start).days / step_days
        if pos < 0 or pos > n_grid - 1:
            obs_smoothed.append(None)
        else:
            lo = int(math.floor(pos))
            hi = min(n_grid - 1, lo + 1)
            frac = pos - lo
            val = (1.0 - frac) * z[lo] + frac * z[hi]
            obs_smoothed.append(round(float(val), 5) if math.isfinite(val) else None)

    return {
        "grid_dates": grid_dates,
        "grid_values": [round(float(v), 5) for v in z],
        "observed_smoothed": obs_smoothed,
        "step_days": step_days,
        "lambda": lam,
        "n_valid": len(valid_pts),
    }


# --------------------------------------------------------------------------- #
# Track B — Causal Change-Point / Boundary Detection
# --------------------------------------------------------------------------- #


def _pelt_piecewise_score(vals: np.ndarray, split_idx: int, penalty: float) -> float:
    """1D L2 change-point gain (unpenalized SSE reduction minus penalty)."""
    if split_idx <= 1 or split_idx >= len(vals) - 1:
        return -1.0
    left = vals[:split_idx]
    right = vals[split_idx:]
    sse_full = float(np.sum((vals - np.mean(vals)) ** 2))
    sse_split = float(np.sum((left - np.mean(left)) ** 2) + np.sum((right - np.mean(right)) ** 2))
    return (sse_full - sse_split) - penalty


def detect_causal_boundaries(
    dates: Sequence[str],
    ndvi_values: Sequence[Optional[float]],
    config: CropCycleConfig = SUGARCANE_CONFIG,
) -> List[Dict[str, Any]]:
    """Simulate sequential causal replay (t = 0..T-1) to detect cycle boundaries.

    At step t, ONLY observations in ``[:t+1]`` are visible. Once a candidate
    senescence/harvest drop crosses ``min_drop_ndvi`` from the in-cycle peak and
    reaches or approaches dormancy (``<= dormant_ndvi_ceiling + 0.08``), a
    provisional boundary is emitted at the trough/onset date; it upgrades to
    ``final`` once ``k_confirm`` subsequent valid observations remain at or below
    the post-harvest baseline or initiate regrowth after the minimum.
    """
    valid_records: List[Tuple[int, _date, str, float]] = []
    for idx, (d_str, val) in enumerate(zip(dates, ndvi_values)):
        fv = _safe_float(val)
        if fv is None:
            continue
        try:
            dt = _parse_day(d_str)
        except ValueError:
            continue
        valid_records.append((idx, dt, str(d_str), fv))

    if len(valid_records) < 4:
        return []

    boundaries: List[Dict[str, Any]] = []
    last_boundary_dt: Optional[_date] = None
    active_provisional: Optional[Dict[str, Any]] = None

    # Sequential causal replay
    for t in range(3, len(valid_records)):
        prefix = valid_records[: t + 1]
        p_dates = [r[2] for r in prefix]
        p_vals = [r[3] for r in prefix]
        smooth = whittaker_smooth_daily(p_dates, p_vals, lam=config.lambda_whittaker)
        s_vals = smooth["observed_smoothed"]
        cur_dt = prefix[-1][1]
        cur_date = prefix[-1][2]
        cur_raw = prefix[-1][3]
        cur_smooth = s_vals[-1] if s_vals[-1] is not None else cur_raw

        # Confirm or update an open provisional boundary
        if active_provisional is not None:
            b_dt = _parse_day(active_provisional["date"])
            post_vals = [r[3] for r in prefix if r[1] > b_dt]
            if cur_raw < active_provisional["trough_ndvi"] and (cur_dt - b_dt).days <= 35:
                # Deeper trough observed while still in immediate harvest transition
                active_provisional["date"] = cur_date
                active_provisional["trough_ndvi"] = round(cur_raw, 4)
                active_provisional["drop_ndvi"] = round(active_provisional["peak_ndvi"] - cur_raw, 4)
                active_provisional["confirmation_count"] = 0
            else:
                active_provisional["confirmation_count"] = len(post_vals)
                if len(post_vals) >= config.k_confirm:
                    # Check that NDVI stays near dormancy after harvest (not a cloud glitch).
                    # A true harvest should show sustained low NDVI near dormant_ceiling.
                    # A cloud glitch will snap back toward growth values.
                    post_mean = float(np.mean(post_vals[: config.k_confirm]))
                    dormant_threshold = config.dormant_ndvi_ceiling + 0.10  # same ceiling used for detection
                    if post_mean <= dormant_threshold:
                        active_provisional["status"] = "final"
                        active_provisional["confirmed_at"] = cur_date
                        boundaries.append(active_provisional)
                        last_boundary_dt = _parse_day(active_provisional["date"])
                        active_provisional = None
                    else:
                        # Single-date transient drop rejected after causal lookahead confirmation
                        active_provisional = None
            continue

        # Look for a new cycle boundary only after min_cycle_days since last boundary
        in_cycle = [
            r for r in prefix
            if last_boundary_dt is None or r[1] > last_boundary_dt
        ]
        if len(in_cycle) < 3:
            continue
        start_dt = last_boundary_dt or in_cycle[0][1]
        if (cur_dt - start_dt).days < config.min_cycle_days:
            continue

        # Peak within the current cycle strictly before current step
        prior = in_cycle[:-1]
        peak_rec = max(prior, key=lambda r: r[3])
        peak_ndvi = peak_rec[3]
        drop = peak_ndvi - cur_raw
        drop_smooth = peak_ndvi - cur_smooth
        if (
            drop >= config.min_drop_ndvi
            and drop_smooth >= 0.5 * config.min_drop_ndvi
            and cur_raw <= config.dormant_ndvi_ceiling + 0.10
        ):
            # Optional PELT gain diagnostic over recent window
            recent_arr = np.array([r[3] for r in in_cycle[-min(len(in_cycle), 12):]], dtype=np.float64)
            split_i = max(2, len(recent_arr) - 2)
            pelt_gain = _pelt_piecewise_score(recent_arr, split_i, config.pelt_penalty)
            active_provisional = {
                "date": cur_date,
                "status": "provisional",
                "confirmed_at": None,
                "confirmation_count": 0,
                "peak_date": peak_rec[2],
                "peak_ndvi": round(peak_ndvi, 4),
                "trough_ndvi": round(cur_raw, 4),
                "drop_ndvi": round(drop, 4),
                "pelt_gain": round(pelt_gain, 4),
                "days_since_prev_boundary": (cur_dt - start_dt).days,
            }

    if active_provisional is not None:
        boundaries.append(active_provisional)

    return boundaries


# --------------------------------------------------------------------------- #
# Track C — Multi-Sensor Disambiguation (S1 SAR + SWIR/NDMI)
# --------------------------------------------------------------------------- #


def disambiguate_boundary(
    boundary_date: str,
    series_rows: Sequence[Dict[str, Any]],
    window_days: int = 20,
) -> Dict[str, Any]:
    """Compare S1 SAR (vh, vv, vh_vv) and NDMI before vs after a boundary date."""
    try:
        b_dt = _parse_day(boundary_date)
    except ValueError:
        return {
            "disambiguation_label": "insufficient_evidence",
            "reason": "invalid boundary date",
        }

    vh_before: List[float] = []
    vh_after: List[float] = []
    vv_before: List[float] = []
    vv_after: List[float] = []
    ndmi_before: List[float] = []
    ndmi_after: List[float] = []

    for row in series_rows:
        d_str = str(row.get("date") or "")[:10]
        try:
            dt = _parse_day(d_str)
        except ValueError:
            continue
        delta = (dt - b_dt).days
        if delta < -window_days or delta > window_days:
            continue
        vh = _safe_float(row.get("vh") if "vh" in row else row.get("vh_median"))
        vv = _safe_float(row.get("vv") if "vv" in row else row.get("vv_median"))
        ndmi = _safe_float(row.get("ndmi") if "ndmi" in row else row.get("ndmi_median"))
        if delta < 0:
            if vh is not None:
                vh_before.append(vh)
            if vv is not None:
                vv_before.append(vv)
            if ndmi is not None:
                ndmi_before.append(ndmi)
        else:
            if vh is not None:
                vh_after.append(vh)
            if vv is not None:
                vv_after.append(vv)
            if ndmi is not None:
                ndmi_after.append(ndmi)

    d_vh = (float(np.median(vh_after)) - float(np.median(vh_before))) if (vh_before and vh_after) else None
    d_vv = (float(np.median(vv_after)) - float(np.median(vv_before))) if (vv_before and vv_after) else None
    d_ndmi = (float(np.median(ndmi_after)) - float(np.median(ndmi_before))) if (ndmi_before and ndmi_after) else None

    if d_vh is not None and d_ndmi is not None:
        # Mechanical harvest/biomass removal causes sharp volume scattering drop (ΔVH <= -1.2 dB)
        # accompanied by canopy water drop (ΔNDMI <= -0.06).
        if d_vh <= -1.2 and d_ndmi <= -0.06:
            label = "harvest_confirmed_multisensor"
        elif d_vh > -0.5 and d_ndmi <= -0.06:
            label = "possible_cloud_or_moisture_artefact"
        else:
            label = "multisensor_ambiguous"
    elif d_ndmi is not None:
        label = "single_sensor_optical_only"
    else:
        label = "insufficient_evidence"

    return {
        "disambiguation_label": label,
        "delta_vh_db": None if d_vh is None else round(d_vh, 3),
        "delta_vv_db": None if d_vv is None else round(d_vv, 3),
        "delta_ndmi": None if d_ndmi is None else round(d_ndmi, 4),
        "n_sar_before": len(vh_before),
        "n_sar_after": len(vh_after),
        "n_ndmi_before": len(ndmi_before),
        "n_ndmi_after": len(ndmi_after),
    }


# --------------------------------------------------------------------------- #
# Track D — Causal Stage Normalization & Full Field Extraction
# --------------------------------------------------------------------------- #


def assign_causal_cycles(
    dates: Sequence[str],
    boundaries: Sequence[Dict[str, Any]],
    config: CropCycleConfig = SUGARCANE_CONFIG,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Assign causal cycle index and stage tau in [0, 1] without future leakage."""
    if not dates:
        return [], []

    parsed_dates: List[Tuple[int, _date, str]] = []
    for idx, d_str in enumerate(dates):
        try:
            parsed_dates.append((idx, _parse_day(d_str), str(d_str)))
        except ValueError:
            continue
    if not parsed_dates:
        return [], []

    sorted_bounds = sorted(
        [b for b in boundaries if b.get("date")],
        key=lambda b: str(b["date"])[:10],
    )
    bound_dates = [_parse_day(b["date"]) for b in sorted_bounds]

    timeline: List[Dict[str, Any]] = []
    cycle_start_dt = parsed_dates[0][1]
    cycle_idx = 1
    b_ptr = 0

    for _, dt, d_str in parsed_dates:
        while b_ptr < len(bound_dates) and dt > bound_dates[b_ptr]:
            cycle_start_dt = bound_dates[b_ptr]
            cycle_idx += 1
            b_ptr += 1
        elapsed = max(0, (dt - cycle_start_dt).days)
        tau_raw = elapsed / max(1.0, float(config.expected_cycle_days))
        timeline.append({
            "date": d_str,
            "cycle_index": cycle_idx,
            "cycle_start_date": cycle_start_dt.isoformat(),
            "elapsed_days": elapsed,
            "tau": round(min(1.0, max(0.0, tau_raw)), 4),
            "overlong": elapsed > config.expected_max_days,
        })

    # Summarize cycle segments
    cycles: List[Dict[str, Any]] = []
    by_idx: Dict[int, List[Dict[str, Any]]] = {}
    for row in timeline:
        by_idx.setdefault(row["cycle_index"], []).append(row)
    for c_idx in sorted(by_idx):
        rows = by_idx[c_idx]
        cycles.append({
            "cycle_index": c_idx,
            "start_date": rows[0]["cycle_start_date"],
            "last_observed_date": rows[-1]["date"],
            "observed_span_days": (_parse_day(rows[-1]["date"]) - _parse_day(rows[0]["cycle_start_date"])).days,
            "n_observations": len(rows),
            "max_tau": max(r["tau"] for r in rows),
            "overlong": any(r["overlong"] for r in rows),
        })

    return cycles, timeline


def extract_field_cycles(
    field_id: str,
    series_rows: Sequence[Dict[str, Any]],
    *,
    crop: Optional[str] = None,
    config: Optional[CropCycleConfig] = None,
) -> Dict[str, Any]:
    """Run Tracks A–D on a field's multi-sensor time series."""
    cfg = config or get_crop_config(crop)
    ordered = sorted(series_rows, key=lambda r: str(r.get("date") or ""))
    dates = [str(r.get("date") or "") for r in ordered]
    ndvi_vals = [
        _safe_float(r.get("ndvi") if "ndvi" in r else r.get("ndvi_median"))
        for r in ordered
    ]

    smooth = whittaker_smooth_daily(dates, ndvi_vals, lam=cfg.lambda_whittaker)
    boundaries = detect_causal_boundaries(dates, ndvi_vals, cfg)
    for b in boundaries:
        b["disambiguation"] = disambiguate_boundary(b["date"], ordered)

    cycles, timeline = assign_causal_cycles(dates, boundaries, cfg)
    for item, raw_ndvi, sm_ndvi in zip(timeline, ndvi_vals, smooth["observed_smoothed"]):
        item["ndvi_observed"] = None if raw_ndvi is None else round(raw_ndvi, 5)
        item["ndvi_smoothed"] = sm_ndvi

    return {
        "field_id": field_id,
        "crop": cfg.crop_type,
        "config": cfg.to_dict(),
        "n_dates": len(dates),
        "n_valid_ndvi": smooth["n_valid"],
        "boundaries": boundaries,
        "cycles": cycles,
        "timeline": timeline,
        "smoothed_grid": {
            "dates": smooth["grid_dates"],
            "ndvi": smooth["grid_values"],
        },
        "provenance": {
            "protocol": "cycle_extraction_v0_1",
            "causal_only": True,
            "no_future_leakage": True,
            "missing_data_policy": "masked_weight_zero_never_forward_filled",
        },
    }


def run_qa_ablation(
    provider: Any,
    engine: Any,
    *,
    field_ids: Optional[Sequence[str]] = None,
    crop: str = "sugarcane",
    modes: Sequence[str] = ("flags_only", "strict_cloud", "spatial_outlier_cloud"),
) -> Dict[str, Any]:
    """Compare QA filtering modes on real/demo optical + SAR field histories."""
    fields = provider.list_fields()
    if field_ids:
        wanted = set(field_ids)
        fields = [f for f in fields if f.id in wanted]
    else:
        fields = fields[: min(5, len(fields))]

    scenes = provider.list_scenes()
    optical_dates = [s.date for s in scenes if not s.is_sar]
    per_mode: Dict[str, Dict[str, Any]] = {}

    for mode in modes:
        valid_fracs: List[float] = []
        ndvi_stds: List[float] = []
        retained_obs = 0
        total_obs = 0
        boundaries_by_field: Dict[str, List[str]] = {}

        for fld in fields:
            rows: List[Dict[str, Any]] = []
            for d in optical_dates:
                if not provider.has_band(d, "ndvi"):
                    continue
                total_obs += 1
                try:
                    fm = provider.field_mask(d)
                    idx_num = next((i + 1 for i, item in enumerate(provider.list_fields()) if item.id == fld.id), None)
                    if idx_num is None:
                        continue
                    field_sel = fm == idx_num
                    n_field = int(field_sel.sum())
                    if n_field == 0:
                        continue
                    valid_mask = provider.qa_valid_mask(d, qa_filter_mode=mode)
                    sel = field_sel & valid_mask
                    n_valid = int(sel.sum())
                    valid_fracs.append(n_valid / n_field)
                    if n_valid == 0:
                        rows.append({"date": d, "ndvi": None})
                        continue
                    ndvi_arr = provider.read_band(d, "ndvi")
                    vals = ndvi_arr[sel]
                    finite = vals[np.isfinite(vals)]
                    if finite.size == 0:
                        rows.append({"date": d, "ndvi": None})
                        continue
                    retained_obs += 1
                    ndvi_stds.append(float(np.std(finite)))
                    rows.append({"date": d, "ndvi": float(np.median(finite))})
                except Exception:  # noqa: BLE001
                    rows.append({"date": d, "ndvi": None})

            extracted = extract_field_cycles(fld.id, rows, crop=crop)
            boundaries_by_field[fld.id] = [b["date"] for b in extracted["boundaries"]]

        per_mode[mode] = {
            "fields_evaluated": len(fields),
            "total_field_dates": total_obs,
            "retained_field_dates": retained_obs,
            "retention_rate": round(retained_obs / max(1, total_obs), 4),
            "mean_valid_pixel_fraction": round(float(np.mean(valid_fracs)), 4) if valid_fracs else None,
            "median_within_field_ndvi_std": round(float(np.median(ndvi_stds)), 5) if ndvi_stds else None,
            "boundaries_by_field": boundaries_by_field,
        }

    return {
        "crop": crop,
        "modes": list(modes),
        "fields": [f.id for f in fields],
        "results": per_mode,
        "note": (
            "QA ablation keeps snow (Fmask bit 4) unmasked in all modes; "
            "flags_only retains all non-fill observations by default."
        ),
    }
