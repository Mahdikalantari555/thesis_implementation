"""Branch A: Process-based sugarcane canopy growth models (RUE primary + Piecewise GDD comparator).

Primary model (Option 2 — Radiation Interception / RUE Canopy ODE):
  Integrates daily meteorological drivers from each cycle's ``start_date`` up to acquisition ``t``:
    - Thermal time: ``GDD_d = clip(T_mean,d - T_base, 0, T_cap - T_base)``
    - Intercepted radiation: ``APAR_d = fPAR(V_d) * PAR_d``
    - Cardinal temperature response ``f_T(T_mean,d)`` (beta/cardinal curve over [T_base, T_opt, T_max])
    - Atmospheric demand modifier ``f_W(VPD_d) = 1 / (1 + k_vpd * max(0, VPD_d - vpd_0))``
    - Late-cycle thermal senescence ``g_sen(GDD_cum) = sigmoid((GDD_cum - GDD_sen) / s_sen)``
    - Daily state update:
        ``V_{d+1} = clip(V_d + eps_rue * fPAR(V_d) * PAR_d * f_T * f_W * (1 - V_d / V_max)
                         - gamma_sen * g_sen * (V_d - V_min), V_min, V_max)``

Strictly causal by construction: ``V(t)`` depends ONLY on ``start_date <= t`` and daily
weather on ``[start_date, date[t]]``; future weather and ``end_date`` are never read.
Fitted on train-only non-censored cycles via two-pass contamination-trimmed least squares
(top 15% highest-RMSE training cycles trimmed before pass 2).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares

from ssl_anomaly.physics_hybrid.data import StudyPanel

T_BASE_SUGARCANE = 12.0
T_OPT_SUGARCANE = 30.0
T_MAX_SUGARCANE = 42.0
T_CAP_GDD = 36.0
VPD_REF_KPA = 1.2


@dataclass(frozen=True)
class RUEParams:
    """7 fitted physiological scalars + fixed cardinal temperature constants."""

    v_min: float = 0.14
    v_max: float = 0.80
    eps_rue: float = 0.0110  # NDVI / canopy-cover gain per MJ m^-2 APAR
    k_vpd: float = 0.18  # kPa^-1 atmospheric vapour-pressure sensitivity
    gamma_sen: float = 0.0080  # d^-1 late-cycle maturation/senescence rate
    gdd_sen: float = 2400.0  # °C·d thermal onset of maturation/ripening
    s_sen: float = 280.0  # °C·d transition width of maturation sigmoid
    t_base: float = T_BASE_SUGARCANE
    t_opt: float = T_OPT_SUGARCANE
    t_max: float = T_MAX_SUGARCANE
    t_cap: float = T_CAP_GDD
    alpha_fpar: float = 1.12
    beta_fpar: float = -0.06

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.v_min,
                self.v_max,
                self.eps_rue,
                self.k_vpd,
                self.gamma_sen,
                self.gdd_sen,
                self.s_sen,
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> RUEParams:
        v_min, v_max, eps_rue, k_vpd, gamma_sen, gdd_sen, s_sen = map(float, vec)
        v_max = max(v_max, v_min + 0.15)
        return cls(
            v_min=v_min,
            v_max=v_max,
            eps_rue=eps_rue,
            k_vpd=k_vpd,
            gamma_sen=gamma_sen,
            gdd_sen=gdd_sen,
            s_sen=s_sen,
        )

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class PiecewiseGDDParams:
    """5-parameter double-logistic thermal-time curve (Option 1 comparator)."""

    v_min: float = 0.15
    v_max: float = 0.78
    k_up: float = 0.0045
    gdd_mid_up: float = 780.0
    k_down: float = 0.0028
    gdd_mid_down: float = 2750.0

    def to_vector(self) -> np.ndarray:
        return np.array(
            [self.v_min, self.v_max, self.k_up, self.gdd_mid_up, self.k_down, self.gdd_mid_down],
            dtype=np.float64,
        )

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> PiecewiseGDDParams:
        v_min, v_max, k_up, g_up, k_dn, g_dn = map(float, vec)
        return cls(
            v_min=v_min,
            v_max=max(v_max, v_min + 0.12),
            k_up=k_up,
            gdd_mid_up=g_up,
            k_down=k_dn,
            gdd_mid_down=max(g_dn, g_up + 400.0),
        )

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class PhysicalFeatures:
    """Precomputed strictly causal daily-integrated physical covariates on ``(F, T)``."""

    ndvi_rue: np.ndarray  # (F, T) float32 expected NDVI from RUE ODE
    ndvi_gdd_curve: np.ndarray  # (F, T) float32 expected NDVI from piecewise GDD curve
    gdd_cum: np.ndarray  # (F, T) float32 cumulative GDD (°C·d) since cycle start_date
    apar_cum: np.ndarray  # (F, T) float32 cumulative intercepted PAR (MJ m^-2)
    delta_gdd: np.ndarray  # (F, T) float32 GDD accumulated over trailing 16 days
    par_16d: np.ndarray  # (F, T) float32 mean daily PAR over trailing 16 days
    precip_14d: np.ndarray  # (F, T) float32 sum precipitation over trailing 14 days
    vpd_14d: np.ndarray  # (F, T) float32 mean VPD over trailing 14 days
    stage_bin: np.ndarray  # (F, T) int32 phenological stage 0..3 from GDD_cum


def cardinal_temp_scalar(
    tmean_c: np.ndarray,
    *,
    t_base: float = T_BASE_SUGARCANE,
    t_opt: float = T_OPT_SUGARCANE,
    t_max: float = T_MAX_SUGARCANE,
) -> np.ndarray:
    """Vectorized Yan & Hunt cardinal temperature response in ``[0, 1]``."""
    t = np.asarray(tmean_c, dtype=np.float64)
    out = np.zeros_like(t, dtype=np.float64)
    inside = (t > t_base) & (t < t_max)
    if np.any(inside):
        ti = t[inside]
        exponent = (t_max - t_opt) / max(t_opt - t_base, 1e-6)
        val = ((ti - t_base) / (t_opt - t_base)) * (((t_max - ti) / (t_max - t_opt)) ** exponent)
        out[inside] = np.clip(val, 0.0, 1.0)
    return out


def daily_gdd_array(
    tmean_c: np.ndarray,
    *,
    t_base: float = T_BASE_SUGARCANE,
    t_cap: float = T_CAP_GDD,
) -> np.ndarray:
    t = np.asarray(tmean_c, dtype=np.float64)
    return np.clip(t - t_base, 0.0, max(0.0, t_cap - t_base))


def assign_gdd_stage(gdd_cum: np.ndarray) -> np.ndarray:
    """Map cumulative thermal time (°C·d) to 4 physiological sugarcane stages:
    0: Establishment (<300), 1: Tillering [300, 850),
    2: Grand Growth [850, 1850), 3: Maturation / Senescence (>=1850).
    """
    g = np.asarray(gdd_cum, dtype=np.float64)
    st = np.zeros(g.shape, dtype=np.int32)
    st[(g >= 300.0) & (g < 850.0)] = 1
    st[(g >= 850.0) & (g < 1850.0)] = 2
    st[g >= 1850.0] = 3
    return st


def integrate_rue_segment(
    gdd_d: np.ndarray,
    par_d: np.ndarray,
    ft_d: np.ndarray,
    vpd_d: np.ndarray,
    params: RUEParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate daily canopy trajectory ``V[0..L-1]``, ``GDD_cum[0..L-1]``, ``APAR_cum[0..L-1]``."""
    L = len(gdd_d)
    v_arr = np.empty(L, dtype=np.float64)
    apar_cum = np.empty(L, dtype=np.float64)
    gdd_cum = np.cumsum(gdd_d) - gdd_d[0]

    fw_d = 1.0 / (1.0 + params.k_vpd * np.maximum(0.0, vpd_d - VPD_REF_KPA))
    drive = params.eps_rue * par_d * ft_d * fw_d
    sen_arg = np.clip((gdd_cum - params.gdd_sen) / max(params.s_sen, 25.0), -30.0, 30.0)
    sen_gate = 1.0 / (1.0 + np.exp(-sen_arg))

    v = float(params.v_min)
    ap_sum = 0.0
    v_min = float(params.v_min)
    v_max = float(params.v_max)
    inv_vmax = 1.0 / max(v_max, 0.20)
    alpha_f = float(params.alpha_fpar)
    beta_f = float(params.beta_fpar)
    gamma_s = float(params.gamma_sen)

    for i in range(L):
        v_arr[i] = v
        fpar = min(0.95, max(0.02, alpha_f * v + beta_f))
        ap_sum += fpar * float(par_d[i])
        apar_cum[i] = ap_sum
        growth = float(drive[i]) * fpar * max(0.0, 1.0 - v * inv_vmax)
        sen = gamma_s * float(sen_gate[i]) * max(0.0, v - v_min)
        v = min(v_max, max(v_min, v + growth - sen))

    return v_arr, gdd_cum, apar_cum


def evaluate_piecewise_gdd(gdd_cum: np.ndarray, params: PiecewiseGDDParams) -> np.ndarray:
    """Double-logistic thermal-time growth and ripening trajectory."""
    g = np.asarray(gdd_cum, dtype=np.float64)
    up = 1.0 / (1.0 + np.exp(-np.clip(params.k_up * (g - params.gdd_mid_up), -30.0, 30.0)))
    dn = 1.0 / (1.0 + np.exp(np.clip(params.k_down * (g - params.gdd_mid_down), -30.0, 30.0)))
    # Preserve mild post-ripening floor slightly above bare-soil v_min
    amp = max(0.05, params.v_max - params.v_min)
    val = params.v_min + amp * up * (0.35 + 0.65 * dn)
    return np.clip(val, -0.05, 0.95)


def fit_rue_model(
    panel: StudyPanel,
    train_end: int,
    *,
    trim_fraction: float = 0.15,
    max_nfev: int = 80,
) -> tuple[RUEParams, PiecewiseGDDParams, dict]:
    """Fit RUEParams and PiecewiseGDDParams on train-only non-censored cycles with trimming."""
    w = panel.weather
    gdd_all = daily_gdd_array(w.tmean_c)
    ft_all = cardinal_temp_scalar(w.tmean_c)
    par_all = w.par_mj_m2.astype(np.float64)
    vpd_all = w.vpd_kpa.astype(np.float64)
    acq_w_idx = w.day_index(panel.dates[:train_end])

    # Collect unique start_date segments and training observations strictly < train_end
    train_cycles: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for sp in panel.cycles:
        if sp.censored:
            continue
        tr_idx = sp.acq_indices[sp.acq_indices < train_end]
        if tr_idx.size < 4:
            continue
        obs_y = panel.ndvi[sp.field_idx, tr_idx].astype(np.float64)
        fin = np.isfinite(obs_y)
        if int(fin.sum()) < 4:
            continue
        tr_idx = tr_idx[fin]
        obs_y = obs_y[fin]
        s_wi = int(w.day_index(np.array([sp.start_date], dtype="datetime64[D]"))[0])
        e_wi = int(acq_w_idx[tr_idx[-1]])
        if e_wi <= s_wi:
            continue
        rel_idx = acq_w_idx[tr_idx] - s_wi
        train_cycles.append((s_wi, e_wi, rel_idx, obs_y))

    if len(train_cycles) < 3:
        raise ValueError("Fewer than 3 admissible non-censored training cycles for physical fitting")

    # Group cycles sharing identical (s_wi, max_e_wi) so daily ODE runs once per unique start_date
    def _eval_residuals(vec: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
        p = RUEParams.from_vector(vec)
        by_start: dict[int, int] = {}
        for idx_c, (s_wi, e_wi, _, _) in enumerate(train_cycles):
            if active_mask[idx_c]:
                by_start[s_wi] = max(by_start.get(s_wi, e_wi), e_wi)
        traj_cache: dict[int, np.ndarray] = {}
        for s_wi, max_e in by_start.items():
            v_seg, _, _ = integrate_rue_segment(
                gdd_all[s_wi : max_e + 1],
                par_all[s_wi : max_e + 1],
                ft_all[s_wi : max_e + 1],
                vpd_all[s_wi : max_e + 1],
                p,
            )
            traj_cache[s_wi] = v_seg

        res_list: list[np.ndarray] = []
        for idx_c, (s_wi, _, rel_idx, obs_y) in enumerate(train_cycles):
            if not active_mask[idx_c]:
                continue
            pred = traj_cache[s_wi][rel_idx]
            res_list.append(pred - obs_y)
        return np.concatenate(res_list)

    init = RUEParams()
    lb = np.array([0.05, 0.45, 0.0020, 0.01, 0.0005, 1400.0, 80.0], dtype=np.float64)
    ub = np.array([0.32, 0.92, 0.0350, 0.80, 0.0300, 3800.0, 800.0], dtype=np.float64)
    all_active = np.ones(len(train_cycles), dtype=bool)

    sol1 = least_squares(
        _eval_residuals,
        x0=np.clip(init.to_vector(), lb + 1e-5, ub - 1e-5),
        bounds=(lb, ub),
        args=(all_active,),
        loss="huber",
        f_scale=0.06,
        max_nfev=max_nfev,
    )
    p_pass1 = RUEParams.from_vector(sol1.x)

    # Pass 2: trim top `trim_fraction` highest-RMSE training cycles (contamination resistance)
    cyc_rmse = np.empty(len(train_cycles), dtype=np.float64)
    for idx_c, (s_wi, e_wi, rel_idx, obs_y) in enumerate(train_cycles):
        v_seg, _, _ = integrate_rue_segment(
            gdd_all[s_wi : e_wi + 1],
            par_all[s_wi : e_wi + 1],
            ft_all[s_wi : e_wi + 1],
            vpd_all[s_wi : e_wi + 1],
            p_pass1,
        )
        cyc_rmse[idx_c] = float(np.sqrt(np.mean((v_seg[rel_idx] - obs_y) ** 2)))

    n_keep = max(3, int(round((1.0 - trim_fraction) * len(train_cycles))))
    keep_idx = np.argsort(cyc_rmse)[:n_keep]
    trimmed_mask = np.zeros(len(train_cycles), dtype=bool)
    trimmed_mask[keep_idx] = True

    sol2 = least_squares(
        _eval_residuals,
        x0=np.clip(sol1.x, lb + 1e-5, ub - 1e-5),
        bounds=(lb, ub),
        args=(trimmed_mask,),
        loss="huber",
        f_scale=0.05,
        max_nfev=max_nfev,
    )
    rue_fitted = RUEParams.from_vector(sol2.x)

    # Also fit Option-1 PiecewiseGDDParams on the same trimmed training cohort
    gdd_obs_list: list[np.ndarray] = []
    y_obs_list: list[np.ndarray] = []
    for idx_c in keep_idx:
        s_wi, e_wi, rel_idx, obs_y = train_cycles[int(idx_c)]
        g_seg = np.cumsum(gdd_all[s_wi : e_wi + 1]) - gdd_all[s_wi]
        gdd_obs_list.append(g_seg[rel_idx])
        y_obs_list.append(obs_y)
    g_cat = np.concatenate(gdd_obs_list)
    y_cat = np.concatenate(y_obs_list)

    p_gdd0 = PiecewiseGDDParams()
    lb_g = np.array([0.05, 0.45, 0.0008, 250.0, 0.0005, 1500.0], dtype=np.float64)
    ub_g = np.array([0.32, 0.92, 0.0200, 1800.0, 0.0150, 4200.0], dtype=np.float64)
    sol_g = least_squares(
        lambda x: evaluate_piecewise_gdd(g_cat, PiecewiseGDDParams.from_vector(x)) - y_cat,
        x0=np.clip(p_gdd0.to_vector(), lb_g + 1e-5, ub_g - 1e-5),
        bounds=(lb_g, ub_g),
        loss="huber",
        f_scale=0.05,
        max_nfev=max_nfev,
    )
    gdd_fitted = PiecewiseGDDParams.from_vector(sol_g.x)

    fit_meta = {
        "n_train_cycles_total": int(len(train_cycles)),
        "n_train_cycles_kept_after_trim": int(n_keep),
        "trim_fraction": float(trim_fraction),
        "rue_pass1_rmse_median": float(np.median(cyc_rmse)),
        "rue_pass2_cost": float(sol2.cost),
        "rue_converged": bool(sol2.success),
        "gdd_curve_converged": bool(sol_g.success),
    }
    return rue_fitted, gdd_fitted, fit_meta


def compute_physical_features(
    panel: StudyPanel,
    rue_params: RUEParams,
    gdd_params: PiecewiseGDDParams,
) -> PhysicalFeatures:
    """Evaluate strictly causal daily physical states at every ``(field, acq_date)`` cell."""
    w = panel.weather
    F, T = panel.ndvi.shape
    gdd_all = daily_gdd_array(w.tmean_c, t_base=rue_params.t_base, t_cap=rue_params.t_cap)
    ft_all = cardinal_temp_scalar(
        w.tmean_c,
        t_base=rue_params.t_base,
        t_opt=rue_params.t_opt,
        t_max=rue_params.t_max,
    )
    par_all = w.par_mj_m2.astype(np.float64)
    vpd_all = w.vpd_kpa.astype(np.float64)
    precip_all = w.precip_mm.astype(np.float64)

    acq_wi = w.day_index(panel.dates)
    start_wi = w.day_index(panel.cycle_start_date.ravel()).reshape(F, T)
    # Clamp start_wi <= acq_wi so causal invariant never reads after acq_wi
    start_wi = np.minimum(start_wi, acq_wi[None, :])

    # Trailing meteorological windows at each acquisition date (shared across district, causal <= date[t])
    delta_gdd_1d = np.zeros(T, dtype=np.float32)
    par_16d_1d = np.zeros(T, dtype=np.float32)
    precip_14d_1d = np.zeros(T, dtype=np.float32)
    vpd_14d_1d = np.zeros(T, dtype=np.float32)
    for t_i, wi in enumerate(acq_wi):
        lo16 = max(0, int(wi) - 15)
        lo14 = max(0, int(wi) - 13)
        delta_gdd_1d[t_i] = float(np.sum(gdd_all[lo16 : int(wi) + 1]))
        par_16d_1d[t_i] = float(np.mean(par_all[lo16 : int(wi) + 1]))
        precip_14d_1d[t_i] = float(np.sum(precip_all[lo14 : int(wi) + 1]))
        vpd_14d_1d[t_i] = float(np.mean(vpd_all[lo14 : int(wi) + 1]))

    # Group all (f, t) cells by unique start_wi so each distinct planting date integrates once
    unique_starts: dict[int, int] = {}
    for fi in range(F):
        for ti in range(T):
            sw = int(start_wi[fi, ti])
            ew = int(acq_wi[ti])
            if sw not in unique_starts or ew > unique_starts[sw]:
                unique_starts[sw] = ew

    seg_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sw, max_ew in unique_starts.items():
        seg_cache[sw] = integrate_rue_segment(
            gdd_all[sw : max_ew + 1],
            par_all[sw : max_ew + 1],
            ft_all[sw : max_ew + 1],
            vpd_all[sw : max_ew + 1],
            rue_params,
        )

    ndvi_rue = np.empty((F, T), dtype=np.float32)
    gdd_cum = np.empty((F, T), dtype=np.float32)
    apar_cum = np.empty((F, T), dtype=np.float32)
    for fi in range(F):
        for ti in range(T):
            sw = int(start_wi[fi, ti])
            rel = int(acq_wi[ti]) - sw
            v_s, g_s, a_s = seg_cache[sw]
            ndvi_rue[fi, ti] = float(v_s[rel])
            gdd_cum[fi, ti] = float(g_s[rel])
            apar_cum[fi, ti] = float(a_s[rel])

    ndvi_gdd = evaluate_piecewise_gdd(gdd_cum, gdd_params).astype(np.float32)
    stage_bin = assign_gdd_stage(gdd_cum)

    return PhysicalFeatures(
        ndvi_rue=ndvi_rue,
        ndvi_gdd_curve=ndvi_gdd,
        gdd_cum=gdd_cum,
        apar_cum=apar_cum,
        delta_gdd=np.broadcast_to(delta_gdd_1d[None, :], (F, T)).copy(),
        par_16d=np.broadcast_to(par_16d_1d[None, :], (F, T)).copy(),
        precip_14d=np.broadcast_to(precip_14d_1d[None, :], (F, T)).copy(),
        vpd_14d=np.broadcast_to(vpd_14d_1d[None, :], (F, T)).copy(),
        stage_bin=stage_bin,
    )
