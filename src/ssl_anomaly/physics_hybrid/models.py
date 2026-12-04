"""Branch B: Capacity-matched Neural Residual Learner & Physics-Guided Regularization.

Protocols:
- ``causal`` (primary, operational=True):
    Unidirectional GRU consuming strictly causal covariates at step ``t``:
      weather/physics up to ``date[t]`` + last observed optical ``NDVI/SAVI/NDMI``
      strictly BEFORE ``t`` (``t_prev < t``). Step ``t``'s own optical observation
      is NEVER in the input vector, making causal leave-current-out prediction exact
      in a single forward pass with zero self-reconstruction shortcut.
- ``retrospective`` (comparator, operational=False):
    Separate forward and backward unidirectional GRUs whose hidden states STRICTLY
    BEFORE ``t`` (``h_fwd[t-1]``) and STRICTLY AFTER ``t`` (``h_bwd[t+1]``) are
    concatenated with step ``t``'s exogenous weather/physics covariates to predict
    ``NDVI[t]``. Step ``t``'s own optical channels are algebraically excluded from
    its prediction in a single pass.

Arms:
- ``E2_gru``: Pure data-driven GRU predicting ``mu_train + head(...)`` (no ``NDVI_phys``,
  no ``prev_phys_residual``, ``lambda_phen = lambda_smooth = lambda_bounds = 0``).
- ``E2_random_init``: Mandatory ``AGENTS.md`` §7 random-init control (same architecture
  and seed with untrained random GRU weights + closed-form Ridge readout fitted on
  train-only frozen random states).
- ``E4_hybrid_physics_gru``: Proposed hybrid residual learner ``NDVI_rue + head(...)``
  trained with stage-gated physics loss (``L_obs + lambda_phen*L_phen + lambda_smooth*L_smooth + lambda_bounds*L_bounds``).
- ``E5_hybrid_no_phys_loss``: Ablation hybrid residual learner ``NDVI_rue + head(...)``
  with ``lambda_phen = lambda_smooth = lambda_bounds = 0.0``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ssl_anomaly.physics_hybrid.data import StudyPanel
from ssl_anomaly.physics_hybrid.physics import PhysicalFeatures


@dataclass(frozen=True)
class PhysicsLossWeights:
    """Hyperparameters for physics-guided regularization."""

    huber_beta: float = 0.08
    trim_frac: float = 0.10  # trim top 10% highest-loss samples per batch (contamination guard)
    lambda_phen: float = 0.25
    lambda_smooth: float = 0.15
    lambda_bounds: float = 0.50
    gdd_veg_min: float = 250.0  # °C·d start of active vegetative canopy expansion
    gdd_veg_max: float = 1450.0  # °C·d end of Grand Growth monotonicity gate (zero in maturation!)
    tol_veg_drop_per_day: float = 0.0020  # allow minor sensor/BRDF jitter (~0.032 over 16d)
    max_rate_per_day: float = 0.0250  # d^-1 upper plausible NDVI rate before smoothness penalty
    ndvi_min_bound: float = -0.10
    ndvi_max_bound: float = 0.95

    @classmethod
    def zero_physics(cls, *, trim_frac: float = 0.10) -> PhysicsLossWeights:
        return cls(
            trim_frac=trim_frac,
            lambda_phen=0.0,
            lambda_smooth=0.0,
            lambda_bounds=0.0,
        )


@dataclass(frozen=True)
class NormStats:
    """Train-only robust feature normalization statistics (median / 1.4826*MAD)."""

    center: np.ndarray  # (D,) float32
    scale: np.ndarray  # (D,) float32
    target_median: float

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.center) / self.scale
        return np.clip(z, -8.0, 8.0).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "target_median": float(self.target_median),
        }

    @classmethod
    def from_dict(cls, d: dict) -> NormStats:
        return cls(
            center=np.asarray(d["center"], dtype=np.float32),
            scale=np.asarray(d["scale"], dtype=np.float32),
            target_median=float(d["target_median"]),
        )


@dataclass(frozen=True)
class PreparedSequenceInputs:
    """Tensors prepared over a partition window without cross-partition leakage."""

    step_features: np.ndarray  # (F, T_sub, D_step) causal step features
    tok_optical: np.ndarray  # (F, T_sub, 5) current-step optical token for retrospective streams
    exog_context: np.ndarray  # (F, T_sub, D_exog) current-step exogenous weather/physics
    prior_baseline: np.ndarray  # (F, T_sub) NDVI_rue for E4/E5, or train_median for E2
    target_ndvi: np.ndarray  # (F, T_sub) float32 (NaN where unobserved)
    obs_mask: np.ndarray  # (F, T_sub) bool
    gdd_cum: np.ndarray  # (F, T_sub) float32
    cycle_id: np.ndarray  # (F, T_sub) int32
    delta_days_acq: np.ndarray  # (F, T_sub) float32 days between t-1 and t


def fit_feature_norm_stats(
    panel: StudyPanel,
    phys: PhysicalFeatures,
    train_end: int,
) -> NormStats:
    """Fit robust median/MAD feature normalizer strictly on ``0 .. train_end-1``."""
    raw = _build_raw_arrays(panel, phys, slice(0, train_end), use_physics_prior=True, target_med=0.35)
    # Concatenate step_features + tok_optical + exog_context statistics individually via a shared raw helper
    sf = raw["step_features"].reshape(-1, raw["step_features"].shape[-1])
    center = np.nanmedian(sf, axis=0).astype(np.float32)
    mad = np.nanmedian(np.abs(sf - center[None, :]), axis=0).astype(np.float32)
    scale = np.where(1.4826 * mad > 1e-4, 1.4826 * mad, 1.0).astype(np.float32)
    # Keep binary mask flags unscaled (center=0, scale=1) at indices [-2, -1]
    center[-2:] = 0.0
    scale[-2:] = 1.0
    t_med = float(np.nanmedian(panel.ndvi[:, :train_end]))
    return NormStats(center=center, scale=scale, target_median=t_med)


def _build_raw_arrays(
    panel: StudyPanel,
    phys: PhysicalFeatures,
    time_slice: slice,
    *,
    use_physics_prior: bool,
    target_med: float,
) -> dict[str, np.ndarray]:
    """Construct unnormalized sequence arrays on ``time_slice`` without future leakage."""
    ndvi = panel.ndvi[:, time_slice]
    savi = panel.savi[:, time_slice]
    ndmi = panel.ndmi[:, time_slice]
    dates = panel.dates[time_slice]
    cyc_id = panel.cycle_id_grid[:, time_slice]
    cens = panel.censored_grid[:, time_slice].astype(np.float32)

    gdd_c = phys.gdd_cum[:, time_slice]
    apar_c = phys.apar_cum[:, time_slice]
    dgdd = phys.delta_gdd[:, time_slice]
    par16 = phys.par_16d[:, time_slice]
    prec14 = phys.precip_14d[:, time_slice]
    vpd14 = phys.vpd_14d[:, time_slice]
    ndvi_rue = phys.ndvi_rue[:, time_slice]

    F_n, T_n = ndvi.shape
    doy = (dates - dates.astype("datetime64[Y]")).astype("timedelta64[D]").astype(np.float32) + 1.0
    sin_doy = np.broadcast_to(np.sin(2.0 * np.pi * doy / 365.25)[None, :], (F_n, T_n)).astype(np.float32)
    cos_doy = np.broadcast_to(np.cos(2.0 * np.pi * doy / 365.25)[None, :], (F_n, T_n)).astype(np.float32)

    acq_days = (dates - dates[0]).astype("timedelta64[D]").astype(np.float32)
    delta_days_acq = np.zeros((F_n, T_n), dtype=np.float32)
    if T_n > 1:
        delta_days_acq[:, 1:] = np.diff(acq_days)[None, :]

    # Strictly causal carry-forward of last observed optical state within the same cycle
    prev_ndvi = np.full((F_n, T_n), target_med, dtype=np.float32)
    prev_savi = np.full((F_n, T_n), 0.84 * target_med, dtype=np.float32)
    prev_ndmi = np.full((F_n, T_n), 0.50 * target_med - 0.08, dtype=np.float32)
    prev_res = np.zeros((F_n, T_n), dtype=np.float32)
    days_since_prev = np.full((F_n, T_n), 32.0, dtype=np.float32)
    has_prev = np.zeros((F_n, T_n), dtype=np.float32)

    obs_mask = np.isfinite(ndvi) & np.isfinite(savi) & np.isfinite(ndmi)

    for fi in range(F_n):
        last_t = -1
        last_cid = -999
        for ti in range(T_n):
            cur_cid = int(cyc_id[fi, ti])
            if last_t >= 0 and cur_cid == last_cid and cur_cid >= 0:
                prev_ndvi[fi, ti] = float(ndvi[fi, last_t])
                prev_savi[fi, ti] = float(savi[fi, last_t])
                prev_ndmi[fi, ti] = float(ndmi[fi, last_t])
                if use_physics_prior:
                    prev_res[fi, ti] = float(ndvi[fi, last_t] - ndvi_rue[fi, last_t])
                days_since_prev[fi, ti] = float(acq_days[ti] - acq_days[last_t])
                has_prev[fi, ti] = 1.0
            if obs_mask[fi, ti]:
                last_t = ti
                last_cid = cur_cid

    # For E2 (pure data-driven), zero out physics-model outputs so E2 relies purely on
    # meteorology + calendar + optical history (fair test of Branch A physical structure!).
    phys_prior_col = ndvi_rue if use_physics_prior else np.full_like(ndvi_rue, target_med)
    gdd_col = gdd_c if use_physics_prior else np.zeros_like(gdd_c)
    apar_col = apar_c if use_physics_prior else np.zeros_like(apar_c)
    prev_res_col = prev_res if use_physics_prior else np.zeros_like(prev_res)

    # 15-channel causal step vector:
    # [0:gdd_col, 1:apar_col, 2:dgdd, 3:par16, 4:prec14, 5:vpd14, 6:phys_prior_col,
    #  7:sin_doy, 8:cos_doy, 9:prev_ndvi, 10:prev_savi, 11:prev_ndmi, 12:prev_res_col,
    #  13:days_since_prev, 14:censored_flag, 15:has_prev_flag] -> 16 channels
    step_features = np.stack(
        [
            gdd_col,
            apar_col,
            dgdd,
            par16,
            prec14,
            vpd14,
            phys_prior_col,
            sin_doy,
            cos_doy,
            prev_ndvi,
            prev_savi,
            prev_ndmi,
            prev_res_col,
            days_since_prev,
            cens,
            has_prev,
        ],
        axis=-1,
    ).astype(np.float32)

    # Current-step optical token for retrospective directional streams (masked where unobserved)
    cur_ndvi = np.where(obs_mask, ndvi, 0.0).astype(np.float32)
    cur_savi = np.where(obs_mask, savi, 0.0).astype(np.float32)
    cur_ndmi = np.where(obs_mask, ndmi, 0.0).astype(np.float32)
    cur_res = np.where(obs_mask & use_physics_prior, ndvi - ndvi_rue, 0.0).astype(np.float32)
    tok_optical = np.stack(
        [cur_ndvi, cur_savi, cur_ndmi, cur_res, obs_mask.astype(np.float32)],
        axis=-1,
    ).astype(np.float32)

    prior_base = ndvi_rue.copy() if use_physics_prior else np.full_like(ndvi_rue, target_med)
    return {
        "step_features": step_features,
        "tok_optical": tok_optical,
        "prior_baseline": prior_base,
        "target_ndvi": ndvi.astype(np.float32),
        "obs_mask": obs_mask,
        "gdd_cum": gdd_c.astype(np.float32),
        "cycle_id": cyc_id,
        "delta_days_acq": delta_days_acq,
    }


def prepare_sequence_inputs(
    panel: StudyPanel,
    phys: PhysicalFeatures,
    norm: NormStats,
    time_slice: slice,
    *,
    use_physics_prior: bool,
) -> PreparedSequenceInputs:
    raw = _build_raw_arrays(
        panel,
        phys,
        time_slice,
        use_physics_prior=use_physics_prior,
        target_med=norm.target_median,
    )
    sf_norm = norm.transform(raw["step_features"])
    # Exogenous current-step context = channels 0..8 + channel 14 (censored flag) -> 10 channels
    exog = np.concatenate([sf_norm[:, :, :9], sf_norm[:, :, 14:15]], axis=-1)
    return PreparedSequenceInputs(
        step_features=sf_norm,
        tok_optical=raw["tok_optical"],
        exog_context=exog,
        prior_baseline=raw["prior_baseline"],
        target_ndvi=raw["target_ndvi"],
        obs_mask=raw["obs_mask"],
        gdd_cum=raw["gdd_cum"],
        cycle_id=raw["cycle_id"],
        delta_days_acq=raw["delta_days_acq"],
    )


class CausalResidualGRU(nn.Module):
    """Unidirectional causal GRU predicting residual over ``prior_baseline`` at step ``t``."""

    def __init__(self, d_in: int = 16, d_model: int = 32, dropout: float = 0.05) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.gru = nn.GRU(input_size=d_in, hidden_size=d_model, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        final_lin = nn.Linear(d_model, 1)
        nn.init.zeros_(final_lin.weight)
        nn.init.zeros_(final_lin.bias)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            final_lin,
        )

    def extract_states(self, step_features: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(step_features)
        return out

    def forward(
        self,
        step_features: torch.Tensor,
        tok_optical: torch.Tensor,
        exog_context: torch.Tensor,
        prior_baseline: torch.Tensor,
    ) -> torch.Tensor:
        del tok_optical, exog_context
        h = self.extract_states(step_features)
        res = self.head(self.drop(h)).squeeze(-1)
        return prior_baseline + res


class RetrospectiveResidualBiGRU(nn.Module):
    """Two-stream leave-current-out bidirectional GRU for offline retrospective comparison.

    At position ``t``, combines ``h_fwd[t-1]`` (optical tokens ``0..t-1``) +
    ``h_bwd[t+1]`` (optical tokens ``t+1..T-1``) + ``exog_context[t]`` (weather/physics at ``t``).
    Step ``t``'s own optical observation never enters ``widehat_NDVI[t]``.
    Hidden size ``d_dir = d_model // 2`` keeps total parameter count matched to ``CausalResidualGRU``.
    """

    def __init__(
        self,
        d_tok: int = 15,
        d_exog: int = 10,
        d_dir: int = 16,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_dir = d_dir
        self.fwd_gru = nn.GRU(input_size=d_tok, hidden_size=d_dir, num_layers=1, batch_first=True)
        self.bwd_gru = nn.GRU(input_size=d_tok, hidden_size=d_dir, num_layers=1, batch_first=True)
        self.h0_fwd = nn.Parameter(torch.zeros(1, 1, d_dir))
        self.h0_bwd = nn.Parameter(torch.zeros(1, 1, d_dir))
        d_cat = 2 * d_dir + d_exog
        self.drop = nn.Dropout(dropout)
        final_lin = nn.Linear(32, 1)
        nn.init.zeros_(final_lin.weight)
        nn.init.zeros_(final_lin.bias)
        self.head = nn.Sequential(
            nn.Linear(d_cat, 32),
            nn.GELU(),
            final_lin,
        )

    def extract_states(
        self,
        tok_optical: torch.Tensor,
        exog_context: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = tok_optical.shape
        stream_in = torch.cat([tok_optical, exog_context], dim=-1)
        hf0 = self.h0_fwd.expand(1, B, self.d_dir).contiguous()
        hb0 = self.h0_bwd.expand(1, B, self.d_dir).contiguous()

        h_fwd_all, _ = self.fwd_gru(stream_in, hf0)  # h_fwd_all[:, t] saw 0..t
        h_bwd_rev, _ = self.bwd_gru(torch.flip(stream_in, dims=[1]), hb0)
        h_bwd_all = torch.flip(h_bwd_rev, dims=[1])  # h_bwd_all[:, t] saw t..T-1

        f_init = self.h0_fwd[-1].expand(B, 1, self.d_dir)
        b_init = self.h0_bwd[-1].expand(B, 1, self.d_dir)
        prev_fwd = torch.cat([f_init, h_fwd_all[:, :-1, :]], dim=1) if T > 1 else f_init
        next_bwd = torch.cat([h_bwd_all[:, 1:, :], b_init], dim=1) if T > 1 else b_init
        return torch.cat([prev_fwd, next_bwd, exog_context], dim=-1)

    def forward(
        self,
        step_features: torch.Tensor,
        tok_optical: torch.Tensor,
        exog_context: torch.Tensor,
        prior_baseline: torch.Tensor,
    ) -> torch.Tensor:
        del step_features
        ctx = self.extract_states(tok_optical, exog_context)
        res = self.head(self.drop(ctx)).squeeze(-1)
        return prior_baseline + res


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def compute_physics_guided_loss(
    pred_ndvi: torch.Tensor,
    target_ndvi: torch.Tensor,
    obs_mask: torch.Tensor,
    gdd_cum: torch.Tensor,
    cycle_id: torch.Tensor,
    delta_days: torch.Tensor,
    weights: PhysicsLossWeights,
    *,
    apply_trimming: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute observation + stage-gated phenology + smoothness + physical-bounds loss."""
    clean_target = torch.where(obs_mask, target_ndvi, torch.zeros_like(target_ndvi))
    raw_huber = F.smooth_l1_loss(pred_ndvi, clean_target, reduction="none", beta=weights.huber_beta)
    obs_vals = raw_huber[obs_mask]
    if obs_vals.numel() == 0:
        zero = pred_ndvi.sum() * 0.0
        return zero, {"loss_total": 0.0, "loss_obs": 0.0, "loss_phen": 0.0, "loss_smooth": 0.0, "loss_bounds": 0.0}

    if apply_trimming and weights.trim_frac > 0.0 and obs_vals.numel() >= 10:
        n_keep = max(1, int(round((1.0 - weights.trim_frac) * obs_vals.numel())))
        kept_vals, _ = torch.topk(obs_vals, k=n_keep, largest=False)
        loss_obs = kept_vals.mean()
    else:
        loss_obs = obs_vals.mean()

    # Physical bounds penalty across all predicted positions
    low_viol = F.relu(weights.ndvi_min_bound - pred_ndvi) ** 2
    high_viol = F.relu(pred_ndvi - weights.ndvi_max_bound) ** 2
    loss_bounds = (low_viol + high_viol).mean()

    # Pairwise same-cycle consecutive step constraints
    if pred_ndvi.shape[1] >= 2:
        same_cyc = (cycle_id[:, 1:] == cycle_id[:, :-1]) & (cycle_id[:, 1:] >= 0)
        dt = torch.clamp(delta_days[:, 1:], min=1.0)
        slope = (pred_ndvi[:, 1:] - pred_ndvi[:, :-1]) / dt

        # Stage-gated phenology: active ONLY in vegetative window [gdd_veg_min, gdd_veg_max]
        # Explicitly ZERO in maturation/senescence (gdd > gdd_veg_max) so real harvest/ripening drops are unpenalized!
        in_veg = (
            same_cyc
            & (gdd_cum[:, :-1] >= weights.gdd_veg_min)
            & (gdd_cum[:, 1:] <= weights.gdd_veg_max)
            & ((gdd_cum[:, 1:] - gdd_cum[:, :-1]) >= 25.0)
        )
        if torch.any(in_veg):
            phen_viol = F.relu(-slope[in_veg] - weights.tol_veg_drop_per_day) ** 2
            loss_phen = phen_viol.mean()
        else:
            loss_phen = pred_ndvi.sum() * 0.0

        if torch.any(same_cyc):
            smooth_viol = F.relu(torch.abs(slope[same_cyc]) - weights.max_rate_per_day) ** 2
            loss_smooth = smooth_viol.mean()
        else:
            loss_smooth = pred_ndvi.sum() * 0.0
    else:
        loss_phen = pred_ndvi.sum() * 0.0
        loss_smooth = pred_ndvi.sum() * 0.0

    total = (
        loss_obs
        + weights.lambda_phen * loss_phen
        + weights.lambda_smooth * loss_smooth
        + weights.lambda_bounds * loss_bounds
    )
    parts = {
        "loss_total": float(total.detach().cpu().item()),
        "loss_obs": float(loss_obs.detach().cpu().item()),
        "loss_phen": float(loss_phen.detach().cpu().item()),
        "loss_smooth": float(loss_smooth.detach().cpu().item()),
        "loss_bounds": float(loss_bounds.detach().cpu().item()),
    }
    return total, parts


def build_model_for_protocol(protocol: str, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    if protocol == "causal":
        return CausalResidualGRU(d_in=16, d_model=32, dropout=0.05)
    if protocol == "retrospective":
        return RetrospectiveResidualBiGRU(d_tok=15, d_exog=10, d_dir=16, dropout=0.05)
    raise ValueError(f"Unsupported protocol {protocol!r}")


def fit_random_init_control(
    protocol: str,
    seed: int,
    train_seq: PreparedSequenceInputs,
    device: str = "cpu",
    ridge_alpha: float = 10.0,
) -> tuple[nn.Module, np.ndarray, float]:
    """Fit linear Ridge readout on frozen random-init GRU states (``E2_random_init`` control)."""
    model = build_model_for_protocol(protocol, seed).to(device)
    model.eval()
    with torch.no_grad():
        sf = torch.from_numpy(train_seq.step_features).to(device)
        tok = torch.from_numpy(train_seq.tok_optical).to(device)
        ex = torch.from_numpy(train_seq.exog_context).to(device)
        if protocol == "causal":
            assert isinstance(model, CausalResidualGRU)
            states = model.extract_states(sf).cpu().numpy()
        else:
            assert isinstance(model, RetrospectiveResidualBiGRU)
            states = model.extract_states(tok, ex).cpu().numpy()

    mask = train_seq.obs_mask
    H = states[mask].astype(np.float64)
    y = (train_seq.target_ndvi[mask] - train_seq.prior_baseline[mask]).astype(np.float64)
    if len(y) < 5:
        return model, np.zeros(states.shape[-1], dtype=np.float32), 0.0
    # Closed-form Ridge regression with intercept
    ones = np.ones((H.shape[0], 1), dtype=np.float64)
    design = np.hstack([H, ones])
    reg = ridge_alpha * np.eye(design.shape[1], dtype=np.float64)
    reg[-1, -1] = 1e-6
    w_full = np.linalg.solve(design.T @ design + reg, design.T @ y)
    return model, w_full[:-1].astype(np.float32), float(w_full[-1])


def predict_random_init_control(
    protocol: str,
    model: nn.Module,
    w_vec: np.ndarray,
    bias: float,
    seq: PreparedSequenceInputs,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        sf = torch.from_numpy(seq.step_features).to(device)
        tok = torch.from_numpy(seq.tok_optical).to(device)
        ex = torch.from_numpy(seq.exog_context).to(device)
        if protocol == "causal":
            assert isinstance(model, CausalResidualGRU)
            states = model.extract_states(sf).cpu().numpy()
        else:
            assert isinstance(model, RetrospectiveResidualBiGRU)
            states = model.extract_states(tok, ex).cpu().numpy()
    pred = seq.prior_baseline + np.tensordot(states, w_vec, axes=([-1], [0])) + bias
    return np.clip(pred, -0.2, 1.0).astype(np.float32)


def train_neural_arm(
    *,
    arm_name: str,
    protocol: str,
    seed: int,
    train_seq: PreparedSequenceInputs,
    loss_weights: PhysicsLossWeights,
    epochs: int,
    lr: float = 2.5e-3,
    batch_fields: int = 32,
    device: str = "cpu",
    checkpoint_path: Path,
    resume: bool = False,
) -> tuple[nn.Module, dict]:
    """Train or resume a single (arm, protocol, seed) neural model with full state sidecar."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model_for_protocol(protocol, seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    start_epoch = 0
    history: list[dict[str, float]] = []

    if resume and checkpoint_path.is_file():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if (
            ckpt.get("arm_name") != arm_name
            or ckpt.get("protocol") != protocol
            or int(ckpt.get("seed", -1)) != seed
        ):
            raise ValueError(f"Checkpoint metadata mismatch at {checkpoint_path}")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["completed_epochs"])
        history = list(ckpt.get("history", []))
        if "numpy_rng_state" in ckpt:
            rng.bit_generator.state = ckpt["numpy_rng_state"]
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())

    n_fields = train_seq.step_features.shape[0]
    sf_all = torch.from_numpy(train_seq.step_features).to(device)
    tok_all = torch.from_numpy(train_seq.tok_optical).to(device)
    ex_all = torch.from_numpy(train_seq.exog_context).to(device)
    pb_all = torch.from_numpy(train_seq.prior_baseline).to(device)
    tgt_all = torch.from_numpy(train_seq.target_ndvi).to(device)
    om_all = torch.from_numpy(train_seq.obs_mask).to(device)
    gdd_all = torch.from_numpy(train_seq.gdd_cum).to(device)
    cid_all = torch.from_numpy(train_seq.cycle_id).to(device)
    dd_all = torch.from_numpy(train_seq.delta_days_acq).to(device)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(start_epoch, epochs):
        model.train()
        order = rng.permutation(n_fields)
        ep_parts: list[dict[str, float]] = []
        for b0 in range(0, n_fields, batch_fields):
            b_idx = torch.as_tensor(order[b0 : b0 + batch_fields], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(sf_all[b_idx], tok_all[b_idx], ex_all[b_idx], pb_all[b_idx])
            loss, parts = compute_physics_guided_loss(
                pred,
                tgt_all[b_idx],
                om_all[b_idx],
                gdd_all[b_idx],
                cid_all[b_idx],
                dd_all[b_idx],
                loss_weights,
                apply_trimming=True,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            ep_parts.append(parts)
        scheduler.step()

        mean_parts = {
            k: float(np.mean([p[k] for p in ep_parts])) for k in ep_parts[0]
        }
        mean_parts["epoch"] = float(ep + 1)
        history.append(mean_parts)

        torch.save(
            {
                "arm_name": arm_name,
                "protocol": protocol,
                "seed": int(seed),
                "completed_epochs": int(ep + 1),
                "target_epochs": int(epochs),
                "loss_weights": asdict(loss_weights),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                "numpy_rng_state": rng.bit_generator.state,
                "history": history,
            },
            checkpoint_path,
        )

    return model, {
        "arm_name": arm_name,
        "protocol": protocol,
        "seed": int(seed),
        "n_parameters": count_parameters(model),
        "completed_epochs": int(max(start_epoch, epochs)),
        "resumed_from_epoch": int(start_epoch),
        "final_loss": history[-1] if history else {},
        "checkpoint": str(checkpoint_path),
    }


def predict_neural_arm(
    model: nn.Module,
    seq: PreparedSequenceInputs,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        sf = torch.from_numpy(seq.step_features).to(device)
        tok = torch.from_numpy(seq.tok_optical).to(device)
        ex = torch.from_numpy(seq.exog_context).to(device)
        pb = torch.from_numpy(seq.prior_baseline).to(device)
        pred = model(sf, tok, ex, pb).cpu().numpy()
    return pred.astype(np.float32)
