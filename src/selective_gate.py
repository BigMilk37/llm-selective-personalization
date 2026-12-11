"""Split Conformal Risk Control (Split-CRC) selective gate and bootstrap inference.

Implements the exact switching rule and threshold calibration from Appendix 6:
  1. Margin confidence score when predictions disagree (`y_pers != y_base`):
         s(x) = p_pers(y_pers) - p_pers(y_base)  in [0, 1]
  2. Per-user realized downside (harm) loss on `D_cal` (monotone non-increasing in tau):
         L_u(tau) = (1 / |I_u|) * sum_{i in I_u} 1[s(x_i) > tau, y_base = y_i, y_pers != y_i]
  3. Split-CRC threshold calibration (Angelopoulos et al., ICLR 2024):
         tau_hat(alpha) = inf { tau in [0, 1] : (m * R_hat_cal(tau) + B) / (m + 1) <= alpha }
     guaranteeing finite-sample risk control `E[L_{u*}(tau_hat(alpha))] <= alpha`
     for any new exchangeable user `u*`.
  4. Full `alpha in [0%, 20%]` tradeoff sweep, RandSwitch matched-frequency control,
     and user-clustered bootstrap confidence intervals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .config import GateConfig


@dataclass(frozen=True)
class GateCalibrationResult:
    """Calibrated Split-CRC threshold and calibration-split diagnostics."""

    alpha: float
    threshold: float
    abstained: bool
    cal_harm: float
    cal_switch_rate: float
    n_cal_users: int
    min_achievable_alpha: float


def compute_margin_confidence(
    probs_pers: np.ndarray,
    base_choice: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute switching confidence `s(x) = p_pers(y_pers) - p_pers(y_base)` and disagreement mask."""
    p_pers = np.asarray(probs_pers, dtype=np.float64)
    k_base = np.asarray(base_choice, dtype=np.int64)
    k_pers = np.argmax(p_pers, axis=1)
    rows = np.arange(len(p_pers))
    p_max = p_pers[rows, k_pers]
    p_at_base = p_pers[rows, k_base]
    margin = np.maximum(p_max - p_at_base, 0.0)
    disagree = k_pers != k_base
    return margin, disagree, k_pers


def calibrate_split_crc(
    cal_df: pd.DataFrame,
    probs_pers_cal: np.ndarray,
    alpha: float,
    *,
    base_choice_col: str = "k_pool_gbdt",
    base_util_col: str = "u_pool_gbdt",
    loss_bound: float = 1.0,
) -> GateCalibrationResult:
    """Find smallest threshold `tau_hat(alpha)` on `D_cal` in O(N log N) time.

    Scans candidate thresholds downward from `+inf` so user-level downside
    `L_u(tau)` increases monotonically and stops at the exact finite-sample
    Split-CRC boundary `(m * mean_u L_u(tau) + B) / (m + 1) <= alpha`.
    """
    k_base = cal_df[base_choice_col].to_numpy(dtype=np.int64)
    u_base = cal_df[base_util_col].to_numpy(dtype=np.float64)
    k_cands = probs_pers_cal.shape[1]
    cand_u = np.stack([cal_df[f"cand_u_{k}"].to_numpy(dtype=np.float64) for k in range(k_cands)], axis=1)

    margin, disagree, k_pers = compute_margin_confidence(probs_pers_cal, k_base)
    u_pers = cand_u[np.arange(len(cal_df)), k_pers]
    harm_if_switch = np.clip(np.maximum(u_base - u_pers, 0.0), 0.0, loss_bound)

    uids = cal_df["user_id"].to_numpy()
    uniq_u, inv_u = np.unique(uids, return_inverse=True)
    m = len(uniq_u)
    if m == 0:
        return GateCalibrationResult(alpha, float("inf"), True, 0.0, 0.0, 0, loss_bound)

    min_alpha = loss_bound / (m + 1.0)
    if min_alpha > alpha:
        return GateCalibrationResult(alpha, float("inf"), True, 0.0, 0.0, m, min_alpha)

    user_counts = np.bincount(inv_u, minlength=m).astype(np.float64)
    row_harm = harm_if_switch / user_counts[inv_u]

    # Only disagreeing rows can ever switch; sort descending by margin score
    disag_idx = np.flatnonzero(disagree)
    if len(disag_idx) == 0:
        return GateCalibrationResult(alpha, float("inf"), True, 0.0, 0.0, m, min_alpha)

    d_scores = margin[disag_idx]
    order = np.argsort(d_scores, kind="mergesort")
    sorted_idx = disag_idx[order]
    sorted_scores = d_scores[order]

    # Group tied scores into contiguous buckets
    is_new = np.empty(len(sorted_scores), dtype=bool)
    is_new[0] = True
    if len(sorted_scores) > 1:
        np.not_equal(sorted_scores[1:], sorted_scores[:-1], out=is_new[1:])
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    if len(starts) > 1:
        ends[:-1] = starts[1:]
    ends[-1] = len(sorted_scores)

    # Sweep downward through unique candidate thresholds; switching is `score > tau`
    sum_user_loss = 0.0
    n_switched = 0
    best_tau = float("inf")
    best_cal_harm = 0.0
    best_sw_rate = 0.0
    n_total = len(cal_df)

    # Candidate threshold `tau` equal to bucket k activates buckets > k; check tau = -1.0 at end
    candidate_taus = list(reversed(sorted_scores[starts].tolist())) + [-1.0]
    bucket_indices_desc = list(range(len(starts) - 1, -1, -1))

    for step_idx, tau in enumerate(candidate_taus):
        if step_idx > 0:
            b = bucket_indices_desc[step_idx - 1]
            rows_b = sorted_idx[starts[b] : ends[b]]
            sum_user_loss += float(np.sum(row_harm[rows_b]))
            n_switched += len(rows_b)

        crc_upper = (sum_user_loss + loss_bound) / (m + 1.0)
        if crc_upper <= alpha:
            best_tau = float(tau)
            best_cal_harm = float(sum_user_loss / m)
            best_sw_rate = float(n_switched / n_total)
        else:
            break

    abstained = best_sw_rate == 0.0
    if abstained:
        best_tau = float("inf")
    return GateCalibrationResult(
        alpha=float(alpha),
        threshold=best_tau,
        abstained=abstained,
        cal_harm=best_cal_harm,
        cal_switch_rate=best_sw_rate,
        n_cal_users=m,
        min_achievable_alpha=min_alpha,
    )


def apply_selective_gate(
    df_eval: pd.DataFrame,
    probs_pers: np.ndarray,
    probs_base: np.ndarray,
    threshold: float,
    base_choice_col: str = "k_pool_gbdt",
) -> tuple[np.ndarray, np.ndarray]:
    """Apply calibrated gate: route to `probs_pers` iff `disagree & (margin > threshold)`."""
    k_base = df_eval[base_choice_col].to_numpy(dtype=np.int64)
    margin, disagree, _ = compute_margin_confidence(probs_pers, k_base)
    switch_mask = disagree & (margin > threshold)
    gated = np.asarray(probs_base, dtype=np.float64).copy()
    gated[switch_mask] = np.asarray(probs_pers, dtype=np.float64)[switch_mask]
    return gated, switch_mask


def user_clustered_bootstrap_metrics(
    df_eval: pd.DataFrame,
    probs: np.ndarray,
    *,
    base_choice_col: str = "k_pool_gbdt",
    base_util_col: str = "u_pool_gbdt",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute user-macro accuracy, gain vs base, harm, switch rate, and 95% bootstrap CI."""
    k_cands = probs.shape[1]
    picks = np.argmax(probs, axis=1)
    cand_u = np.stack([df_eval[f"cand_u_{k}"].to_numpy(dtype=np.float64) for k in range(k_cands)], axis=1)
    u = cand_u[np.arange(len(df_eval)), picks]
    u0 = df_eval[base_util_col].to_numpy(dtype=np.float64)
    harm = np.maximum(u0 - u, 0.0)
    sw = (picks != df_eval[base_choice_col].to_numpy(dtype=np.int64)).astype(np.float64)

    tmp = pd.DataFrame(
        {
            "user_id": df_eval["user_id"].values,
            "u": u,
            "u0": u0,
            "diff": u - u0,
            "harm": harm,
            "sw": sw,
        }
    )
    um = tmp.groupby("user_id", sort=False).mean()
    diff_arr = um["diff"].to_numpy(dtype=np.float64)
    n_users = len(diff_arr)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_users, size=(n_boot, n_users))
    boot_diff = diff_arr[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_diff, [2.5, 97.5])

    acc = float(um["u"].mean())
    base_acc = float(um["u0"].mean())
    return {
        "n_users": int(n_users),
        "n_interactions": int(len(df_eval)),
        "acc": acc,
        "base_acc": base_acc,
        "gain": float(diff_arr.mean()),
        "rel_gain_pct": float(100.0 * (acc - base_acc) / max(base_acc, 1e-12)),
        "gain_ci_lo": float(ci_lo),
        "gain_ci_hi": float(ci_hi),
        "harm": float(um["harm"].mean()),
        "switch_rate": float(um["sw"].mean()),
    }


def user_clustered_paired_diff(
    df_eval: pd.DataFrame,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired user-macro accuracy difference `(A - B)` with 95% cluster bootstrap CI."""
    k_cands = probs_a.shape[1]
    cand_u = np.stack([df_eval[f"cand_u_{k}"].to_numpy(dtype=np.float64) for k in range(k_cands)], axis=1)
    rows = np.arange(len(df_eval))
    diff = cand_u[rows, np.argmax(probs_a, axis=1)] - cand_u[rows, np.argmax(probs_b, axis=1)]
    user_diff = pd.Series(diff).groupby(df_eval["user_id"].values, sort=False).mean().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(user_diff), size=(n_boot, len(user_diff)))
    boot = user_diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": float(user_diff.mean()), "ci_lo": float(lo), "ci_hi": float(hi)}


def exact_rand_switch_control(
    df_eval: pd.DataFrame,
    switch_rate: float,
    base_choice_col: str = "k_pool_gbdt",
    base_util_col: str = "u_pool_gbdt",
) -> dict[str, float]:
    """Analytical switch-frequency-matched random switching control (RandSwitch).

    When switching randomly to a uniform non-base candidate with probability `switch_rate`,
    computes exact expected accuracy and harm to verify that selective routing strictly
    beats random deferral at equal intervention frequency.
    """
    k_base = df_eval[base_choice_col].to_numpy(dtype=np.int64)
    u_base = df_eval[base_util_col].to_numpy(dtype=np.float64)
    k_cands = 4
    cand_u = np.stack([df_eval[f"cand_u_{k}"].to_numpy(dtype=np.float64) for k in range(k_cands)], axis=1)
    sum_other = cand_u.sum(axis=1) - u_base
    mean_other = sum_other / (k_cands - 1)
    exp_u = (1.0 - switch_rate) * u_base + switch_rate * mean_other
    exp_harm = switch_rate * np.maximum(u_base - mean_other, 0.0)
    uids = df_eval["user_id"].values
    u_acc = float(pd.Series(exp_u).groupby(uids, sort=False).mean().mean())
    u_harm = float(pd.Series(exp_harm).groupby(uids, sort=False).mean().mean())
    return {"switch_rate": float(switch_rate), "expected_acc": u_acc, "expected_harm": u_harm}


def sweep_alpha_tradeoff(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    probs_pers_cal: np.ndarray,
    probs_pers_test: np.ndarray,
    probs_base_test: np.ndarray,
    alphas: Sequence[float] | None = None,
    cfg: GateConfig = GateConfig(),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run full accuracy-harm tradeoff sweep across `alpha in [0%, 20%]` + ungated."""
    grid = list(cfg.alpha_grid if alphas is None else alphas)
    curve: list[dict[str, Any]] = []

    # Anchor point at alpha = 0.0 (pure Branch A baseline, zero switching)
    base_row = user_clustered_bootstrap_metrics(
        test_df, probs_base_test, n_boot=cfg.bootstrap_reps, seed=seed
    )
    base_row.update({"alpha": 0.0, "threshold": float("inf"), "abstained": True})
    curve.append(base_row)

    for alpha in grid:
        if alpha >= 1.0:
            tau = -1.0
            abstained = False
            gated = probs_pers_test
        else:
            cal_res = calibrate_split_crc(
                cal_df, probs_pers_cal, float(alpha), loss_bound=cfg.loss_bound
            )
            tau = cal_res.threshold
            abstained = cal_res.abstained
            gated, _ = apply_selective_gate(test_df, probs_pers_test, probs_base_test, tau)

        metrics = user_clustered_bootstrap_metrics(
            test_df, gated, n_boot=cfg.bootstrap_reps, seed=seed
        )
        metrics.update(
            {
                "alpha": float(alpha),
                "threshold": float(tau),
                "abstained": bool(abstained),
                "rand_switch": exact_rand_switch_control(test_df, metrics["switch_rate"]),
            }
        )
        curve.append(metrics)
    return curve
