"""Unified evaluation harness for Experiments 1-4 and cross-domain transfer checks.

Covers:
  - Experiment 1: Model comparison ladder on Community Alignment (`D_test`, 602 users,
    2,753 dialogues, plus `USER_INITIATED` slice: 430 users, 907 dialogues).
  - Experiment 2: Full Split-CRC accuracy-harm tradeoff curve `alpha in [0%, 20%]`.
  - Experiment 3: Fixed-cohort history depth scaling `n = 0 -> 40` across 4 backbones
    (LightGBM, Pooled-Linear, Skywork-8B, ArmoRM-8B).
  - Experiment 4: Standalone LoRA domain-adaptation (`n=0`) vs history (`n=20`) control.
  - Validation checks: PRISM (`n=4`), OLS length-orthogonality retention (`< 1e-9` corr),
    and classical catalog transfer (MovieLens 32M `n=20, 200`; Jester `n=5, 10, 20`).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.special import softmax

from .baseline import PooledLinear
from .config import ARMORM_ATTRIBUTES, ExperimentConfig
from .data import build_fixed_depth_cohort, filter_user_initiated, load_ca_turn0_candidates
from .features import LengthOrthogonalizer, build_interpretable_feature_tensor
from .lora_finetune import summarize_lora_diagnostic
from .personalizer import (
    DeltaWPersonalizer,
    HybridPersonalizer,
    analyze_preference_axes,
)
from .selective_gate import (
    apply_selective_gate,
    calibrate_split_crc,
    sweep_alpha_tradeoff,
    user_clustered_bootstrap_metrics,
    user_clustered_paired_diff,
)


def _extract_prob_matrix(df: pd.DataFrame, prefix: str, k_cands: int = 4) -> np.ndarray:
    return np.stack([df[f"{prefix}_{k}"].to_numpy(dtype=np.float64) for k in range(k_cands)], axis=1)


def run_community_alignment_suite(
    cfg: ExperimentConfig,
    val_qwen_csv: Path,
    val_gemma_csv: Path,
    cal_test_qwen_csv: Path,
    cal_test_gemma_csv: Path,
    *,
    tune_on_val: bool = False,
) -> dict[str, Any]:
    """Run Experiments 1, 2, and 4 end-to-end on Community Alignment cached predictions."""
    t0 = time.perf_counter()
    ca_proc = cfg.paths.dataset_processed("ca")
    ca_cache = cfg.paths.dataset_cache("ca")

    cands_t0 = load_ca_turn0_candidates(ca_proc, require_k=4)
    armorm_attrs = np.load(ca_cache / "armorm_attrs.npy")
    armorm_score = np.load(ca_cache / "armorm_score.npy")
    skywork = np.load(ca_cache / "skywork_rewards.npy")
    rerank = np.load(ca_cache / "qwen3_rerank.npy")
    style = np.load(ca_proc / "style_features.npy")

    vq = pd.read_csv(val_qwen_csv)
    vg = pd.read_csv(val_gemma_csv)
    cq = pd.read_csv(cal_test_qwen_csv)
    cg = pd.read_csv(cal_test_gemma_csv)
    if not (vq["interaction_id"].values == vg["interaction_id"].values).all():
        raise ValueError("Mismatched interaction ordering between val Qwen3 and Gemma4 predictions.")
    if not (cq["interaction_id"].values == cg["interaction_id"].values).all():
        raise ValueError("Mismatched interaction ordering between cal_test Qwen3 and Gemma4 predictions.")

    target_users = set(vq["user_id"].unique()) | set(cq["user_id"].unique())
    sub_cands = cands_t0[cands_t0["user_id"].isin(target_users)].copy()
    sub_cands.sort_values(["interaction_id", "cand_idx"], inplace=True)

    inter_meta = sub_cands.iloc[::4][["interaction_id", "user_id", "conv_order"]].reset_index(drop=True)
    y_idx = np.argmax(sub_cands["is_chosen"].to_numpy().reshape(-1, 4), axis=1)
    test_users = set(cq.loc[cq["is_test"] == 1, "user_id"].unique())
    nontest_mask = ~inter_meta["user_id"].isin(test_users).to_numpy()

    X_norm, _feat_std = build_interpretable_feature_tensor(
        sub_cands,
        armorm_attrs,
        armorm_score,
        skywork,
        rerank,
        style,
        nontest_mask,
        k_cands=4,
    )

    # Fit population prior strictly on D_val users (zero test leakage)
    val_mask_inter = inter_meta["user_id"].isin(set(vq["user_id"].unique())).to_numpy()
    p_base_val = _extract_prob_matrix(vq, "p_gbdt")
    p_base_ct = _extract_prob_matrix(cq, "p_gbdt")

    pers_37 = DeltaWPersonalizer(
        l2_lambda=cfg.personalizer.l2_lambda,
        beta=cfg.personalizer.beta,
        pop_prior_lambda=cfg.personalizer.pop_prior_lambda,
    )
    pers_37.fit_population_prior(X_norm[val_mask_inter], y_idx[val_mask_inter])
    if tune_on_val:
        pers_37.tune_on_validation(vq, p_base_val, X_norm, y_idx, inter_meta, cfg.personalizer)

    p_log_val, _, _ = pers_37.fit_and_predict_eval(vq, p_base_val, X_norm, y_idx, inter_meta)
    p_log_ct, _, fit_summary = pers_37.fit_and_predict_eval(cq, p_base_ct, X_norm, y_idx, inter_meta)

    # ArmoRM-19 interpretability fit for taste-axis dispersion analysis
    pers_19 = DeltaWPersonalizer(
        l2_lambda=cfg.personalizer.armorm_only_lambda,
        beta=1.0,
        pop_prior_lambda=cfg.personalizer.pop_prior_lambda,
        feature_slice=slice(0, len(ARMORM_ATTRIBUTES)),
    )
    pers_19.fit_population_prior(X_norm[val_mask_inter], y_idx[val_mask_inter])
    p_log19_ct, _, fit_19 = pers_19.fit_and_predict_eval(cq, p_base_ct, X_norm, y_idx, inter_meta)

    p_q_own_v = _extract_prob_matrix(vq, "lora_own_p_deb")
    p_g_own_v = _extract_prob_matrix(vg, "lora_own_p_deb")
    p_q_own_ct = _extract_prob_matrix(cq, "lora_own_p_deb")
    p_g_own_ct = _extract_prob_matrix(cg, "lora_own_p_deb")
    p_q_zero_ct = _extract_prob_matrix(cq, "lora_zero_p_deb")
    p_g_zero_ct = _extract_prob_matrix(cg, "lora_zero_p_deb")
    p_q_frz_ct = _extract_prob_matrix(cq, "frozen_own_p_deb")
    p_g_frz_ct = _extract_prob_matrix(cg, "frozen_own_p_deb")

    hybrid = HybridPersonalizer.from_config(cfg.personalizer)
    if tune_on_val:
        hybrid.fit_weights_on_val(vq, p_log_val, p_q_own_v, p_g_own_v)

    p_hyb_own_ct = hybrid.combine(p_log_ct, p_q_own_ct, p_g_own_ct)
    p_hyb_zero_ct = hybrid.combine(p_base_ct, p_q_zero_ct, p_g_zero_ct)

    cal_mask = (cq["is_test"] == 0).to_numpy()
    test_mask = (cq["is_test"] == 1).to_numpy()
    cal_df = cq[cal_mask].reset_index(drop=True)
    test_df = cq[test_mask].reset_index(drop=True)
    ui_mask = (test_df["is_user_initiated"] == 1).to_numpy()
    test_ui_df = filter_user_initiated(test_df)

    # Experiment 1: model comparison ladder on D_test
    cal_a2 = calibrate_split_crc(cal_df, p_hyb_own_ct[cal_mask], cfg.gate.alpha_default)
    p_hyb_a2_test, _ = apply_selective_gate(
        test_df, p_hyb_own_ct[test_mask], p_base_ct[test_mask], cal_a2.threshold
    )

    ladder_inputs = {
        "Pooled-GBDT (LightGBM)": p_base_ct[test_mask],
        "Frozen Qwen3-8B (ICL)": p_q_frz_ct[test_mask],
        "Frozen Gemma-4-E4B (ICL)": p_g_frz_ct[test_mask],
        "Qwen3-8B LoRA (n=0)": p_q_zero_ct[test_mask],
        "Qwen3-8B LoRA (n=20)": p_q_own_ct[test_mask],
        "Gemma-4-E4B LoRA (n=0)": p_g_zero_ct[test_mask],
        "Gemma-4-E4B LoRA (n=20)": p_g_own_ct[test_mask],
        "L2-LogReg (ArmoRM-19)": p_log19_ct[test_mask],
        "L2-LogReg (37d)": p_log_ct[test_mask],
        "Hybrid (Zero-LoRA control)": p_hyb_zero_ct[test_mask],
        "Hybrid (ungated)": p_hyb_own_ct[test_mask],
        "Hybrid + Split-CRC (alpha=2%)": p_hyb_a2_test,
    }
    exp1_all = {
        name: user_clustered_bootstrap_metrics(
            test_df, probs, n_boot=cfg.gate.bootstrap_reps, seed=cfg.primary_seed
        )
        for name, probs in ladder_inputs.items()
    }
    exp1_ui = {
        name: user_clustered_bootstrap_metrics(
            test_ui_df, probs[ui_mask], n_boot=cfg.gate.bootstrap_reps, seed=cfg.primary_seed
        )
        for name, probs in ladder_inputs.items()
    }

    # Experiment 2: full alpha tradeoff curves
    curve_models = {
        "Hybrid": p_hyb_own_ct,
        "Gemma-4-E4B LoRA": p_g_own_ct,
        "Qwen3-8B LoRA": p_q_own_ct,
        "Frozen Qwen3-8B (ICL)": p_q_frz_ct,
        "L2-LogReg (37d)": p_log_ct,
    }
    exp2_curves = {}
    for name, pm in curve_models.items():
        exp2_curves[name] = {
            "ALL": sweep_alpha_tradeoff(
                cal_df,
                test_df,
                pm[cal_mask],
                pm[test_mask],
                p_base_ct[test_mask],
                alphas=[0.01, 0.02, 0.05, 0.10, 0.15, 1.0],
                cfg=cfg.gate,
                seed=cfg.primary_seed,
            ),
            "USER_INITIATED": sweep_alpha_tradeoff(
                cal_df,
                test_ui_df,
                pm[cal_mask],
                pm[test_mask][ui_mask],
                p_base_ct[test_mask][ui_mask],
                alphas=[0.01, 0.02, 0.05, 0.10, 0.15, 1.0],
                cfg=cfg.gate,
                seed=cfg.primary_seed,
            ),
        }

    # Experiment 4: LoRA domain-adaptation vs user-history diagnostic
    lora_diag = {
        "Qwen3-8B": summarize_lora_diagnostic(
            "Qwen3-8B", test_df, p_q_frz_ct[test_mask], p_q_zero_ct[test_mask], p_q_own_ct[test_mask]
        ).__dict__,
        "Gemma-4-E4B": summarize_lora_diagnostic(
            "Gemma-4-E4B", test_df, p_g_frz_ct[test_mask], p_g_zero_ct[test_mask], p_g_own_ct[test_mask]
        ).__dict__,
        "paired_hybrid_own_vs_zero": user_clustered_paired_diff(
            test_df, p_hyb_own_ct[test_mask], p_hyb_zero_ct[test_mask], seed=cfg.primary_seed
        ),
    }

    # Taste-axis dispersion over test users
    test_w19 = {str(u): fit_19.user_weights[str(u)] for u in test_df["user_id"].unique()}
    axes_df = analyze_preference_axes(test_w19)

    return {
        "config": cfg.to_dict(),
        "hybrid_weights": {
            "w_log": hybrid.w_log,
            "w_qwen3": hybrid.w_qwen3,
            "w_gemma4": hybrid.w_gemma4,
        },
        "mean_profile_fit_ms": round(fit_summary.mean_fit_ms, 3),
        "exp1_all": exp1_all,
        "exp1_user_initiated": exp1_ui,
        "exp2_alpha_curves": exp2_curves,
        "exp4_lora_diagnostic": lora_diag,
        "armorm_axis_dispersion": axes_df.to_dict(orient="records"),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def evaluate_depth_scaling_cohort(
    X_norm: np.ndarray,
    y_idx: np.ndarray,
    inter_meta: pd.DataFrame,
    base_probs_by_name: dict[str, np.ndarray],
    depths: Sequence[int] = (0, 5, 10, 20, 40),
    l2_lambda: float = 50.0,
) -> pd.DataFrame:
    """Experiment 3: Evaluate L2 logistic regression across n in {0, 5, 10, 20, 40} on fixed cohort."""
    cohort_rows, _eligible = build_fixed_depth_cohort(inter_meta, min_history=max(depths))
    if cohort_rows.empty:
        return pd.DataFrame(columns=["backbone", "n_history", "acc", "rel_gain_pct"])

    eval_indices = cohort_rows.index.to_numpy()
    eval_df = cohort_rows.copy()
    for k in range(X_norm.shape[1]):
        eval_df[f"cand_u_{k}"] = (y_idx[eval_indices] == k).astype(np.float64)

    records: list[dict[str, Any]] = []
    for name, p_base_all in base_probs_by_name.items():
        p_base_eval = p_base_all[eval_indices]
        base_acc = float(
            pd.Series(
                (np.argmax(p_base_eval, axis=1) == y_idx[eval_indices]).astype(np.float64)
            )
            .groupby(eval_df["user_id"].values, sort=False)
            .mean()
            .mean()
        )
        for depth in depths:
            if depth == 0:
                acc = base_acc
            else:
                pers = DeltaWPersonalizer(l2_lambda=l2_lambda, beta=1.0)
                p_pers, _, _ = pers.fit_and_predict_eval(
                    eval_df, p_base_eval, X_norm, y_idx, inter_meta, max_hist=depth
                )
                acc = float(
                    pd.Series(
                        (np.argmax(p_pers, axis=1) == y_idx[eval_indices]).astype(np.float64)
                    )
                    .groupby(eval_df["user_id"].values, sort=False)
                    .mean()
                    .mean()
                )
            records.append(
                {
                    "backbone": name,
                    "n_history": int(depth),
                    "acc": acc,
                    "rel_gain_pct": float(100.0 * (acc - base_acc) / max(base_acc, 1e-12)),
                }
            )
    return pd.DataFrame(records)


def evaluate_length_orthogonality_retention(
    X_raw_3d: np.ndarray,
    y_idx: np.ndarray,
    inter_meta: pd.DataFrame,
    nontest_mask: np.ndarray,
    eval_df: pd.DataFrame,
    p_base_eval: np.ndarray,
    l2_lambda: float = 50.0,
) -> dict[str, float]:
    """Compare personalization gain before vs after OLS length orthogonalization."""
    orth = LengthOrthogonalizer().fit(X_raw_3d[nontest_mask])
    max_corr = orth.max_abs_length_correlation(X_raw_3d[nontest_mask])
    X_orth = orth.transform(X_raw_3d)
    X_orth = X_orth - X_orth.mean(axis=1, keepdims=True)

    X_std = X_raw_3d - X_raw_3d.mean(axis=1, keepdims=True)
    raw_scale = np.where(
        X_std[nontest_mask].reshape(-1, X_std.shape[-1]).std(axis=0) < 1e-6,
        1.0,
        X_std[nontest_mask].reshape(-1, X_std.shape[-1]).std(axis=0),
    )
    X_std = X_std / raw_scale[None, None, :]

    pers_raw = DeltaWPersonalizer(l2_lambda=l2_lambda, beta=1.0)
    pers_orth = DeltaWPersonalizer(l2_lambda=l2_lambda, beta=1.0)
    p_raw, _, _ = pers_raw.fit_and_predict_eval(eval_df, p_base_eval, X_std, y_idx, inter_meta)
    p_orth, _, _ = pers_orth.fit_and_predict_eval(eval_df, p_base_eval, X_orth, y_idx, inter_meta)

    m_raw = user_clustered_bootstrap_metrics(eval_df, p_raw, n_boot=500)
    m_orth = user_clustered_bootstrap_metrics(eval_df, p_orth, n_boot=500)
    retention = (
        100.0 * m_orth["gain"] / m_raw["gain"]
        if abs(m_raw["gain"]) > 1e-9
        else float("nan")
    )
    return {
        "max_abs_length_corr": float(max_corr),
        "raw_gain": m_raw["gain"],
        "orth_gain": m_orth["gain"],
        "retention_pct": float(retention),
    }


def evaluate_prism_short_history(
    X_prism_3d: np.ndarray,
    y_prism_idx: np.ndarray,
    inter_meta: pd.DataFrame,
    fit_users: set[str],
    cal_users: set[str],
    test_users: set[str],
    max_hist: int = 4,
    alpha: float = 0.005,
    l2_lambda: float = 100.0,
) -> dict[str, float]:
    """Evaluate Branch A + Branch B + Split-CRC on PRISM short-history (`n=4`) split."""
    fit_mask = inter_meta["user_id"].isin(fit_users).to_numpy()
    base = PooledLinear(l2_lambda=50.0).fit(X_prism_3d[fit_mask], y_prism_idx[fit_mask])
    p_base_all = base.predict_probs(X_prism_3d)

    def _build_eval(users: set[str]) -> tuple[pd.DataFrame, np.ndarray]:
        sub = inter_meta[
            inter_meta["user_id"].isin(users) & (inter_meta["conv_order"] >= max_hist)
        ].copy()
        idxs = sub.index.to_numpy()
        p_b = p_base_all[idxs]
        sub["k_pool_gbdt"] = np.argmax(p_b, axis=1)
        for k in range(X_prism_3d.shape[1]):
            sub[f"cand_u_{k}"] = (y_prism_idx[idxs] == k).astype(np.float64)
        sub["u_pool_gbdt"] = (sub["k_pool_gbdt"].to_numpy() == y_prism_idx[idxs]).astype(np.float64)
        return sub.reset_index(drop=True), p_b

    cal_df, p_base_cal = _build_eval(cal_users)
    test_df, p_base_test = _build_eval(test_users)

    pers = DeltaWPersonalizer(l2_lambda=l2_lambda, beta=1.0)
    pers.fit_population_prior(X_prism_3d[fit_mask], y_prism_idx[fit_mask])
    p_cal, _, _ = pers.fit_and_predict_eval(cal_df, p_base_cal, X_prism_3d, y_prism_idx, inter_meta, max_hist=max_hist)
    p_test, _, _ = pers.fit_and_predict_eval(test_df, p_base_test, X_prism_3d, y_prism_idx, inter_meta, max_hist=max_hist)

    cal_res = calibrate_split_crc(cal_df, p_cal, alpha=alpha)
    p_gated, _ = apply_selective_gate(test_df, p_test, p_base_test, cal_res.threshold)
    m_base = user_clustered_bootstrap_metrics(test_df, p_base_test, n_boot=500)
    m_gated = user_clustered_bootstrap_metrics(test_df, p_gated, n_boot=500)
    return {
        "n_test_users": m_gated["n_users"],
        "base_acc": m_base["acc"],
        "pers_gated_acc": m_gated["acc"],
        "harm": m_gated["harm"],
        "alpha": float(alpha),
    }


def evaluate_binary_catalog_transfer(
    user_ids: np.ndarray,
    p_base_pos: np.ndarray,
    p_pers_pos: np.ndarray,
    labels: np.ndarray,
    cal_mask: np.ndarray,
    test_mask: np.ndarray,
    alpha: float = 0.02,
) -> dict[str, float]:
    """Evaluate Split-CRC transfer on binary preference catalogs (MovieLens 32M, Jester)."""

    def _to_frame(mask: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        pb = np.column_stack([1.0 - p_base_pos[mask], p_base_pos[mask]])
        pp = np.column_stack([1.0 - p_pers_pos[mask], p_pers_pos[mask]])
        y = labels[mask].astype(np.int64)
        k_base = np.argmax(pb, axis=1)
        df = pd.DataFrame(
            {
                "user_id": user_ids[mask],
                "k_pool_gbdt": k_base,
                "u_pool_gbdt": (k_base == y).astype(np.float64),
                "cand_u_0": (y == 0).astype(np.float64),
                "cand_u_1": (y == 1).astype(np.float64),
            }
        )
        return df, pb, pp

    cal_df, _pb_cal, pp_cal = _to_frame(cal_mask)
    test_df, pb_test, pp_test = _to_frame(test_mask)

    cal_res = calibrate_split_crc(cal_df, pp_cal, alpha=alpha)
    p_gated, _ = apply_selective_gate(test_df, pp_test, pb_test, cal_res.threshold)

    m_base = user_clustered_bootstrap_metrics(test_df, pb_test, n_boot=500)
    m_ungated = user_clustered_bootstrap_metrics(test_df, pp_test, n_boot=500)
    m_gated = user_clustered_bootstrap_metrics(test_df, p_gated, n_boot=500)
    return {
        "base_acc": m_base["acc"],
        "ungated_acc": m_ungated["acc"],
        "ungated_harm": m_ungated["harm"],
        "gated_acc": m_gated["acc"],
        "gated_harm": m_gated["harm"],
        "alpha": float(alpha),
    }


def save_results_json(payload: dict[str, Any], out_path: Path) -> Path:
    """Persist structured evaluation metrics to JSON with UTF-8 encoding."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
