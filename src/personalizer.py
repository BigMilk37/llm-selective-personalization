"""Branch B residual personalizer (L2 multinomial logistic regression) and Hybrid combiner.

Implements:
  1. `fit_user_delta_w`: convex L2-regularized multinomial logistic regression
     minimizing `-sum_j log P(y_j | q_j, A_j; w) + (lambda / 2) ||w||^2` with
     exact analytical gradient via SciPy L-BFGS (~0.5 ms CPU per user).
  2. `DeltaWPersonalizer`: per-user causal history trainer & residual scorer
     `p_log(k) = softmax_k(log p_base(k) + beta * delta_w_u^T phi(q, a_k))`.
  3. `HybridPersonalizer`: convex probability ensemble combining the explicit
     taste-profile channel with fine-tuned LoRA text channels:
     `p_pers = 0.5 * p_log + 0.2 * p_Qwen3 + 0.3 * p_Gemma4` (weights selected
     strictly on `D_val`).
  4. `analyze_preference_axes`: dispersion and consensus-vs-taste decomposition
     over the 19 interpretable ArmoRM criteria.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .config import ARMORM_ATTRIBUTES, PersonalizerConfig


def fit_user_delta_w(
    X_hist: np.ndarray,
    y_hist: np.ndarray,
    s0_hist: np.ndarray,
    l2_lambda: float = 1000.0,
    return_covariance: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Fit per-user residual taste vector `delta_w_u` via L-BFGS-B.

    Objective (strictly convex for `l2_lambda > 0`):
        L(w) = -sum_{j=1}^n log softmax_{y_j}(s0_j + X_j w) + 0.5 * lambda * ||w||^2

    Parameters
    ----------
    X_hist : ndarray of shape (n, K, D)
        Prompt-centered, standardized candidate features for the user's past `n` choices.
    y_hist : ndarray of shape (n,)
        Integer indices of chosen candidates in `{0, ..., K-1}`.
    s0_hist : ndarray of shape (n, K)
        Fixed baseline logits (population prior without user history).
    l2_lambda : float
        Isotropic Gaussian prior precision (L2 shrinkage strength).
    return_covariance : bool
        If True, also return the Laplace posterior covariance `(H + lambda I)^{-1}`.
    """
    n_hist, _k, n_dims = X_hist.shape
    if n_hist == 0:
        w_zero = np.zeros(n_dims, dtype=np.float64)
        if return_covariance:
            return w_zero, np.eye(n_dims, dtype=np.float64) / max(l2_lambda, 1e-6)
        return w_zero

    rows = np.arange(n_hist)
    chosen_x = X_hist[rows, y_hist]

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = s0_hist + np.einsum("tkd,d->tk", X_hist, w)
        lse = logsumexp(logits, axis=1, keepdims=True)
        log_p = logits - lse
        probs = np.exp(log_p)
        nll = float(-np.sum(log_p[rows, y_hist]) + 0.5 * l2_lambda * np.dot(w, w))
        exp_x = np.einsum("tk,tkd->td", probs, X_hist)
        grad = np.sum(exp_x - chosen_x, axis=0) + l2_lambda * w
        return nll, grad

    res = minimize(
        _loss_and_grad,
        np.zeros(n_dims, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
    )
    w_hat = res.x.astype(np.float64)
    if not return_covariance:
        return w_hat

    # Exact Fisher/Hessian at MAP estimate for uncertainty diagnostics
    logits = s0_hist + np.einsum("tkd,d->tk", X_hist, w_hat)
    probs = softmax(logits, axis=1)
    mean_x = np.einsum("tk,tkd->td", probs, X_hist)
    centered = X_hist - mean_x[:, None, :]
    hess = np.einsum("tk,tkd,tke->de", probs, centered, centered)
    hess += l2_lambda * np.eye(n_dims, dtype=np.float64)
    cov = np.linalg.inv(0.5 * (hess + hess.T))
    return w_hat, cov


@dataclass
class UserProfileFitSummary:
    """Summary of per-user residual logistic regression fits."""

    user_weights: dict[str, np.ndarray]
    user_hist_counts: dict[str, int]
    mean_fit_ms: float
    l2_lambda: float
    beta: float


class DeltaWPersonalizer:
    """Causal per-user L2-regularized multinomial logistic regression personalizer."""

    def __init__(
        self,
        l2_lambda: float = 1000.0,
        beta: float = 1.0,
        pop_prior_lambda: float = 50.0,
        feature_slice: slice | None = None,
    ) -> None:
        self.l2_lambda = float(l2_lambda)
        self.beta = float(beta)
        self.pop_prior_lambda = float(pop_prior_lambda)
        self.feature_slice = slice(None) if feature_slice is None else feature_slice

        self.w_pop_: np.ndarray | None = None
        self.user_weights_: dict[str, np.ndarray] = {}

    def fit_population_prior(
        self,
        X_val_norm: np.ndarray,
        y_val_idx: np.ndarray,
    ) -> np.ndarray:
        """Fit baseline logit offset `w_pop` strictly on non-test users."""
        X_sub = X_val_norm[:, :, self.feature_slice]
        s0_zero = np.zeros((len(X_sub), X_sub.shape[1]), dtype=np.float64)
        self.w_pop_ = fit_user_delta_w(
            X_sub, y_val_idx, s0_zero, l2_lambda=self.pop_prior_lambda
        )
        return self.w_pop_

    def fit_and_predict_eval(
        self,
        df_eval: pd.DataFrame,
        p_base_eval: np.ndarray,
        X_all_norm: np.ndarray,
        y_all_idx: np.ndarray,
        inter_meta: pd.DataFrame,
        max_hist: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, UserProfileFitSummary]:
        """Fit `delta_w_u` strictly on `conv_order < min_eval_order` and score eval rows."""
        X_sub = X_all_norm[:, :, self.feature_slice]
        if self.w_pop_ is None:
            s0_all = np.zeros((len(X_sub), X_sub.shape[1]), dtype=np.float64)
        else:
            s0_all = np.einsum("tkd,d->tk", X_sub, self.w_pop_)

        inter_to_idx = dict(zip(inter_meta["interaction_id"].values, np.arange(len(inter_meta))))
        user_groups: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for uid, grp in inter_meta.groupby("user_id", sort=False):
            grp_s = grp.sort_values("conv_order")
            user_groups[str(uid)] = (
                grp_s["conv_order"].to_numpy(),
                grp_s.index.to_numpy(),
            )

        eval_min_order = df_eval.groupby("user_id")["conv_order"].min().to_dict()
        user_w: dict[str, np.ndarray] = {}
        user_hist_n: dict[str, int] = {}

        t0 = time.perf_counter()
        for uid_raw, min_ord in eval_min_order.items():
            uid = str(uid_raw)
            orders, idxs = user_groups[uid]
            hist_idxs = idxs[orders < min_ord]
            if max_hist is not None and len(hist_idxs) > max_hist:
                hist_idxs = hist_idxs[-max_hist:]
            user_hist_n[uid] = int(len(hist_idxs))
            user_w[uid] = fit_user_delta_w(
                X_sub[hist_idxs],
                y_all_idx[hist_idxs],
                s0_all[hist_idxs],
                l2_lambda=self.l2_lambda,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mean_ms = elapsed_ms / max(1, len(user_w))
        self.user_weights_ = user_w

        eval_idxs = np.array([inter_to_idx[iid] for iid in df_eval["interaction_id"].values])
        X_ev = X_sub[eval_idxs]
        delta_logits = np.zeros((len(df_eval), X_ev.shape[1]), dtype=np.float64)
        for i, uid_raw in enumerate(df_eval["user_id"].values):
            delta_logits[i] = X_ev[i] @ user_w[str(uid_raw)]

        log_base = np.log(np.clip(np.asarray(p_base_eval, dtype=np.float64), 1e-6, 1.0))
        probs = softmax(log_base + self.beta * delta_logits, axis=1)
        summary = UserProfileFitSummary(
            user_weights=user_w,
            user_hist_counts=user_hist_n,
            mean_fit_ms=mean_ms,
            l2_lambda=self.l2_lambda,
            beta=self.beta,
        )
        return probs, delta_logits, summary

    def tune_on_validation(
        self,
        df_val: pd.DataFrame,
        p_base_val: np.ndarray,
        X_all_norm: np.ndarray,
        y_all_idx: np.ndarray,
        inter_meta: pd.DataFrame,
        cfg: PersonalizerConfig,
        max_hist: int | None = None,
    ) -> dict[str, float]:
        """Grid-search `(l2_lambda, beta)` strictly on `D_val` users."""
        cand_u = np.stack([df_val[f"cand_u_{k}"].values for k in range(p_base_val.shape[1])], axis=1)
        uids = df_val["user_id"].values
        best = {"acc": -1.0, "l2_lambda": self.l2_lambda, "beta": self.beta}

        for lam in cfg.l2_lambda_grid:
            self.l2_lambda = float(lam)
            self.beta = 1.0
            _, delta_logits, _ = self.fit_and_predict_eval(
                df_val, p_base_val, X_all_norm, y_all_idx, inter_meta, max_hist=max_hist
            )
            log_base = np.log(np.clip(p_base_val, 1e-6, 1.0))
            for beta in cfg.beta_grid:
                probs = softmax(log_base + float(beta) * delta_logits, axis=1)
                picks = np.argmax(probs, axis=1)
                u_val = cand_u[np.arange(len(df_val)), picks]
                acc = float(pd.Series(u_val).groupby(uids, sort=False).mean().mean())
                if acc > best["acc"]:
                    best = {"acc": acc, "l2_lambda": float(lam), "beta": float(beta)}

        self.l2_lambda = best["l2_lambda"]
        self.beta = best["beta"]
        return best


class HybridPersonalizer:
    """Hybrid ensemble combining Branch B logistic regression with fine-tuned LoRA channels.

    Default formula (matching Slide 10 & Appendix 5):
        p_pers = 0.5 * p_log + 0.2 * p_Qwen3 + 0.3 * p_Gemma4
    """

    def __init__(
        self,
        w_log: float = 0.5,
        w_qwen3: float = 0.2,
        w_gemma4: float = 0.3,
    ) -> None:
        total = w_log + w_qwen3 + w_gemma4
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Hybrid weights must sum to 1.0, got {total:.4f}.")
        self.w_log = float(w_log)
        self.w_qwen3 = float(w_qwen3)
        self.w_gemma4 = float(w_gemma4)

    @classmethod
    def from_config(cls, cfg: PersonalizerConfig) -> "HybridPersonalizer":
        return cls(
            w_log=cfg.weight_log,
            w_qwen3=cfg.weight_qwen3,
            w_gemma4=cfg.weight_gemma4,
        )

    def combine(
        self,
        p_log: np.ndarray,
        p_qwen3: np.ndarray,
        p_gemma4: np.ndarray,
    ) -> np.ndarray:
        """Compute convex combination `p_pers` over K=4 candidate probabilities."""
        p = (
            self.w_log * np.asarray(p_log, dtype=np.float64)
            + self.w_qwen3 * np.asarray(p_qwen3, dtype=np.float64)
            + self.w_gemma4 * np.asarray(p_gemma4, dtype=np.float64)
        )
        row_sums = np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
        return p / row_sums

    def fit_weights_on_val(
        self,
        df_val: pd.DataFrame,
        p_log_val: np.ndarray,
        p_qwen3_val: np.ndarray,
        p_gemma4_val: np.ndarray,
        grid: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
    ) -> dict[str, float]:
        """Simplex grid search over mixing weights strictly on `D_val`."""
        k_cands = p_log_val.shape[1]
        cand_u = np.stack([df_val[f"cand_u_{k}"].values for k in range(k_cands)], axis=1)
        uids = df_val["user_id"].values
        best = {
            "acc": -1.0,
            "w_log": self.w_log,
            "w_qwen3": self.w_qwen3,
            "w_gemma4": self.w_gemma4,
        }
        for wl in grid:
            for wq in grid:
                wg = round(1.0 - wl - wq, 6)
                if wg < min(grid) - 1e-6 or wg > max(grid) + 1e-6:
                    continue
                p_mix = wl * p_log_val + wq * p_qwen3_val + wg * p_gemma4_val
                u_val = cand_u[np.arange(len(df_val)), np.argmax(p_mix, axis=1)]
                acc = float(pd.Series(u_val).groupby(uids, sort=False).mean().mean())
                if acc > best["acc"]:
                    best = {"acc": acc, "w_log": float(wl), "w_qwen3": float(wq), "w_gemma4": float(wg)}

        self.w_log = best["w_log"]
        self.w_qwen3 = best["w_qwen3"]
        self.w_gemma4 = best["w_gemma4"]
        return best


def analyze_preference_axes(
    user_weights_19: dict[str, np.ndarray],
    X_armorm_3d: np.ndarray | None = None,
    y_idx: np.ndarray | None = None,
    user_ids: np.ndarray | None = None,
    attribute_names: Sequence[str] = ARMORM_ATTRIBUTES,
) -> pd.DataFrame:
    """Measure inter-user weight dispersion `std(delta_w_u)` and consensus sign agreement.

    Distinguishes consensus axes (e.g. instruction following, correctness: >94%
    users positive, low `delta_w_u` dispersion) from taste axes (e.g. safety /
    censorship, verbosity, complexity: high `delta_w_u` dispersion).
    """
    W = np.vstack([np.asarray(w, dtype=np.float64)[: len(attribute_names)] for w in user_weights_19.values()])
    w_mean = W.mean(axis=0)
    w_std = W.std(axis=0)

    frac_pos = np.full(len(attribute_names), np.nan, dtype=np.float64)
    if X_armorm_3d is not None and y_idx is not None and user_ids is not None:
        rows = np.arange(len(y_idx))
        chosen_delta = X_armorm_3d[rows, y_idx] - X_armorm_3d.mean(axis=1)
        df_tmp = pd.DataFrame(chosen_delta, columns=list(attribute_names))
        df_tmp["user_id"] = user_ids
        u_means = df_tmp.groupby("user_id", sort=False).mean()
        frac_pos = (u_means.to_numpy() > 0.0).mean(axis=0)

    out = pd.DataFrame(
        {
            "attribute": list(attribute_names),
            "user_weight_mean": w_mean,
            "user_weight_std": w_std,
            "frac_users_positive": frac_pos,
        }
    )
    return out.sort_values("user_weight_std", ascending=False).reset_index(drop=True)
