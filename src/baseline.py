"""Branch A pooled baselines and frozen LLM in-context prompting (ICL) evaluator.

Implements:
  - `PooledGBDT`: LightGBM (or scikit-learn HistGradientBoosting fallback)
    trained without user history using within-group augmented features
    `[X, X - group_mean(X)]` and temperature-calibrated 4-way probabilities.
  - `PooledLinear`: L2-regularized pooled conditional logit ranker.
  - `ZeroShotRewardRanker`: direct evaluation of ArmoRM-8B, Skywork-8B, and
    Qwen3-Reranker-0.6B without history.
  - `FrozenICLRanker`: frozen LLM prompting baseline (`Qwen3-8B` / `Gemma-4-E4B-it`)
    with deterministic candidate permutation and prior calibration debiasing.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover - clean fallback to HistGradientBoosting
    lgb = None


ICL_LABELS: tuple[str, ...] = ("A", "B", "C", "D")


def _encode_groups(group_ids: Sequence[Any] | np.ndarray) -> tuple[np.ndarray, int]:
    arr = np.asarray(group_ids)
    mapping: dict[Any, int] = {}
    codes = np.empty(len(arr), dtype=np.int64)
    for i, val in enumerate(arr.tolist()):
        code = mapping.get(val)
        if code is None:
            code = len(mapping)
            mapping[val] = code
        codes[i] = code
    return codes, len(mapping)


def _augment_within_group(X: np.ndarray, group_ids: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Build `[X, X - group_mean(X)]` so tree splits see relative candidate margins."""
    X_arr = np.asarray(X, dtype=np.float64)
    codes, n_groups = _encode_groups(group_ids)
    counts = np.bincount(codes, minlength=n_groups).astype(np.float64)
    sums = np.zeros((n_groups, X_arr.shape[1]), dtype=np.float64)
    np.add.at(sums, codes, X_arr)
    means = sums / np.maximum(counts[:, None], 1.0)
    X_rel = X_arr - means[codes]
    return np.hstack([X_arr, X_rel]).astype(np.float32, copy=False)


def calibrate_temperature(scores_2d: np.ndarray, chosen_idx: np.ndarray) -> float:
    """Fit positive scalar temperature T minimizing K-way cross-entropy on `D_val`."""
    scores = np.asarray(scores_2d, dtype=np.float64)
    y = np.asarray(chosen_idx, dtype=np.int64)
    if len(scores) < 5:
        return 1.0

    def _nll(log_t: float) -> float:
        temp = math.exp(log_t)
        logits = scores / temp
        log_p = logits - logsumexp(logits, axis=1, keepdims=True)
        return float(-np.mean(log_p[np.arange(len(y)), y]))

    res = minimize_scalar(_nll, bounds=(-3.0, 3.0), method="bounded")
    return float(math.exp(res.x)) if res.success else 1.0


class PooledGBDT:
    """Branch A pooled gradient-boosted ranker (LightGBM) without user history."""

    def __init__(
        self,
        mode: str = "choice",
        n_estimators: int = 200,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        reg_lambda: float = 1.0,
        seed: int = 42,
        prefer_lightgbm: bool = True,
    ) -> None:
        if mode not in ("choice", "rating"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'choice' or 'rating'.")
        self.mode = mode
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.reg_lambda = float(reg_lambda)
        self.seed = int(seed)
        self.prefer_lightgbm = bool(prefer_lightgbm)

        self.model_: Any = None
        self.temperature_: float = 1.0
        self.n_features_in_: int = 0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        group_ids: Sequence[Any] | np.ndarray,
    ) -> "PooledGBDT":
        Z = _augment_within_group(X, group_ids)
        y_arr = np.asarray(y, dtype=np.float64)
        self.n_features_in_ = int(X.shape[1])

        use_lgb = self.prefer_lightgbm and lgb is not None
        if self.mode == "choice":
            y_bin = (y_arr >= 0.5).astype(np.int64)
            if use_lgb:
                clf = lgb.LGBMClassifier(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    reg_lambda=self.reg_lambda,
                    random_state=self.seed,
                    verbose=-1,
                )
            else:
                clf = HistGradientBoostingClassifier(
                    max_iter=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    l2_regularization=self.reg_lambda,
                    early_stopping=False,
                    random_state=self.seed,
                )
            clf.fit(Z, y_bin)
            self.model_ = clf
        else:
            if use_lgb:
                reg = lgb.LGBMRegressor(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    reg_lambda=self.reg_lambda,
                    random_state=self.seed,
                    verbose=-1,
                )
            else:
                reg = HistGradientBoostingRegressor(
                    max_iter=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    l2_regularization=self.reg_lambda,
                    early_stopping=False,
                    random_state=self.seed,
                )
            reg.fit(Z, y_arr)
            self.model_ = reg
        return self

    def predict_scores(
        self,
        X: np.ndarray,
        group_ids: Sequence[Any] | np.ndarray,
    ) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("PooledGBDT must be fitted before predict_scores().")
        Z = _augment_within_group(X, group_ids)
        if self.mode == "rating":
            return np.asarray(self.model_.predict(Z), dtype=np.float64).ravel()
        if hasattr(self.model_, "predict_proba") and lgb is not None and isinstance(
            self.model_, lgb.LGBMClassifier
        ):
            raw = self.model_.predict(Z, raw_score=True)
            return np.asarray(raw, dtype=np.float64).ravel()
        return np.asarray(self.model_.decision_function(Z), dtype=np.float64).ravel()

    def fit_temperature(
        self,
        X_val: np.ndarray,
        y_val_idx: np.ndarray,
        group_ids_val: Sequence[Any] | np.ndarray,
        k_cands: int = 4,
    ) -> float:
        scores = self.predict_scores(X_val, group_ids_val).reshape(-1, k_cands)
        self.temperature_ = calibrate_temperature(scores, y_val_idx)
        return self.temperature_

    def predict_probs(
        self,
        X: np.ndarray,
        group_ids: Sequence[Any] | np.ndarray,
        k_cands: int = 4,
    ) -> np.ndarray:
        """Return temperature-calibrated (N_inter, K) choice probability matrix."""
        scores = self.predict_scores(X, group_ids).reshape(-1, k_cands)
        return softmax(scores / self.temperature_, axis=1)


class PooledLinear:
    """L2-regularized pooled multinomial logistic regression baseline (no history)."""

    def __init__(self, l2_lambda: float = 50.0) -> None:
        self.l2_lambda = float(l2_lambda)
        self.coef_: np.ndarray | None = None

    def fit(self, X_3d: np.ndarray, y_idx: np.ndarray) -> "PooledLinear":
        n_inter, _k, n_dims = X_3d.shape
        rows = np.arange(n_inter)

        def _obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            logits = np.einsum("tkd,d->tk", X_3d, w)
            log_p = logits - logsumexp(logits, axis=1, keepdims=True)
            probs = np.exp(log_p)
            nll = float(-np.sum(log_p[rows, y_idx]) + 0.5 * self.l2_lambda * np.dot(w, w))
            grad = np.sum(np.einsum("tk,tkd->td", probs, X_3d) - X_3d[rows, y_idx], axis=0)
            grad += self.l2_lambda * w
            return nll, grad

        res = minimize(_obj_grad, np.zeros(n_dims, dtype=np.float64), jac=True, method="L-BFGS-B")
        self.coef_ = res.x.astype(np.float64)
        return self

    def predict_logits(self, X_3d: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("PooledLinear must be fitted before predict_logits().")
        return np.einsum("tkd,d->tk", X_3d, self.coef_)

    def predict_probs(self, X_3d: np.ndarray) -> np.ndarray:
        return softmax(self.predict_logits(X_3d), axis=1)


class ZeroShotRewardRanker:
    """Evaluate frozen scalar reward/reranker scores (ArmoRM, Skywork, Qwen3-Reranker)."""

    def __init__(self, name: str, temperature: float = 1.0) -> None:
        self.name = name
        self.temperature = float(temperature)

    def predict_probs(self, scalar_scores: np.ndarray, k_cands: int = 4) -> np.ndarray:
        mat = np.asarray(scalar_scores, dtype=np.float64).reshape(-1, k_cands)
        return softmax(mat / self.temperature, axis=1)


def deterministic_candidate_perm(interaction_id: str, k_cands: int = 4, seed: int = 42) -> np.ndarray:
    """Hash-based deterministic candidate permutation to neutralize A/B/C/D position bias."""
    digest = hashlib.sha256(f"{seed}:{interaction_id}".encode("utf-8")).digest()
    local_seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(local_seed)
    return rng.permutation(k_cands)


def build_icl_prompt(
    history_items: Sequence[dict[str, Any]],
    target_prompt: str,
    target_responses: Sequence[str],
    max_chars_per_turn: int = 480,
) -> str:
    """Format a user's causal past choices + K=4 candidate responses as an ICL prompt."""
    lines = [
        "You predict which assistant response a specific user will prefer.",
        "Study the user's past preference history below, then pick the single",
        "best letter (A, B, C, or D) for the new prompt. Reply with one letter only.",
    ]
    if history_items:
        lines.append("\n### User Preference History")
        for idx, item in enumerate(history_items, start=1):
            p_txt = str(item["prompt"])[:max_chars_per_turn]
            chosen = str(item["chosen_response"])[:max_chars_per_turn]
            rejected = str(item["rejected_response"])[:max_chars_per_turn]
            lines.append(
                f"[{idx}] Prompt: {p_txt}\n"
                f"    Preferred: {chosen}\n"
                f"    Not preferred: {rejected}"
            )
    lines.append("\n### New Prompt")
    lines.append(str(target_prompt)[: max_chars_per_turn * 2])
    lines.append("\n### Candidate Responses")
    for label, resp in zip(ICL_LABELS, target_responses):
        lines.append(f"({label}) {str(resp)[: max_chars_per_turn * 2]}")
    lines.append("\nAnswer (A, B, C, or D):")
    return "\n".join(lines)


def apply_prior_debiasing(
    raw_logits: np.ndarray,
    cal_logits: np.ndarray | None = None,
) -> np.ndarray:
    """Subtract mean label-position log-prior estimated strictly on calibration rows."""
    logits = np.asarray(raw_logits, dtype=np.float64)
    if cal_logits is not None and len(cal_logits) > 0:
        cal_log_p = cal_logits - logsumexp(cal_logits, axis=1, keepdims=True)
        bias = np.mean(cal_log_p, axis=0, keepdims=True)
        logits = logits - bias
    return softmax(logits, axis=1)


class FrozenICLRanker:
    """Zero-training frozen LLM in-context personalization evaluator."""

    def __init__(
        self,
        model_id: str,
        max_seq_len: int = 8192,
        enable_thinking: bool = False,
    ) -> None:
        self.model_id = model_id
        self.max_seq_len = int(max_seq_len)
        self.enable_thinking = bool(enable_thinking)

    def score_examples(
        self,
        examples: Sequence[dict[str, Any]],
        seed: int = 42,
    ) -> np.ndarray:
        """Compute unpermuted 4-way candidate logits via single-step next-token logprobs."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        tok = AutoTokenizer.from_pretrained(self.model_id, use_fast=True)
        mdl = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=dtype).to(device)
        mdl.eval()

        letter_ids = [tok.encode(lbl, add_special_tokens=False)[-1] for lbl in ICL_LABELS]
        letter_tensor = torch.tensor(letter_ids, dtype=torch.long, device=device)
        out_logits = np.zeros((len(examples), len(ICL_LABELS)), dtype=np.float64)

        for i, ex in enumerate(examples):
            perm = deterministic_candidate_perm(str(ex["interaction_id"]), len(ICL_LABELS), seed)
            cands_perm = [ex["responses"][int(p)] for p in perm]
            prompt_text = build_icl_prompt(ex.get("history", []), ex["prompt"], cands_perm)
            messages = [{"role": "user", "content": prompt_text}]
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if "qwen3" in self.model_id.lower():
                kwargs["enable_thinking"] = self.enable_thinking
            formatted = tok.apply_chat_template(messages, **kwargs)
            enc = tok(
                formatted,
                truncation=True,
                max_length=self.max_seq_len,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                last = mdl(**enc).logits[0, -1, :].float()
                perm_logits = last.index_select(0, letter_tensor).cpu().numpy()
            inv_perm = np.argsort(perm)
            out_logits[i] = perm_logits[inv_perm]
        return out_logits
