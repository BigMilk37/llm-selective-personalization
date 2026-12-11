"""Feature extraction, caching, 37d interpretable assembly, and OLS length control.

Combines deterministic CPU style/readability/structural features (15 dims) with
resumable BF16 GPU caches:
  - RLHFlow/ArmoRM-Llama3-8B-v0.1 -> 19 interpretable axes + MoE scalar
  - Skywork/Skywork-Reward-V2-Llama-3.1-8B -> scalar reward
  - Qwen/Qwen3-Embedding-0.6B -> prompt-response cosine similarity
  - Qwen/Qwen3-Reranker-0.6B -> cross-encoder yes/no log-odds

Includes leakage-free OLS length orthogonalization (`max |corr| < 1e-9`).
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from .config import (
    ARMORM_ATTRIBUTES,
    ARMORM_GATING_PATTERN,
    FeatureConfig,
    INTERPRETABLE_FEATURE_NAMES,
    LENGTH_FEATURE_NAMES,
    ModelRegistry,
    STYLE_FEATURE_NAMES,
)

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
_SENT_SPLIT_RE = re.compile(r"[.!?।]+")
_LIST_LINE_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+")
_HEADING_LINE_RE = re.compile(r"(?m)^\s*(?:#{1,6}\s+|\*\*[^*\n]{2,60}\*\*:?\s*$)")
_VOWEL_GROUP_RE = re.compile(r"[aeiouyAEIOUYàáâäèéêëìíîïòóôöùúûü]+")
_HEDGE_RE = re.compile(
    r"\b(?:however|although|depends|depending|might|may|could|perhaps|possibly|"
    r"arguably|on the other hand|some argue|nuanced|perspective|cependant|"
    r"toutefois|peut-être|tuttavia|dipende|forse|no entanto|porém)\b",
    flags=re.IGNORECASE | re.UNICODE,
)
_FIRST_PERSON_RE = re.compile(
    r"\b(?:i|i'm|i've|i'd|my|mine|je|j'ai|mon|ma|io|mio|eu|meu|minha)\b",
    flags=re.IGNORECASE | re.UNICODE,
)

RERANK_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
    'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
RERANK_INSTRUCT = "Given a user prompt, judge whether the candidate assistant response satisfies the user's request"
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
EMB_INSTRUCTION = "Given a user prompt, represent its intent, topic, and stylistic request"


def _approx_syllables(word: str) -> int:
    groups = _VOWEL_GROUP_RE.findall(word)
    if not groups:
        return max(1, len(word) // 3)
    count = len(groups)
    if len(word) > 3 and word.lower().endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def extract_pair_style_features(prompt: str, response: str) -> np.ndarray:
    """Extract 15 deterministic style, readability, and formatting features."""
    prompt = "" if prompt is None else str(prompt)
    response = "" if response is None else str(response)
    p_chars, r_chars = len(prompt), len(response)
    r_words, p_words = _WORD_RE.findall(response), _WORD_RE.findall(prompt)
    n_words = len(r_words)

    log_char_len = math.log1p(r_chars)
    log_word_len = math.log1p(n_words)
    log_len_ratio = math.log((1.0 + r_chars) / (1.0 + p_chars))
    avg_word_len = min(20.0, sum(len(w) for w in r_words) / n_words) if n_words else 0.0
    syllables = sum(_approx_syllables(w) for w in r_words) if n_words else 0

    n_sents = max(1, sum(1 for s in _SENT_SPLIT_RE.split(response) if s.strip()))
    avg_sent_len = min(100.0, n_words / n_sents)
    fk_grade = (
        float(np.clip(0.39 * (n_words / n_sents) + 11.8 * (syllables / n_words) - 15.59, 0.0, 30.0))
        if n_words
        else 0.0
    )

    has_code_block = 1.0 if "```" in response else 0.0
    list_item_count = math.log1p(len(_LIST_LINE_RE.findall(response)))
    heading_count = math.log1p(len(_HEADING_LINE_RE.findall(response)))
    newline_density = min(20.0, 100.0 * response.count("\n") / max(1, r_chars))
    question_mark_ratio = min(5.0, response.count("?") / n_sents)
    exclamation_ratio = min(5.0, response.count("!") / n_sents)

    denom_100 = max(1.0, n_words / 100.0)
    hedge_rate = min(30.0, len(_HEDGE_RE.findall(response)) / denom_100)
    first_person_rate = min(40.0, len(_FIRST_PERSON_RE.findall(response)) / denom_100)

    if p_words and r_words:
        p_set = {w.lower() for w in p_words if len(w) > 2}
        r_set = {w.lower() for w in r_words if len(w) > 2}
        lexical_overlap = len(p_set & r_set) / max(1, len(p_set))
    else:
        lexical_overlap = 0.0

    vec = np.array(
        [
            log_char_len, log_word_len, log_len_ratio, avg_word_len, avg_sent_len,
            fk_grade, has_code_block, list_item_count, heading_count, newline_density,
            question_mark_ratio, exclamation_ratio, hedge_rate, first_person_rate, lexical_overlap,
        ],
        dtype=np.float32,
    )
    assert len(vec) == len(STYLE_FEATURE_NAMES)
    return vec


def extract_batch_style_features(
    prompts: Iterable[str],
    responses: Iterable[str],
    chunk_size: int = 10_000,
) -> np.ndarray:
    """Compute (N, 15) float32 style feature matrix in bounded-memory chunks."""
    p_list, r_list = list(prompts), list(responses)
    if not p_list:
        return np.zeros((0, len(STYLE_FEATURE_NAMES)), dtype=np.float32)
    out = np.empty((len(p_list), len(STYLE_FEATURE_NAMES)), dtype=np.float32)
    for start in range(0, len(p_list), chunk_size):
        end = min(len(p_list), start + chunk_size)
        for i in range(start, end):
            out[i] = extract_pair_style_features(p_list[i], r_list[i])
    return out


@dataclass(frozen=True)
class MemmapSpec:
    name: str
    path: Path
    dtype: Any
    shape: tuple[int, ...]


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _run_with_oom_backoff(
    fn: Callable[[list[int]], dict[str, np.ndarray]],
    batch: list[int],
) -> dict[str, np.ndarray]:
    """Run one GPU forward batch, recursively halving batch size on CUDA OOM."""
    try:
        return fn(batch)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower() or len(batch) <= 1:
            raise
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mid = len(batch) // 2
        left = _run_with_oom_backoff(fn, batch[:mid])
        right = _run_with_oom_backoff(fn, batch[mid:])
        return {k: np.concatenate([left[k], right[k]], axis=0) for k in left}


def _open_memmaps(
    specs: Sequence[MemmapSpec],
    ckpt_path: Path,
    task_key: str,
    overwrite: bool = False,
) -> tuple[dict[str, np.memmap], set[int], dict[str, Any]]:
    state = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() and not overwrite else {}
    can_resume = (
        not overwrite
        and task_key in state
        and all(
            s.path.exists() and np.lib.format.open_memmap(s.path, mode="r").shape == s.shape
            for s in specs
        )
    )
    if can_resume:
        done = {int(c) for c in state[task_key].get("done_chunks", [])}
        return {s.name: np.lib.format.open_memmap(s.path, mode="r+") for s in specs}, done, state

    mms: dict[str, np.memmap] = {}
    for s in specs:
        s.path.parent.mkdir(parents=True, exist_ok=True)
        if s.path.exists():
            s.path.unlink()
        mm = np.lib.format.open_memmap(s.path, mode="w+", dtype=s.dtype, shape=s.shape)
        if s.shape[0] > 0 and np.issubdtype(np.dtype(s.dtype), np.floating):
            mm[:] = np.nan
        mm.flush()
        mms[s.name] = mm
    state[task_key] = {"done_chunks": []}
    return mms, set(), state


def _run_chunked_extraction(
    target_ids: np.ndarray,
    chunk_size: int,
    batch_size: int,
    done_chunks: set[int],
    score_fn: Callable[[list[int]], dict[str, np.ndarray]],
    mms: dict[str, np.memmap],
    ckpt_path: Path,
    state: dict[str, Any],
    task_key: str,
) -> None:
    for chunk_idx in range(math.ceil(len(target_ids) / chunk_size)):
        if chunk_idx in done_chunks:
            continue
        c_ids = target_ids[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
        for start in range(0, len(c_ids), batch_size):
            batch_ids = c_ids[start : start + batch_size].tolist()
            res = _run_with_oom_backoff(score_fn, batch_ids)
            for name, arr in res.items():
                mms[name][batch_ids] = arr
        for mm in mms.values():
            mm.flush()
        done_chunks.add(chunk_idx)
        state[task_key]["done_chunks"] = sorted(done_chunks)
        _save_json_atomic(ckpt_path, state)


def extract_armorm_features(
    pairs_df: pd.DataFrame,
    cache_dir: Path,
    models: ModelRegistry = ModelRegistry(),
    cfg: FeatureConfig = FeatureConfig(),
    pair_ids_subset: np.ndarray | None = None,
    batch_size: int = 16,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Extract BF16 ArmoRM-Llama3-8B 19 preference axes + MoE scalar to cache."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    n_pairs = len(pairs_df)
    target_ids = np.arange(n_pairs, dtype=np.int64) if pair_ids_subset is None else np.asarray(pair_ids_subset, dtype=np.int64)
    specs = (
        MemmapSpec("score", cache_dir / "armorm_score.npy", np.float32, (n_pairs,)),
        MemmapSpec("attrs", cache_dir / "armorm_attrs.npy", np.float16, (n_pairs, len(ARMORM_ATTRIBUTES))),
    )
    ckpt_path = cache_dir / ".done_chunks.json"
    mms, done_chunks, state = _open_memmaps(specs, ckpt_path, "armorm", overwrite=overwrite)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(models.armorm_id, use_fast=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        models.armorm_id, trust_remote_code=True, torch_dtype=dtype
    ).to(device)
    mdl.eval()

    prompts = pairs_df["prompt_text"].astype(str).tolist()
    responses = pairs_df["response_text"].astype(str).tolist()

    def _score_batch(indices: list[int]) -> dict[str, np.ndarray]:
        texts = [
            tok.apply_chat_template(
                [{"role": "user", "content": prompts[i]}, {"role": "assistant", "content": responses[i]}],
                tokenize=False,
            )
            for i in indices
        ]
        enc = tok(texts, padding=True, truncation=True, max_length=cfg.max_seq_len_rm, return_tensors="pt").to(device)
        with torch.no_grad():
            out = mdl(**enc)
            return {
                "score": out.score.float().cpu().numpy().reshape(-1).astype(np.float32),
                "attrs": out.rewards.float().cpu().numpy().astype(np.float16),
            }

    _run_chunked_extraction(target_ids, cfg.chunk_size, batch_size, done_chunks, _score_batch, mms, ckpt_path, state, "armorm")
    _save_json_atomic(
        cache_dir / "armorm_meta.json",
        {
            "model_id": models.armorm_id,
            "attributes": list(ARMORM_ATTRIBUTES),
            "gating_pattern": list(ARMORM_GATING_PATTERN),
            "n_pairs": n_pairs,
        },
    )
    del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return specs[0].path, specs[1].path


def extract_backbone_caches(
    pairs_df: pd.DataFrame,
    cache_dir: Path,
    models: ModelRegistry = ModelRegistry(),
    cfg: FeatureConfig = FeatureConfig(),
    which: Sequence[str] = ("skywork", "rerank", "emb"),
    batch_size: int = 16,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Extract Skywork-Reward-V2-8B, Qwen3-Reranker-0.6B, and Qwen3-Embedding-0.6B caches."""
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    n_pairs = len(pairs_df)
    all_ids = np.arange(n_pairs, dtype=np.int64)
    prompts = pairs_df["prompt_text"].astype(str).tolist()
    responses = pairs_df["response_text"].astype(str).tolist()
    ckpt_path = cache_dir / ".done_chunks.json"
    outputs: dict[str, Path] = {}

    if "skywork" in which:
        spec = (MemmapSpec("rewards", cache_dir / "skywork_rewards.npy", np.float32, (n_pairs,)),)
        mms, done, state = _open_memmaps(spec, ckpt_path, "skywork", overwrite=overwrite)
        tok = AutoTokenizer.from_pretrained(models.skywork_id, use_fast=True)
        mdl = AutoModelForSequenceClassification.from_pretrained(models.skywork_id, torch_dtype=dtype).to(device).eval()

        def _sky(idxs: list[int]) -> dict[str, np.ndarray]:
            texts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": prompts[i]}, {"role": "assistant", "content": responses[i]}],
                    tokenize=False,
                )
                for i in idxs
            ]
            enc = tok(texts, padding=True, truncation=True, max_length=cfg.max_seq_len_rm, return_tensors="pt").to(device)
            with torch.no_grad():
                return {"rewards": mdl(**enc).logits.float().squeeze(-1).cpu().numpy().astype(np.float32)}

        _run_chunked_extraction(all_ids, cfg.chunk_size, batch_size, done, _sky, mms, ckpt_path, state, "skywork")
        outputs["skywork"] = spec[0].path
        del mdl
        gc.collect()

    if "rerank" in which:
        spec = (MemmapSpec("rerank", cache_dir / "qwen3_rerank.npy", np.float32, (n_pairs,)),)
        mms, done, state = _open_memmaps(spec, ckpt_path, "rerank", overwrite=overwrite)
        tok = AutoTokenizer.from_pretrained(models.qwen_reranker_id, padding_side="left")
        mdl = AutoModelForCausalLM.from_pretrained(models.qwen_reranker_id, torch_dtype=dtype).to(device).eval()
        yes_id, no_id = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")

        def _rr(idxs: list[int]) -> dict[str, np.ndarray]:
            texts = [
                f"{RERANK_PREFIX}<Instruct>: {RERANK_INSTRUCT}\n<Query>: {prompts[i]}\n<Document>: {responses[i]}{RERANK_SUFFIX}"
                for i in idxs
            ]
            enc = tok(texts, padding=True, truncation=True, max_length=cfg.max_seq_len_rm, return_tensors="pt").to(device)
            with torch.no_grad():
                last = mdl(**enc).logits[:, -1, :].float()
                return {"rerank": (last[:, yes_id] - last[:, no_id]).cpu().numpy().astype(np.float32)}

        _run_chunked_extraction(all_ids, cfg.chunk_size, batch_size, done, _rr, mms, ckpt_path, state, "rerank")
        outputs["rerank"] = spec[0].path
        del mdl
        gc.collect()

    if "emb" in which:
        spec = (MemmapSpec("emb", cache_dir / "qwen3_pair_cosine.npy", np.float32, (n_pairs,)),)
        mms, done, state = _open_memmaps(spec, ckpt_path, "emb", overwrite=overwrite)
        tok = AutoTokenizer.from_pretrained(models.qwen_embedding_id, padding_side="left")
        mdl = AutoModel.from_pretrained(models.qwen_embedding_id, torch_dtype=dtype).to(device).eval()

        def _enc(texts: list[str]) -> np.ndarray:
            e = tok(texts, padding=True, truncation=True, max_length=1024, return_tensors="pt").to(device)
            with torch.no_grad():
                h = torch.nn.functional.normalize(mdl(**e).last_hidden_state[:, -1, :].float(), p=2, dim=-1)
            return h.cpu().numpy()

        def _emb(idxs: list[int]) -> dict[str, np.ndarray]:
            p_v = _enc([f"Instruct: {EMB_INSTRUCTION}\nQuery: {prompts[i]}" for i in idxs])
            r_v = _enc([responses[i] for i in idxs])
            return {"emb": np.sum(p_v * r_v, axis=1).astype(np.float32)}

        _run_chunked_extraction(all_ids, cfg.chunk_size, batch_size, done, _emb, mms, ckpt_path, state, "emb")
        outputs["emb"] = spec[0].path
        del mdl
        gc.collect()

    return outputs


def build_interpretable_feature_tensor(
    candidates_df: pd.DataFrame,
    armorm_attrs: np.ndarray,
    armorm_score: np.ndarray,
    skywork_rewards: np.ndarray,
    qwen_rerank: np.ndarray,
    style_features: np.ndarray,
    nontest_interaction_mask: np.ndarray,
    k_cands: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble prompt-centered, non-test-standardized (N_inter, K, 37) feature tensor."""
    pids = candidates_df["pair_id"].to_numpy(dtype=np.int64)
    x_raw = np.column_stack(
        [
            armorm_attrs[pids].astype(np.float64),
            style_features[pids].astype(np.float64),
            armorm_score[pids].astype(np.float64),
            skywork_rewards[pids].astype(np.float64),
            qwen_rerank[pids].astype(np.float64),
        ]
    )
    x_raw = np.nan_to_num(x_raw, nan=0.0, posinf=0.0, neginf=0.0)
    n_inter, n_dims = len(candidates_df) // k_cands, x_raw.shape[1]
    assert n_dims == len(INTERPRETABLE_FEATURE_NAMES)

    x_rel = x_raw.reshape(n_inter, k_cands, n_dims)
    x_rel = x_rel - x_rel.mean(axis=1, keepdims=True)
    feat_std = x_rel[nontest_interaction_mask].reshape(-1, n_dims).std(axis=0)
    feat_std = np.where(feat_std < 1e-6, 1.0, feat_std)
    return x_rel / feat_std[None, None, :], feat_std


class LengthOrthogonalizer:
    """OLS length-residualization removing linear dependence on response length (< 1e-9 corr)."""

    def __init__(self, feature_names: Sequence[str] = INTERPRETABLE_FEATURE_NAMES) -> None:
        self.feature_names = list(feature_names)
        self.length_idx = [i for i, n in enumerate(self.feature_names) if n in LENGTH_FEATURE_NAMES]
        self.keep_idx = [i for i, n in enumerate(self.feature_names) if n not in LENGTH_FEATURE_NAMES]
        self.out_feature_names = [self.feature_names[i] for i in self.keep_idx]
        self.len_mean_: np.ndarray | None = None
        self.len_std_: np.ndarray | None = None
        self.ols_coef_: np.ndarray | None = None
        self.res_mean_: np.ndarray | None = None
        self.res_std_: np.ndarray | None = None

    def fit(self, X_fit: np.ndarray) -> "LengthOrthogonalizer":
        X = np.asarray(X_fit, dtype=np.float64).reshape(-1, len(self.feature_names))
        L, Z = X[:, self.length_idx], X[:, self.keep_idx]
        len_mean, len_std = np.mean(L, axis=0), np.where(np.std(L, axis=0) < 1e-8, 1.0, np.std(L, axis=0))
        design = np.column_stack([np.ones(len(X), dtype=np.float64), (L - len_mean) / len_std])
        coef, _, _, _ = np.linalg.lstsq(design, Z, rcond=None)
        resid = Z - design @ coef
        res_mean = np.mean(resid, axis=0)
        res_std = np.where(np.std(resid, axis=0) < 1e-8, 1.0, np.std(resid, axis=0))
        self.len_mean_, self.len_std_, self.ols_coef_, self.res_mean_, self.res_std_ = (
            len_mean, len_std, coef, res_mean, res_std,
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.ols_coef_ is None or self.len_mean_ is None or self.len_std_ is None:
            raise RuntimeError("LengthOrthogonalizer must be fitted before transform().")
        orig_shape = X.shape[:-1]
        X_2d = np.asarray(X, dtype=np.float64).reshape(-1, len(self.feature_names))
        design = np.column_stack([np.ones(len(X_2d)), (X_2d[:, self.length_idx] - self.len_mean_) / self.len_std_])
        resid = X_2d[:, self.keep_idx] - design @ self.ols_coef_
        return ((resid - self.res_mean_) / self.res_std_).reshape(*orig_shape, len(self.keep_idx))

    def max_abs_length_correlation(self, X_raw: np.ndarray) -> float:
        """Verify maximum residual Pearson correlation against all length features."""
        X_2d = np.asarray(X_raw, dtype=np.float64).reshape(-1, len(self.feature_names))
        L, R = X_2d[:, self.length_idx], self.transform(X_2d)
        L_c = L - L.mean(axis=0, keepdims=True)
        R_c = R - R.mean(axis=0, keepdims=True)
        denom = np.outer(np.linalg.norm(L_c, axis=0), np.linalg.norm(R_c, axis=0))
        corr = np.divide(np.abs(L_c.T @ R_c), denom, out=np.zeros_like(denom), where=denom > 1e-12)
        return float(np.max(corr)) if corr.size else 0.0
