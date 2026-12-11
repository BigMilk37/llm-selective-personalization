"""Dataset preparation and user-disjoint chronological split builders.

Supports all four evaluation domains:
  1. Community Alignment (K=4, train/val/cal/test 5-way disjoint splits,
     USER_INITIATED slice, and fixed n=0..40 depth cohort).
  2. PRISM (continuous human preference ratings, short history n=4).
  3. MovieLens 32M (chronological pre/post-2018 transfer check, n=20, 200).
  4. Jester (dense humor ratings transfer check, n=5, 10, 20).
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .config import ExperimentConfig

CANDIDATE_COLUMNS: tuple[str, ...] = (
    "row_idx", "dataset", "user_id", "conversation_id", "conv_order",
    "interaction_id", "turn_idx", "cand_idx", "n_cands", "prompt_id",
    "response_id", "pair_id", "is_chosen", "human_utility", "raw_score",
    "lang", "conv_type", "model_name",
)
_CA_LETTERS: tuple[str, ...] = ("a", "b", "c", "d")
_CA_PREF_MAP: dict[str, str] = {
    "response_a": "a", "response_b": "b", "response_c": "c", "response_d": "d",
    "a": "a", "b": "b", "c": "c", "d": "d",
}


class StringInterner:
    """Deduplicate prompts, responses, and (prompt, response) pairs into dense IDs."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.responses: list[str] = []
        self.pairs: list[tuple[int, int]] = []
        self._p_map: dict[str, int] = {}
        self._r_map: dict[str, int] = {}
        self._pair_map: dict[tuple[int, int], int] = {}

    def intern_pair(self, prompt_text: str, response_text: str) -> tuple[int, int, int]:
        pid = self._p_map.setdefault(prompt_text, len(self.prompts))
        if pid == len(self.prompts):
            self.prompts.append(prompt_text)
        rid = self._r_map.setdefault(response_text, len(self.responses))
        if rid == len(self.responses):
            self.responses.append(response_text)
        key = (pid, rid)
        pair_id = self._pair_map.setdefault(key, len(self.pairs))
        if pair_id == len(self.pairs):
            self.pairs.append(key)
        return pid, rid, pair_id


@dataclass(frozen=True)
class FiveWaySplit:
    """Strictly user-disjoint 5-way partition for Community Alignment."""

    train_fit_users: frozenset[str]
    val_fit_users: frozenset[str]
    donor_pool_users: frozenset[str]
    cal_users: frozenset[str]
    test_users: frozenset[str]

    def verify_disjointness(self) -> None:
        groups = (
            self.train_fit_users, self.val_fit_users, self.donor_pool_users,
            self.cal_users, self.test_users,
        )
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if groups[i] & groups[j]:
                    raise AssertionError(f"User overlap detected between splits {i} and {j}.")

    @property
    def fit_model_users(self) -> frozenset[str]:
        return self.train_fit_users | self.val_fit_users


def _clean_text(val: Any) -> str:
    return "" if val is None else str(val).replace("\x00", "").strip()


def _parse_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def build_stratified_user_splits(
    user_conv_counts: dict[str, int],
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
    split_fracs: tuple[float, float, float] = (0.50, 0.25, 0.25),
) -> dict[str, dict[str, list[str]]]:
    """Create strictly user-disjoint 50/25/25 splits stratified by history depth."""
    if split_fracs != (0.50, 0.25, 0.25):
        raise ValueError(f"Expected 50/25/25 split_fracs, got {split_fracs}.")
    users_sorted = sorted(user_conv_counts.keys())
    n_users = len(users_sorted)
    if n_users < 4:
        raise ValueError(f"Need at least 4 users, got {n_users}.")

    splits: dict[str, dict[str, list[str]]] = {}
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        tie_breakers = rng.random(n_users)
        order = sorted(range(n_users), key=lambda i: (user_conv_counts[users_sorted[i]], tie_breakers[i]))
        ordered = [users_sorted[i] for i in order]
        buckets: tuple[list[str], list[str], list[str]] = ([], [], [])

        n_full, rem = divmod(n_users, 4)
        regular = n_full - 1 if rem > 0 else n_full
        for b in range(regular):
            for uid, idx in zip(ordered[4 * b : 4 * (b + 1)], rng.permutation([0, 0, 1, 2])):
                buckets[int(idx)].append(uid)
        if rem > 0:
            pattern = [0, 0, 1, 2] + ({1: [0], 2: [0, int(rng.choice([1, 2]))], 3: [0, 1, 2]}[rem])
            for uid, idx in zip(ordered[4 * regular :], rng.permutation(pattern)):
                buckets[int(idx)].append(uid)
        splits[str(seed)] = {
            "fit_users": sorted(buckets[0]),
            "cal_users": sorted(buckets[1]),
            "test_users": sorted(buckets[2]),
        }
    return splits


def build_five_way_ca_split(
    user_conv_counts: dict[str, int],
    fit_users: set[str],
    cal_users: set[str],
    test_users: set[str],
    *,
    donor_frac: float = 0.50,
    val_frac: float = 200.0 / 900.0,
    min_depth: int = 20,
    seed: int = 42,
) -> FiveWaySplit:
    """Partition `fit_users` into `train_fit`, `val_fit`, and `donor_pool` stratified by depth."""

    def _split_two(users: set[str], frac_b: float, local_seed: int) -> tuple[set[str], set[str]]:
        rng = np.random.default_rng(local_seed)
        part_a, part_b = set(), set()
        for cond in (True, False):
            group = sorted(u for u in users if (user_conv_counts.get(u, 0) >= min_depth + 1) is cond)
            arr = np.array(group, dtype=object)
            rng.shuffle(arr)
            n_b = int(round(len(arr) * frac_b))
            part_b.update(arr[:n_b].tolist())
            part_a.update(arr[n_b:].tolist())
        return part_a, part_b

    fit_model_u, donor_pool_u = _split_two(fit_users, donor_frac, seed)
    train_fit_u, val_fit_u = _split_two(fit_model_u, val_frac, seed + 1000)
    split = FiveWaySplit(
        frozenset(train_fit_u), frozenset(val_fit_u), frozenset(donor_pool_u),
        frozenset(cal_users), frozenset(test_users),
    )
    split.verify_disjointness()
    return split


def prepare_community_alignment(
    raw_csv_path: Path,
    out_dir: Path,
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Parse Community Alignment Turn-0 K=4 preference records into processed tables."""
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Missing Community Alignment raw CSV: {raw_csv_path}")

    interner = StringInterner()
    convs_by_user: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with raw_csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row_num, rec in enumerate(csv.DictReader(fh)):
            if max_rows is not None and row_num >= max_rows:
                break
            uid = _clean_text(rec.get("annotator_id") or rec.get("user_id"))
            conv_id = _clean_text(rec.get("conversation_id")) or f"ca_{row_num}"
            prompt = _clean_text(rec.get("first_turn_prompt") or rec.get("prompt"))
            pref = _CA_PREF_MAP.get(_clean_text(rec.get("first_turn_preferred_response") or rec.get("preferred")).lower())
            if not uid or not prompt or pref not in _CA_LETTERS:
                continue

            cands, pid = [], 0
            for letter in _CA_LETTERS:
                resp = _clean_text(rec.get(f"first_turn_response_{letter}"))
                if not resp:
                    cands = []
                    break
                pid, rid, pair_id = interner.intern_pair(prompt, resp)
                chosen = int(letter == pref)
                model_name = _clean_text(rec.get(f"model_{letter}")) or "unknown"
                cands.append((rid, pair_id, chosen, float(chosen), float("nan"), model_name))
            if len(cands) != 4:
                continue

            convs_by_user[uid].append(
                {
                    "conversation_id": conv_id,
                    "sort_key": (_clean_text(rec.get("created_at")), conv_id, row_num),
                    "lang": _clean_text(rec.get("assigned_lang") or rec.get("lang")) or "en",
                    "conv_type": _clean_text(rec.get("prompt_type") or rec.get("conv_type")) or "standard",
                    "prompt_id": pid,
                    "interaction_id": f"{conv_id}_t0",
                    "cands": cands,
                }
            )
    return _write_processed_dataset("ca", out_dir, convs_by_user, interner, seeds)


def prepare_prism(
    raw_dir: Path,
    out_dir: Path,
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
) -> dict[str, Any]:
    """Parse raw PRISM conversations.jsonl + utterances.jsonl into processed tables."""
    conv_path, utt_path = raw_dir / "conversations.jsonl", raw_dir / "utterances.jsonl"
    if not conv_path.exists() or not utt_path.exists():
        raise FileNotFoundError(f"Expected PRISM jsonl files under {raw_dir}")

    conv_meta: dict[str, tuple[str, str, str]] = {}
    with conv_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                cid = _clean_text(rec.get("conversation_id"))
                if cid:
                    conv_meta[cid] = (
                        _clean_text(rec.get("user_id")),
                        _clean_text(rec.get("generated_datetime")),
                        _clean_text(rec.get("conversation_type")) or "unknown",
                    )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with utt_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                cid = _clean_text(rec.get("conversation_id"))
                if cid in conv_meta and int(rec.get("turn", 0)) == 0:
                    grouped[cid].append(rec)

    interner = StringInterner()
    convs_by_user: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cid, utts in grouped.items():
        uid, dt, ctype = conv_meta[cid]
        prompt = _clean_text(utts[0].get("user_prompt"))
        scored = [
            (_clean_text(u.get("model_response")), _parse_float(u.get("score")), _clean_text(u.get("model_name")) or "unknown")
            for u in utts
        ]
        scored = [(r, s, m) for r, s, m in scored if r and s is not None]
        if not uid or not prompt or len(scored) < 2:
            continue
        best_idx = int(np.argmax([s for _, s, _ in scored]))
        cands, pid = [], 0
        for idx, (resp, score, model_name) in enumerate(scored):
            pid, rid, pair_id = interner.intern_pair(prompt, resp)
            cands.append((rid, pair_id, int(idx == best_idx), float(np.clip(score / 100.0, 0.0, 1.0)), score, model_name))
        convs_by_user[uid].append(
            {
                "conversation_id": cid, "sort_key": (dt, cid), "lang": "en",
                "conv_type": ctype, "prompt_id": pid, "interaction_id": f"{cid}_t0", "cands": cands,
            }
        )
    return _write_processed_dataset("prism", out_dir, convs_by_user, interner, seeds)


def _write_processed_dataset(
    dataset_name: str,
    out_dir: Path,
    convs_by_user: dict[str, list[dict[str, Any]]],
    interner: StringInterner,
    seeds: Sequence[int],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    user_conv_counts: dict[str, int] = {}
    row_idx = 0

    with gzip.open(out_dir / "candidates.csv.gz", "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CANDIDATE_COLUMNS)
        for uid in sorted(convs_by_user.keys()):
            convs = sorted(convs_by_user[uid], key=lambda c: c["sort_key"])
            user_conv_counts[uid] = len(convs)
            for conv_order, conv in enumerate(convs):
                cands = conv["cands"]
                for cand_idx, (rid, pair_id, chosen, util, raw_score, model_name) in enumerate(cands):
                    writer.writerow([
                        row_idx, dataset_name, uid, conv["conversation_id"], conv_order,
                        conv["interaction_id"], 0, cand_idx, len(cands), conv["prompt_id"],
                        rid, pair_id, chosen, f"{util:.6f}", "" if math.isnan(raw_score) else f"{raw_score:.6g}",
                        conv["lang"], conv["conv_type"], model_name,
                    ])
                    row_idx += 1

    with gzip.open(out_dir / "unique_pairs.csv.gz", "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["pair_id", "prompt_id", "response_id", "prompt_text", "response_text"])
        for pair_id, (pid, rid) in enumerate(interner.pairs):
            writer.writerow([pair_id, pid, rid, interner.prompts[pid], interner.responses[rid]])

    splits = build_stratified_user_splits(user_conv_counts, seeds=seeds)
    (out_dir / "user_splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    summary = {
        "dataset": dataset_name, "n_users": len(user_conv_counts),
        "n_conversations": int(sum(user_conv_counts.values())),
        "n_candidates": row_idx, "n_unique_pairs": len(interner.pairs),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_ca_turn0_candidates(processed_dir: Path, require_k: int = 4) -> pd.DataFrame:
    """Load Turn-0 K-way candidates sorted cleanly by (interaction_id, cand_idx)."""
    df = pd.read_csv(processed_dir / "candidates.csv.gz")
    df = df[(df["turn_idx"] == 0) & (df["n_cands"] == require_k)].copy()
    df = df[df.groupby("interaction_id")["cand_idx"].transform("count") == require_k].copy()
    df.sort_values(["interaction_id", "cand_idx"], inplace=True)
    return df.reset_index(drop=True)


def filter_user_initiated(df: pd.DataFrame) -> pd.DataFrame:
    """Return the USER_INITIATED prompt slice (open-ended user-authored prompts)."""
    if "is_user_initiated" in df.columns:
        return df[df["is_user_initiated"] == 1].reset_index(drop=True)
    mask = df["conv_type"].astype(str).str.upper().str.contains("USER_INITIATED")
    return df[mask].reset_index(drop=True)


def build_fixed_depth_cohort(
    inter_meta: pd.DataFrame,
    min_history: int = 40,
) -> tuple[pd.DataFrame, set[str]]:
    """Select users with >= `min_history + 1` dialogues and their identical post-`min_history` test rows."""
    counts = inter_meta.groupby("user_id")["conv_order"].count()
    eligible = set(counts[counts >= min_history + 1].index.tolist())
    cohort = inter_meta[inter_meta["user_id"].isin(eligible) & (inter_meta["conv_order"] >= min_history)].copy()
    return cohort.reset_index(drop=True), eligible


def prepare_movielens_chronological_split(
    ratings_csv: Path,
    split_year: int = 2018,
    min_train_ratings: int = 20,
    min_test_ratings: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load MovieLens 32M ratings with strict pre/post-`split_year` chronological split."""
    if not ratings_csv.exists():
        raise FileNotFoundError(f"Missing MovieLens ratings file: {ratings_csv}")
    df = pd.read_csv(ratings_csv, usecols=["userId", "movieId", "rating", "timestamp"])
    cutoff = int(pd.Timestamp(f"{split_year}-01-01", tz="UTC").timestamp())
    df["label"] = (df["rating"] >= 4.0).astype(np.int8)
    train_df, test_df = df[df["timestamp"] < cutoff].copy(), df[df["timestamp"] >= cutoff].copy()
    tr_cnt, te_cnt = train_df.groupby("userId")["movieId"].count(), test_df.groupby("userId")["movieId"].count()
    valid = set(tr_cnt[tr_cnt >= min_train_ratings].index) & set(te_cnt[te_cnt >= min_test_ratings].index)
    train_df = train_df[train_df["userId"].isin(valid)].sort_values(["userId", "timestamp"]).reset_index(drop=True)
    test_df = test_df[test_df["userId"].isin(valid)].sort_values(["userId", "timestamp"]).reset_index(drop=True)
    return train_df, test_df


def prepare_jester_matrix(
    jester_csv: Path,
    missing_sentinel: float = 99.0,
    min_rated: int = 30,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Load Jester dense rating matrix into binary preference labels + observed mask."""
    if not jester_csv.exists():
        raise FileNotFoundError(f"Missing Jester ratings CSV: {jester_csv}")
    raw = pd.read_csv(jester_csv, header=None).to_numpy(dtype=np.float64)
    ratings = raw[:, 1:] if raw.shape[1] > 100 else raw
    observed = np.isfinite(ratings) & (np.abs(ratings - missing_sentinel) > 1e-6)
    keep = observed.sum(axis=1) >= min_rated
    labels = np.where(observed[keep], (ratings[keep] > 0.0).astype(np.float64), np.nan)
    perm = np.random.default_rng(seed).permutation(len(labels))
    return labels[perm], observed[keep][perm]


def load_experiment_splits(
    cfg: ExperimentConfig, dataset: str = "ca", seed: int | None = None
) -> dict[str, set[str]]:
    """Load user-disjoint fit/cal/test user sets for a given dataset and seed."""
    use_seed = str(cfg.primary_seed if seed is None else seed)
    splits_path = cfg.paths.dataset_processed(dataset) / "user_splits.json"
    entry = json.loads(splits_path.read_text(encoding="utf-8"))[use_seed]
    return {
        "fit_users": set(entry["fit_users"]),
        "cal_users": set(entry["cal_users"]),
        "test_users": set(entry["test_users"]),
    }
