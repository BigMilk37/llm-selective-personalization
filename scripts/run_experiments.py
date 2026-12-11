#!/usr/bin/env python3
"""Command-line entrypoint for Selective Personalization of LLM Response Ranking.

Subcommands:
  prepare         Build processed datasets and user-disjoint splits (CA / PRISM).
  extract         Extract CPU style features and frozen GPU backbone caches.
  train-baseline  Train Branch A Pooled-GBDT (LightGBM) and calibrate temperature.
  train-lora      Fine-tune BF16 PEFT LoRA adapters (Qwen3-8B / Gemma-4-E4B-it).
  run-hybrid      Fit Branch B L2-LogReg, Hybrid ensemble, and Split-CRC sweep.
  verify-length   Run OLS length-orthogonality residualization check (< 1e-9 corr).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baseline import PooledGBDT
from src.config import ExperimentConfig, PathsConfig
from src.data import (
    load_ca_turn0_candidates,
    load_experiment_splits,
    prepare_community_alignment,
    prepare_prism,
)
from src.evaluation import (
    evaluate_length_orthogonality_retention,
    run_community_alignment_suite,
    save_results_json,
)
from src.features import (
    extract_armorm_features,
    extract_backbone_caches,
    extract_batch_style_features,
)
from src.lora_finetune import (
    build_causal_train_examples,
    evaluate_lora_arms,
    train_bf16_lora,
)


def _build_config(args: argparse.Namespace) -> ExperimentConfig:
    paths = PathsConfig(
        root_dir=Path(args.root_dir),
        raw_dir=Path(args.raw_dir),
        processed_dir=Path(args.processed_dir),
        cache_dir=Path(args.cache_dir),
        results_dir=Path(args.results_dir),
        figures_dir=Path(args.figures_dir),
    )
    paths.ensure_dirs()
    return ExperimentConfig(primary_seed=int(args.seed), paths=paths)


def _load_37d_raw_matrix(proc_dir: Path, cache_dir: Path, cands: pd.DataFrame) -> np.ndarray:
    pids = cands["pair_id"].to_numpy(dtype=np.int64)
    X = np.column_stack([
        np.load(cache_dir / "armorm_attrs.npy")[pids].astype(np.float64),
        np.load(proc_dir / "style_features.npy")[pids].astype(np.float64),
        np.load(cache_dir / "armorm_score.npy")[pids].astype(np.float64),
        np.load(cache_dir / "skywork_rewards.npy")[pids].astype(np.float64),
        np.load(cache_dir / "qwen3_rerank.npy")[pids].astype(np.float64),
    ])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def cmd_prepare(args: argparse.Namespace) -> None:
    cfg = _build_config(args)
    if args.dataset in ("ca", "all"):
        summary = prepare_community_alignment(
            cfg.paths.dataset_raw("ca") / "community_alignment.csv",
            cfg.paths.dataset_processed("ca"),
            seeds=cfg.seeds,
        )
        print(f"[prepare:ca] {json.dumps(summary)}")
    if args.dataset in ("prism", "all"):
        summary = prepare_prism(
            cfg.paths.dataset_raw("prism"),
            cfg.paths.dataset_processed("prism"),
            seeds=cfg.seeds,
        )
        print(f"[prepare:prism] {json.dumps(summary)}")


def cmd_extract(args: argparse.Namespace) -> None:
    cfg = _build_config(args)
    proc_dir, cache_dir = cfg.paths.dataset_processed(args.dataset), cfg.paths.dataset_cache(args.dataset)
    pairs_df = pd.read_csv(proc_dir / "unique_pairs.csv.gz", keep_default_na=False)

    if args.style or args.all_backbones:
        style = extract_batch_style_features(pairs_df["prompt_text"].tolist(), pairs_df["response_text"].tolist())
        out_path = proc_dir / "style_features.npy"
        np.save(out_path, style)
        print(f"[extract:style] Saved {style.shape} -> {out_path}")

    if args.armorm or args.all_backbones:
        subset = None
        if args.dataset == "ca" and cfg.features.ca_turn0_only:
            subset = np.unique(load_ca_turn0_candidates(proc_dir, require_k=4)["pair_id"].to_numpy(dtype=np.int64))
        score_p, attrs_p = extract_armorm_features(
            pairs_df, cache_dir, models=cfg.models, cfg=cfg.features,
            pair_ids_subset=subset, batch_size=args.batch_size, overwrite=args.overwrite,
        )
        print(f"[extract:armorm] Saved {score_p} and {attrs_p}")

    which = (
        ["skywork", "rerank", "emb"]
        if args.all_backbones
        else [k for k in ("skywork", "rerank", "emb") if getattr(args, k)]
    )
    if which:
        out_map = extract_backbone_caches(
            pairs_df, cache_dir, models=cfg.models, cfg=cfg.features,
            which=which, batch_size=args.batch_size, overwrite=args.overwrite,
        )
        print(f"[extract:backbones] Saved { {k: str(v) for k, v in out_map.items()} }")


def cmd_train_baseline(args: argparse.Namespace) -> None:
    cfg = _build_config(args)
    proc_dir, cache_dir = cfg.paths.dataset_processed("ca"), cfg.paths.dataset_cache("ca")
    cands = load_ca_turn0_candidates(proc_dir, require_k=4)
    splits = load_experiment_splits(cfg, "ca", seed=cfg.primary_seed)

    X = _load_37d_raw_matrix(proc_dir, cache_dir, cands)
    y = cands["is_chosen"].to_numpy(dtype=np.float64)
    gids = cands["interaction_id"].to_numpy()
    fit_m = cands["user_id"].isin(splits["fit_users"]).to_numpy()
    cal_m = cands["user_id"].isin(splits["cal_users"]).to_numpy()
    test_m = cands["user_id"].isin(splits["test_users"]).to_numpy()

    model = PooledGBDT(mode="choice", seed=cfg.primary_seed).fit(X[fit_m], y[fit_m], gids[fit_m])
    temp = model.fit_temperature(X[cal_m], np.argmax(y[cal_m].reshape(-1, 4), axis=1), gids[cal_m], k_cands=4)
    p_test = model.predict_probs(X[test_m], gids[test_m], k_cands=4)
    test_acc = float(np.mean(np.argmax(p_test, axis=1) == np.argmax(y[test_m].reshape(-1, 4), axis=1)))

    out_path = cfg.paths.root_dir / cfg.paths.results_dir / "baseline_gbdt_summary.json"
    save_results_json(
        {"model": "Pooled-GBDT (LightGBM)", "seed": cfg.primary_seed, "temperature": temp, "test_acc": test_acc},
        out_path,
    )
    print(f"[train-baseline] T={temp:.3f}, test_acc={test_acc * 100:.2f}% -> {out_path}")


def cmd_train_lora(args: argparse.Namespace) -> None:
    cfg = _build_config(args)
    model_id = cfg.models.qwen_llm_id if args.model == "qwen3" else cfg.models.gemma_llm_id
    payload: dict[str, Any] = json.loads(Path(args.examples_json).read_text(encoding="utf-8"))
    train_examples = build_causal_train_examples(
        payload["user_sequences"], set(payload["train_users"]),
        cfg=cfg.lora, max_hist=cfg.personalizer.max_history_ca, seed=cfg.primary_seed,
    )
    out_dir = cfg.paths.root_dir / cfg.paths.results_dir / f"{args.model}_lora"
    selected = train_bf16_lora(model_id, train_examples, payload["val_examples"], out_dir, cfg=cfg.lora, seed=cfg.primary_seed)
    print(f"[train-lora:{args.model}] Locked checkpoint: {selected['selected_checkpoint']}")

    if "eval_examples" in payload and "cal_mask" in payload:
        arms = evaluate_lora_arms(
            model_id, Path(selected["selected_checkpoint"]), payload["eval_examples"],
            np.asarray(payload["cal_mask"], dtype=bool), cfg=cfg.lora, seed=cfg.primary_seed,
        )
        np.savez_compressed(out_dir / "lora_arm_predictions.npz", **arms)
        print(f"[train-lora:{args.model}] Saved LoRA-Zero and LoRA-Own predictions.")


def cmd_run_hybrid(args: argparse.Namespace) -> None:
    cfg = _build_config(args)
    results = run_community_alignment_suite(
        cfg,
        val_qwen_csv=Path(args.val_qwen),
        val_gemma_csv=Path(args.val_gemma),
        cal_test_qwen_csv=Path(args.cal_test_qwen),
        cal_test_gemma_csv=Path(args.cal_test_gemma),
        tune_on_val=args.tune_on_val,
    )
    out_path = cfg.paths.root_dir / cfg.paths.results_dir / args.output_name
    save_results_json(results, out_path)
    hyb = results["exp1_all"]["Hybrid + Split-CRC (alpha=2%)"]
    base = results["exp1_all"]["Pooled-GBDT (LightGBM)"]
    print(
        f"[run-hybrid] Base={base['acc']*100:.2f}% | Hybrid(a=2%)={hyb['acc']*100:.2f}% "
        f"(+{hyb['rel_gain_pct']:.1f}% rel, Harm={hyb['harm']*100:.2f}%) | "
        f"fit={results['mean_profile_fit_ms']:.2f} ms/user -> {out_path}"
    )


def cmd_verify_length(args: argparse.Namespace) -> None:
    cfg = _build_config(args)
    proc_dir, cache_dir = cfg.paths.dataset_processed("ca"), cfg.paths.dataset_cache("ca")
    cands = load_ca_turn0_candidates(proc_dir, require_k=4)
    X_raw = _load_37d_raw_matrix(proc_dir, cache_dir, cands).reshape(-1, 4, 37)
    inter_meta = cands.iloc[::4][["interaction_id", "user_id", "conv_order"]].reset_index(drop=True)
    y_idx = np.argmax(cands["is_chosen"].to_numpy().reshape(-1, 4), axis=1)
    splits = load_experiment_splits(cfg, "ca", seed=cfg.primary_seed)
    nontest_mask = ~inter_meta["user_id"].isin(splits["test_users"]).to_numpy()
    eval_df = pd.read_csv(args.cal_test_qwen)
    eval_df = eval_df[eval_df["is_test"] == 1].reset_index(drop=True)
    p_base = np.stack([eval_df[f"p_gbdt_{k}"].to_numpy() for k in range(4)], axis=1)

    report = evaluate_length_orthogonality_retention(X_raw, y_idx, inter_meta, nontest_mask, eval_df, p_base)
    out_path = cfg.paths.root_dir / cfg.paths.results_dir / "length_orthogonality_report.json"
    save_results_json(report, out_path)
    print(f"[verify-length] {json.dumps(report, indent=2)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Selective Personalization of LLM Response Ranking CLI")
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--seed", type=int, default=42)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare CA / PRISM datasets and splits")
    p_prep.add_argument("--dataset", choices=("ca", "prism", "all"), default="ca")
    p_prep.set_defaults(func=cmd_prepare)

    p_ext = sub.add_parser("extract", help="Extract style and GPU backbone features")
    p_ext.add_argument("--dataset", choices=("ca", "prism"), default="ca")
    for flag in ("--style", "--armorm", "--skywork", "--rerank", "--emb", "--all-backbones", "--overwrite"):
        p_ext.add_argument(flag, action="store_true")
    p_ext.add_argument("--batch-size", type=int, default=16)
    p_ext.set_defaults(func=cmd_extract)

    p_base = sub.add_parser("train-baseline", help="Train Branch A Pooled-GBDT (LightGBM)")
    p_base.set_defaults(func=cmd_train_baseline)

    p_lora = sub.add_parser("train-lora", help="Train BF16 PEFT LoRA adapter")
    p_lora.add_argument("--model", choices=("qwen3", "gemma4"), required=True)
    p_lora.add_argument("--examples-json", required=True)
    p_lora.set_defaults(func=cmd_train_lora)

    p_hyb = sub.add_parser("run-hybrid", help="Run Branch B + Hybrid + Split-CRC evaluation")
    p_hyb.add_argument("--val-qwen", default="results/qwen3_lora/predictions_val_fit.csv.gz")
    p_hyb.add_argument("--val-gemma", default="results/gemma4_lora/predictions_val_fit.csv.gz")
    p_hyb.add_argument("--cal-test-qwen", default="results/qwen3_lora/predictions_cal_test.csv.gz")
    p_hyb.add_argument("--cal-test-gemma", default="results/gemma4_lora/predictions_cal_test.csv.gz")
    p_hyb.add_argument("--tune-on-val", action="store_true")
    p_hyb.add_argument("--output-name", default="hybrid_evaluation_results.json")
    p_hyb.set_defaults(func=cmd_run_hybrid)

    p_len = sub.add_parser("verify-length", help="Run OLS length-orthogonality retention test")
    p_len.add_argument("--cal-test-qwen", default="results/qwen3_lora/predictions_cal_test.csv.gz")
    p_len.set_defaults(func=cmd_verify_length)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
