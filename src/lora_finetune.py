"""BF16 PEFT LoRA fine-tuning and 4-way choice evaluation for Qwen3-8B & Gemma-4-E4B.

Protocol highlights:
  - 8,192-token context window, BF16 weights, PEFT `r=16, alpha=32`, LM-only
    linear projections (excludes vision/audio towers on multimodal Gemma-4-E4B).
  - Exact 4-way candidate-letter cross-entropy loss over `{A, B, C, D}` logits
    with shuffled candidate order and causal history prefixes (n <= 20).
  - Strict `val_fit`-only checkpoint selection locked via adapter SHA-256.
  - Diagnostic control (`LoRA-Zero` at n=0 vs `LoRA-Own` at n=20).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .baseline import ICL_LABELS, apply_prior_debiasing, build_icl_prompt, deterministic_candidate_perm
from .config import LoRAConfig

NON_LM_MODULE_TOKENS: tuple[str, ...] = ("vision", "audio", "mm_projector", "multi_modal")


def sample_history_prefix_length(
    target_rank: int,
    max_hist: int,
    rng: np.random.Generator,
    empty_prob: float = 0.20,
    partial_prob: float = 0.30,
) -> int:
    """Sample causal prefix length (~20% empty, ~30% intermediate, ~50% full)."""
    if target_rank <= 0 or max_hist <= 0:
        return 0
    cap = min(int(max_hist), int(target_rank))
    u = float(rng.random())
    if u < empty_prob:
        return 0
    if u < empty_prob + partial_prob:
        return int(rng.integers(1, cap)) if cap >= 2 else 1
    return cap


def build_causal_train_examples(
    user_sequences: dict[str, list[dict[str, Any]]],
    train_users: set[str],
    cfg: LoRAConfig = LoRAConfig(),
    max_hist: int = 20,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Construct shuffled causal training examples strictly from `train_fit` users."""
    rng = np.random.default_rng(int(seed))
    examples: list[dict[str, Any]] = []
    for uid in sorted(train_users):
        seq = user_sequences.get(uid, [])
        for rank, item in enumerate(seq):
            responses = item["responses"]
            if len(responses) != 4:
                continue
            k_hist = sample_history_prefix_length(
                rank, max_hist, rng, cfg.history_empty_prob, cfg.history_partial_prob
            )
            perm = rng.permutation(4)
            target_pos = int(np.flatnonzero(perm == int(item["chosen_idx"]))[0])
            examples.append(
                {
                    "user_id": uid,
                    "interaction_id": str(item["interaction_id"]),
                    "turn0_rank": rank,
                    "k_hist": k_hist,
                    "history": seq[rank - k_hist : rank] if k_hist > 0 else [],
                    "prompt": item["prompt"],
                    "responses": [responses[int(p)] for p in perm],
                    "perm": perm.tolist(),
                    "target_pos": target_pos,
                }
            )
    rng.shuffle(examples)
    return examples


def select_lm_lora_targets(model: Any, cfg: LoRAConfig = LoRAConfig()) -> list[str]:
    """Select LM linear projection modules while excluding multimodal towers."""
    suffixes = set(cfg.target_modules)
    matched = [
        name
        for name, mod in model.named_modules()
        if hasattr(mod, "weight")
        and not any(tok in name.lower() for tok in NON_LM_MODULE_TOKENS)
        and name.split(".")[-1] in suffixes
    ]
    return sorted(set(matched)) if matched else list(cfg.target_modules)


def compute_dir_sha256(adapter_dir: Path) -> str:
    """Compute deterministic SHA-256 fingerprint over saved LoRA adapter artifacts."""
    h = hashlib.sha256()
    files = sorted(
        p for p in adapter_dir.rglob("*")
        if p.is_file() and not p.name.startswith(".") and p.name != "trainer_state.pt"
    )
    if not files:
        raise FileNotFoundError(f"No adapter artifacts found in {adapter_dir}")
    for path in files:
        h.update(path.relative_to(adapter_dir).as_posix().encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def format_chat_prompt(
    tokenizer: Any,
    model_id: str,
    history_items: Sequence[dict[str, Any]],
    target_prompt: str,
    candidate_responses: Sequence[str],
) -> str:
    """Apply chat template with `enable_thinking=False` for Qwen3-8B."""
    content = build_icl_prompt(history_items, target_prompt, candidate_responses)
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if "qwen3" in model_id.lower():
        kwargs["enable_thinking"] = False
    return str(tokenizer.apply_chat_template([{"role": "user", "content": content}], **kwargs))


def _letter_token_ids(tokenizer: Any) -> list[int]:
    return [int(tokenizer.encode(lbl, add_special_tokens=False)[-1]) for lbl in ICL_LABELS]


def train_bf16_lora(
    model_id: str,
    train_examples: Sequence[dict[str, Any]],
    val_examples: Sequence[dict[str, Any]],
    output_dir: Path,
    cfg: LoRAConfig = LoRAConfig(),
    seed: int = 42,
) -> dict[str, Any]:
    """Train BF16 PEFT LoRA with 4-way letter cross-entropy and `val_fit` checkpoint lock."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig as PeftLoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    base.config.use_cache = False
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()

    peft_cfg = PeftLoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=select_lm_lora_targets(base, cfg),
    )
    model = get_peft_model(base, peft_cfg).to(device)
    letter_ids = torch.tensor(_letter_token_ids(tok), dtype=torch.long, device=device)

    n_train = len(train_examples)
    total_steps = int(math.ceil(n_train * cfg.num_epochs))
    opt_steps = max(1, math.ceil(total_steps / cfg.grad_accum_steps))
    eval_every = max(1, int(round(n_train * cfg.eval_every_epoch_frac)))

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    sched = get_cosine_schedule_with_warmup(opt, int(round(opt_steps * cfg.warmup_ratio)), opt_steps)

    best_nll, best_dir, history = float("inf"), None, []
    model.train()
    opt.zero_grad(set_to_none=True)

    for step in range(1, total_steps + 1):
        ex = train_examples[(step - 1) % n_train]
        text = format_chat_prompt(tok, model_id, ex["history"], ex["prompt"], ex["responses"])
        enc = tok(text, truncation=True, max_length=cfg.max_seq_len, return_tensors="pt").to(device)
        logits = model(**enc).logits[0, -1, :].float().index_select(0, letter_ids)
        target = torch.tensor([int(ex["target_pos"])], dtype=torch.long, device=device)
        (F.cross_entropy(logits.unsqueeze(0), target) / cfg.grad_accum_steps).backward()

        if step % cfg.grad_accum_steps == 0 or step == total_steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        if step % eval_every == 0 or step == total_steps:
            ep = round(step / max(1, n_train), 2)
            val_nll, val_acc = _evaluate_val_checkpoint(model, tok, model_id, letter_ids, val_examples, cfg.max_seq_len, device)
            ckpt_dir = output_dir / f"ckpt_ep{ep:.2f}"
            model.save_pretrained(ckpt_dir)
            history.append({"step": step, "epoch": ep, "val_nll": val_nll, "val_acc": val_acc, "ckpt_dir": str(ckpt_dir)})
            if val_nll < best_nll:
                best_nll, best_dir = val_nll, ckpt_dir
            model.train()

    assert best_dir is not None
    selected = {
        "model_id": model_id,
        "selected_checkpoint": str(best_dir),
        "val_nll": best_nll,
        "sha256": compute_dir_sha256(best_dir),
        "checkpoints": history,
    }
    (output_dir / "selected_checkpoint.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    return selected


def _evaluate_val_checkpoint(
    model: Any,
    tok: Any,
    model_id: str,
    letter_ids: Any,
    val_examples: Sequence[dict[str, Any]],
    max_seq_len: int,
    device: str,
) -> tuple[float, float]:
    import torch
    import torch.nn.functional as F

    model.eval()
    losses, correct = [], 0
    with torch.no_grad():
        for ex in val_examples:
            text = format_chat_prompt(tok, model_id, ex["history"], ex["prompt"], ex["responses"])
            enc = tok(text, truncation=True, max_length=max_seq_len, return_tensors="pt").to(device)
            logits = model(**enc).logits[0, -1, :].float().index_select(0, letter_ids)
            target = int(ex["target_pos"])
            losses.append(float(F.cross_entropy(logits.unsqueeze(0), torch.tensor([target], device=device)).item()))
            correct += int(int(torch.argmax(logits).item()) == target)
    return float(np.mean(losses)), float(correct / max(1, len(losses)))


def evaluate_lora_arms(
    model_id: str,
    adapter_dir: Path,
    eval_examples: Sequence[dict[str, Any]],
    cal_mask: np.ndarray,
    cfg: LoRAConfig = LoRAConfig(),
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Evaluate paired `LoRA-Zero (n=0)` and `LoRA-Own (n=20)` debiased 4-way probabilities."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, str(adapter_dir)).to(device).eval()
    letter_ids = torch.tensor(_letter_token_ids(tok), dtype=torch.long, device=device)

    n = len(eval_examples)
    raw_zero = np.zeros((n, 4), dtype=np.float64)
    raw_own = np.zeros((n, 4), dtype=np.float64)
    with torch.no_grad():
        for i, ex in enumerate(eval_examples):
            perm = deterministic_candidate_perm(str(ex["interaction_id"]), 4, seed)
            inv_perm = np.argsort(perm)
            cands_perm = [ex["responses"][int(p)] for p in perm]
            for arm_hist, out_arr in (([], raw_zero), (ex.get("history", []), raw_own)):
                text = format_chat_prompt(tok, model_id, arm_hist, ex["prompt"], cands_perm)
                enc = tok(text, truncation=True, max_length=cfg.max_seq_len, return_tensors="pt").to(device)
                logits = model(**enc).logits[0, -1, :].float().index_select(0, letter_ids)
                out_arr[i] = logits.cpu().numpy()[inv_perm]

    return {
        "lora_zero_probs": apply_prior_debiasing(raw_zero, raw_zero[cal_mask]),
        "lora_own_probs": apply_prior_debiasing(raw_own, raw_own[cal_mask]),
        "lora_zero_logits": raw_zero,
        "lora_own_logits": raw_own,
    }


@dataclass(frozen=True)
class LoRADiagnosticReport:
    model_name: str
    frozen_icl_acc: float
    lora_zero_acc: float
    lora_own_acc: float
    domain_adaptation_pp: float
    history_contribution_pp: float
    history_share_pct: float


def summarize_lora_diagnostic(
    model_name: str,
    df_eval: pd.DataFrame,
    p_frozen_icl: np.ndarray,
    p_lora_zero: np.ndarray,
    p_lora_own: np.ndarray,
) -> LoRADiagnosticReport:
    """Decompose LoRA accuracy gain into task adaptation (n=0) vs user history (n=20)."""
    cand_u = np.stack([df_eval[f"cand_u_{k}"].values for k in range(4)], axis=1)
    rows, uids = np.arange(len(df_eval)), df_eval["user_id"].values

    def _u_acc(probs: np.ndarray) -> float:
        return float(pd.Series(cand_u[rows, np.argmax(probs, axis=1)]).groupby(uids, sort=False).mean().mean())

    acc_frz, acc_zero, acc_own = _u_acc(p_frozen_icl), _u_acc(p_lora_zero), _u_acc(p_lora_own)
    adapt_pp, hist_pp = (acc_zero - acc_frz) * 100.0, (acc_own - acc_zero) * 100.0
    total_pp = max(acc_own - acc_frz, 1e-9) * 100.0
    return LoRADiagnosticReport(
        model_name, acc_frz, acc_zero, acc_own, adapt_pp, hist_pp, float(100.0 * hist_pp / total_pp)
    )
