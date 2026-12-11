#!/usr/bin/env python3
"""Generate publication-ready monochrome (B&W) matplotlib figures for Experiments 1-4.

Produces four core figures directly from `results/summary_metrics.json`:
  1. `fig1_taste_axes.png`        — Consensus vs. taste axes (ArmoRM-19 dispersion)
  2. `fig2_alpha_tradeoff.png`    — Accuracy-harm tradeoff curve across alpha in [0%, 20%]
  3. `fig3_depth_scaling.png`     — Fixed-cohort history scaling (n = 0 -> 40) across 4 bases
  4. `fig4_lora_diagnostic.png`   — LoRA domain-adaptation (n = 0) vs. user history (n = 20)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BLACK = "#111111"
DARK = "#333333"
MID = "#6E737B"
LIGHT = "#A6ABB3"
PALE = "#D7DBE0"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": DARK,
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E2E2E2",
            "grid.linewidth": 0.65,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def fmt_ru(val: float, digits: int = 1, sign: bool = False) -> str:
    txt = f"{val:+.{digits}f}" if sign else f"{val:.{digits}f}"
    return txt.replace(".", ",").replace("-", "−")


def plot_fig1_taste_axes(metrics: dict[str, Any], out_dir: Path) -> Path:
    """Plot consensus vs. taste-divergent ArmoRM criteria alongside learned Δw_u dispersion."""
    rows = metrics["taste_axes_panel"]
    labels = [r["label_ru"] for r in rows][::-1]
    pos_vals = [r["frac_users_positive_pct"] for r in rows][::-1]
    std_vals = [r["user_weight_std"] * 100.0 for r in rows][::-1]
    is_div = [bool(r["is_taste_axis"]) for r in rows][::-1]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.15), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    y = np.arange(len(labels))
    colors = [BLACK if d else LIGHT for d in is_div]

    ax1.barh(y, pos_vals, height=0.60, color=colors, edgecolor=BLACK, linewidth=0.7)
    ax1.axvline(50.0, color=MID, linestyle="--", linewidth=1.0)
    for i, (val, div) in enumerate(zip(pos_vals, is_div)):
        if div and val < 35.0:
            txt = f"{val:.0f}%  (раскол 24 / 76)"
        elif div:
            txt = f"{val:.0f}%  (разброс вкусов)"
        else:
            txt = f"{val:.0f}%"
        ax1.text(
            val + 2.0,
            i,
            txt,
            va="center",
            ha="left",
            fontsize=9.8,
            fontweight="bold" if div else "normal",
            color=BLACK if div else DARK,
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=10.5, color=BLACK)
    ax1.set_xlim(0, 128)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.spines["bottom"].set_bounds(0, 100)
    ax1.set_xlabel("Доля пользователей с положительной оценкой (%)", fontsize=10.0, color=DARK)
    ax1.set_title("А. Общее согласие vs. личные вкусы", fontsize=11.5, fontweight="bold", color=BLACK, pad=10)
    ax1.grid(axis="y", visible=False)

    ax2.barh(y, std_vals, height=0.60, color=colors, edgecolor=BLACK, linewidth=0.7)
    for i, (val, div) in enumerate(zip(std_vals, is_div)):
        ax2.text(
            val + 0.14,
            i,
            fmt_ru(val, 2),
            va="center",
            ha="left",
            fontsize=9.8,
            fontweight="bold" if div else "normal",
            color=BLACK if div else DARK,
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, max(std_vals) * 1.28)
    ax2.set_xlabel("Разброс личных весов Δw в модели (×100)", fontsize=10.0, color=DARK)
    ax2.set_title("Б. Какие критерии персонализирует модель", fontsize=11.5, fontweight="bold", color=BLACK, pad=10)
    ax2.grid(axis="y", visible=False)

    plt.tight_layout(w_pad=2.0)
    out_path = out_dir / "fig1_taste_axes.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_fig2_alpha_tradeoff(metrics: dict[str, Any], out_dir: Path) -> Path:
    """Plot Experiment 2 full accuracy-harm tradeoff progression across alpha in [0%, 20%]."""
    curves = metrics["alpha_tradeoff"]
    x_labels = ["0%\n(без перс.)", "1%", "2%", "5%", "10%", "15%", "20%\n(без отбора)"]
    x = np.arange(len(x_labels))
    base_all = curves["base_acc_all_pct"]
    base_ui = curves["base_acc_ui_pct"]

    series_spec = [
        ("Предлагаемый гибрид", "hybrid", BLACK, "o", 2.8, "-"),
        ("Gemma-4-E4B LoRA", "gemma4_lora", DARK, "s", 1.9, "-"),
        ("Qwen3-8B LoRA", "qwen3_lora", MID, "^", 1.9, "--"),
        ("Qwen3-8B (история в промпте)", "frozen_qwen3_icl", MID, "D", 1.6, ":"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.15))
    halo = dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88)

    for ax, split_key, base_val, title, ylim in (
        (ax1, "all_acc_pct", base_all, "А. Все тестовые запросы (602 польз.)", (40.8, 53.7)),
        (ax2, "ui_acc_pct", base_ui, "Б. Уникальные запросы пользователей (430 польз.)", (35.5, 50.5)),
    ):
        ax.axvspan(1.65, 3.35, color="#EFEFEF", zorder=0)
        ax.text(
            2.5,
            ylim[1] - 0.25,
            "Оптимум компромисса (α = 2–5%)",
            ha="center",
            va="top",
            fontsize=9.1,
            fontweight="bold",
            color=BLACK,
        )
        ax.axhline(base_val, color=LIGHT, linestyle="--", linewidth=1.15)
        for label, key, color, marker, lw, ls in series_spec:
            vals = curves["series"][key][split_key]
            ax.plot(x, vals, marker=marker, color=color, linewidth=lw, linestyle=ls, markersize=6.2, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.2, color=BLACK)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Допустимая доля ухудшений α (прогрессия 0% → 20%)", fontsize=10.0, color=DARK)
        ax.set_ylabel("Средняя точность (Accuracy, %)", fontsize=10.0, color=DARK)
        ax.set_title(title, fontsize=10.6, fontweight="bold", color=BLACK, pad=10)

    hyb_all = curves["series"]["hybrid"]["all_acc_pct"]
    hyb_ui = curves["series"]["hybrid"]["ui_acc_pct"]
    ax1.annotate(
        f"Пик {fmt_ru(hyb_all[2], 1)}%",
        xy=(2, hyb_all[2]),
        xytext=(0.2, 52.0),
        fontsize=9.8,
        fontweight="bold",
        color=BLACK,
        bbox=halo,
        arrowprops=dict(arrowstyle="->", color=BLACK, lw=1.2),
    )
    ax1.annotate(
        f"Без отбора: {fmt_ru(hyb_all[-1], 1)}%",
        xy=(6, hyb_all[-1]),
        xytext=(5.15, 46.6),
        fontsize=9.0,
        fontweight="bold",
        color=BLACK,
        bbox=halo,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=BLACK, lw=1.1),
    )
    ax2.annotate(
        f"Пик {fmt_ru(hyb_ui[2], 1)}%",
        xy=(2, hyb_ui[2]),
        xytext=(0.1, 48.2),
        fontsize=9.5,
        fontweight="bold",
        color=BLACK,
        bbox=halo,
        arrowprops=dict(arrowstyle="->", color=BLACK, lw=1.2),
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9.6, bbox_to_anchor=(0.5, -0.06))
    plt.tight_layout(rect=[0, 0.06, 1, 1], w_pad=2.2)
    out_path = out_dir / "fig2_alpha_tradeoff.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_fig3_depth_scaling(metrics: dict[str, Any], out_dir: Path) -> Path:
    """Plot Experiment 3 fixed-cohort accuracy scaling n = 0 -> 40 across 4 backbones."""
    depth = metrics["depth_scaling_n0_40"]
    depths = depth["depths"]
    x = np.arange(len(depths))
    series = depth["backbones"]

    a_gbdt = series["Pooled-GBDT"]["acc_pct"]
    a_lin = series["Pooled-Linear"]["acc_pct"]
    a_sky = series["Skywork-Reward-V2-8B"]["acc_pct"]
    a_arm = series["ArmoRM-8B"]["acc_pct"]

    fig, ax = plt.subplots(figsize=(10.6, 4.35))
    ax.axhline(a_gbdt[0], color=LIGHT, linestyle="--", linewidth=1.2, zorder=0)
    ax.axhline(a_sky[0], color=LIGHT, linestyle=":", linewidth=1.2, zorder=0)

    ax.plot(x, a_gbdt, marker="o", color=BLACK, linewidth=3.0, linestyle="-", markersize=7.8, label="LightGBM + лог. регрессия (основная связка)")
    ax.plot(x, a_lin, marker="D", color=DARK, linewidth=2.2, linestyle="-.", markersize=6.4, label="Линейная модель + лог. регрессия")
    ax.plot(x, a_sky, marker="^", color=DARK, linewidth=2.4, linestyle="--", markersize=7.2, label="Skywork-8B + лог. регрессия")
    ax.plot(x, a_arm, marker="s", color=MID, linewidth=2.2, linestyle=":", markersize=6.6, label="ArmoRM-8B + лог. регрессия")

    halo = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.90)
    for arr, dy, suffix, col, fw in (
        (a_gbdt, 0.14, "", BLACK, "bold"),
        (a_lin, 0.04, "", DARK, "bold"),
        (a_arm, 0.35, " к ArmoRM", MID, "normal"),
        (a_sky, -0.45, " к Skywork", DARK, "bold"),
    ):
        rel = (arr[-1] - arr[0]) / arr[0] * 100.0
        ax.text(
            4.08,
            arr[-1] + dy,
            f"{fmt_ru(arr[-1], 1)}%  (+{fmt_ru(rel, 1)}%{suffix})",
            va="center",
            ha="left",
            fontsize=10.1,
            fontweight=fw,
            color=col,
            bbox=halo,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(["n = 0\n(без перс.)", "n = 5", "n = 10", "n = 20", "n = 40"], fontsize=11.0, color=BLACK)
    ax.set_xlim(-0.18, 5.45)
    ax.set_ylim(35.8, 45.6)
    ax.set_xlabel("Число прошлых выборов пользователя (n)", fontsize=11.2, color=DARK, labelpad=6)
    ax.set_ylabel("Средняя точность (Accuracy, %)", fontsize=11.2, color=DARK)
    ax.set_title("Рост точности с длиной истории (121 польз., ~1 600 диалогов × 5 разбиений)", fontsize=11.3, fontweight="bold", color=BLACK, pad=10)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=10.0, bbox_to_anchor=(0.5, -0.28))

    plt.tight_layout()
    out_path = out_dir / "fig3_depth_scaling.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_fig4_lora_diagnostic(metrics: dict[str, Any], out_dir: Path) -> Path:
    """Plot Experiment 4 LoRA domain-adaptation (n=0) vs user-history (n=20) diagnostic."""
    diag = metrics["lora_diagnostic"]
    models = ["Qwen3-8B", "Gemma-4-E4B"]
    frz = [diag[m]["frozen_icl_acc_pct"] for m in models]
    lz = [diag[m]["lora_zero_acc_pct"] for m in models]
    lo = [diag[m]["lora_own_acc_pct"] for m in models]

    fig, ax = plt.subplots(figsize=(10.4, 4.30))
    gx = np.array([0.0, 1.45])
    w, dx = 0.28, 0.32

    b1 = ax.bar(gx - dx, frz, width=w, color=PALE, edgecolor=BLACK, linewidth=0.9, label="Промптинг с историей (без LoRA)")
    b2 = ax.bar(gx, lz, width=w, color=MID, edgecolor=BLACK, linewidth=0.9, label="LoRA БЕЗ истории (n = 0)")
    b3 = ax.bar(gx + dx, lo, width=w, color=BLACK, edgecolor=BLACK, linewidth=0.9, label="LoRA С историей (n = 20)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.28,
                f"{fmt_ru(h, 1)}%",
                ha="center",
                va="bottom",
                fontsize=11.4,
                fontweight="bold",
                color=BLACK,
            )

    for x0, hf, h0, h20 in zip(gx, frz, lz, lo):
        top = max(h0, h20) + 1.55
        ax.plot([x0, x0, x0 + dx, x0 + dx], [top - 0.32, top, top, top - 0.32], color=BLACK, lw=1.3)
        ax.text(
            x0 + dx / 2.0,
            top + 0.18,
            f"вклад истории (n = 20): +{fmt_ru(h20 - h0, 1)} п.п.",
            ha="center",
            va="bottom",
            fontsize=10.4,
            fontweight="bold",
            color=BLACK,
        )
        ax.annotate(
            f"адаптация\n+{fmt_ru(h0 - hf, 1)} п.п.",
            xy=(x0 - w * 0.52, h0 - 0.4),
            xytext=(x0 - dx - 0.18, (hf + h0) / 2.0 + 1.2),
            ha="center",
            va="center",
            fontsize=9.6,
            color=DARK,
            arrowprops=dict(arrowstyle="->", color=DARK, lw=1.1),
        )

    ax.set_xticks(gx)
    ax.set_xticklabels(models, fontsize=12.6, fontweight="bold", color=BLACK)
    ax.set_xlim(-0.78, 2.08)
    ax.set_ylim(38.0, 53.6)
    ax.set_ylabel("Точность (Accuracy, %)", fontsize=11.6, color=DARK)
    ax.set_title("Разложение прироста LoRA: адаптация к задаче (n = 0) против истории (n = 20)", fontsize=11.8, fontweight="bold", color=BLACK, pad=14)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=10.0, bbox_to_anchor=(0.5, -0.14))

    plt.tight_layout()
    out_path = out_dir / "fig4_lora_diagnostic.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate monochrome B&W experiment figures")
    parser.add_argument("--metrics", default="results/summary_metrics.json", help="Path to summary_metrics.json")
    parser.add_argument("--out-dir", default="figures", help="Directory to write PNG figures")
    args = parser.parse_args()

    configure_style()
    metrics_path = Path(args.metrics)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    saved = [
        plot_fig1_taste_axes(metrics, out_dir),
        plot_fig2_alpha_tradeoff(metrics, out_dir),
        plot_fig3_depth_scaling(metrics, out_dir),
        plot_fig4_lora_diagnostic(metrics, out_dir),
    ]
    for path in saved:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
