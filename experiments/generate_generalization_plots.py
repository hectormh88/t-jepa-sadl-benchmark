"""Generate 6-dataset generalization performance and anti-collapse figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"


def load_gen() -> dict:
    return json.loads((ROOT / "results_generalization.json").read_text(encoding="utf-8"))


def plot_6dataset_grid(data: dict) -> Path:
    agg = {(r["dataset"], r["experiment_id"]): r for r in data["aggregated"]}

    datasets = [
        ("higgs", "Higgs (HI — Binaria, D=28, 5 sem.)", 100.0, "Acc (%)", "up", (48, 76.5)),
        ("adult", "Adult (AD — Binaria, D=14, 3 sem.)", 100.0, "Acc (%)", "up", (70, 91.0)),
        ("california", "California (CA — Regresión, D=8, 3 sem.)", 1.0, "RMSE ↓", "down", (0.30, 1.15)),
        ("jannis", "Jannis (JA — 4 clases, D=54, 3 sem.)", 100.0, "Acc (%)", "up", (50, 76.5)),
        ("helena", "Helena (HE — 100 clases, D=27, 3 sem.)", 100.0, "Acc (%)", "up", (20, 41.5)),
        ("aloi", "ALOI (AL — 1000 clases, D=128, 3 sem.)", 100.0, "Acc (%)", "up", (0, 112.0)),
    ]

    exps = [
        ("exp1a_xgboost", "XGB", "#2C3E50"),
        ("exp1b_mlp_raw", "MLP\nBase", "#7F8C8D"),
        ("exp2_tjepa_orig", "T-JEPA\nOrig", "#C0392B"),
        ("exp3_tjepa_sadl", "T-JEPA\n+SADL", "#27AE60"),
        ("exp4a_tiny_control", "Tiny\nCtrl", "#D35400"),
        ("exp4b_tiny_sadl", "Tiny\n+SADL", "#2980B9"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    axes = axes.ravel()

    for ax, (ds, title, scale, ylabel, direction, ylim) in zip(axes, datasets):
        x = np.arange(len(exps))
        means = [agg[(ds, e)]["primary_mean"] * scale for e, _, _ in exps]
        stds = [agg[(ds, e)]["primary_std"] * scale for e, _, _ in exps]
        colors = [c for _, _, c in exps]
        labels = [l for _, l, _ in exps]

        bars = ax.bar(x, means, yerr=stds, capsize=3.5, color=colors, alpha=0.9, edgecolor="black", linewidth=0.7)
        xgb_v = agg[(ds, "exp1a_xgboost")]["primary_mean"] * scale
        mlp_v = agg[(ds, "exp1b_mlp_raw")]["primary_mean"] * scale
        ax.axhline(xgb_v, color="#2C3E50", linestyle="--", linewidth=1.1, alpha=0.7)
        ax.axhline(mlp_v, color="#7F8C8D", linestyle=":", linewidth=1.2, alpha=0.8)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        span = ylim[1] - ylim[0]
        for bar, m, s in zip(bars, means, stds):
            txt = f"{m:.2f}%" if scale == 100.0 else f"{m:.2f}"
            y_pos = min(ylim[1] - 0.06 * span, m + s + 0.02 * span)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    fig.suptitle(
        "Generalización de T-JEPA + SADL en los 6 Datasets Oficiales de T-JEPA (Receta Unificada sin Ajuste por Dataset)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out = FIG_DIR / "generalization_6datasets_performance.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_6dataset_health(data: dict) -> Path:
    agg = {(r["dataset"], r["experiment_id"]): r for r in data["aggregated"]}
    datasets = ["higgs", "adult", "california", "jannis", "helena", "aloi"]
    ds_labels = ["Higgs\n(D=28)", "Adult\n(D=14)", "Calif.\n(D=8)", "Jannis\n(D=54)", "Helena\n(D=27)", "ALOI\n(D=128)"]

    x = np.arange(len(datasets))
    w = 0.20

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4))

    # Left: Dead Dimensions (%) across all 6 datasets
    series = [
        ("exp2_tjepa_orig", "Exp 2: T-JEPA Orig (1.8M)", "#C0392B", -1.5 * w),
        ("exp3_tjepa_sadl", "Exp 3: T-JEPA + SADL (1.8M)", "#27AE60", -0.5 * w),
        ("exp4a_tiny_control", "Exp 4A: Tiny Ctrl (67K)", "#D35400", 0.5 * w),
        ("exp4b_tiny_sadl", "Exp 4B: Tiny + SADL (67K)", "#2980B9", 1.5 * w),
    ]
    for exp_id, lbl, col, offset in series:
        vals = [agg[(ds, exp_id)]["dead_dim_fraction_mean"] * 100 for ds in datasets]
        bars = ax1.bar(x + offset, vals, width=w, color=col, alpha=0.9, edgecolor="black", linewidth=0.6, label=lbl)
        for bar, v in zip(bars, vals):
            if v >= 5 or exp_id == "exp3_tjepa_sadl":
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_labels, fontsize=9.2)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Dimensiones Muertas (%) ↓", fontsize=10.5, fontweight="bold")
    ax1.set_title("Dimensiones Muertas en Embeddings de Validación (6 Datasets)", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.3, ncol=2)

    # Right: RankMe (flat, log scale) across all 6 datasets
    for exp_id, lbl, col, offset in series:
        vals = [agg[(ds, exp_id)]["rankme_flat_mean"] for ds in datasets]
        bars = ax2.bar(x + offset, vals, width=w, color=col, alpha=0.9, edgecolor="black", linewidth=0.6, label=lbl)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.07, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ds_labels, fontsize=9.2)
    ax2.set_ylim(0.8, 380)
    ax2.set_ylabel("RankMe (Effective Rank, flat — escala log) ↑", fontsize=10.5, fontweight="bold")
    ax2.set_title("Rango Efectivo (RankMe) de Embeddings (6 Datasets)", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.0, ncol=2)

    fig.tight_layout()
    out = FIG_DIR / "generalization_6datasets_health.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = load_gen()
    p1 = plot_6dataset_grid(data)
    p2 = plot_6dataset_health(data)
    print(f"Generated:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
