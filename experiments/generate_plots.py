"""Generate summary and diagnostic plots from results_summary.json and per-run logs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"
PER_RUN_DIR = ROOT / "results" / "per_run"


def load_summary() -> dict:
    return json.loads((ROOT / "results_summary.json").read_text(encoding="utf-8"))


def load_histories(exp_id: str, seeds: list[int]) -> list[list[dict]]:
    hists = []
    for s in seeds:
        p = PER_RUN_DIR / f"{exp_id}_seed{s}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            if "pretrain_history" in d:
                hists.append(d["pretrain_history"])
    return hists


def plot_benchmark_comparison(summary: dict) -> Path:
    agg = {r["experiment_id"]: r for r in summary["aggregated"]}

    main_items = [
        ("exp1a_xgboost", "Exp 1A\nXGBoost", "#2C3E50"),
        ("exp1b_mlp_raw", "Exp 1B\nMLP Base", "#7F8C8D"),
        ("exp2_tjepa_orig", "Exp 2\nT-JEPA Orig\n(1.81M)", "#C0392B"),
        ("exp3c_tjepa_donly_nobridge", "Exp 3c\nSolo Demanda\n(λ_S=0)", "#E67E22"),
        ("exp3_tjepa_sadl", "Exp 3\nT-JEPA+SADL\n(1.81M)", "#27AE60"),
        ("exp3b_tjepa_sadl_noreg", "Exp 3b\n+SADL\nsin [REG]", "#16A085"),
        ("exp4a_tiny_control", "Exp 4A\nTiny Ctrl\n(67K)", "#D35400"),
        ("exp4b_tiny_sadl", "Exp 4B\nTiny+SADL\n(67K)", "#2980B9"),
    ]

    bonus_items = [
        ("bonus_xgb_10pct", "XGBoost\n(10%)", "#2C3E50"),
        ("bonus_mlp_raw_10pct", "MLP Base\n(10%)", "#7F8C8D"),
        ("bonus_tjepa_sadl_10pct", "T-JEPA+SADL\n1.81M (10%)", "#27AE60"),
        ("bonus_tiny_sadl_10pct", "Tiny+SADL\n67K (10%)", "#2980B9"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [2.2, 1.0]})

    # Left: 100% labels Accuracy
    x1 = np.arange(len(main_items))
    means1 = [agg[k]["accuracy_mean"] * 100 for k, _, _ in main_items]
    stds1 = [agg[k]["accuracy_std"] * 100 for k, _, _ in main_items]
    colors1 = [c for _, _, c in main_items]
    labels1 = [lbl for _, lbl, _ in main_items]

    bars1 = ax1.bar(x1, means1, yerr=stds1, capsize=4, color=colors1, alpha=0.9, edgecolor="black", linewidth=0.7)
    ax1.axhline(agg["exp1a_xgboost"]["accuracy_mean"] * 100, color="#2C3E50", linestyle="--", linewidth=1.2, alpha=0.7, label="XGBoost (72.53%)")
    ax1.axhline(agg["exp1b_mlp_raw"]["accuracy_mean"] * 100, color="#7F8C8D", linestyle=":", linewidth=1.3, alpha=0.8, label="MLP Base (70.67%)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels1, fontsize=8.8)
    ax1.set_ylim(48, 76.5)
    ax1.set_ylabel("Test Accuracy (%)", fontsize=11, fontweight="bold")
    ax1.set_title("Higgs (100% Etiquetas) — Accuracy en Test (Media ± DE)", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=9)

    for bar, m, s, (k, _, _) in zip(bars1, means1, stds1, main_items):
        auc = agg[k]["roc_auc_mean"]
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            m + s + 0.55,
            f"{m:.2f}%\n(AUC {auc:.3f})",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )

    # Right: Bonus 10% labels Accuracy
    x2 = np.arange(len(bonus_items))
    means2 = [agg[k]["accuracy_mean"] * 100 for k, _, _ in bonus_items]
    stds2 = [agg[k]["accuracy_std"] * 100 for k, _, _ in bonus_items]
    colors2 = [c for _, _, c in bonus_items]
    labels2 = [lbl for _, lbl, _ in bonus_items]

    bars2 = ax2.bar(x2, means2, yerr=stds2, capsize=4, color=colors2, alpha=0.9, edgecolor="black", linewidth=0.7)
    ax2.axhline(agg["bonus_xgb_10pct"]["accuracy_mean"] * 100, color="#2C3E50", linestyle="--", linewidth=1.2, alpha=0.7)
    ax2.axhline(agg["bonus_mlp_raw_10pct"]["accuracy_mean"] * 100, color="#7F8C8D", linestyle=":", linewidth=1.3, alpha=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, fontsize=8.8)
    ax2.set_ylim(55, 74.5)
    ax2.set_ylabel("Test Accuracy (%)", fontsize=11, fontweight="bold")
    ax2.set_title("Bonus: Régimen 10% Etiquetas\n(Preentrenamiento 100% sin etiquetas)", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, m, s, (k, _, _) in zip(bars2, means2, stds2, bonus_items):
        auc = agg[k]["roc_auc_mean"]
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            m + s + 0.45,
            f"{m:.2f}%\n(AUC {auc:.3f})",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    fig.tight_layout()
    out = FIG_DIR / "higgs_benchmark_comparison.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_sadl_dynamics(summary: dict) -> Path:
    agg = {r["experiment_id"]: r for r in summary["aggregated"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4))

    # Left: Supply k vs Demand q across epochs for Exp 3, Exp 3c (no bridge), Exp 4B (Tiny+SADL)
    curves = [
        ("exp3_tjepa_sadl", [0, 1, 2, 3, 4], "Exp 3: T-JEPA+SADL (1.81M)", "#27AE60"),
        ("exp4b_tiny_sadl", [0, 1, 2, 3, 4], "Exp 4B: Tiny+SADL (67K)", "#2980B9"),
        ("exp3c_tjepa_donly_nobridge", [0, 1, 2], "Exp 3c: Solo Demanda (λ_S=0)", "#E67E22"),
    ]
    for exp_id, seeds, label, color in curves:
        hists = load_histories(exp_id, seeds)
        epochs = np.array([h["epoch"] for h in hists[0]])
        k_arr = np.array([[h["supply_k"] for h in run] for run in hists])
        q_arr = np.array([[h["demand_q"] for h in run] for run in hists])
        k_m, k_s = k_arr.mean(axis=0), k_arr.std(axis=0)
        q_m = q_arr.mean(axis=0)
        ax1.plot(epochs, k_m, color=color, linewidth=2.2, label=f"{label} — Supply $k$")
        ax1.fill_between(epochs, k_m - k_s, k_m + k_s, color=color, alpha=0.16)
        ax1.plot(epochs, q_m, color=color, linewidth=1.4, linestyle="--", alpha=0.8, label=f"{label} — Demand $q$")

    ax1.set_xlabel("Época de Preentrenamiento", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Capacidad Normalizada ($k, q \\in [0, 1]$)", fontsize=11, fontweight="bold")
    ax1.set_title("Dinámica Oferta ($k$) vs Demanda ($q$) durante Preentrenamiento", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.34), fontsize=8.0, ncol=1, framealpha=0.95)

    # Right: Representation Health — RankMe (flat) and Dead Dim Fraction
    health_items = [
        ("exp2_tjepa_orig", "Exp 2\nT-JEPA\nOrig", "#C0392B"),
        ("exp3c_tjepa_donly_nobridge", "Exp 3c\nSolo Dem.\n(λ_S=0)", "#E67E22"),
        ("exp3_tjepa_sadl", "Exp 3\nT-JEPA\n+SADL", "#27AE60"),
        ("exp3b_tjepa_sadl_noreg", "Exp 3b\n+SADL\nsin [REG]", "#16A085"),
        ("exp4a_tiny_control", "Exp 4A\nTiny\nCtrl", "#D35400"),
        ("exp4b_tiny_sadl", "Exp 4B\nTiny\n+SADL", "#2980B9"),
    ]
    x = np.arange(len(health_items))
    w = 0.38
    rk_vals = [agg[k]["rankme_flat_mean"] for k, _, _ in health_items]
    rk_stds = [agg[k]["rankme_flat_std"] for k, _, _ in health_items]
    dead_vals = [agg[k]["dead_dim_fraction_mean"] * 100 for k, _, _ in health_items]
    labels = [lbl for _, lbl, _ in health_items]

    b1 = ax2.bar(x - w / 2, rk_vals, width=w, yerr=rk_stds, capsize=3, color="#2E86C1", alpha=0.9, edgecolor="black", linewidth=0.7, label="RankMe (flat) ↑")
    ax2_twin = ax2.twinx()
    b2 = ax2_twin.bar(x + w / 2, dead_vals, width=w, color="#E74C3C", alpha=0.78, edgecolor="black", linewidth=0.7, label="Dims Muertas (%) ↓")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("RankMe (Effective Rank, flat) ↑", fontsize=10.5, fontweight="bold", color="#2E86C1")
    ax2_twin.set_ylabel("Dimensiones Muertas (%) ↓", fontsize=10.5, fontweight="bold", color="#C0392B")
    ax2.set_ylim(0, 115)
    ax2_twin.set_ylim(0, 108)
    ax2.set_title("Salud Interna de Embeddings en Validación (Anti-Colapso)", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    for bar, v, s in zip(b1, rk_vals, rk_stds):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + s + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, color="#1B4F72", fontweight="bold")
    for bar, v in zip(b2, dead_vals):
        ax2_twin.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#922B21", fontweight="bold")

    lines1, labels1_l = ax2.get_legend_handles_labels()
    lines2, labels2_l = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1_l + labels2_l, loc="upper right", fontsize=8.8)

    fig.tight_layout()
    out = FIG_DIR / "sadl_collapse_dynamics.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = load_summary()
    p1 = plot_benchmark_comparison(summary)
    p2 = plot_sadl_dynamics(summary)
    print(f"Generated figures:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
