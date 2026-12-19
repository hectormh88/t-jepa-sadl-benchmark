"""Generate English 6-dataset Phase 2 comparison & mechanistic diagnostic figures."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
P2_DIR = ROOT / "results" / "phase2_360jepa"
FIG_DIR = ROOT / "results" / "figures"

# Ordered by T/d = (D + 1) / 128 to highlight the stability phase transition
DATASET_META = [
    ("california", "California\n(RMSE ↓, D=8)", 9 / 128, False, 0.36, 0.50),
    ("adult", "Adult\n(Acc ↑, D=14)", 15 / 128, True, 84.0, 88.2),
    ("helena", "Helena\n(Acc ↑, 100-cls, D=27)", 28 / 128, True, 34.5, 38.0),
    ("higgs", "Higgs\n(Acc ↑, D=28)", 29 / 128, True, 69.5, 73.6),
    ("jannis", "Jannis\n(Acc ↑, 4-cls, D=54)", 55 / 128, True, 65.0, 74.0),
    ("aloi", "ALOI\n(Acc ↑, 1000-cls, D=128)", 129 / 128, True, 35.0, 118.0),
]


def _load_p1_paired(ds: str) -> dict[str, float]:
    pat = (
        str(ROOT / "results" / "per_run" / "exp3_tjepa_sadl_seed[012].json")
        if ds == "higgs"
        else str(
            ROOT
            / "results"
            / "generalization"
            / "per_run"
            / f"{ds}_exp3_tjepa_sadl_seed[012].json"
        )
    )
    runs = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(pat))]
    vals = [r.get("test_primary", r.get("test_accuracy")) for r in runs]
    deads = [r["dead_dim_fraction"] for r in runs]
    rks = [r["rankme_flat"] for r in runs]
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)),
        "dead": float(np.mean(deads)),
        "rk": float(np.mean(rks)),
    }


def make_6dataset_figure(
    agg: dict[tuple[str, str], dict], p1_ref: dict[str, dict]
) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=180)
    fig.subplots_adjust(
        hspace=0.42, wspace=0.25, top=0.84, bottom=0.08, left=0.06, right=0.98
    )
    fig.suptitle(
        "Phase 2 (6 Datasets, 3 Paired Seeds): T-JEPA + SADL (Phase 1) vs. 360°-JEPA-C Recipes",
        fontsize=14,
        fontweight="bold",
        y=0.968,
    )
    fig.text(
        0.5,
        0.925,
        "Datasets sorted by T/d = (D+1)/128 · P2A (Target LN+L1) wins 5/6 and cuts variance on 6/6 · P2B (+Visible 0.5) excels when T/d ≤ 0.25",
        ha="center",
        fontsize=10.2,
        color="#333333",
    )

    c_p1 = "#4C78A8"
    c_p2a = "#2A9D8F"
    c_p2b = "#E76F51"
    c_xgb = "#1D3557"
    c_mlp = "#6C757D"

    for idx, (ds, title, td, is_acc, ymin, ymax) in enumerate(DATASET_META):
        ax = axes[idx // 3, idx % 3]
        p1 = _load_p1_paired(ds)
        a = agg[(ds, "p2a_ln_l1")]
        b = agg[(ds, "p2b_ln_l1_vis")]
        scale = 100.0 if is_acc else 1.0

        means = [p1["mean"] * scale, a["primary_mean"] * scale, b["primary_mean"] * scale]
        stds = [p1["std"] * scale, a["primary_std"] * scale, b["primary_std"] * scale]
        deads = [
            p1["dead"] * 100,
            a["dead_dim_fraction_mean"] * 100,
            b["dead_dim_fraction_mean"] * 100,
        ]
        labels = ["Phase 1\nExp 3\n(MSE)", "P2A\nLN + L1\n(vis=0)", "P2B\nLN + L1\n(vis=0.5)"]
        x = np.arange(3)
        bars = ax.bar(
            x,
            means,
            yerr=stds,
            capsize=5,
            width=0.56,
            color=[c_p1, c_p2a, c_p2b],
            edgecolor="#222222",
            linewidth=0.85,
            error_kw=dict(ecolor="#222222", lw=1.2),
        )

        xgb = p1_ref[f"{ds}:exp1a_xgboost"]["primary_mean"] * scale
        mlp = p1_ref[f"{ds}:exp1b_mlp_raw"]["primary_mean"] * scale
        fmt = "{:.2f}%" if is_acc else "{:.3f}"
        ax.axhline(xgb, color=c_xgb, ls="--", lw=1.4, label=f"XGBoost ({fmt.format(xgb)})")
        ax.axhline(mlp, color=c_mlp, ls=":", lw=1.4, label=f"Raw MLP ({fmt.format(mlp)})")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel("Test Accuracy (%) ↑" if is_acc else "Test RMSE ↓ (lower is better)")
        zone = "T/d ≤ 0.25" if td <= 0.25 else "T/d ≥ 0.43"
        ax.set_title(f"{title}  [T/d={td:.2f} · {zone}]", fontsize=10.6)
        ax.grid(axis="y", alpha=0.25)

        loc = "upper right" if ds == "california" else "lower left"
        ax.legend(loc=loc, fontsize=8.0, framealpha=0.92)

        span = ymax - ymin
        for bar, m, s, d in zip(bars, means, stds, deads):
            val_str = f"{m:.2f}%" if is_acc else f"{m:.3f}"
            extra = f"\n(dead {d:.0f}%)" if d >= 1.0 else ""
            y_pos = m + s + 0.025 * span
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                val_str + extra,
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.84, pad=1.0),
            )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "phase2_6datasets_comparison.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def make_diagnostics_figure(
    agg: dict[tuple[str, str], dict], p1_ref: dict[str, dict]
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=180)
    fig.subplots_adjust(
        hspace=0.38, wspace=0.26, top=0.90, bottom=0.09, left=0.07, right=0.97
    )
    fig.suptitle(
        "Phase 2 — Mechanistic Diagnostics: T/d Transition, Variance Reduction & Failure Modes (57 Runs)",
        fontsize=13.5,
        fontweight="bold",
        y=0.965,
    )

    c_p1 = "#4C78A8"
    c_p2a = "#2A9D8F"
    c_p2b = "#E76F51"
    c_soft = "#F4A261"
    c_p2d = "#9B5DE5"
    c_bad = "#B56576"

    ds_names = ["CA", "AD", "HE", "HI", "JA", "AL"]
    tds = [m[2] for m in DATASET_META]
    p2a_gains, p2b_gains = [], []
    p2a_stds_rel = []
    p1_deads, p2a_deads, p2b_deads = [], [], []

    for ds, _, _, is_acc, _, _ in DATASET_META:
        p1 = _load_p1_paired(ds)
        a = agg[(ds, "p2a_ln_l1")]
        b = agg[(ds, "p2b_ln_l1_vis")]
        scale = 100.0
        da = (a["primary_mean"] - p1["mean"]) * scale if is_acc else (p1["mean"] - a["primary_mean"]) * scale
        db = (b["primary_mean"] - p1["mean"]) * scale if is_acc else (p1["mean"] - b["primary_mean"]) * scale
        p2a_gains.append(da)
        p2b_gains.append(db)
        p2a_stds_rel.append(a["primary_std"] / max(p1["std"], 1e-9))
        p1_deads.append(p1["dead"] * 100)
        p2a_deads.append(a["dead_dim_fraction_mean"] * 100)
        p2b_deads.append(b["dead_dim_fraction_mean"] * 100)

    # Panel A: T/d transition curve
    ax = axes[0, 0]
    x = np.arange(len(ds_names))
    w = 0.35
    ax.axvspan(-0.5, 3.5, color="#2A9D8F", alpha=0.08, label="Visible-safe zone (T/d ≤ 0.25)")
    ax.axvspan(3.5, 5.5, color="#E76F51", alpha=0.08, label="Boundary/sparse zone (T/d ≥ 0.43)")
    b1 = ax.bar(x - w / 2, p2a_gains, width=w, color=c_p2a, edgecolor="#222", lw=0.8, label="P2A: Target LN + L1")
    b2 = ax.bar(x + w / 2, p2b_gains, width=w, color=c_p2b, edgecolor="#222", lw=0.8, label="P2B: LN + L1 + Visible (0.5)")
    ax.axhline(0, color="#222222", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(T/d={t:.2f})" for n, t in zip(ds_names, tds)], fontsize=8.8)
    ax.set_ylim(-10.5, 11.5)
    ax.set_ylabel("Gain vs. Phase 1 Exp 3 (pp or −ΔRMSE×100)")
    ax.set_title("A. Sharp T/d Phase Transition: Universal P2A vs. Regime-Dependent P2B")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92, ncol=2)
    for gi, grp in enumerate((b1, b2)):
        for bar in grp:
            v = bar.get_height()
            off = 0.35 if v >= 0 else -0.40
            va = "bottom" if v >= 0 else "top"
            dx = -0.05 if gi == 0 else 0.05
            ax.text(
                bar.get_x() + bar.get_width() / 2 + dx,
                v + off,
                f"{v:+.2f}",
                ha="center",
                va=va,
                fontsize=7.3,
                fontweight="bold",
            )

    # Panel B: Relative seed std reduction across 6/6 datasets
    ax = axes[0, 1]
    reduction_pct = [(1.0 - r) * 100.0 for r in p2a_stds_rel]
    bars_r = ax.bar(x, reduction_pct, width=0.55, color=c_p2a, edgecolor="#222", lw=0.85)
    ax.axhline(0, color="#222222", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(ds_names, fontsize=9.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Cross-Seed Std Reduction vs. Phase 1 (%) ↑")
    ax.set_title("B. P2A (Target LN + L1) Reduces Seed Variance on 6/6 Datasets")
    ax.grid(axis="y", alpha=0.25)
    for bar, pct in zip(bars_r, reduction_pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            pct + 2.2,
            f"−{pct:.0f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )

    # Panel C: Higgs ablation ladder
    ax = axes[1, 0]
    p1_hi = _load_p1_paired("higgs")
    hi_labels = [
        "Phase 1\nExp 3",
        "P2V\nMSE+Vis\n(s0)",
        "P2A\nLN+L1\n(v=0)",
        "P2B-Soft\nLN+L1\n(v=0.15)",
        "P2B\nLN+L1\n(v=0.5)",
        "P2C\n+Norm\nClip",
        "P2D-Cl\nProtot.\n(360-P)",
    ]
    hi_means = [
        p1_hi["mean"] * 100,
        agg[("higgs", "p2v_mse_vis")]["primary_mean"] * 100,
        agg[("higgs", "p2a_ln_l1")]["primary_mean"] * 100,
        agg[("higgs", "p2b_soft_vis15")]["primary_mean"] * 100,
        agg[("higgs", "p2b_ln_l1_vis")]["primary_mean"] * 100,
        agg[("higgs", "p2c_ln_l1_vis_opt")]["primary_mean"] * 100,
        agg[("higgs", "p2d_proto_clean")]["primary_mean"] * 100,
    ]
    hi_stds = [
        p1_hi["std"] * 100,
        0.0,
        agg[("higgs", "p2a_ln_l1")]["primary_std"] * 100,
        agg[("higgs", "p2b_soft_vis15")]["primary_std"] * 100,
        agg[("higgs", "p2b_ln_l1_vis")]["primary_std"] * 100,
        0.0,
        0.0,
    ]
    x3 = np.arange(len(hi_labels))
    bars3 = ax.bar(
        x3,
        hi_means,
        yerr=hi_stds,
        capsize=4,
        width=0.62,
        color=[c_p1, c_bad, c_p2a, c_soft, c_p2b, "#D62828", c_p2d],
        edgecolor="#222",
        lw=0.8,
        error_kw=dict(ecolor="#222", lw=1.1),
    )
    xgb_hi = p1_ref["higgs:exp1a_xgboost"]["primary_mean"] * 100
    ax.axhline(xgb_hi, color="#1D3557", ls="--", lw=1.3, label=f"XGBoost ({xgb_hi:.2f}%)")
    ax.axhline(52.86, color="#888", ls="-.", lw=1.0, label="Majority class (52.86%)")
    ax.set_xticks(x3)
    ax.set_xticklabels(hi_labels, fontsize=8.0)
    ax.set_ylim(48, 77.2)
    ax.set_ylabel("Test Accuracy (%) ↑")
    ax.set_title("C. Higgs — Visible Dose-Response & Failure Modes (NormClip / Prototypes)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.2, framealpha=0.92)
    for bar, m, s in zip(bars3, hi_means, hi_stds):
        y_pos = m + s + (0.85 if m > 70 else 0.55)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{m:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8),
        )

    # Panel D: Dead dimension fraction across 6 datasets
    ax = axes[1, 1]
    w3 = 0.26
    ax.bar(x - w3, p1_deads, width=w3, color=c_p1, edgecolor="#222", lw=0.75, label="Phase 1 Exp 3 (MSE)")
    ax.bar(x, p2a_deads, width=w3, color=c_p2a, edgecolor="#222", lw=0.75, label="P2A (Target LN + L1)")
    ax.bar(x + w3, p2b_deads, width=w3, color=c_p2b, edgecolor="#222", lw=0.75, label="P2B (+ Visible 0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(T/d={t:.2f})" for n, t in zip(ds_names, tds)], fontsize=8.8)
    ax.set_ylim(0, 72)
    ax.set_ylabel("Dead Dimensions (%) ↓ (lower is better)")
    ax.set_title("D. Representation Health: Dead Dimensions Across 6 Datasets")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    for xi, d1, da, db in zip(x, p1_deads, p2a_deads, p2b_deads):
        for off, val in [(-w3, d1), (0.0, da), (w3, db)]:
            if val >= 0.5:
                ax.text(
                    xi + off,
                    val + 1.2,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.7),
                )
            elif xi <= 3 and off == 0.0:
                ax.text(xi, 1.5, "0%", ha="center", va="bottom", fontsize=7.6, color="#2A9D8F", fontweight="bold")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "phase2_360jepa_diagnostics.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    p2 = json.loads((P2_DIR / "results_phase2_360jepa.json").read_text(encoding="utf-8"))
    agg = {(r["benchmark"], r["variant_id"]): r for r in p2["aggregated"]}
    p1_ref = p2["phase1_baselines"]

    p_main = make_6dataset_figure(agg, p1_ref)
    p_diag = make_diagnostics_figure(agg, p1_ref)
    print(f"Saved {p_main}")
    print(f"Saved {p_diag}")


if __name__ == "__main__":
    main()
