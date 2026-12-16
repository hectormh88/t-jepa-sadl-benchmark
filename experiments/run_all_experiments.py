"""Run the complete T-JEPA + SADL experimental protocol on Higgs.

Executes:
  - Exp 1A: XGBoost (5 seeds, 100% labels)
  - Exp 1B: Raw MLP without pretraining (5 seeds, 100% labels)
  - Exp 2 : T-JEPA Original (d=128, L=8, 1.81M enc params; 5 seeds)
  - Exp 3 : T-JEPA + SADL (exact same arch/params; 5 seeds)
  - Exp 3b: Ablation — T-JEPA + SADL without [REG] tokens (n_cls_tokens=0; 3 seeds)
  - Exp 3c: Ablation — T-JEPA + VISReg Demand-only without SADL supply bridge (lambda_S=0; 3 seeds)
  - Exp 4A: Tiny T-JEPA Control without SADL (d=32, L=4, 67K enc params; 5 seeds)
  - Exp 4B: Tiny T-JEPA + SADL (67K enc params; 5 seeds)
  - Bonus : 10%-label regime (XGBoost, Raw MLP, T-JEPA+SADL, Tiny T-JEPA+SADL; 5 seeds)

Saves every individual run to results/per_run/, caches pretrained target encoders
for Exp 3 and Exp 4B in checkpoints/, and regenerates results_summary.json and
results_summary.csv in the project root after every run.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.data import TabularSplitData, load_tabular_splits
from experiments.downstream import MLPHyperparams, train_eval_mlp, train_eval_xgboost
from experiments.metrics import compute_representation_health
from experiments.tjepa_sadl import (
    TJEPAHyperparams,
    build_tjepa_models,
    count_trainable_params,
    extract_embeddings,
    pretrain_tjepa,
)

warnings.filterwarnings("ignore", category=UserWarning)

RESULTS_DIR = ROOT / "results"
PER_RUN_DIR = RESULTS_DIR / "per_run"
CKPT_DIR = ROOT / "checkpoints"

MAIN_SEEDS = [0, 1, 2, 3, 4]
ABLATION_SEEDS = [0, 1, 2]
PRETRAIN_EPOCHS = 30
PRETRAIN_WARMUP = 3

MLP_HP = MLPHyperparams(
    hidden_dim=256,
    n_hidden=4,
    dropout=0.1,
    lr=1e-3,
    weight_decay=1e-4,
    batch_size=512,
    max_epochs=80,
    patience=15,
    embed_adapter="linear_per_feature",
)

MLP_HP_10PCT = MLPHyperparams(
    hidden_dim=256,
    n_hidden=4,
    dropout=0.1,
    lr=1e-3,
    weight_decay=1e-4,
    batch_size=256,
    max_epochs=100,
    patience=15,
    embed_adapter="linear_per_feature",
)


def make_std_tjepa_hp(
    use_sadl: bool,
    n_cls_tokens: int = 1,
    bridge_weight: float = 0.05,
    demand_weight: float = 0.2,
    epochs: int = PRETRAIN_EPOCHS,
) -> TJEPAHyperparams:
    return TJEPAHyperparams(
        model_dim_hidden=128,
        model_dim_feedforward=512,
        model_num_layers=8,
        model_num_heads=4,
        model_dropout_prob=0.005,
        pred_embed_dim=64,
        pred_num_layers=4,
        pred_num_heads=4,
        pred_dim_feedforward=256,
        pred_p_dropout=0.005,
        n_cls_tokens=n_cls_tokens,
        batch_size=512,
        epochs=epochs,
        exp_warmup=PRETRAIN_WARMUP,
        exp_lr=5e-4,
        use_sadl=use_sadl,
        sadl_demand_reg="visreg",
        sadl_sigreg_weight=demand_weight,
        sadl_bridge_weight=bridge_weight,
        sadl_sigreg_num_proj=256,
        sadl_visreg_eps=1e-12,
        sadl_pooling="full_tokens",
        sadl_full_batch_size=256,
    )


def make_tiny_tjepa_hp(
    use_sadl: bool,
    n_cls_tokens: int = 1,
    bridge_weight: float = 0.05,
    demand_weight: float = 0.2,
    epochs: int = PRETRAIN_EPOCHS,
) -> TJEPAHyperparams:
    return TJEPAHyperparams(
        model_dim_hidden=32,
        model_dim_feedforward=128,
        model_num_layers=4,
        model_num_heads=2,
        model_dropout_prob=0.005,
        pred_embed_dim=32,
        pred_num_layers=2,
        pred_num_heads=2,
        pred_dim_feedforward=128,
        pred_p_dropout=0.005,
        n_cls_tokens=n_cls_tokens,
        batch_size=512,
        epochs=epochs,
        exp_warmup=PRETRAIN_WARMUP,
        exp_lr=5e-4,
        use_sadl=use_sadl,
        sadl_demand_reg="visreg",
        sadl_sigreg_weight=demand_weight,
        sadl_bridge_weight=bridge_weight,
        sadl_sigreg_num_proj=256,
        sadl_visreg_eps=1e-12,
        sadl_pooling="full_tokens",
        sadl_full_batch_size=256,
    )


EXPERIMENT_ORDER = [
    ("exp1a_xgboost", "Exp 1A: XGBoost (Raw, 100% labels)"),
    ("exp1b_mlp_raw", "Exp 1B: MLP sin preentrenamiento (Raw, 100% labels)"),
    ("exp2_tjepa_orig", "Exp 2: T-JEPA Original (1.81M params, sin SADL)"),
    ("exp3_tjepa_sadl", "Exp 3: T-JEPA + SADL (1.81M params, mismo tamaño)"),
    ("exp3b_tjepa_sadl_noreg", "Exp 3b (Ablación): T-JEPA + SADL sin [REG]"),
    ("exp3c_tjepa_donly_nobridge", "Exp 3c (Ablación): T-JEPA + VISReg sin puente SADL (λ_S=0)"),
    ("exp4a_tiny_control", "Exp 4A: T-JEPA Diminuto Control (67K params, sin SADL)"),
    ("exp4b_tiny_sadl", "Exp 4B: T-JEPA Diminuto + SADL (67K params)"),
    ("bonus_xgb_10pct", "Bonus (10% etiquetas): XGBoost"),
    ("bonus_mlp_raw_10pct", "Bonus (10% etiquetas): MLP sin preentrenamiento"),
    ("bonus_tjepa_sadl_10pct", "Bonus (10% etiquetas): MLP + T-JEPA + SADL (1.81M)"),
    ("bonus_tiny_sadl_10pct", "Bonus (10% etiquetas): MLP + T-JEPA Diminuto + SADL (67K)"),
]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def run_file_path(exp_id: str, seed: int) -> Path:
    return PER_RUN_DIR / f"{exp_id}_seed{seed}.json"


def save_run(record: dict[str, Any]) -> None:
    path = run_file_path(record["experiment_id"], record["seed"])
    _atomic_write_text(path, json.dumps(record, indent=2) + "\n")


def load_all_runs() -> list[dict[str, Any]]:
    if not PER_RUN_DIR.exists():
        return []
    runs = []
    for p in sorted(PER_RUN_DIR.glob("*.json")):
        runs.append(json.loads(p.read_text(encoding="utf-8")))
    return runs


def aggregate_and_save_summaries() -> dict[str, Any]:
    """Build results_summary.json and results_summary.csv from all completed runs."""
    runs = load_all_runs()
    by_exp: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_exp.setdefault(r["experiment_id"], []).append(r)

    label_map = dict(EXPERIMENT_ORDER)
    agg_list = []

    def _mean_std(vals: list[float | None]) -> tuple[float | None, float | None]:
        clean = [float(v) for v in vals if v is not None]
        if not clean:
            return None, None
        arr = np.asarray(clean, dtype=np.float64)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        return mean, std

    for exp_id, desc in EXPERIMENT_ORDER:
        exp_runs = sorted(by_exp.get(exp_id, []), key=lambda x: x["seed"])
        if not exp_runs:
            continue
        n_seeds = len(exp_runs)
        acc_m, acc_s = _mean_std([r["test_accuracy"] for r in exp_runs])
        auc_m, auc_s = _mean_std([r["test_roc_auc"] for r in exp_runs])
        val_acc_m, val_acc_s = _mean_std([r["val_accuracy"] for r in exp_runs])
        rk_pool_m, rk_pool_s = _mean_std([r.get("rankme_pooled") for r in exp_runs])
        rk_pool_c_m, rk_pool_c_s = _mean_std([r.get("rankme_pooled_centered") for r in exp_runs])
        rk_flat_m, rk_flat_s = _mean_std([r.get("rankme_flat") for r in exp_runs])
        var_m, var_s = _mean_std([r.get("mean_dim_variance") for r in exp_runs])
        dead_m, dead_s = _mean_std([r.get("dead_dim_fraction") for r in exp_runs])
        fz_m, fz_s = _mean_std([r.get("excitation_energy_flat") for r in exp_runs])
        cos_m, cos_s = _mean_std([r.get("mean_sample_cosine") for r in exp_runs])
        pt_m, pt_s = _mean_std([r.get("pretrain_time_sec") for r in exp_runs])
        ds_m, ds_s = _mean_std([r.get("downstream_time_sec") for r in exp_runs])
        n_collapsed = sum(1 for r in exp_runs if r["test_accuracy"] < 0.55)
        enc_params = exp_runs[0].get("encoder_params", 0)

        agg_list.append(
            {
                "experiment_id": exp_id,
                "description": label_map.get(exp_id, exp_id),
                "n_seeds": n_seeds,
                "seeds": [r["seed"] for r in exp_runs],
                "label_fraction": exp_runs[0].get("label_fraction", 1.0),
                "encoder_params": enc_params,
                "accuracy_mean": acc_m,
                "accuracy_std": acc_s,
                "roc_auc_mean": auc_m,
                "roc_auc_std": auc_s,
                "val_accuracy_mean": val_acc_m,
                "val_accuracy_std": val_acc_s,
                "rankme_pooled_mean": rk_pool_m,
                "rankme_pooled_std": rk_pool_s,
                "rankme_pooled_centered_mean": rk_pool_c_m,
                "rankme_pooled_centered_std": rk_pool_c_s,
                "rankme_flat_mean": rk_flat_m,
                "rankme_flat_std": rk_flat_s,
                "mean_dim_variance_mean": var_m,
                "mean_dim_variance_std": var_s,
                "dead_dim_fraction_mean": dead_m,
                "dead_dim_fraction_std": dead_s,
                "excitation_energy_flat_mean": fz_m,
                "excitation_energy_flat_std": fz_s,
                "mean_sample_cosine_mean": cos_m,
                "mean_sample_cosine_std": cos_s,
                "pretrain_time_sec_mean": pt_m,
                "pretrain_time_sec_std": pt_s,
                "downstream_time_sec_mean": ds_m,
                "downstream_time_sec_std": ds_s,
                "collapsed_seeds": n_collapsed,
                "collapse_rate": float(n_collapsed / n_seeds),
            }
        )

    # Compact per-run records (omit full epoch history from top-level CSV; keep in JSON)
    summary_payload = {
        "dataset": "higgs",
        "split_file": "data_splits/higgs_split.npz",
        "pretrain_epochs": PRETRAIN_EPOCHS,
        "aggregated": agg_list,
        "per_run": [
            {k: v for k, v in r.items() if k != "pretrain_history"} for r in runs
        ],
    }
    _atomic_write_text(
        ROOT / "results_summary.json", json.dumps(summary_payload, indent=2) + "\n"
    )

    # Write flat CSV (both aggregated table and per-run table)
    csv_fields = [
        "row_type",
        "experiment_id",
        "description",
        "seed",
        "n_seeds",
        "label_fraction",
        "encoder_params",
        "accuracy",
        "accuracy_std",
        "roc_auc",
        "roc_auc_std",
        "rankme_pooled",
        "rankme_pooled_std",
        "rankme_flat",
        "rankme_flat_std",
        "mean_dim_variance",
        "mean_dim_variance_std",
        "dead_dim_fraction",
        "excitation_energy_flat",
        "mean_sample_cosine",
        "pretrain_time_sec",
        "downstream_time_sec",
        "collapsed_seeds",
        "collapse_rate",
    ]
    csv_path = ROOT / "results_summary.csv"
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for a in agg_list:
            writer.writerow(
                {
                    "row_type": "summary",
                    "experiment_id": a["experiment_id"],
                    "description": a["description"],
                    "seed": "all",
                    "n_seeds": a["n_seeds"],
                    "label_fraction": a["label_fraction"],
                    "encoder_params": a["encoder_params"],
                    "accuracy": a["accuracy_mean"],
                    "accuracy_std": a["accuracy_std"],
                    "roc_auc": a["roc_auc_mean"],
                    "roc_auc_std": a["roc_auc_std"],
                    "rankme_pooled": a["rankme_pooled_mean"],
                    "rankme_pooled_std": a["rankme_pooled_std"],
                    "rankme_flat": a["rankme_flat_mean"],
                    "rankme_flat_std": a["rankme_flat_std"],
                    "mean_dim_variance": a["mean_dim_variance_mean"],
                    "mean_dim_variance_std": a["mean_dim_variance_std"],
                    "dead_dim_fraction": a["dead_dim_fraction_mean"],
                    "excitation_energy_flat": a["excitation_energy_flat_mean"],
                    "mean_sample_cosine": a["mean_sample_cosine_mean"],
                    "pretrain_time_sec": a["pretrain_time_sec_mean"],
                    "downstream_time_sec": a["downstream_time_sec_mean"],
                    "collapsed_seeds": a["collapsed_seeds"],
                    "collapse_rate": a["collapse_rate"],
                }
            )
        for exp_id, desc in EXPERIMENT_ORDER:
            for r in sorted(by_exp.get(exp_id, []), key=lambda x: x["seed"]):
                writer.writerow(
                    {
                        "row_type": "per_seed",
                        "experiment_id": r["experiment_id"],
                        "description": desc,
                        "seed": r["seed"],
                        "n_seeds": 1,
                        "label_fraction": r.get("label_fraction", 1.0),
                        "encoder_params": r.get("encoder_params", 0),
                        "accuracy": r["test_accuracy"],
                        "accuracy_std": "",
                        "roc_auc": r["test_roc_auc"],
                        "roc_auc_std": "",
                        "rankme_pooled": r.get("rankme_pooled", ""),
                        "rankme_pooled_std": "",
                        "rankme_flat": r.get("rankme_flat", ""),
                        "rankme_flat_std": "",
                        "mean_dim_variance": r.get("mean_dim_variance", ""),
                        "mean_dim_variance_std": "",
                        "dead_dim_fraction": r.get("dead_dim_fraction", ""),
                        "excitation_energy_flat": r.get("excitation_energy_flat", ""),
                        "mean_sample_cosine": r.get("mean_sample_cosine", ""),
                        "pretrain_time_sec": r.get("pretrain_time_sec", 0.0),
                        "downstream_time_sec": r.get("downstream_time_sec", 0.0),
                        "collapsed_seeds": int(r["test_accuracy"] < 0.55),
                        "collapse_rate": float(r["test_accuracy"] < 0.55),
                    }
                )
    tmp_csv.replace(csv_path)
    return summary_payload


def run_tjepa_experiment(
    exp_id: str,
    hp: TJEPAHyperparams,
    seeds: list[int],
    data: TabularSplitData,
    device: torch.device,
    save_ckpt: bool = False,
) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        ckpt_path = CKPT_DIR / f"{exp_id}_seed{seed}_target_encoder.pt"
        if run_file_path(exp_id, seed).exists() and (not save_ckpt or ckpt_path.exists()):
            print(f"[SKIP] {exp_id} seed={seed} already completed.", flush=True)
            continue

        print(f"\n>>> Running {exp_id} | seed={seed} | epochs={hp.epochs} | use_sadl={hp.use_sadl} <<<", flush=True)
        pt = pretrain_tjepa(
            data.X_train_jepa,
            data.num_features,
            data.cardinalities,
            data.D,
            hp=hp,
            seed=seed,
            device=device,
        )
        if save_ckpt:
            torch.save(pt["target_encoder"].state_dict(), ckpt_path)

        Z_tr = extract_embeddings(pt["target_encoder"], data.X_train_jepa, device)
        Z_va = extract_embeddings(pt["target_encoder"], data.X_val_jepa, device)
        Z_te = extract_embeddings(pt["target_encoder"], data.X_test_jepa, device)
        health = compute_representation_health(Z_va)

        ds = train_eval_mlp(
            Z_tr, data.y_train, Z_va, data.y_val, Z_te, data.y_test,
            hp=MLP_HP, seed=seed, device=device,
        )

        record = {
            "experiment_id": exp_id,
            "seed": seed,
            "label_fraction": 1.0,
            "encoder_params": pt["encoder_params"],
            "predictor_params": pt["predictor_params"],
            "pretrain_time_sec": pt["pretrain_time_sec"],
            "downstream_time_sec": ds["downstream_time_sec"],
            "val_accuracy": ds["val_accuracy"],
            "val_roc_auc": ds["val_roc_auc"],
            "test_accuracy": ds["test_accuracy"],
            "test_roc_auc": ds["test_roc_auc"],
            "collapsed": ds["collapsed"],
            "best_epoch": ds["best_epoch"],
            "mlp_params": ds["mlp_params"],
            **health,
            "last_epoch_stats": pt["history"][-1],
            "pretrain_history": pt["history"],
            "hparams": pt["hparams"],
        }
        save_run(record)
        aggregate_and_save_summaries()
        print(
            f"[DONE] {exp_id} s={seed}: acc={ds['test_accuracy']:.4f}, auc={ds['test_roc_auc']:.4f}, "
            f"rankme_pool={health['rankme_pooled']:.2f}, rankme_flat={health['rankme_flat']:.2f}, "
            f"var={health['mean_dim_variance']:.5f}, dead={health['dead_dim_fraction']:.3f}, "
            f"pt={pt['pretrain_time_sec']:.1f}s, ds={ds['downstream_time_sec']:.1f}s",
            flush=True,
        )


def run_bonus_from_ckpt(
    exp_id: str,
    source_exp_id: str,
    hp: TJEPAHyperparams,
    seeds: list[int],
    data: TabularSplitData,
    device: torch.device,
) -> None:
    idx10 = data.train_10pct_local_idx
    X_tr_10 = data.X_train_jepa[idx10]
    y_tr_10 = data.y_train[idx10]

    for seed in seeds:
        if run_file_path(exp_id, seed).exists():
            print(f"[SKIP] {exp_id} seed={seed} already completed.", flush=True)
            continue

        ckpt_path = CKPT_DIR / f"{source_exp_id}_seed{seed}_target_encoder.pt"
        src_run = json.loads(run_file_path(source_exp_id, seed).read_text(encoding="utf-8"))

        _, target_encoder, _ = build_tjepa_models(
            hp=hp,
            num_features=data.num_features,
            cardinalities=data.cardinalities,
            D=data.D,
            device=device,
        )
        target_encoder.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

        Z_tr_10 = extract_embeddings(target_encoder, X_tr_10, device)
        Z_va = extract_embeddings(target_encoder, data.X_val_jepa, device)
        Z_te = extract_embeddings(target_encoder, data.X_test_jepa, device)

        ds = train_eval_mlp(
            Z_tr_10, y_tr_10, Z_va, data.y_val, Z_te, data.y_test,
            hp=MLP_HP_10PCT, seed=seed, device=device,
        )
        record = {
            "experiment_id": exp_id,
            "seed": seed,
            "label_fraction": 0.1,
            "source_pretrain_exp": source_exp_id,
            "encoder_params": src_run["encoder_params"],
            "pretrain_time_sec": src_run["pretrain_time_sec"],
            "downstream_time_sec": ds["downstream_time_sec"],
            "val_accuracy": ds["val_accuracy"],
            "val_roc_auc": ds["val_roc_auc"],
            "test_accuracy": ds["test_accuracy"],
            "test_roc_auc": ds["test_roc_auc"],
            "collapsed": ds["collapsed"],
            "best_epoch": ds["best_epoch"],
            "rankme_pooled": src_run["rankme_pooled"],
            "rankme_pooled_centered": src_run["rankme_pooled_centered"],
            "rankme_flat": src_run["rankme_flat"],
            "rankme_flat_centered": src_run["rankme_flat_centered"],
            "mean_dim_variance": src_run["mean_dim_variance"],
            "dead_dim_fraction": src_run["dead_dim_fraction"],
            "excitation_energy_flat": src_run["excitation_energy_flat"],
            "mean_sample_cosine": src_run["mean_sample_cosine"],
        }
        save_run(record)
        aggregate_and_save_summaries()
        print(
            f"[DONE] {exp_id} s={seed}: acc={ds['test_accuracy']:.4f}, auc={ds['test_roc_auc']:.4f}, "
            f"ds={ds['downstream_time_sec']:.1f}s",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of experiment IDs to run.")
    args = parser.parse_args()
    selected = set(args.only) if args.only else None

    def should_run(exp_id: str) -> bool:
        return selected is None or exp_id in selected

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting Full T-JEPA + SADL Protocol on Higgs ({device}) ===", flush=True)
    data = load_tabular_splits("higgs")
    print(
        f"Higgs split: train={len(data.y_train)}, val={len(data.y_val)}, "
        f"test={len(data.y_test)}, train_10pct={len(data.train_10pct_local_idx)}",
        flush=True,
    )

    # --- Experiment 1A: XGBoost (100% labels) ---
    if should_run("exp1a_xgboost"):
        for seed in MAIN_SEEDS:
            if run_file_path("exp1a_xgboost", seed).exists():
                print(f"[SKIP] exp1a_xgboost seed={seed}", flush=True)
                continue
            res = train_eval_xgboost(
                data.X_train_raw, data.y_train,
                data.X_val_raw, data.y_val,
                data.X_test_raw, data.y_test,
                seed=seed, n_estimators=1000, max_depth=5, learning_rate=0.1,
                early_stopping_rounds=50,
            )
            record = {
                "experiment_id": "exp1a_xgboost",
                "seed": seed,
                "label_fraction": 1.0,
                "encoder_params": 0,
                "pretrain_time_sec": 0.0,
                **res,
            }
            save_run(record)
            aggregate_and_save_summaries()
            print(f"[DONE] exp1a_xgboost s={seed}: acc={res['test_accuracy']:.4f}, auc={res['test_roc_auc']:.4f}, t={res['downstream_time_sec']:.2f}s", flush=True)

    # --- Experiment 1B: Raw MLP without pretraining (100% labels) ---
    if should_run("exp1b_mlp_raw"):
        for seed in MAIN_SEEDS:
            if run_file_path("exp1b_mlp_raw", seed).exists():
                print(f"[SKIP] exp1b_mlp_raw seed={seed}", flush=True)
                continue
            res = train_eval_mlp(
                data.X_train_raw, data.y_train,
                data.X_val_raw, data.y_val,
                data.X_test_raw, data.y_test,
                hp=MLP_HP, seed=seed, device=device,
            )
            record = {
                "experiment_id": "exp1b_mlp_raw",
                "seed": seed,
                "label_fraction": 1.0,
                "encoder_params": 0,
                "pretrain_time_sec": 0.0,
                **res,
            }
            save_run(record)
            aggregate_and_save_summaries()
            print(f"[DONE] exp1b_mlp_raw s={seed}: acc={res['test_accuracy']:.4f}, auc={res['test_roc_auc']:.4f}, t={res['downstream_time_sec']:.1f}s", flush=True)

    # --- Experiment 2: T-JEPA Original (1.81M params, no SADL) ---
    if should_run("exp2_tjepa_orig"):
        run_tjepa_experiment(
            "exp2_tjepa_orig",
            make_std_tjepa_hp(use_sadl=False),
            MAIN_SEEDS,
            data,
            device,
            save_ckpt=False,
        )

    # --- Experiment 3: T-JEPA + SADL (1.81M params, pure A/B test) ---
    if should_run("exp3_tjepa_sadl"):
        run_tjepa_experiment(
            "exp3_tjepa_sadl",
            make_std_tjepa_hp(use_sadl=True, n_cls_tokens=1, bridge_weight=0.05, demand_weight=0.2),
            MAIN_SEEDS,
            data,
            device,
            save_ckpt=True,
        )

    # --- Experiment 3b: Ablation — T-JEPA + SADL without [REG] tokens ---
    if should_run("exp3b_tjepa_sadl_noreg"):
        run_tjepa_experiment(
            "exp3b_tjepa_sadl_noreg",
            make_std_tjepa_hp(use_sadl=True, n_cls_tokens=0, bridge_weight=0.05, demand_weight=0.2),
            ABLATION_SEEDS,
            data,
            device,
            save_ckpt=False,
        )

    # --- Experiment 3c: Ablation — Demand Regularizer only (lambda_S = 0, no SADL bridge) ---
    if should_run("exp3c_tjepa_donly_nobridge"):
        run_tjepa_experiment(
            "exp3c_tjepa_donly_nobridge",
            make_std_tjepa_hp(use_sadl=True, n_cls_tokens=1, bridge_weight=0.0, demand_weight=0.2),
            ABLATION_SEEDS,
            data,
            device,
            save_ckpt=False,
        )

    # --- Experiment 4A: Tiny T-JEPA Control without SADL (67K params) ---
    if should_run("exp4a_tiny_control"):
        run_tjepa_experiment(
            "exp4a_tiny_control",
            make_tiny_tjepa_hp(use_sadl=False),
            MAIN_SEEDS,
            data,
            device,
            save_ckpt=False,
        )

    # --- Experiment 4B: Tiny T-JEPA + SADL (67K params) ---
    if should_run("exp4b_tiny_sadl"):
        run_tjepa_experiment(
            "exp4b_tiny_sadl",
            make_tiny_tjepa_hp(use_sadl=True, n_cls_tokens=1, bridge_weight=0.05, demand_weight=0.2),
            MAIN_SEEDS,
            data,
            device,
            save_ckpt=True,
        )

    # --- Bonus Experiment: 10% Labels Regime ---
    idx10 = data.train_10pct_local_idx
    X_tr_raw_10 = data.X_train_raw[idx10]
    y_tr_10 = data.y_train[idx10]

    if should_run("bonus_xgb_10pct"):
        for seed in MAIN_SEEDS:
            if run_file_path("bonus_xgb_10pct", seed).exists():
                print(f"[SKIP] bonus_xgb_10pct seed={seed}", flush=True)
                continue
            res = train_eval_xgboost(
                X_tr_raw_10, y_tr_10,
                data.X_val_raw, data.y_val,
                data.X_test_raw, data.y_test,
                seed=seed, n_estimators=1000, max_depth=5, learning_rate=0.1,
                early_stopping_rounds=50,
            )
            record = {
                "experiment_id": "bonus_xgb_10pct",
                "seed": seed,
                "label_fraction": 0.1,
                "encoder_params": 0,
                "pretrain_time_sec": 0.0,
                **res,
            }
            save_run(record)
            aggregate_and_save_summaries()
            print(f"[DONE] bonus_xgb_10pct s={seed}: acc={res['test_accuracy']:.4f}, auc={res['test_roc_auc']:.4f}", flush=True)

    if should_run("bonus_mlp_raw_10pct"):
        for seed in MAIN_SEEDS:
            if run_file_path("bonus_mlp_raw_10pct", seed).exists():
                print(f"[SKIP] bonus_mlp_raw_10pct seed={seed}", flush=True)
                continue
            res = train_eval_mlp(
                X_tr_raw_10, y_tr_10,
                data.X_val_raw, data.y_val,
                data.X_test_raw, data.y_test,
                hp=MLP_HP_10PCT, seed=seed, device=device,
            )
            record = {
                "experiment_id": "bonus_mlp_raw_10pct",
                "seed": seed,
                "label_fraction": 0.1,
                "encoder_params": 0,
                "pretrain_time_sec": 0.0,
                **res,
            }
            save_run(record)
            aggregate_and_save_summaries()
            print(f"[DONE] bonus_mlp_raw_10pct s={seed}: acc={res['test_accuracy']:.4f}, auc={res['test_roc_auc']:.4f}", flush=True)

    if should_run("bonus_tjepa_sadl_10pct"):
        run_bonus_from_ckpt(
            "bonus_tjepa_sadl_10pct",
            "exp3_tjepa_sadl",
            make_std_tjepa_hp(use_sadl=True),
            MAIN_SEEDS,
            data,
            device,
        )

    if should_run("bonus_tiny_sadl_10pct"):
        run_bonus_from_ckpt(
            "bonus_tiny_sadl_10pct",
            "exp4b_tiny_sadl",
            make_tiny_tjepa_hp(use_sadl=True),
            MAIN_SEEDS,
            data,
            device,
        )

    summary = aggregate_and_save_summaries()
    print("\n================ FINAL AGGREGATED SUMMARY ================", flush=True)
    for row in summary["aggregated"]:
        acc = f"{row['accuracy_mean']*100:.2f} ± {row['accuracy_std']*100:.2f}%"
        auc = f"{row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f}"
        rk = f"{row['rankme_flat_mean']:.1f}" if row["rankme_flat_mean"] is not None else "-"
        print(
            f"{row['experiment_id']:28s} | n={row['n_seeds']} | acc={acc:16s} | auc={auc:15s} | "
            f"rankme_flat={rk:6s} | col={row['collapsed_seeds']}/{row['n_seeds']}",
            flush=True,
        )
    print("=== ALL EXPERIMENTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
