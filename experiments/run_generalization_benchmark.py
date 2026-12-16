"""Run the full T-JEPA + SADL generalization benchmark across all remaining T-JEPA datasets.

Datasets evaluated here (3 seeds each, 6 core experiments per dataset = 90 runs):
  - california (CA, Regression, RMSE ↓, D=8, N=20,433)
  - adult      (AD, Binary, Acc ↑, D=14, N=48,842)
  - helena     (HE, Multi-class 100, Acc ↑, D=27, N=65,196)
  - jannis     (JA, Multi-class 4, Acc ↑, D=54, N=83,733)
  - aloi       (AL, Multi-class 1000, Acc ↑, D=128, N=108,000)

Combined with the already-completed 5-seed Higgs (HI) results in results_summary.json,
this script compiles a unified 6-dataset benchmark in:
  - results_generalization.json
  - results_generalization.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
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
from experiments.tjepa_sadl import TJEPAHyperparams, extract_embeddings, pretrain_tjepa

warnings.filterwarnings("ignore", category=UserWarning)

GEN_DIR = ROOT / "results" / "generalization"
PER_RUN_DIR = GEN_DIR / "per_run"

SEEDS = [0, 1, 2]

# Step-budget-balanced (~3,000-4,000 steps) schedule per dataset; SADL recipe identical everywhere.
DATASET_SCHEDULE: dict[str, dict[str, Any]] = {
    "california": {
        "code": "CA",
        "metric_name": "RMSE",
        "direction": "down",
        "batch_size": 256,
        "epochs": 50,
        "warmup": 5,
        "mlp_hidden": 256,
        "xgb_gpu": False,
        "xgb_n_est": 1000,
        "xgb_es": 50,
    },
    "adult": {
        "code": "AD",
        "metric_name": "Accuracy",
        "direction": "up",
        "batch_size": 512,
        "epochs": 40,
        "warmup": 4,
        "mlp_hidden": 256,
        "xgb_gpu": False,
        "xgb_n_est": 1000,
        "xgb_es": 50,
    },
    "helena": {
        "code": "HE",
        "metric_name": "Accuracy",
        "direction": "up",
        "batch_size": 512,
        "epochs": 30,
        "warmup": 3,
        "mlp_hidden": 512,
        "xgb_gpu": True,
        "xgb_n_est": 1000,
        "xgb_es": 50,
    },
    "jannis": {
        "code": "JA",
        "metric_name": "Accuracy",
        "direction": "up",
        "batch_size": 512,
        "epochs": 30,
        "warmup": 3,
        "mlp_hidden": 256,
        "xgb_gpu": False,
        "xgb_n_est": 1000,
        "xgb_es": 50,
    },
    "aloi": {
        "code": "AL",
        "metric_name": "Accuracy",
        "direction": "up",
        "batch_size": 512,
        "epochs": 20,
        "warmup": 2,
        "mlp_hidden": 512,
        "xgb_gpu": True,
        "xgb_n_est": 200,
        "xgb_es": 20,
    },
}

DATASET_ORDER = ["california", "adult", "helena", "jannis", "aloi"]
ALL_6_ORDER = ["higgs", "adult", "california", "jannis", "helena", "aloi"]

EXP_ORDER = [
    ("exp1a_xgboost", "Exp 1A: XGBoost"),
    ("exp1b_mlp_raw", "Exp 1B: MLP Base (Raw)"),
    ("exp2_tjepa_orig", "Exp 2: T-JEPA Original (1.8M)"),
    ("exp3_tjepa_sadl", "Exp 3: T-JEPA + SADL (1.8M)"),
    ("exp4a_tiny_control", "Exp 4A: Tiny Control (67K)"),
    ("exp4b_tiny_sadl", "Exp 4B: Tiny + SADL (67K)"),
]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def run_path(dataset_name: str, exp_id: str, seed: int) -> Path:
    return PER_RUN_DIR / f"{dataset_name}_{exp_id}_seed{seed}.json"


def save_run(record: dict[str, Any]) -> None:
    p = run_path(record["dataset"], record["experiment_id"], record["seed"])
    _atomic_write_text(p, json.dumps(record, indent=2) + "\n")


def make_tjepa_hp(cfg: dict[str, Any], tiny: bool, use_sadl: bool) -> TJEPAHyperparams:
    if tiny:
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
            n_cls_tokens=1,
            batch_size=cfg["batch_size"],
            epochs=cfg["epochs"],
            exp_warmup=cfg["warmup"],
            exp_lr=5e-4,
            use_sadl=use_sadl,
            sadl_demand_reg="visreg",
            sadl_sigreg_weight=0.2,
            sadl_bridge_weight=0.05,
            sadl_sigreg_num_proj=256,
            sadl_visreg_eps=1e-12,
            sadl_pooling="full_tokens",
            sadl_full_batch_size=256,
        )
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
        n_cls_tokens=1,
        batch_size=cfg["batch_size"],
        epochs=cfg["epochs"],
        exp_warmup=cfg["warmup"],
        exp_lr=5e-4,
        use_sadl=use_sadl,
        sadl_demand_reg="visreg",
        sadl_sigreg_weight=0.2,
        sadl_bridge_weight=0.05,
        sadl_sigreg_num_proj=256,
        sadl_visreg_eps=1e-12,
        sadl_pooling="full_tokens",
        sadl_full_batch_size=256,
    )


def _mean_std(vals: list[float | None]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None, None
    arr = np.asarray(clean, dtype=np.float64)
    return float(arr.mean()), (float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)


def aggregate_all_6_datasets() -> dict[str, Any]:
    """Aggregate generalization runs plus the completed 5-seed Higgs runs."""
    all_runs: list[dict[str, Any]] = []

    # 1. Include Higgs core experiments from existing results_summary.json
    higgs_summary_path = ROOT / "results_summary.json"
    if higgs_summary_path.exists():
        higgs_data = json.loads(higgs_summary_path.read_text(encoding="utf-8"))
        core_ids = {k for k, _ in EXP_ORDER}
        for r in higgs_data.get("per_run", []):
            if r["experiment_id"] in core_ids:
                rr = dict(r)
                rr["dataset"] = "higgs"
                rr["task_type"] = "binary_class"
                rr["metric_name"] = "Accuracy"
                rr["direction"] = "up"
                rr["test_primary"] = r["test_accuracy"]
                rr["val_primary"] = r["val_accuracy"]
                all_runs.append(rr)

    # 2. Include all generalization per-run JSONs
    if PER_RUN_DIR.exists():
        for p in sorted(PER_RUN_DIR.glob("*.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            all_runs.append({k: v for k, v in r.items() if k != "pretrain_history"})

    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in all_runs:
        by_key.setdefault((r["dataset"], r["experiment_id"]), []).append(r)

    label_map = dict(EXP_ORDER)
    agg_rows: list[dict[str, Any]] = []

    for ds in ALL_6_ORDER:
        for exp_id, _ in EXP_ORDER:
            runs = sorted(by_key.get((ds, exp_id), []), key=lambda x: x["seed"])
            if not runs:
                continue
            n = len(runs)
            p_m, p_s = _mean_std([r["test_primary"] for r in runs])
            auc_m, auc_s = _mean_std([r.get("test_roc_auc") for r in runs])
            r2_m, r2_s = _mean_std([r.get("test_r2") for r in runs])
            rkp_m, rkp_s = _mean_std([r.get("rankme_pooled") for r in runs])
            rkf_m, rkf_s = _mean_std([r.get("rankme_flat") for r in runs])
            var_m, var_s = _mean_std([r.get("mean_dim_variance") for r in runs])
            dead_m, dead_s = _mean_std([r.get("dead_dim_fraction") for r in runs])
            fz_m, _ = _mean_std([r.get("excitation_energy_flat") for r in runs])
            cos_m, _ = _mean_std([r.get("mean_sample_cosine") for r in runs])
            pt_m, _ = _mean_std([r.get("pretrain_time_sec") for r in runs])
            ds_m, _ = _mean_std([r.get("downstream_time_sec") for r in runs])
            n_col = sum(1 for r in runs if bool(r.get("collapsed", False)))

            agg_rows.append(
                {
                    "dataset": ds,
                    "task_type": runs[0]["task_type"],
                    "metric_name": runs[0]["metric_name"],
                    "direction": runs[0]["direction"],
                    "experiment_id": exp_id,
                    "description": label_map[exp_id],
                    "n_seeds": n,
                    "seeds": [r["seed"] for r in runs],
                    "encoder_params": runs[0].get("encoder_params", 0),
                    "primary_mean": p_m,
                    "primary_std": p_s,
                    "roc_auc_mean": auc_m,
                    "roc_auc_std": auc_s,
                    "r2_mean": r2_m,
                    "r2_std": r2_s,
                    "rankme_pooled_mean": rkp_m,
                    "rankme_pooled_std": rkp_s,
                    "rankme_flat_mean": rkf_m,
                    "rankme_flat_std": rkf_s,
                    "mean_dim_variance_mean": var_m,
                    "mean_dim_variance_std": var_s,
                    "dead_dim_fraction_mean": dead_m,
                    "dead_dim_fraction_std": dead_s,
                    "excitation_energy_flat_mean": fz_m,
                    "mean_sample_cosine_mean": cos_m,
                    "pretrain_time_sec_mean": pt_m,
                    "downstream_time_sec_mean": ds_m,
                    "collapsed_seeds": n_col,
                    "collapse_rate": float(n_col / n),
                }
            )

    payload = {
        "datasets": ALL_6_ORDER,
        "aggregated": agg_rows,
        "per_run": all_runs,
    }
    _atomic_write_text(
        ROOT / "results_generalization.json", json.dumps(payload, indent=2) + "\n"
    )

    csv_fields = [
        "dataset",
        "task_type",
        "metric_name",
        "direction",
        "experiment_id",
        "description",
        "n_seeds",
        "encoder_params",
        "primary_mean",
        "primary_std",
        "roc_auc_mean",
        "roc_auc_std",
        "r2_mean",
        "rankme_pooled_mean",
        "rankme_flat_mean",
        "rankme_flat_std",
        "mean_dim_variance_mean",
        "dead_dim_fraction_mean",
        "excitation_energy_flat_mean",
        "mean_sample_cosine_mean",
        "pretrain_time_sec_mean",
        "downstream_time_sec_mean",
        "collapsed_seeds",
        "collapse_rate",
    ]
    csv_path = ROOT / "results_generalization.csv"
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for row in agg_rows:
            w.writerow({k: row.get(k, "") for k in csv_fields})
    tmp_csv.replace(csv_path)
    return payload


def run_dataset(dataset_name: str, device: torch.device) -> None:
    cfg = DATASET_SCHEDULE[dataset_name]
    data: TabularSplitData = load_tabular_splits(dataset_name)
    mlp_hp = MLPHyperparams(
        hidden_dim=cfg["mlp_hidden"],
        n_hidden=4,
        dropout=0.1,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=512,
        max_epochs=80,
        patience=15,
        embed_adapter="linear_per_feature",
    )

    print(
        f"\n==================== DATASET: {dataset_name.upper()} "
        f"(task={data.task_type}, N_tr={len(data.y_train)}, D={data.D}, K={data.num_classes}, "
        f"epochs={cfg['epochs']}, bs={cfg['batch_size']}) ====================",
        flush=True,
    )

    # 1A: XGBoost
    for seed in SEEDS:
        if run_path(dataset_name, "exp1a_xgboost", seed).exists():
            print(f"[SKIP] {dataset_name} exp1a_xgboost s={seed}", flush=True)
            continue
        res = train_eval_xgboost(
            data.X_train_raw, data.y_train,
            data.X_val_raw, data.y_val,
            data.X_test_raw, data.y_test,
            seed=seed,
            task_type=data.task_type,
            num_classes=data.num_classes,
            majority_class_rate=data.majority_class_rate,
            y_std_scale=data.y_std_scale,
            n_estimators=cfg["xgb_n_est"],
            max_depth=5,
            learning_rate=0.1,
            early_stopping_rounds=cfg["xgb_es"],
            use_gpu=cfg["xgb_gpu"],
        )
        rec = {
            "dataset": dataset_name,
            "task_type": data.task_type,
            "metric_name": cfg["metric_name"],
            "direction": cfg["direction"],
            "experiment_id": "exp1a_xgboost",
            "seed": seed,
            "encoder_params": 0,
            "pretrain_time_sec": 0.0,
            **res,
        }
        save_run(rec)
        aggregate_all_6_datasets()
        print(f"[DONE] {dataset_name} exp1a_xgboost s={seed}: {cfg['metric_name']}={res['test_primary']:.4f}, t={res['downstream_time_sec']:.2f}s", flush=True)

    # 1B: Raw MLP
    for seed in SEEDS:
        if run_path(dataset_name, "exp1b_mlp_raw", seed).exists():
            print(f"[SKIP] {dataset_name} exp1b_mlp_raw s={seed}", flush=True)
            continue
        res = train_eval_mlp(
            data.X_train_raw, data.y_train,
            data.X_val_raw, data.y_val,
            data.X_test_raw, data.y_test,
            hp=mlp_hp,
            seed=seed,
            device=device,
            task_type=data.task_type,
            num_classes=data.num_classes,
            majority_class_rate=data.majority_class_rate,
            y_std_scale=data.y_std_scale,
        )
        rec = {
            "dataset": dataset_name,
            "task_type": data.task_type,
            "metric_name": cfg["metric_name"],
            "direction": cfg["direction"],
            "experiment_id": "exp1b_mlp_raw",
            "seed": seed,
            "encoder_params": 0,
            "pretrain_time_sec": 0.0,
            **res,
        }
        save_run(rec)
        aggregate_all_6_datasets()
        print(f"[DONE] {dataset_name} exp1b_mlp_raw s={seed}: {cfg['metric_name']}={res['test_primary']:.4f}, ep={res['best_epoch']}, t={res['downstream_time_sec']:.1f}s", flush=True)

    # Exp 2, Exp 3, Exp 4A, Exp 4B
    tjepa_specs = [
        ("exp2_tjepa_orig", False, False),
        ("exp3_tjepa_sadl", False, True),
        ("exp4a_tiny_control", True, False),
        ("exp4b_tiny_sadl", True, True),
    ]
    for exp_id, tiny, use_sadl in tjepa_specs:
        hp = make_tjepa_hp(cfg, tiny=tiny, use_sadl=use_sadl)
        for seed in SEEDS:
            if run_path(dataset_name, exp_id, seed).exists():
                print(f"[SKIP] {dataset_name} {exp_id} s={seed}", flush=True)
                continue
            print(f">>> {dataset_name} | {exp_id} | seed={seed} | epochs={hp.epochs} | sadl={use_sadl} <<<", flush=True)
            pt = pretrain_tjepa(
                data.X_train_jepa,
                data.num_features,
                data.cardinalities,
                data.D,
                hp=hp,
                seed=seed,
                device=device,
            )
            Z_tr = extract_embeddings(pt["target_encoder"], data.X_train_jepa, device)
            Z_va = extract_embeddings(pt["target_encoder"], data.X_val_jepa, device)
            Z_te = extract_embeddings(pt["target_encoder"], data.X_test_jepa, device)
            health = compute_representation_health(Z_va)
            ds = train_eval_mlp(
                Z_tr, data.y_train,
                Z_va, data.y_val,
                Z_te, data.y_test,
                hp=mlp_hp,
                seed=seed,
                device=device,
                task_type=data.task_type,
                num_classes=data.num_classes,
                majority_class_rate=data.majority_class_rate,
                y_std_scale=data.y_std_scale,
            )
            rec = {
                "dataset": dataset_name,
                "task_type": data.task_type,
                "metric_name": cfg["metric_name"],
                "direction": cfg["direction"],
                "experiment_id": exp_id,
                "seed": seed,
                "encoder_params": pt["encoder_params"],
                "predictor_params": pt["predictor_params"],
                "pretrain_time_sec": pt["pretrain_time_sec"],
                **ds,
                **health,
                "last_epoch_stats": pt["history"][-1],
                "pretrain_history": pt["history"],
                "hparams": pt["hparams"],
            }
            save_run(rec)
            aggregate_all_6_datasets()
            print(
                f"[DONE] {dataset_name} {exp_id} s={seed}: {cfg['metric_name']}={ds['test_primary']:.4f}, "
                f"rk_p={health['rankme_pooled']:.2f}, rk_f={health['rankme_flat']:.1f}, "
                f"var={health['mean_dim_variance']:.5f}, dead={health['dead_dim_fraction']:.3f}, "
                f"col={ds['collapsed']}, pt={pt['pretrain_time_sec']:.1f}s, ds={ds['downstream_time_sec']:.1f}s",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASET_ORDER)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting 5-Dataset Generalization Benchmark on {device} ===", flush=True)
    for ds in args.datasets:
        run_dataset(ds, device)

    payload = aggregate_all_6_datasets()
    print("\n================ UNIFIED 6-DATASET SUMMARY ================", flush=True)
    for row in payload["aggregated"]:
        scale = 100.0 if row["metric_name"] == "Accuracy" else 1.0
        unit = "%" if row["metric_name"] == "Accuracy" else " RMSE"
        val = f"{row['primary_mean']*scale:.2f} ± {row['primary_std']*scale:.2f}{unit}"
        rk = f"{row['rankme_flat_mean']:.1f}" if row["rankme_flat_mean"] is not None else "-"
        dead = f"{row['dead_dim_fraction_mean']*100:.1f}%" if row["dead_dim_fraction_mean"] is not None else "-"
        print(
            f"{row['dataset']:10s} | {row['experiment_id']:20s} | n={row['n_seeds']} | "
            f"{val:20s} | rk_f={rk:6s} | dead={dead:6s} | col={row['collapsed_seeds']}/{row['n_seeds']}",
            flush=True,
        )
    print("=== ALL 6 DATASETS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
