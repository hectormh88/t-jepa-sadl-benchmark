"""Phase 2 Experimental Runner: 360-JEPA-inspired objectives on T-JEPA + SADL.

Clean 1-variable-at-a-time ablation ladder (all using identical fixed splits,
identical T-JEPA encoder architecture, identical SADL VISReg + Capacity Bridge
weights lambda_D=0.2, lambda_S=0.05, and identical downstream MLP evaluator):

  Baseline (Phase 1): exp3_tjepa_sadl   (MSE, raw target, masked-only, 1x pred LR, value clip)
  Step 1 (p2a):       p2a_ln_l1         + Parameter-free target F.layer_norm + L1 loss (360-JEPA-C core)
  Step 2 (p2b):       p2b_ln_l1_vis     + Visible context token supervision (context_weight=0.5)
  Step 3 (p2c):       p2c_ln_l1_vis_opt + Predictor 2x LR + global L2 grad norm clipping (1.0)
  Step 4 (p2d):       p2d_proto_vis     + Swap continuous L1 -> Centered Prototype CE (360-JEPA-P)
  Optional (p2e):     p2e_hybrid_vis    + Hybrid continuous L1 + 0.5*Prototype CE + visible + opt

Saves every run atomically to `results/phase2_360jepa/per_run/` and compiles
`results/phase2_360jepa/results_phase2_360jepa.{json,csv}`. Never modifies Phase 1 outputs.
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
from experiments.downstream import MLPHyperparams, train_eval_mlp
from experiments.metrics import compute_representation_health
from experiments.tjepa_360_phase2 import (
    Phase2Hyperparams,
    extract_embeddings,
    pretrain_tjepa_phase2,
)

warnings.filterwarnings("ignore", category=UserWarning)

P2_DIR = ROOT / "results" / "phase2_360jepa"
PER_RUN_DIR = P2_DIR / "per_run"

# Exact schedules matching Phase 1 (run_all_experiments.py & run_generalization_benchmark.py)
BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "higgs": {
        "dataset": "higgs",
        "tiny": False,
        "code": "HI",
        "metric_name": "Accuracy",
        "direction": "up",
        "batch_size": 512,
        "epochs": 30,
        "warmup": 3,
        "mlp_hidden": 256,
        "baseline_exp": "exp3_tjepa_sadl",
    },
    "adult": {
        "dataset": "adult",
        "tiny": False,
        "code": "AD",
        "metric_name": "Accuracy",
        "direction": "up",
        "batch_size": 512,
        "epochs": 40,
        "warmup": 4,
        "mlp_hidden": 256,
        "baseline_exp": "exp3_tjepa_sadl",
    },
    "california": {
        "dataset": "california",
        "tiny": False,
        "code": "CA",
        "metric_name": "RMSE",
        "direction": "down",
        "batch_size": 256,
        "epochs": 50,
        "warmup": 5,
        "mlp_hidden": 256,
        "baseline_exp": "exp3_tjepa_sadl",
    },
    "jannis": {
        "dataset": "jannis",
        "tiny": False,
        "code": "JA",
        "metric_name": "Accuracy",
        "direction": "up",
        "batch_size": 512,
        "epochs": 30,
        "warmup": 3,
        "mlp_hidden": 256,
        "baseline_exp": "exp3_tjepa_sadl",
    },
    "helena": {
        "dataset": "helena",
        "tiny": False,
        "code": "HE",
        "metric_name": "Accuracy",
        "direction": "up",
        "batch_size": 512,
        "epochs": 30,
        "warmup": 3,
        "mlp_hidden": 512,
        "baseline_exp": "exp3_tjepa_sadl",
    },
    "aloi": {
        "dataset": "aloi",
        "tiny": False,
        "code": "AL",
        "metric_name": "Accuracy",
        "direction": "up",
        "batch_size": 512,
        "epochs": 20,
        "warmup": 2,
        "mlp_hidden": 512,
        "baseline_exp": "exp3_tjepa_sadl",
    },
    "aloi_tiny": {
        "dataset": "aloi",
        "tiny": True,
        "code": "AL-Tiny",
        "metric_name": "Accuracy",
        "direction": "up",
        "batch_size": 512,
        "epochs": 20,
        "warmup": 2,
        "mlp_hidden": 512,
        "baseline_exp": "exp4b_tiny_sadl",
    },
}

VARIANT_SPECS: list[tuple[str, str, dict[str, Any]]] = [
    (
        "p2v_mse_vis",
        "P2V: MSE + Visible (0.5) only",
        dict(
            jepa_objective="mse",
            context_weight=0.5,
            predictor_lr_mult=1.0,
            grad_clip_mode="value_enc",
        ),
    ),
    (
        "p2a_ln_l1",
        "P2A: Target LN + L1 (360-JEPA-C core)",
        dict(
            jepa_objective="ln_l1",
            context_weight=0.0,
            predictor_lr_mult=1.0,
            grad_clip_mode="value_enc",
        ),
    ),
    (
        "p2b_soft_vis15",
        "P2B-Soft: Target LN + L1 + Soft Visible (0.15)",
        dict(
            jepa_objective="ln_l1",
            context_weight=0.15,
            predictor_lr_mult=1.0,
            grad_clip_mode="value_enc",
        ),
    ),
    (
        "p2b_ln_l1_vis",
        "P2B: Target LN + L1 + Visible (0.5)",
        dict(
            jepa_objective="ln_l1",
            context_weight=0.5,
            predictor_lr_mult=1.0,
            grad_clip_mode="value_enc",
        ),
    ),
    (
        "p2c_ln_l1_vis_opt",
        "P2C: LN+L1+Vis + 2x Pred LR + NormClip",
        dict(
            jepa_objective="ln_l1",
            context_weight=0.5,
            predictor_lr_mult=2.0,
            grad_clip_mode="norm_all",
        ),
    ),
    (
        "p2d_proto_vis",
        "P2D: Prototype CE + Vis + Opt (360-JEPA-P)",
        dict(
            jepa_objective="patch_ce",
            context_weight=0.5,
            predictor_lr_mult=2.0,
            grad_clip_mode="norm_all",
            proto_center_momentum=0.95,
            proto_teacher_temp=0.04,
            proto_student_temp=0.1,
            proto_normalize_by_logk=True,
            proto_target_ln=True,
        ),
    ),
    (
        "p2d_proto_clean",
        "P2D-Clean: Prototype CE + Vis (1x LR, ValueClip)",
        dict(
            jepa_objective="patch_ce",
            context_weight=0.5,
            predictor_lr_mult=1.0,
            grad_clip_mode="value_enc",
            proto_center_momentum=0.95,
            proto_teacher_temp=0.04,
            proto_student_temp=0.1,
            proto_normalize_by_logk=True,
            proto_target_ln=True,
        ),
    ),
    (
        "p2e_hybrid_vis",
        "P2E: Hybrid (L1 + 0.5*Proto CE) + Vis (Clean)",
        dict(
            jepa_objective="hybrid_l1_ce",
            context_weight=0.5,
            predictor_lr_mult=1.0,
            grad_clip_mode="value_enc",
            proto_center_momentum=0.95,
            proto_teacher_temp=0.04,
            proto_student_temp=0.1,
            proto_normalize_by_logk=True,
            proto_target_ln=True,
            hybrid_ce_weight=0.5,
        ),
    ),
]

DEFAULT_VARIANTS = [
    "p2v_mse_vis",
    "p2a_ln_l1",
    "p2b_ln_l1_vis",
    "p2d_proto_clean",
]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def run_path(bench_key: str, variant_id: str, seed: int) -> Path:
    return PER_RUN_DIR / f"{bench_key}_{variant_id}_seed{seed}.json"


def save_run(record: dict[str, Any]) -> None:
    p = run_path(record["benchmark"], record["variant_id"], record["seed"])
    _atomic_write_text(p, json.dumps(record, indent=2) + "\n")


def make_phase2_hp(spec: dict[str, Any], variant_kwargs: dict[str, Any]) -> Phase2Hyperparams:
    tiny = bool(spec["tiny"])
    base_kwargs = dict(
        model_dim_hidden=32 if tiny else 128,
        model_dim_feedforward=128 if tiny else 512,
        model_num_layers=4 if tiny else 8,
        model_num_heads=2 if tiny else 4,
        model_dropout_prob=0.005,
        pred_embed_dim=32 if tiny else 64,
        pred_num_layers=2 if tiny else 4,
        pred_num_heads=2 if tiny else 4,
        pred_dim_feedforward=128 if tiny else 256,
        pred_p_dropout=0.005,
        n_cls_tokens=1,
        batch_size=spec["batch_size"],
        epochs=spec["epochs"],
        exp_warmup=spec["warmup"],
        exp_lr=5e-4,
        use_sadl=True,
        sadl_demand_reg="visreg",
        sadl_sigreg_weight=0.2,
        sadl_bridge_weight=0.05,
        sadl_sigreg_num_proj=256,
        sadl_visreg_eps=1e-12,
        sadl_pooling="full_tokens",
        sadl_full_batch_size=256,
        proto_num=256 if tiny else 1024,
    )
    base_kwargs.update(variant_kwargs)
    return Phase2Hyperparams(**base_kwargs)


def _mean_std(vals: list[float | None]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None, None
    arr = np.asarray(clean, dtype=np.float64)
    return float(arr.mean()), (float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)


def _load_phase1_baselines() -> dict[str, dict[str, Any]]:
    """Load Phase 1 reference metrics (XGB, Raw MLP, Exp 2, Exp 3, Exp 4B) without altering them."""
    gen_path = ROOT / "results_generalization.json"
    if not gen_path.exists():
        return {}
    data = json.loads(gen_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for row in data.get("aggregated", []):
        out[f"{row['dataset']}:{row['experiment_id']}"] = row
    return out


def aggregate_phase2() -> dict[str, Any]:
    all_runs: list[dict[str, Any]] = []
    if PER_RUN_DIR.exists():
        for p in sorted(PER_RUN_DIR.glob("*.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            all_runs.append({k: v for k, v in r.items() if k != "pretrain_history"})

    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in all_runs:
        by_key.setdefault((r["benchmark"], r["variant_id"]), []).append(r)

    desc_map = {vid: desc for vid, desc, _ in VARIANT_SPECS}
    agg_rows: list[dict[str, Any]] = []

    for bkey in BENCHMARK_SPECS:
        for vid, _, _ in VARIANT_SPECS:
            runs = sorted(by_key.get((bkey, vid), []), key=lambda x: x["seed"])
            if not runs:
                continue
            n = len(runs)
            p_m, p_s = _mean_std([r["test_primary"] for r in runs])
            auc_m, auc_s = _mean_std([r.get("test_roc_auc") for r in runs])
            r2_m, r2_s = _mean_std([r.get("test_r2") for r in runs])
            rkp_m, _ = _mean_std([r.get("rankme_pooled") for r in runs])
            rkf_m, rkf_s = _mean_std([r.get("rankme_flat") for r in runs])
            var_m, _ = _mean_std([r.get("mean_dim_variance") for r in runs])
            dead_m, dead_s = _mean_std([r.get("dead_dim_fraction") for r in runs])
            cos_m, _ = _mean_std([r.get("mean_sample_cosine") for r in runs])
            pt_m, _ = _mean_std([r.get("pretrain_time_sec") for r in runs])
            ds_m, _ = _mean_std([r.get("downstream_time_sec") for r in runs])
            n_col = sum(1 for r in runs if bool(r.get("collapsed", False)))

            agg_rows.append(
                {
                    "benchmark": bkey,
                    "dataset": runs[0]["dataset"],
                    "tiny": runs[0]["tiny"],
                    "metric_name": runs[0]["metric_name"],
                    "direction": runs[0]["direction"],
                    "variant_id": vid,
                    "description": desc_map.get(vid, vid),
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
                    "rankme_flat_mean": rkf_m,
                    "rankme_flat_std": rkf_s,
                    "mean_dim_variance_mean": var_m,
                    "dead_dim_fraction_mean": dead_m,
                    "dead_dim_fraction_std": dead_s,
                    "mean_sample_cosine_mean": cos_m,
                    "pretrain_time_sec_mean": pt_m,
                    "downstream_time_sec_mean": ds_m,
                    "collapsed_seeds": n_col,
                    "collapse_rate": float(n_col / n),
                }
            )

    payload = {
        "phase1_baselines": _load_phase1_baselines(),
        "aggregated": agg_rows,
        "per_run": all_runs,
    }
    _atomic_write_text(
        P2_DIR / "results_phase2_360jepa.json", json.dumps(payload, indent=2) + "\n"
    )

    csv_fields = [
        "benchmark",
        "dataset",
        "tiny",
        "metric_name",
        "direction",
        "variant_id",
        "description",
        "n_seeds",
        "encoder_params",
        "primary_mean",
        "primary_std",
        "roc_auc_mean",
        "r2_mean",
        "rankme_pooled_mean",
        "rankme_flat_mean",
        "dead_dim_fraction_mean",
        "mean_sample_cosine_mean",
        "pretrain_time_sec_mean",
        "downstream_time_sec_mean",
        "collapsed_seeds",
    ]
    csv_path = P2_DIR / "results_phase2_360jepa.csv"
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for row in agg_rows:
            w.writerow({k: row.get(k, "") for k in csv_fields})
    tmp_csv.replace(csv_path)
    return payload


def run_benchmark(
    bench_key: str,
    variant_ids: list[str],
    seeds: list[int],
    device: torch.device,
) -> None:
    spec = BENCHMARK_SPECS[bench_key]
    data: TabularSplitData = load_tabular_splits(spec["dataset"])
    mlp_hp = MLPHyperparams(
        hidden_dim=spec["mlp_hidden"],
        n_hidden=4,
        dropout=0.1,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=512,
        max_epochs=80,
        patience=15,
        embed_adapter="linear_per_feature",
    )
    variant_map = {vid: (desc, kw) for vid, desc, kw in VARIANT_SPECS}

    print(
        f"\n==================== PHASE 2: {bench_key.upper()} "
        f"(ds={spec['dataset']}, tiny={spec['tiny']}, D={data.D}, K={data.num_classes}, "
        f"ep={spec['epochs']}, bs={spec['batch_size']}) ====================",
        flush=True,
    )

    for vid in variant_ids:
        desc, vkw = variant_map[vid]
        hp = make_phase2_hp(spec, vkw)
        for seed in seeds:
            if run_path(bench_key, vid, seed).exists():
                print(f"[SKIP] {bench_key} {vid} s={seed}", flush=True)
                continue
            print(f">>> {bench_key} | {vid} ({desc}) | seed={seed} <<<", flush=True)
            pt = pretrain_tjepa_phase2(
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
                Z_tr,
                data.y_train,
                Z_va,
                data.y_val,
                Z_te,
                data.y_test,
                hp=mlp_hp,
                seed=seed,
                device=device,
                task_type=data.task_type,
                num_classes=data.num_classes,
                majority_class_rate=data.majority_class_rate,
                y_std_scale=data.y_std_scale,
            )
            rec = {
                "benchmark": bench_key,
                "dataset": spec["dataset"],
                "tiny": spec["tiny"],
                "task_type": data.task_type,
                "metric_name": spec["metric_name"],
                "direction": spec["direction"],
                "variant_id": vid,
                "description": desc,
                "seed": seed,
                "encoder_params": pt["encoder_params"],
                "predictor_params": pt["predictor_params"],
                "proto_params": pt["proto_params"],
                "pretrain_time_sec": pt["pretrain_time_sec"],
                **ds,
                **health,
                "last_epoch_stats": pt["history"][-1],
                "pretrain_history": pt["history"],
                "hparams": pt["hparams"],
            }
            save_run(rec)
            aggregate_phase2()
            scale = 100.0 if spec["metric_name"] == "Accuracy" else 1.0
            unit = "%" if spec["metric_name"] == "Accuracy" else ""
            auc_str = f" auc={ds['test_roc_auc']:.4f}" if ds.get("test_roc_auc") is not None else ""
            ent = pt["history"][-1].get("proto_norm_entropy")
            ent_str = f" ent={ent:.3f}" if ent is not None else ""
            print(
                f"[DONE] {bench_key:9s} {vid:18s} s={seed}: "
                f"{spec['metric_name']}={ds['test_primary']*scale:.3f}{unit}{auc_str} | "
                f"rk_f={health['rankme_flat']:.1f} dead={health['dead_dim_fraction']*100:.1f}% "
                f"col={ds['collapsed']}{ent_str} | pt={pt['pretrain_time_sec']:.1f}s ds={ds['downstream_time_sec']:.1f}s",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["california", "higgs", "aloi", "aloi_tiny"],
        choices=list(BENCHMARK_SPECS.keys()),
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=DEFAULT_VARIANTS,
        choices=[v[0] for v in VARIANT_SPECS],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 2 (360-JEPA-inspired objectives) on {device} ===", flush=True)
    for bkey in args.benchmarks:
        run_benchmark(bkey, args.variants, args.seeds, device)

    payload = aggregate_phase2()
    print("\n================ PHASE 2 SUMMARY ================", flush=True)
    for row in payload["aggregated"]:
        scale = 100.0 if row["metric_name"] == "Accuracy" else 1.0
        unit = "%" if row["metric_name"] == "Accuracy" else " RMSE"
        val = f"{row['primary_mean']*scale:.3f} ± {row['primary_std']*scale:.3f}{unit}"
        print(
            f"{row['benchmark']:9s} | {row['variant_id']:18s} | n={row['n_seeds']} | "
            f"{val:22s} | rk_f={row['rankme_flat_mean']:5.1f} | "
            f"dead={row['dead_dim_fraction_mean']*100:5.1f}% | col={row['collapsed_seeds']}/{row['n_seeds']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
