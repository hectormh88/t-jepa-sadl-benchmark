"""Smoke test on Adult dataset (1 epoch pretraining + downstream MLP + equivalence checks)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.data import load_tabular_splits
from experiments.downstream import MLPHyperparams, train_eval_mlp, train_eval_xgboost
from experiments.metrics import compute_representation_health
from experiments.tjepa_sadl import (
    TJEPAHyperparams,
    build_tjepa_models,
    extract_embeddings,
    pretrain_tjepa,
    set_all_seeds,
)


def verify_fast_embed_equivalence(data, device: torch.device) -> None:
    """Verify GPU-native categorical embedding matches original T-JEPA OHE+argmax exactly."""
    set_all_seeds(0)
    hp = TJEPAHyperparams(model_dim_hidden=32, model_dim_feedforward=64, model_num_layers=2, model_num_heads=2)
    from argparse import Namespace
    from src.encoder import Encoder

    args_ns = Namespace(n_cls_tokens=1, model_act_func="relu")
    enc_orig = Encoder(
        idx_num_features=data.num_features,
        cardinalities=data.cardinalities,
        hidden_dim=hp.model_dim_hidden,
        num_layers=hp.model_num_layers,
        num_heads=hp.model_num_heads,
        p_dropout=0.0,
        layer_norm_eps=1e-5,
        gradient_clipping=0.0,
        feature_type_embedding=False,
        feature_index_embedding=False,
        dim_feedforward=hp.model_dim_feedforward,
        device=device,
        args=args_ns,
    ).to(device).eval()

    enc_fast = copy.deepcopy(enc_orig)
    from experiments.tjepa_sadl import patch_encoder_fast_embed

    patch_encoder_fast_embed(enc_fast)

    xb = torch.from_numpy(data.X_train_jepa[:128]).to(device)
    with torch.no_grad():
        y_orig = enc_orig(xb)
        y_fast = enc_fast(xb)
    max_diff = float((y_orig - y_fast).abs().max().item())
    print(f"[Equivalence check] max_abs_diff(orig_OHE vs fast_GPU) = {max_diff:.3e}")
    assert max_diff < 1e-5, f"Fast embed mismatch: {max_diff}"


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Adult smoke test on device: {device}")
    data = load_tabular_splits("adult")
    print(
        f"Adult loaded: train={data.X_train_jepa.shape}, val={data.X_val_jepa.shape}, "
        f"test={data.X_test_jepa.shape}, raw_dim={data.X_train_raw.shape[1]}"
    )

    verify_fast_embed_equivalence(data, device)

    # Quick baseline checks
    xgb_res = train_eval_xgboost(
        data.X_train_raw, data.y_train, data.X_val_raw, data.y_val, data.X_test_raw, data.y_test,
        seed=0, n_estimators=200,
    )
    print(f"[Adult XGBoost smoke] test_acc={xgb_res['test_accuracy']:.4f}, auc={xgb_res['test_roc_auc']:.4f}, t={xgb_res['downstream_time_sec']:.2f}s")

    mlp_hp = MLPHyperparams(max_epochs=5, patience=3)
    mlp_res = train_eval_mlp(
        data.X_train_raw, data.y_train, data.X_val_raw, data.y_val, data.X_test_raw, data.y_test,
        hp=mlp_hp, seed=0, device=device,
    )
    print(f"[Adult Raw MLP 5ep] test_acc={mlp_res['test_accuracy']:.4f}, auc={mlp_res['test_roc_auc']:.4f}, t={mlp_res['downstream_time_sec']:.2f}s")

    # 1-epoch T-JEPA Original vs T-JEPA + SADL smoke test
    for label, use_sadl in [("T-JEPA Original (1ep)", False), ("T-JEPA + SADL (1ep)", True)]:
        hp = TJEPAHyperparams(
            model_dim_hidden=64,
            model_dim_feedforward=256,
            model_num_layers=4,
            model_num_heads=4,
            pred_embed_dim=32,
            pred_num_layers=2,
            pred_num_heads=4,
            pred_dim_feedforward=128,
            batch_size=512,
            epochs=1,
            exp_warmup=1,
            use_sadl=use_sadl,
        )
        pt = pretrain_tjepa(
            data.X_train_jepa,
            data.num_features,
            data.cardinalities,
            data.D,
            hp=hp,
            seed=0,
            device=device,
        )
        Z_tr = extract_embeddings(pt["target_encoder"], data.X_train_jepa, device)
        Z_va = extract_embeddings(pt["target_encoder"], data.X_val_jepa, device)
        Z_te = extract_embeddings(pt["target_encoder"], data.X_test_jepa, device)
        health = compute_representation_health(Z_va)
        ds_res = train_eval_mlp(
            Z_tr, data.y_train, Z_va, data.y_val, Z_te, data.y_test,
            hp=mlp_hp, seed=0, device=device,
        )
        print(
            f"[{label}] enc_params={pt['encoder_params']:,}, "
            f"pt_time={pt['pretrain_time_sec']:.2f}s, "
            f"Z_shape={Z_va.shape}, "
            f"rankme_pool={health['rankme_pooled']:.2f}/{health['rankme_max_pooled']:.0f}, "
            f"rankme_flat={health['rankme_flat']:.2f}, "
            f"var={health['mean_dim_variance']:.4f}, "
            f"f_Z={health['excitation_energy_flat']:.4f}, "
            f"test_acc={ds_res['test_accuracy']:.4f}, auc={ds_res['test_roc_auc']:.4f}"
        )
        print(f"   last_epoch_log={pt['history'][-1]}")

    print("SMOKE TEST PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
