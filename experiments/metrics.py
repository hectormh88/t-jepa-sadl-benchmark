"""Representation health (RankMe, variance, excitation) and downstream metrics."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, roc_auc_score


def compute_rankme_from_matrix(
    Z: np.ndarray | torch.Tensor,
    eps: float = 1e-7,
    center: bool = False,
) -> float:
    """Compute RankMe (Effective Rank) per Garrido et al. (2023) & Protocol Sec. 6.

    RankMe(Z) = exp(-sum_k p_k * log(p_k + eps)),  p_k = sigma_k / ||sigma||_1
    """
    if isinstance(Z, np.ndarray):
        t = torch.from_numpy(Z)
    else:
        t = Z.detach()
    t = t.float()
    if center:
        t = t - t.mean(dim=0, keepdim=True)

    # For very wide matrices (e.g., ALOI: N=10800, T*D=129*128=16512), SVD via
    # Gram/covariance or subsample keeps exact spectrum fast on GPU/CPU.
    n_rows, n_cols = t.shape
    if n_rows * n_cols > 60_000_000:
        # Use up to 4096 deterministic validation samples for flat SVD (exact up to numerical noise)
        rng = np.random.default_rng(0)
        idx = rng.choice(n_rows, size=min(n_rows, 4096), replace=False)
        t = t[torch.from_numpy(idx)]

    if torch.cuda.is_available() and t.numel() <= 75_000_000:
        t = t.cuda()
        s = torch.linalg.svdvals(t).double().cpu()
    else:
        s = torch.linalg.svdvals(t.double())

    s_sum = s.sum().clamp_min(1e-12)
    p = s / s_sum
    entropy = -(p * torch.log(p + eps)).sum()
    return float(torch.exp(entropy).item())


def compute_representation_health(
    Z_val: np.ndarray,
    eps: float = 1e-7,
) -> dict[str, float]:
    """Compute all anti-collapse diagnostics on validation embeddings."""
    Z = np.asarray(Z_val, dtype=np.float32)
    if Z.ndim == 3:
        N, T, D = Z.shape
        Z_pooled = Z.mean(axis=1)  # [N, D]
        Z_flat = Z.reshape(N, T * D)  # [N, T*D]
    elif Z.ndim == 2:
        N, D = Z.shape
        T = 1
        Z_pooled = Z
        Z_flat = Z
    else:
        raise ValueError(f"Expected 2D or 3D embeddings, got shape {Z.shape}")

    rankme_pooled = compute_rankme_from_matrix(Z_pooled, eps=eps, center=False)
    rankme_pooled_centered = compute_rankme_from_matrix(Z_pooled, eps=eps, center=True)
    rankme_flat = compute_rankme_from_matrix(Z_flat, eps=eps, center=False)
    rankme_flat_centered = compute_rankme_from_matrix(Z_flat, eps=eps, center=True)

    dim_var_flat = np.var(Z_flat, axis=0)
    dim_var_pooled = np.var(Z_pooled, axis=0)
    mean_dim_variance = float(np.mean(dim_var_flat))
    pooled_mean_dim_variance = float(np.mean(dim_var_pooled))
    dead_dim_fraction = float(np.mean(dim_var_flat < 1e-4))

    total_energy_flat = float(np.mean(np.square(Z_flat)))
    excitation_energy_flat = float(mean_dim_variance / max(total_energy_flat, 1e-12))

    total_energy_pooled = float(np.mean(np.square(Z_pooled)))
    excitation_energy_pooled = float(pooled_mean_dim_variance / max(total_energy_pooled, 1e-12))

    rng = np.random.default_rng(0)
    sub_idx = rng.choice(N, size=min(N, 1024), replace=False)
    sub = Z_flat[sub_idx]
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    sub_norm = sub / np.maximum(norms, 1e-12)
    cos_mat = sub_norm @ sub_norm.T
    off_diag = (cos_mat.sum() - np.trace(cos_mat)) / (len(sub) * (len(sub) - 1))

    return {
        "rankme_pooled": rankme_pooled,
        "rankme_pooled_centered": rankme_pooled_centered,
        "rankme_flat": rankme_flat,
        "rankme_flat_centered": rankme_flat_centered,
        "rankme_max_pooled": float(min(N, D)),
        "rankme_max_flat": float(min(N, T * D)),
        "mean_dim_variance": mean_dim_variance,
        "pooled_mean_dim_variance": pooled_mean_dim_variance,
        "dead_dim_fraction": dead_dim_fraction,
        "excitation_energy_flat": excitation_energy_flat,
        "excitation_energy_pooled": excitation_energy_pooled,
        "mean_sample_cosine": float(off_diag),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    majority_class_rate: float = 0.5286,
) -> dict[str, float]:
    y_int = np.asarray(y_true).astype(np.int64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    preds = (p >= 0.5).astype(np.int64)
    acc = float(accuracy_score(y_int, preds))
    try:
        auc = float(roc_auc_score(y_int, p))
    except ValueError:
        auc = 0.5
    return {
        "accuracy": acc,
        "roc_auc": auc,
        "primary_metric": acc,
        "collapsed": bool(acc <= majority_class_rate + 0.03),
    }


def compute_multiclass_metrics(
    y_true: np.ndarray,
    preds_or_logits: np.ndarray,
    majority_class_rate: float,
) -> dict[str, float]:
    y_int = np.asarray(y_true).astype(np.int64).reshape(-1)
    arr = np.asarray(preds_or_logits)
    preds = arr.argmax(axis=1) if arr.ndim == 2 else arr.astype(np.int64).reshape(-1)
    acc = float(accuracy_score(y_int, preds))
    return {
        "accuracy": acc,
        "roc_auc": None,
        "primary_metric": acc,
        "collapsed": bool(acc <= majority_class_rate + 0.03),
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std_scale: float = 1.0,
) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp))
    return {
        "rmse": rmse,
        "rmse_raw": float(rmse * y_std_scale),
        "r2": r2,
        "primary_metric": rmse,
        "collapsed": bool(rmse >= 0.95),
    }
