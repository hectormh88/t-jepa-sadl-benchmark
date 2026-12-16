"""Downstream supervised evaluators (XGBoost & MLP) for binary, multiclass, and regression."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier, XGBRegressor

from experiments.metrics import (
    compute_classification_metrics,
    compute_multiclass_metrics,
    compute_regression_metrics,
)
from experiments.tjepa_sadl import set_all_seeds


@dataclass
class MLPHyperparams:
    hidden_dim: int = 256
    n_hidden: int = 4
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 512
    max_epochs: int = 100
    patience: int = 15
    # Adapter from [B, T, D] embeddings to flat vector:
    # "flatten", "linear_per_feature", "linear_flatten", "mean_pool"
    embed_adapter: str = "linear_per_feature"


class TabularMLP(nn.Module):
    """Exact T-JEPA MLP architecture (t-jepa/src/models/mlp.py) with clean adapters."""

    def __init__(
        self,
        input_shape: tuple[int, ...],
        hp: MLPHyperparams,
        out_dim: int = 1,
    ) -> None:
        super().__init__()
        self.hp = hp
        self.out_dim = out_dim
        if len(input_shape) == 1:
            self.adapter = nn.Identity()
            in_dim = input_shape[0]
        elif len(input_shape) == 2:
            n_tokens, d_embed = input_shape
            if hp.embed_adapter == "flatten":
                self.adapter = nn.Flatten(start_dim=1)
                in_dim = n_tokens * d_embed
            elif hp.embed_adapter == "linear_flatten":
                # Keep at least 64 dims if n_tokens is small (e.g., California D=8)
                proj_dim = max(n_tokens, 64) if n_tokens < 16 else n_tokens
                self.adapter = nn.Sequential(
                    nn.Flatten(start_dim=1),
                    nn.Linear(n_tokens * d_embed, proj_dim),
                )
                in_dim = proj_dim
            elif hp.embed_adapter == "linear_per_feature":
                self.adapter = _LinearPerFeature(n_tokens, d_embed)
                in_dim = n_tokens
            elif hp.embed_adapter == "mean_pool":
                self.adapter = _MeanPoolTokens()
                in_dim = d_embed
            else:
                raise ValueError(f"Unsupported embed_adapter: {hp.embed_adapter}")
        else:
            raise ValueError(f"Expected 1D or 2D sample shape, got {input_shape}")

        layers: list[nn.Module] = [nn.Linear(in_dim, hp.hidden_dim)]
        for _ in range(hp.n_hidden - 1):
            layers.extend(
                [
                    nn.Linear(hp.hidden_dim, hp.hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(hp.dropout),
                    nn.BatchNorm1d(hp.hidden_dim),
                ]
            )
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Linear(hp.hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.adapter(x)
        x = self.encoder(x)
        out = self.head(x)
        return out.squeeze(-1) if self.out_dim == 1 else out


class _LinearPerFeature(nn.Module):
    def __init__(self, n_tokens: int, d_embed: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_tokens, d_embed))
        self.bias = nn.Parameter(torch.zeros(n_tokens))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.weight.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0)


class _MeanPoolTokens(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1)


def train_eval_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    hp: MLPHyperparams,
    seed: int,
    device: torch.device,
    task_type: str = "binary_class",
    num_classes: int = 2,
    majority_class_rate: float = 0.5286,
    y_std_scale: float = 1.0,
) -> dict[str, Any]:
    """Train downstream MLP with AdamW, CosineAnnealingLR & early stopping on val_loss."""
    set_all_seeds(seed)

    X_tr_t = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32))
    X_va_t = torch.from_numpy(np.ascontiguousarray(X_val, dtype=np.float32))
    X_te_t = torch.from_numpy(np.ascontiguousarray(X_test, dtype=np.float32))

    if task_type == "multi_class":
        y_tr_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64))
        y_va_t = torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.int64))
        out_dim = num_classes
        loss_fn: nn.Module = nn.CrossEntropyLoss()
    elif task_type == "binary_class":
        y_tr_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32))
        y_va_t = torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.float32))
        out_dim = 1
        loss_fn = nn.BCEWithLogitsLoss()
    elif task_type == "regression":
        y_tr_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32))
        y_va_t = torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.float32))
        out_dim = 1
        loss_fn = nn.MSELoss()
    else:
        raise ValueError(f"Unsupported task_type: {task_type}")

    model = TabularMLP(input_shape=tuple(X_train.shape[1:]), hp=hp, out_dim=out_dim).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hp.lr, weight_decay=hp.weight_decay
    )

    g = torch.Generator()
    g.manual_seed(seed)
    drop_last = len(X_tr_t) > hp.batch_size
    train_loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t),
        batch_size=hp.batch_size,
        shuffle=True,
        drop_last=drop_last,
        generator=g,
    )
    total_steps = max(1, hp.max_epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=0.0
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, hp.max_epochs + 1):
        model.train()
        for xb, yb in train_loader:
            if len(xb) < 2:
                continue
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            optimizer.step()
            scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        with torch.inference_mode():
            for start in range(0, len(X_va_t), 2048):
                xb = X_va_t[start : start + 2048].to(device)
                yb = y_va_t[start : start + 2048].to(device)
                out = model(xb)
                val_loss_sum += float(loss_fn(out, yb).item()) * len(xb)
                val_count += len(xb)
        val_loss = val_loss_sum / max(1, val_count)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= hp.patience:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.eval()

    def _predict_raw(X_t: torch.Tensor) -> np.ndarray:
        outs = []
        with torch.inference_mode():
            for start in range(0, len(X_t), 2048):
                xb = X_t[start : start + 2048].to(device)
                logits = model(xb)
                if task_type == "binary_class":
                    logits = torch.sigmoid(logits)
                elif task_type == "multi_class":
                    logits = logits.argmax(dim=-1)
                outs.append(logits.cpu().numpy())
        return np.concatenate(outs, axis=0)

    val_pred = _predict_raw(X_va_t)
    test_pred = _predict_raw(X_te_t)

    result: dict[str, Any] = {
        "val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "downstream_time_sec": float(train_time),
        "mlp_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }

    if task_type == "binary_class":
        val_m = compute_classification_metrics(y_val, val_pred, majority_class_rate)
        test_m = compute_classification_metrics(y_test, test_pred, majority_class_rate)
        result.update(
            {
                "val_accuracy": val_m["accuracy"],
                "val_roc_auc": val_m["roc_auc"],
                "test_accuracy": test_m["accuracy"],
                "test_roc_auc": test_m["roc_auc"],
                "val_primary": val_m["primary_metric"],
                "test_primary": test_m["primary_metric"],
                "collapsed": test_m["collapsed"],
            }
        )
    elif task_type == "multi_class":
        val_m = compute_multiclass_metrics(y_val, val_pred, majority_class_rate)
        test_m = compute_multiclass_metrics(y_test, test_pred, majority_class_rate)
        result.update(
            {
                "val_accuracy": val_m["accuracy"],
                "val_roc_auc": None,
                "test_accuracy": test_m["accuracy"],
                "test_roc_auc": None,
                "val_primary": val_m["primary_metric"],
                "test_primary": test_m["primary_metric"],
                "collapsed": test_m["collapsed"],
            }
        )
    else:  # regression
        val_m = compute_regression_metrics(y_val, val_pred, y_std_scale)
        test_m = compute_regression_metrics(y_test, test_pred, y_std_scale)
        result.update(
            {
                "val_rmse": val_m["rmse"],
                "val_r2": val_m["r2"],
                "test_rmse": test_m["rmse"],
                "test_rmse_raw": test_m["rmse_raw"],
                "test_r2": test_m["r2"],
                "val_primary": val_m["primary_metric"],
                "test_primary": test_m["primary_metric"],
                "collapsed": test_m["collapsed"],
            }
        )
    return result


def train_eval_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    task_type: str = "binary_class",
    num_classes: int = 2,
    majority_class_rate: float = 0.5286,
    y_std_scale: float = 1.0,
    n_estimators: int = 1000,
    max_depth: int = 5,
    learning_rate: float = 0.1,
    early_stopping_rounds: int | None = 50,
    use_gpu: bool = False,
) -> dict[str, Any]:
    """Train XGBoost matching T-JEPA's reference configuration across all task types."""
    t0 = time.perf_counter()
    common: dict[str, Any] = dict(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=seed,
    )
    if use_gpu and torch.cuda.is_available():
        common["device"] = "cuda"
    else:
        common["n_jobs"] = -1

    if early_stopping_rounds is not None:
        common["early_stopping_rounds"] = early_stopping_rounds

    if task_type == "binary_class":
        clf = XGBClassifier(eval_metric="logloss", **common)
        if early_stopping_rounds is not None:
            clf.fit(X_train, y_train.astype(np.int64), eval_set=[(X_val, y_val.astype(np.int64))], verbose=False)
        else:
            clf.fit(X_train, y_train.astype(np.int64), verbose=False)
        elapsed = time.perf_counter() - t0
        val_m = compute_classification_metrics(y_val, clf.predict_proba(X_val)[:, 1], majority_class_rate)
        test_m = compute_classification_metrics(y_test, clf.predict_proba(X_test)[:, 1], majority_class_rate)
        return {
            "val_accuracy": val_m["accuracy"],
            "val_roc_auc": val_m["roc_auc"],
            "test_accuracy": test_m["accuracy"],
            "test_roc_auc": test_m["roc_auc"],
            "val_primary": val_m["primary_metric"],
            "test_primary": test_m["primary_metric"],
            "collapsed": test_m["collapsed"],
            "downstream_time_sec": float(elapsed),
            "best_iteration": int(getattr(clf, "best_iteration", n_estimators)),
        }
    elif task_type == "multi_class":
        clf = XGBClassifier(
            objective="multi:softprob",
            num_class=num_classes,
            eval_metric="mlogloss",
            **common,
        )
        if early_stopping_rounds is not None:
            clf.fit(X_train, y_train.astype(np.int64), eval_set=[(X_val, y_val.astype(np.int64))], verbose=False)
        else:
            clf.fit(X_train, y_train.astype(np.int64), verbose=False)
        elapsed = time.perf_counter() - t0
        val_m = compute_multiclass_metrics(y_val, clf.predict(X_val), majority_class_rate)
        test_m = compute_multiclass_metrics(y_test, clf.predict(X_test), majority_class_rate)
        return {
            "val_accuracy": val_m["accuracy"],
            "val_roc_auc": None,
            "test_accuracy": test_m["accuracy"],
            "test_roc_auc": None,
            "val_primary": val_m["primary_metric"],
            "test_primary": test_m["primary_metric"],
            "collapsed": test_m["collapsed"],
            "downstream_time_sec": float(elapsed),
            "best_iteration": int(getattr(clf, "best_iteration", n_estimators)),
        }
    elif task_type == "regression":
        reg = XGBRegressor(eval_metric="rmse", **common)
        if early_stopping_rounds is not None:
            reg.fit(X_train, y_train.astype(np.float32), eval_set=[(X_val, y_val.astype(np.float32))], verbose=False)
        else:
            reg.fit(X_train, y_train.astype(np.float32), verbose=False)
        elapsed = time.perf_counter() - t0
        val_m = compute_regression_metrics(y_val, reg.predict(X_val), y_std_scale)
        test_m = compute_regression_metrics(y_test, reg.predict(X_test), y_std_scale)
        return {
            "val_rmse": val_m["rmse"],
            "val_r2": val_m["r2"],
            "test_rmse": test_m["rmse"],
            "test_rmse_raw": test_m["rmse_raw"],
            "test_r2": test_m["r2"],
            "val_primary": val_m["primary_metric"],
            "test_primary": test_m["primary_metric"],
            "collapsed": test_m["collapsed"],
            "downstream_time_sec": float(elapsed),
            "best_iteration": int(getattr(reg, "best_iteration", n_estimators)),
        }
    else:
        raise ValueError(f"Unsupported task_type: {task_type}")
