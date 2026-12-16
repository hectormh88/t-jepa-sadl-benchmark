"""Dataset loading and leak-free preprocessing using fixed splits for all 6 T-JEPA datasets."""

from __future__ import annotations

import sys
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
TJEPA_DIR = ROOT / "t-jepa"
if str(TJEPA_DIR) not in sys.path:
    sys.path.insert(0, str(TJEPA_DIR))

from src.datasets.dict_to_data import DATASET_NAME_TO_DATASET_MAP  # noqa: E402


@dataclass
class TabularSplitData:
    name: str
    task_type: str  # "binary_class", "multi_class", "regression"
    num_classes: int  # 2 for binary, K for multi_class, 1 for regression
    majority_class_rate: float  # for collapse threshold in classification (0.0 for regression)
    y_std_scale: float  # original y_train std for regression (1.0 for classification)
    # T-JEPA format: numerical cols MinMax-scaled (fit on train only),
    # categorical cols kept as integer indices 0..C-1.
    X_train_jepa: np.ndarray
    X_val_jepa: np.ndarray
    X_test_jepa: np.ndarray
    # Supervised raw baseline format: numerical MinMax-scaled + categorical One-Hot (fit on train only)
    X_train_raw: np.ndarray
    X_val_raw: np.ndarray
    X_test_raw: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    # Indices into X_train_* for the 10% labeled subset
    train_10pct_local_idx: np.ndarray
    # Schema metadata matching T-JEPA
    D: int
    num_features: list[int]
    cat_features: list[int]
    cardinalities: list[tuple[int, int]]


def load_tabular_splits(dataset_name: str) -> TabularSplitData:
    data_path = str(TJEPA_DIR / "datasets")
    args = Namespace(data_path=data_path)
    if dataset_name not in DATASET_NAME_TO_DATASET_MAP or dataset_name.endswith("_embedded"):
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    ds = DATASET_NAME_TO_DATASET_MAP[dataset_name](args)
    ds.load()

    split_file = ROOT / "data_splits" / f"{dataset_name}_split.npz"
    if not split_file.exists():
        raise FileNotFoundError(
            f"Fixed split file not found: {split_file}. Run experiments/prepare_splits.py first."
        )
    splits = np.load(split_file)
    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]
    train_10pct_global = splits["train_10pct_idx"]

    pos_map = {int(g): i for i, g in enumerate(train_idx)}
    train_10pct_local = np.array([pos_map[int(g)] for g in train_10pct_global], dtype=np.int64)

    X_raw_all = ds.X.astype(np.float32)
    X_tr = X_raw_all[train_idx]
    X_va = X_raw_all[val_idx]
    X_te = X_raw_all[test_idx]

    task_type = ds.task_type
    if task_type == "regression":
        y_all = ds.y.astype(np.float32)
        y_scaler = StandardScaler()
        y_tr = y_scaler.fit_transform(y_all[train_idx].reshape(-1, 1)).reshape(-1).astype(np.float32)
        y_va = y_scaler.transform(y_all[val_idx].reshape(-1, 1)).reshape(-1).astype(np.float32)
        y_te = y_scaler.transform(y_all[test_idx].reshape(-1, 1)).reshape(-1).astype(np.float32)
        num_classes = 1
        majority_class_rate = 0.0
        y_std_scale = float(y_scaler.scale_[0])
    elif task_type == "binary_class":
        y_all = ds.y.astype(np.float32)
        y_tr = y_all[train_idx]
        y_va = y_all[val_idx]
        y_te = y_all[test_idx]
        _, counts = np.unique(y_te.astype(np.int64), return_counts=True)
        num_classes = 2
        majority_class_rate = float(counts.max() / len(y_te))
        y_std_scale = 1.0
    elif task_type == "multi_class":
        y_all = ds.y.astype(np.int64)
        y_tr = y_all[train_idx]
        y_va = y_all[val_idx]
        y_te = y_all[test_idx]
        num_classes = int(len(np.unique(y_all)))
        _, counts = np.unique(y_te, return_counts=True)
        majority_class_rate = float(counts.max() / len(y_te))
        y_std_scale = 1.0
    else:
        raise ValueError(f"Unsupported task_type: {task_type}")

    # Note: t-jepa's Aloi class has a typo `self.cardinality` instead of `self.cardinalities`
    cardinalities = [(int(a), int(b)) for a, b in getattr(ds, "cardinalities", [])]
    cat_map = {card[0]: card[1] for card in cardinalities}

    jepa_tr_cols, jepa_va_cols, jepa_te_cols = [], [], []
    raw_tr_cols, raw_va_cols, raw_te_cols = [], [], []

    for col_idx in range(ds.D):
        tr_col = X_tr[:, col_idx : col_idx + 1]
        va_col = X_va[:, col_idx : col_idx + 1]
        te_col = X_te[:, col_idx : col_idx + 1]

        if col_idx in cat_map:
            jepa_tr_cols.append(tr_col.astype(np.float32))
            jepa_va_cols.append(va_col.astype(np.float32))
            jepa_te_cols.append(te_col.astype(np.float32))

            cats = [list(range(cat_map[col_idx]))]
            ohe = OneHotEncoder(sparse_output=False, categories=cats, handle_unknown="ignore")
            ohe.fit(tr_col)
            raw_tr_cols.append(ohe.transform(tr_col).astype(np.float32))
            raw_va_cols.append(ohe.transform(va_col).astype(np.float32))
            raw_te_cols.append(ohe.transform(te_col).astype(np.float32))
        else:
            scaler = MinMaxScaler()
            scaler.fit(tr_col)
            tr_s = scaler.transform(tr_col).astype(np.float32)
            va_s = scaler.transform(va_col).astype(np.float32)
            te_s = scaler.transform(te_col).astype(np.float32)
            jepa_tr_cols.append(tr_s)
            jepa_va_cols.append(va_s)
            jepa_te_cols.append(te_s)
            raw_tr_cols.append(tr_s)
            raw_va_cols.append(va_s)
            raw_te_cols.append(te_s)

    return TabularSplitData(
        name=dataset_name,
        task_type=task_type,
        num_classes=num_classes,
        majority_class_rate=majority_class_rate,
        y_std_scale=y_std_scale,
        X_train_jepa=np.concatenate(jepa_tr_cols, axis=1).astype(np.float32),
        X_val_jepa=np.concatenate(jepa_va_cols, axis=1).astype(np.float32),
        X_test_jepa=np.concatenate(jepa_te_cols, axis=1).astype(np.float32),
        X_train_raw=np.concatenate(raw_tr_cols, axis=1).astype(np.float32),
        X_val_raw=np.concatenate(raw_va_cols, axis=1).astype(np.float32),
        X_test_raw=np.concatenate(raw_te_cols, axis=1).astype(np.float32),
        y_train=y_tr,
        y_val=y_va,
        y_test=y_te,
        train_10pct_local_idx=train_10pct_local,
        D=int(ds.D),
        num_features=list(ds.num_features),
        cat_features=list(ds.cat_features),
        cardinalities=cardinalities,
    )
