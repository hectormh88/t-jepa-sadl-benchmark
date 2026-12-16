"""Create and persist fixed train/val/test splits for all 6 official T-JEPA datasets.

Existing split files (such as higgs_split.npz and adult_split.npz) are preserved
unchanged unless --overwrite is explicitly specified.
"""

from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
TJEPA_DIR = ROOT / "t-jepa"
sys.path.insert(0, str(TJEPA_DIR))

from src.datasets.dict_to_data import DATASET_NAME_TO_DATASET_MAP  # noqa: E402

ALL_DATASETS = ["higgs", "adult", "california", "jannis", "helena", "aloi"]


def make_splits(
    y: np.ndarray,
    task_type: str,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    few_label_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    n = len(y)
    indices = np.arange(n, dtype=np.int64)
    is_clf = task_type in {"binary_class", "multi_class"}
    y_strat = y.astype(np.int64) if is_clf else None

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_ratio,
        random_state=seed,
        stratify=y_strat,
    )
    relative_val = val_ratio / (1.0 - test_ratio)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val,
        random_state=seed,
        stratify=(y_strat[train_val_idx] if is_clf else None),
    )

    # For 10% subset: stratify only when every class has enough samples (>= 20 in train)
    strat_10 = None
    if is_clf:
        _, counts = np.unique(y_strat[train_idx], return_counts=True)
        if int(counts.min()) >= 20:
            strat_10 = y_strat[train_idx]
    train_10pct_idx, _ = train_test_split(
        train_idx,
        train_size=few_label_ratio,
        random_state=seed,
        stratify=strat_10,
    )
    return {
        "train_idx": np.sort(train_idx),
        "val_idx": np.sort(val_idx),
        "test_idx": np.sort(test_idx),
        "train_10pct_idx": np.sort(train_10pct_idx),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    args_cli = parser.parse_args()

    splits_dir = ROOT / "data_splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    data_path = str(TJEPA_DIR / "datasets")

    summary = {}
    for name in ALL_DATASETS:
        ds = DATASET_NAME_TO_DATASET_MAP[name](Namespace(data_path=data_path))
        ds.load()
        out_file = splits_dir / f"{name}_split.npz"

        if out_file.exists() and not args_cli.overwrite:
            loaded = np.load(out_file)
            splits = {k: loaded[k] for k in loaded.files}
            status = "preserved"
        else:
            splits = make_splits(ds.y, ds.task_type, val_ratio=0.1, test_ratio=0.1, few_label_ratio=0.1, seed=42)
            np.savez(out_file, **splits)
            status = "created"

        assert len(set(splits["train_idx"]) & set(splits["val_idx"])) == 0
        assert len(set(splits["train_idx"]) & set(splits["test_idx"])) == 0
        assert len(set(splits["val_idx"]) & set(splits["test_idx"])) == 0
        assert len(splits["train_idx"]) + len(splits["val_idx"]) + len(splits["test_idx"]) == ds.N
        assert set(splits["train_10pct_idx"]).issubset(set(splits["train_idx"]))

        cards = list(getattr(ds, "cardinalities", []))
        info: dict = {
            "task_type": ds.task_type,
            "N": int(ds.N),
            "D": int(ds.D),
            "num_features": list(ds.num_features),
            "cat_features": list(ds.cat_features),
            "cardinalities": [list(c) for c in cards],
            "file": str(out_file.relative_to(ROOT)),
            "splits": {},
        }
        if ds.task_type == "regression":
            y_f = ds.y.astype(np.float64)
            info["num_classes"] = 1
            for k, v in splits.items():
                info["splits"][k] = {"count": int(len(v)), "y_mean": float(y_f[v].mean()), "y_std": float(y_f[v].std())}
        else:
            y_i = ds.y.astype(np.int64)
            u, c = np.unique(y_i, return_counts=True)
            info["num_classes"] = int(len(u))
            info["majority_class_rate"] = float(c.max() / len(y_i))
            for k, v in splits.items():
                _, cv = np.unique(y_i[v], return_counts=True)
                info["splits"][k] = {
                    "count": int(len(v)),
                    "n_classes_present": int(len(cv)),
                    "maj_rate": float(cv.max() / len(v)),
                }

        summary[name] = info
        print(f"[{name:10s}] ({status:9s}) task={ds.task_type:12s} N={ds.N:6d} D={ds.D:3d} classes={info['num_classes']:4d} -> {out_file.name}")

    (splits_dir / "splits_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
