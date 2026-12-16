# T-JEPA + SADL Tabular Benchmark

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg)](.python-version)
[![T-JEPA](https://img.shields.io/badge/T--JEPA-ICLR_2025_(arXiv:2410.05016)-B31B1B.svg)](https://arxiv.org/abs/2410.05016)
[![SADL](https://img.shields.io/badge/SADL-arXiv:2611.21596-287745.svg)](https://arxiv.org/abs/2611.21596)

**Stabilizing Tabular Joint-Embedding Predictive Architectures ([T-JEPA](https://github.com/jose-melo/t-jepa)) using Supply And Demand Loss ([SADL](https://github.com/zju3dv/SADL)) — with zero architectural modifications and zero extra trainable parameters.**

This repository provides a fully reproducible, leak-free **6-dataset tabular benchmark** (136 runs total across Higgs, Adult, California Housing, Jannis, Helena, and ALOI), including controlled ablations (removing `[REG]` tokens and removing the SADL supply bridge $\lambda_S = 0$), a **27× smaller encoder compression study**, a **10% low-label regime study**, and an empirical characterization of **non-BatchNorm collapse boundaries** on high-dimensional sparse tabular data.

---

## Key Findings

1. **Universal rescue of standard T-JEPA (`Exp 3` vs `Exp 2`, ~1.81M encoder params, 0 added params):**
   - **6/6 datasets won** over vanilla T-JEPA using a single unified SADL recipe with **no per-dataset hyperparameter tuning** (`+18.88 pp` on Higgs, `+5.28 pp` on Adult, `-0.59 RMSE` on California, `+10.31 pp` on Jannis, `+5.21 pp` on Helena, `+53.24 pp` on ALOI).
   - **Overall collapse rate reduced from 55% (`11/20` seeds) to 0% (`0/20` seeds).**
   - **`0.0%` dead latent dimensions** on 5/6 datasets (`HI, AD, CA, JA, HE`) and **16×–57× higher effective rank** (`RankMe flat`).
   - Outperforms supervised Raw MLP on **4/6 datasets** (`HI, AD, CA, JA`) and ties on `HE`.
2. **27× Encoder Compression (`Exp 4B`, ~67K params):**
   - **0% collapses** on 5/6 datasets (`HI, AD, CA, JA, HE`).
   - On **Higgs**, the 66,912-parameter encoder reaches **`72.21 ± 0.35%` accuracy** (outperforming the 27× larger model by `+0.47 pp` and Raw MLP by `+1.54 pp`, within `-0.32 pp` of XGBoost) and **`0.8033 ± 0.0034` ROC-AUC** — a **virtual tie with XGBoost (`0.8033 ± 0.0007`)**, pretraining 2.6× faster.
   - On **Helena** (100 classes), it reaches **`36.61 ± 0.55%`**, outperforming both Raw MLP (`36.13%`) and standard T-JEPA+SADL (`35.99%`), within `-0.42 pp` of XGBoost (`37.03%`).
3. **Mechanistic Ablations on Higgs:**
   - **SADL replaces `[REG]` tokens (`Exp 3b`, `n_cls_tokens=0`):** achieves **`71.83 ± 0.18%`** (`0.0%` dead dims, `0/3` collapses), matching or slightly improving on `Exp 3` with `[REG]`.
   - **Validating the SADL Supply Bridge (`Exp 3c`, Demand-only $\lambda_S = 0$):** keeping `VISReg` on $Z$ without the supply bridge drops accuracy to **`60.16 ± 0.85%`** (`74.8%` dead dims, encoder supply stuck at $k \approx 0.04$ despite demand $q \approx 0.90$). The supply bridge alone contributes **`+11.58 pp`** and eliminates encoder collapse.
4. **Empirical Boundary Condition without BatchNorm (`ALOI`, $D = 128$ sparse, 1,000 classes):**
   - Although `Exp 3` rescues collapse on ALOI (`31.13% → 84.37%`, `2/3 → 0/3` collapses), partial degradation persists (`55.8%` dead dims) and `Exp 4B` (Tiny, $d=32$, $T/d = 4.03$) still collapses in `2/3` seeds.
   - Controlled diagnostics isolate the mechanism (dropout noise exploitation in `.train()` mode vs. `LayerNorm2` affine shrinkage when deterministic without `BatchNorm1d`), empirically illuminating the non-BatchNorm limitation highlighted in Section 5 of the SADL paper.

---

## 1. Unified 6-Dataset Generalization Benchmark

All 6 official T-JEPA datasets use fixed leak-free `80/10/10` splits ([`data_splits/`](data_splits/)), scalers fit strictly on `train`, frozen target-encoder representations evaluated with T-JEPA's `linear_per_feature` 4-layer MLP, and identical SADL hyperparameters across every dataset (`VISRegularizer(eps=1e-12)` + `CanonicalCapacityMatching`, $\lambda_D = 0.2$, $\lambda_S = 0.05$, $\alpha = 0.5$, $\text{ridge} = 10^{-3}$, $\text{SNR} = 9.0$, unmasked `full_tokens` view). Results report `mean ± SD` across 5 seeds (`[0..4]`) on Higgs and 3 seeds (`[0..2]`) on the remaining 5 datasets ([`results_generalization.json`](results_generalization.json), [`results_generalization.csv`](results_generalization.csv)).

### Downstream Performance (Fixed Test Set)

| Dataset (Task, $N$, $D$) | Metric | **Exp 1A XGBoost** | **Exp 1B Raw MLP** | **Exp 2 T-JEPA Orig (1.8M)** | **Exp 3 T-JEPA + SADL (1.8M)** | **Exp 4A Tiny Ctrl (67K)** | **Exp 4B Tiny + SADL (67K)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Higgs (HI)** *(Bin, 98k, $D=28$)* | Acc ↑ | **72.53 ± 0.14%** | 70.67 ± 0.10% | 52.86 ± 0.00% *(5/5 col.)* | **71.74 ± 0.20%** *(0/5)* | 69.99 ± 3.43% | **72.21 ± 0.35%** *(0/5)* |
| **Adult (AD)** *(Bin, 49k, $D=14$)* | Acc ↑ | **87.14 ± 0.16%** | 85.47 ± 0.09% | 80.27 ± 5.41% *(1/3 col.)* | **85.55 ± 0.30%** *(0/3)* | 85.95 ± 0.23% | **85.88 ± 0.29%** *(0/3)* |
| **California (CA)** *(Reg, 20k, $D=8$)* | RMSE ↓ | **0.393 ± 0.006** | 0.467 ± 0.033 | 1.018 ± 0.000 *(3/3 col.)* | **0.427 ± 0.022** *(0/3)* | 0.514 ± 0.062 | **0.444 ± 0.018** *(0/3)* |
| **Jannis (JA)** *(4-cls, 84k, $D=54$)* | Acc ↑ | **71.83 ± 0.06%** | 69.95 ± 0.13% | 60.47 ± 7.52% *(degr.)* | **70.78 ± 0.30%** *(0/3)* | 67.53 ± 6.55% | 69.56 ± 2.34% *(0/3)* |
| **Helena (HE)** *(100-cls, 65k, $D=27$)* | Acc ↑ | **37.03 ± 0.05%** | 36.13 ± 0.16% | 30.78 ± 6.89% *(degr.)* | 35.99 ± 0.44% *(0/3)* | 34.69 ± 0.71% | **36.61 ± 0.55%** *(0/3)* |
| **ALOI (AL)** *(1000-cls, 108k, $D=128$)* | Acc ↑ | 95.06 ± 0.04% | **96.95 ± 0.14%** | 31.13 ± 53.74% *(2/3 col.)* | **84.37 ± 8.91%** *(0/3)* | 96.49 ± 0.35% | 29.18 ± 50.37% *(2/3 col.)* |

### Representation Health (`RankMe`, Dead Dimensions, Collapse Rate)

| Dataset | Exp 2 `RankMe(flat)` | **Exp 3 `RankMe(flat)`** | Exp 2 Dead Dims | **Exp 3 Dead Dims** | Exp 4A `RankMe` / Dead | **Exp 4B `RankMe` / Dead** | Collapses (Exp 2 → Exp 3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Higgs (HI)** | 1.33 | **67.24** *(50.7×)* | 89.4% | **0.0%** | 3.19 / 42.2% | **21.80 / 0.1%** | 5/5 → **0/5** |
| **Adult (AD)** | 1.88 | **102.82** *(54.7×)* | 59.3% | **0.0%** | 11.77 / 0.1% | **56.30 / 0.0%** | 1/3 → **0/3** |
| **California (CA)** | 1.10 | **17.92** *(16.3×)* | 95.1% | **0.0%** | 2.97 / 1.6% | **16.23 / 0.0%** | 3/3 → **0/3** |
| **Jannis (JA)** | 1.50 | **82.16** *(54.8×)* | 86.2% | **0.0%** | 2.68 / 39.5% | 3.36 / 39.8% | 0/3 *(degr.)* → **0/3** |
| **Helena (HE)** | 1.22 | **69.52** *(57.0×)* | 92.6% | **0.0%** | 5.24 / 2.5% | **10.17 / 3.3%** | 0/3 *(degr.)* → **0/3** |
| **ALOI (AL)** | 1.25 | **20.30** *(16.2×)* | 98.3% | 55.8% | 4.01 / 52.7% | 1.59 / 99.8% | 2/3 → **0/3** |
| **Aggregate (20 seeds)** | — | **6/6 wins** | **86.8% mean** | **0.0% on 5/6** | — | **0% col. on 5/6** | **11/20 (55%) → 0/20 (0%)** |

![6-Dataset Downstream Performance](results/figures/generalization_6datasets_performance.png)

![6-Dataset Representation Health](results/figures/generalization_6datasets_health.png)

---

## 2. Deep Dive on Higgs: Ablations, Tiny Encoder & 10% Label Regime

Complete per-seed and aggregate Higgs results are stored in [`results_summary.json`](results_summary.json) and [`results_summary.csv`](results_summary.csv).

### 2.1 Full Labels (100% = 78,439 train rows; $n_{\text{test}} = 9{,}805$)

| Experiment | Seeds | Enc. Params | Test Acc (%) | Test ROC-AUC | `RankMe(pool)` | `RankMe(flat)` | Mean Dim Var | Dead Dims | Pretrain (s) | Collapse Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1A — XGBoost (Ceiling)** | 5 | — | **72.53 ± 0.14** | **0.8033 ± 0.0007** | — | — | — | — | 0.0 | 0/5 (0%) |
| **Exp 1B — Raw MLP (Floor)** | 5 | — | 70.67 ± 0.10 | 0.7790 ± 0.0024 | — | — | — | — | 0.0 | 0/5 (0%) |
| **Exp 2 — T-JEPA Original** | 5 | 1,810,304 | 52.86 ± 0.00 | 0.5235 ± 0.0191 | 1.06 ± 0.01 | 1.33 ± 0.04 | 3.73e-5 | 89.4% | 116.5 | **5/5 (100%)** |
| **Exp 3 — T-JEPA + SADL** *(pure A/B)* | 5 | 1,810,304 | **71.74 ± 0.20** | **0.7963 ± 0.0024** | 3.78 ± 0.91 | **67.24 ± 27.58** | 0.0329 | **0.0%** | 166.1 | **0/5 (0%)** |
| **Exp 3b — SADL without `[REG]`** | 3 | 1,810,176 | **71.83 ± 0.18** | **0.7957 ± 0.0017** | 4.26 ± 0.67 | **73.46 ± 16.38** | 0.0405 | **0.0%** | 164.8 | **0/3 (0%)** |
| **Exp 3c — Demand-only ($\lambda_S = 0$)** | 3 | 1,810,304 | 60.16 ± 0.85 | 0.6476 ± 0.0103 | 1.48 ± 0.20 | 32.86 ± 21.70 | 8.56e-5 | 74.8% | 166.4 | 0/3 *(degraded)* |
| **Exp 4A — Tiny Control (no SADL)** | 5 | 66,912 | 69.99 ± 3.43 | 0.7748 ± 0.0339 | 1.46 ± 0.16 | 3.19 ± 1.09 | 0.0277 | 42.2% | 41.0 | 0/5 *(unstable)* |
| **Exp 4B — Tiny + SADL (27× smaller)** | 5 | **66,912** | **72.21 ± 0.35** | **0.8033 ± 0.0034** | 2.68 ± 0.14 | **21.80 ± 1.54** | **0.0986** | **0.1%** | 64.6 | **0/5 (0%)** |

### 2.2 Bonus — Low-Label Regime (10% = 7,843 labeled rows, 100% unlabeled pretraining)

| Model (10% Labels) | Seeds | Enc. Params | Test Acc (%) | Test ROC-AUC | $\Delta$ vs Raw MLP (10%) | $\Delta$ vs XGBoost (10%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (10%)** | 5 | — | **70.19 ± 0.18** | **0.7741 ± 0.0011** | +9.51 pp | 0.00 pp |
| **Raw MLP (10%)** | 5 | — | 60.68 ± 0.38 | 0.6537 ± 0.0039 | 0.00 pp | -9.51 pp |
| **T-JEPA + SADL (1.81M, 10%)** | 5 | 1,810,304 | 65.81 ± 1.49 | 0.7230 ± 0.0191 | **+5.13 pp** | -4.38 pp |
| **Tiny + SADL (67K, 10%)** | 5 | 66,912 | **66.32 ± 0.46** | **0.7236 ± 0.0065** | **+5.64 pp** | **-3.87 pp** |

![Higgs Benchmark Comparison](results/figures/higgs_benchmark_comparison.png)

![SADL Supply-Demand Dynamics and Representation Health](results/figures/sadl_collapse_dynamics.png)

---

## 3. Technical Integration Details

Both upstream repositories (`t-jepa` and `SADL`) are included **strictly unmodified** as pinned git submodules. All integration logic lives in [`experiments/tjepa_sadl.py`](experiments/tjepa_sadl.py):

1. **Zero-parameter hook coupling ($H$ and $Z$):** In `t-jepa/src/encoder.py`, `TabularEncoder` already separates its trunk (`transformer -> dropout1 -> layernorm1`) from its final projection (`fc -> dropout2 -> layernorm2`). We capture $H$ via a forward hook on `context_encoder.encoder.layernorm1` and take $Z$ from `layernorm2`, passing `(H, Z)` directly into unmodified `CanonicalCapacityMatching` from `SADL/src/model/collapse_study/regularizers.py`.
2. **Demand Regularizer (`VISRegularizer(eps=1e-12)` vs `SIGReg`):** Because T-JEPA ends in `LayerNorm` rather than a `BatchNorm1d` projector, `SIGReg` gets trapped at its zero-gradient saddle point near $Z \approx 0$ ($\nabla_Z \text{SIGReg}(0) = 0$), leaving $q \approx 0$ so the supply bridge never activates. Using SADL's official `VISRegularizer` with `eps=1e-12` provides an $O(1)$ quantile-transport gradient from step 1, unlocking the supply-demand bridge.
3. **Unmasked `full_tokens` SADL view:** Applying SADL to randomly masked context views `context_encoder(batch, masks_enc)` allows per-sample column-mask randomness to spoof $k_{\text{exc}}$ while representations remain collapsed under unmasked evaluation ($f_Z = 0.0017$). Evaluating SADL on an unmasked mini-batch slice `batch[:256]` transposed to `[T, B, D]` aligns every column token across the batch so all measured variance is strictly data-dependent and geometrically compatible with `LayerNorm2`.
4. **Non-BatchNorm Sparse Boundary Analysis (`ALOI`, $T / d_{\text{model}} > 1$):** Across all 12 `(dataset, encoder size)` cells under the unified recipe, every configuration with $T / d_{\text{model}} < 1$ (`0.07–0.91`) achieved **0% collapses** and `0.0%–3.3%` dead dims. On sparse high-dimensional ALOI ($D=128$, >80% near-zero entries), controlled ablations showed that `.train()`-mode `dropout=0.005` noise can spoof SADL ($k \approx 0.93$, $q \approx 0.97$ in `.train()` vs `var ≈ 1e-5` in `.eval()`), whereas disabling dropout lets `LayerNorm2` shrink its affine weights and stall `VISReg` at `D ≈ 1.04`. This empirically confirms why SADL's Section 5 notes that non-BatchNorm architectures behave differently in extreme regimes—pointing to a temporary pretraining-only `BatchNorm1d` projector as a clean future fix for sparse $D \gg d_{\text{model}}$ tables.

---

## 4. Scientific Audit Notes on Upstream `t-jepa`

For full transparency when interpreting Higgs numbers across the literature:

- **Audit of `t-jepa/results/higgs_HI/` JSONs:** Inspecting the saved JSON files in `jose-melo/t-jepa` (commit `98dda991`) reveals that all 20 runs for `mlp` (`0.517 ± 0.086`), `dcnv2` (`0.525 ± 0.084`), `autoint` (`0.517 ± 0.086`), and `ft_transformer` (`0.551 ± 0.070`) were accidentally executed with `"test": true, "mock": true, "exp_train_total_epochs": 1` (`support: 128`), whereas `resnet` (`0.705 ± 0.006`) ran with `"mock": false, "exp_train_total_epochs": 200`.
- **Real collapse independently verified:** Crucially, our unmocked, full-dataset training on all 78,439 Higgs rows (`Exp 2`) demonstrates that vanilla T-JEPA **genuinely collapses in 5/5 seeds** (`52.86 ± 0.00%`, `RankMe(flat)=1.33`, `89.4%` dead dims, cosine similarity `0.99996`), and collapses in **11/20 seeds (55%)** across the 6-dataset suite—confirming that the underlying collapse phenomenon rescued by SADL is real.
- **Minor upstream typo in `aloi.py`:** `t-jepa/src/datasets/aloi.py` (line 46) assigns `self.cardinality = []` instead of `self.cardinalities = []`. Our loader ([`experiments/data.py`](experiments/data.py)) handles this cleanly without modifying the `t-jepa` submodule.

---

## 5. Reproducibility Quick Start

### Prerequisites
- Linux with NVIDIA CUDA GPU (tested on RTX 4070 Ti SUPER 16GB, CUDA 12.6)
- [`uv`](https://docs.astral.sh/uv/) package manager

### Setup

```bash
# 1. Clone with pinned upstream submodules (t-jepa @ 98dda991, SADL @ dc19e236)
git clone --recursive https://github.com/hectormh88/t-jepa-sadl-benchmark.git
cd t-jepa-sadl-benchmark

# 2. Install exact Python 3.12 environment via uv
uv sync --python 3.12

# 3. Download the 6 official T-JEPA datasets and verify fixed 80/10/10 splits
./scripts/setup_data.sh
```

### Run Experiments

```bash
# Fast 1-epoch Adult smoke test + bitwise GPU-embedding equivalence check (~20 s)
uv run python experiments/smoke_test_adult.py

# Full Higgs protocol (Exp 1A, 1B, 2, 3, 3b, 3c, 4A, 4B + Bonus 10%; 46 runs)
uv run python experiments/run_all_experiments.py

# Generalization study on remaining 5 datasets (CA, AD, HE, JA, AL; 90 runs)
uv run python experiments/run_generalization_benchmark.py

# Regenerate all figures in results/figures/
uv run python experiments/generate_plots.py
uv run python experiments/generate_generalization_plots.py
```

### Repository Layout

```text
t-jepa-sadl-benchmark/
├── t-jepa/                                  # Unmodified git submodule (commit 98dda991, MIT)
├── SADL/                                    # Unmodified git submodule (commit dc19e236, MIT)
├── experiments/
│   ├── prepare_splits.py                    # Generates/verifies fixed 80/10/10 splits
│   ├── data.py                              # Leak-free preprocessing across all 6 datasets
│   ├── metrics.py                           # RankMe, dead dims, f_Z, cosine, Acc/AUC/RMSE/R2
│   ├── tjepa_sadl.py                        # Clean T-JEPA + SADL integration (0 extra params)
│   ├── downstream.py                        # T-JEPA MLP (linear_per_feature) & XGBoost evaluators
│   ├── smoke_test_adult.py                  # 1-epoch Adult smoke test & equivalence verification
│   ├── run_all_experiments.py               # Multi-seed Higgs protocol + ablations + 10% bonus
│   ├── run_generalization_benchmark.py      # Multi-seed 5-dataset extension & 6-dataset merge
│   ├── generate_plots.py                    # Higgs performance & SADL dynamics figures
│   └── generate_generalization_plots.py     # 6-dataset comparison & health figures
├── data_splits/                             # Exact fixed split indices (*.npz) & splits_summary.json
├── results/
│   ├── figures/                             # Publication-ready PNG figures
│   ├── per_run/                             # 46 per-seed JSON logs with epoch histories (Higgs)
│   └── generalization/per_run/              # 90 per-seed JSON logs with epoch histories (CA/AD/HE/JA/AL)
├── reports/
│   ├── REPORTE_RESULTADOS_HIGGS_ES.md       # Detailed Higgs experimental report (Spanish)
│   └── REPORTE_GENERALIZACION_6_DATASETS_ES.md  # Detailed 6-dataset report (Spanish)
├── scripts/setup_data.sh                    # Automated dataset download & split verification
├── results_summary.{json,csv}               # Higgs aggregated & per-seed metrics
├── results_generalization.{json,csv}        # Unified 6-dataset metrics
├── LICENSE                                  # Apache License 2.0
└── NOTICE                                   # Third-party attributions & MIT notices
```

---

## 6. License & Attribution

- **Original benchmark code, scripts, and documentation:** Licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).
- **Third-party submodules:** [`t-jepa`](https://github.com/jose-melo/t-jepa) (Copyright 2024 Hugo Thimonier) and [`SADL`](https://github.com/zju3dv/SADL) (Copyright 2026 Junhan Sun, Hao Zhao, and Guofeng Zhang) are included unmodified as git submodules and remain under their respective **MIT Licenses**. See [`NOTICE`](NOTICE) for full attributions.
- **Datasets:** Third-party tabular datasets (Higgs, Adult, California Housing, Jannis, Helena, ALOI) are not redistributed or relicensed here and retain their original licenses.

---

## 7. Citations

If you build on this benchmark, please cite both upstream papers:

```bibtex
@inproceedings{thimonier2025tjepa,
  title     = {{T-JEPA}: Augmentation-Free Self-Supervised Learning for Tabular Data},
  author    = {Thimonier, Hugo and de Melo Costa, Jos{\'e} Lucas and Popineau, Fabrice and
               Rimmel, Arpad and Doan, Bich-Li{\^e}n},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2410.05016},
  archivePrefix = {arXiv}
}

@article{sun2026sadl,
  title   = {{SADL}: On the Demand-Supply Geometry of Representation Collapse},
  author  = {Sun, Junhan and Feng, Yigui and Liu, Mingzhe and Xu, Haoyan and
             Ye, Lei and Han, Ziqi and Bai, Hanru and Zhang, Yanzhao and
             Zhao, Hao and Zhang, Guofeng},
  journal = {arXiv preprint arXiv:2611.21596},
  year    = {2026}
}
```

---

## 8. Development & AI Transparency

This benchmark repository was designed, implemented, debugged, executed, and documented in collaboration with **Gemini 4 Neon** through **Google Antigravity**, under human direction, protocol specification, and final review by the repository author. All empirical metrics reported above were produced by real, unmocked GPU executions logged verbatim in [`results_summary.json`](results_summary.json) and [`results_generalization.json`](results_generalization.json), and every script in [`experiments/`](experiments/) is provided to reproduce the findings independently.
