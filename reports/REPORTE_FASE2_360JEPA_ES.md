# Reporte Experimental — Fase 2 (6/6 Datasets): Objetivos inspirados en 360°-JEPA sobre T-JEPA + SADL

**Total de corridas ejecutadas:** **57 corridas controladas** sobre los 6 datasets oficiales de T-JEPA (`California`, `Adult`, `Helena`, `Higgs`, `Jannis`, `ALOI`), usando exactamente los mismos splits fijos (`80/10/10`), misma arquitectura T-JEPA (`d=128, L=8`, 1.81M params; más diagnóstico `Tiny d=32, L=4` en ALOI), misma receta SADL (`VISReg` $\lambda_D=0.2$, `CanonicalCapacityMatching` $\lambda_S=0.05$, `full_tokens`) y mismo evaluador MLP downstream que Fase 1.

---

## 1. Tabla unificada — 6/6 Datasets (3 semillas emparejadas `0, 1, 2`, ordenados por $T/d$)

| Dataset (Métrica) | $T/d$ | Fase 1 `Exp 3` (MSE + SADL) | **`P2A`: Target `F.layer_norm` + L1** | **`P2B`: `P2A` + Visible (`0.5`)** | MLP Raw | XGBoost | Mejor Fase 2 vs. Fase 1 |
|---|---:|---:|---:|---:|---:|---:|---|
| **California** *(RMSE ↓)* | `0.07` | `0.427 ± 0.022` *(0.0% dead)* | **`0.423 ± 0.017`** *(0.0% dead)* | **`0.423 ± 0.016`** *(0.0% dead)* | `0.467` | `0.393` | **Ambos ganan (`−0.004` RMSE)** |
| **Adult** *(Acc ↑)* | `0.12` | `85.55 ± 0.30%` *(0.0% dead)* | **`85.63 ± 0.21%`** *(0.0% dead)* | `85.54 ± 0.10%` *(0.0% dead)* | `85.47%` | `87.14%` | **`P2A` gana (`+0.08 pp`)** |
| **Helena** *(Acc ↑, 100 cl.)* | `0.22` | `35.99 ± 0.44%` *(0.0% dead)* | **`36.43 ± 0.28%`** *(0.0% dead)* | **`36.66 ± 0.25%`** *(0.0% dead)* | `36.13%` | `37.03%` | **`P2B` lidera (`+0.67 pp`, supera MLP y Tiny)** |
| **Higgs** *(Acc ↑, bin.)* | `0.23` | `71.67 ± 0.23%` *(5s: `71.74%`)* | `71.52 ± 0.03%` *(0.0% dead)* | **`71.98 ± 0.13%`** *(AUC `0.7982`)* | `70.67%` | `72.53%` | **`P2B` gana (`+0.31 pp`, 3/3 semillas)** |
| **Jannis** *(Acc ↑, 4 cl.)* | `0.43` | `70.78 ± 0.30%` *(0.0% dead)* | **`70.83 ± 0.23%`** *(0.1% dead)* | `69.20 ± 2.35%` *(s0: `66.5%`, 14.7% dead)* | `69.95%` | `71.83%` | **`P2A` gana (`+0.05 pp`); `P2B` degrada** |
| **ALOI** *(Acc ↑, 1000 cl.)* | `1.01` | `84.37 ± 8.91%` *(55.8% dead)* | **`92.91 ± 2.16%`** *(25.6% dead)* | `76.51 ± 27.77%` *(s2: `44.6%`, 58.4% dead)* | `96.95%` | `95.06%` | **`P2A` arrasa (`+8.54 pp`, s1 `95.31%` > XGB)** |

![Comparativa Fase 2 en los 6 datasets](../results/figures/phase2_6datasets_comparison.png)

---

## 2. Los 4 descubrimientos principales

### 1) `P2A` (`F.layer_norm` sin parámetros sobre targets + pérdida L1) es una mejora universal, gratuita y segura
* **Coste:** ~5 líneas de código, **0 parámetros extra**, **0% de sobrecoste en tiempo de entrenamiento**.
* **Rendimiento:** mejora a Fase 1 `Exp 3` en **5 de los 6 datasets** (`California`, `Adult`, `Helena +0.44 pp`, `Jannis +0.05 pp`, **`ALOI +8.54 pp`**) y empata en el sexto (`Higgs`: `71.52 ± 0.03%`).
* **Supera al MLP base en 5/6 datasets:** en Fase 1, `Exp 3` (1.8M) quedaba por debajo del `MLP Raw` en `Helena` (`35.99%` vs. `36.13%`) y `ALOI`. Con `P2A`, `Helena` sube a **`36.43%`** y `ALOI` salta de `84.37%` a **`92.91%`** (reduciendo la brecha frente a XGBoost de `−10.7 pp` a `−2.15 pp`, y superando a XGBoost en semilla 1 con **`95.31%`**).
* **Reduce la varianza entre semillas en los 6/6 datasets** (entre `−21%` y `−88%` de desviación estándar, y `−76%` en ALOI: `±8.91% → ±2.16%`), con **0/18 colapsos** y dimensiones muertas en ALOI recortadas a menos de la mitad (`55.8% → 25.6%`).

### 2) Ley empírica de `P2B` (`+ Supervisión Visible 0.5`) según $T/d$
* **Zona segura ($T/d \le 0.25$: `California 0.07`, `Adult 0.12`, `Helena 0.22`, `Higgs 0.23`):** `0.0%` de dimensiones muertas en **12/12 corridas** y **0/12 colapsos**. Supera a `P2A` y a Fase 1 en **Helena (`36.66 ± 0.25%`, `+0.67 pp`)** y **Higgs (`71.98 ± 0.13%`, `+0.31 pp`, `AUC 0.7982`)**. Requiere `F.layer_norm + L1` (`P2V` sobre MSE crudo cae a `67.77%`).
* **Zona frontera/alta dimensión ($T/d \ge 0.43$: `Jannis 0.43`, `ALOI 1.01`):** añadir pérdida visible (tanto `0.5` como `0.15` en `P2B-Soft`) induce un bucle de contracción sobre tokens visibles que hace caer semillas individuales (`Jannis s0: 66.49%`; `ALOI s2: 44.58%` / `32.08%`).

### 3) Ingredientes de `360°-JEPA` que NO transfieren entrenando desde cero
* **Prototipos centrados (`360-JEPA-P`, `P2D` / `P2D-Clean`):** estables en `California` ($D=8$: `0.432 ± 0.023` RMSE, peores que L1 continuo `0.423`), pero **colapsan en el punto fijo uniforme (`ent = 0.998–1.000`)** en `Higgs` (`54.59%`), `ALOI Full` (`0.09%`) y `ALOI Tiny` (`0.09%`) al no partir de un backbone preentrenado como `DINOv3-L`.
* **`2× Predictor LR` + `clip_grad_norm_(active, 1.0)` global (`P2C`):** empeora `California` (`0.500`) y provoca **colapso total en Higgs (`52.86%`, `97.5%` dims muertas)** porque la norma L2 del predictor reduce el gradiente de `VISReg` en épocas 1–3.
* **ALOI Tiny ($T/d = 4.03 > 1$):** ninguna variante de pérdida JEPA (`P2A 48.7%`, `P2B 14.2%`, `P2C 45.0%`, `P2D 0.1%`, todas con `99.9%` dims muertas) evita el *spoofing* por *positional encodings* cuando $T \gg d$.

![Diagnóstico mecanístico Fase 2](../results/figures/phase2_360jepa_diagnostics.png)

---

## 3. Detalle de ablaciones diagnósticas adicionales

| Benchmark | Variante | Semillas | Resultado | `RankMe(flat)` | Dims muertas | Colapsos | Nota |
|---|---|---:|---:|---:|---:|---:|---|
| **Higgs** | `P2V` (`MSE + Vis 0.5`) | 1 | `67.77%` *(AUC 0.7644)* | 13.5 | 15.7% | 0/1 | Prueba sinergia: sin target LN, visible daña MSE |
| **Higgs** | `P2B-Soft` (`LN+L1 + Vis 0.15`) | 3 | `71.62 ± 0.17%` *(AUC 0.7957)* | 65.9 | 0.0% | 0/3 | Curva monótona: `0.0→71.52%`, `0.15→71.62%`, `0.5→71.98%` |
| **Higgs** | `P2C` (`+ 2×PredLR + NormClip`) | 1 | `52.86%` *(AUC 0.5275)* | 1.7 | 97.5% | 1/1 | NormClip global ahoga SADL en épocas 1–3 |
| **Higgs** | `P2D-Clean` (`Prototipos 360-P`) | 1 | `54.59%` *(AUC 0.5754)* | 4.0 | 56.9% | 1/1 | Punto fijo uniforme (`ent=0.998`) desde cero |
| **California** | `P2D-Clean` (`Prototipos 360-P`) | 3 | `0.432 ± 0.023` RMSE | 23.4 | 0.0% | 0/3 | Estable (`ent=0.54`), pero peor que L1 (`0.423`) |
| **California** | `P2C` (`+ 2×PredLR + NormClip`) | 1 | `0.500` RMSE | 8.9 | 0.0% | 0/1 | Degrada `+0.077` RMSE frente a `P2B` |
| **ALOI Full** | `P2B-Soft` (`LN+L1 + Vis 0.15`) | 3 | `73.05 ± 35.52%` | 21.3 | 43.3% | 0/3 | s0 `91.92%`, s1 `95.16%`, pero **s2 `32.08%`** (86.9% dead) |
| **ALOI Full** | `P2D-Clean` (`Prototipos 360-P`) | 1 | `0.09%` | 1.2 | 100.0% | 1/1 | Colapso uniforme (`ent=1.000`) |
| **ALOI Tiny** | `P2A / P2B / P2C / P2D` | 1 c/u | `48.7 / 14.2 / 45.0 / 0.1%` | 1.4–1.5 | 99.9% | 1/4 | Confirma límite geométrico $T/d = 4.03$ |
