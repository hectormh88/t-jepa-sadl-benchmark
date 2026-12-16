# Informe de Resultados: Estabilización de T-JEPA en Higgs mediante SADL

## 1. Resumen Ejecutivo

Se ejecutó de forma completa y reproducible el protocolo experimental sobre el dataset **Higgs** ($N = 98{,}049$, $D = 28$ características, clasificación binaria) bajo una **única partición estratificada fija** (`80 %` train / `10 %` val / `10 %` test; $78{,}439$ / $9{,}805$ / $9{,}805$ filas, tasa positiva $52{,}86\,\%$, guardada en `data_splits/higgs_split.npz`), con escaladores ajustados estrictamente sobre `train` y preentrenamiento auto-supervisado sin etiquetas ni fuga de datos. Tras superar la prueba de humo de 1 época en `adult` (verificando equivalencia numérica exacta `max_abs_diff = 0.000e+00` del embedding categórico nativo en GPU), se corrieron **5 semillas independientes (`[0, 1, 2, 3, 4]`)** en todos los experimentos principales y el Bonus de 10 % de etiquetas, más **3 semillas (`[0, 1, 2]`)** en dos ablaciones de mecanismo (sin tokens `[REG]` y sin puente de suministro SADL).

**Conclusión principal:** La hipótesis experimental se valida de forma contundente. **T-JEPA original colapsa en el 100 % de las semillas (5/5)** al nivel de la clase mayoritaria (`52,86 ± 0,00 %` accuracy, `RankMe flat = 1,33`, `89,4 %` dimensiones muertas). Integrar **SADL** sin modificar la arquitectura ni añadir parámetros rescató el 100 % de las semillas (**0/5 colapsos**), elevando el modelo estándar a **`71,74 ± 0,20 %`** (`ROC-AUC 0,7963`) y llevando al **codificador diminuto (66.912 parámetros, 27× más compacto)** hasta **`72,21 ± 0,35 %`** de precisión y **`0,8033 ± 0,0034` de ROC-AUC** — empatando virtualmente el ROC-AUC de XGBoost (`0,8033`) y superando en **+1,54 pp** al MLP base (`70,67 %`).

---

## 2. Tabla Comparativa Completa (Higgs — Test Fijo, $n_{\text{test}} = 9{,}805$)

Todos los resultados completos por semilla y agregados se encuentran en `results_summary.json` y `results_summary.csv`.

### 2.1 Experimentos Principales y Ablaciones (100 % Etiquetas en Downstream)

| Experimento | Semillas | Params Codificador | Accuracy Test (%) | ROC-AUC Test | RankMe (pool) ↑ | RankMe (flat) ↑ | Var. Media Dim ↑ | Dims Muertas ↓ | Tiempo Pretrain (s) | Tiempo Downstream (s) | Tasa Colapso (<55 %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1A — XGBoost (Techo)** | 5 | — | **72,53 ± 0,14** | **0,8033 ± 0,0007** | — | — | — | — | 0,0 | 0,7 | 0/5 (0 %) |
| **Exp 1B — MLP Base (Suelo)** | 5 | — | 70,67 ± 0,10 | 0,7790 ± 0,0024 | — | — | — | — | 0,0 | 9,8 | 0/5 (0 %) |
| **Exp 2 — T-JEPA Original** | 5 | 1.810.304 | 52,86 ± 0,00 | 0,5235 ± 0,0191 | 1,06 ± 0,01 | 1,33 ± 0,04 | 3,73e-5 | 89,4 % | 116,5 | 9,6 | **5/5 (100 %)** |
| **Exp 3 — T-JEPA + SADL** *(A/B puro)* | 5 | 1.810.304 | **71,74 ± 0,20** | **0,7963 ± 0,0024** | 3,78 ± 0,91 | **67,24 ± 27,58** | 0,0329 | **0,0 %** | 166,1 | 18,8 | **0/5 (0 %)** |
| **Exp 3b — T-JEPA + SADL sin `[REG]`** | 3 | 1.810.176 | **71,83 ± 0,18** | **0,7957 ± 0,0017** | 4,26 ± 0,67 | **73,46 ± 16,38** | 0,0405 | **0,0 %** | 164,8 | 16,3 | **0/3 (0 %)** |
| **Exp 3c — Solo Demanda ($\lambda_S = 0$)** | 3 | 1.810.304 | 60,16 ± 0,85 | 0,6476 ± 0,0103 | 1,48 ± 0,20 | 32,86 ± 21,70 | 8,56e-5 | 74,8 % | 166,4 | 29,9 | 0/3 *(degradado)* |
| **Exp 4A — Diminuto Control (sin SADL)** | 5 | 66.912 | 69,99 ± 3,43 | 0,7748 ± 0,0339 | 1,46 ± 0,16 | 3,19 ± 1,09 | 0,0277 | 42,2 % | 41,0 | 18,5 | 0/5 *(inestable)* |
| **Exp 4B — Diminuto + SADL (27× menor)** | 5 | **66.912** | **72,21 ± 0,35** | **0,8033 ± 0,0034** | 2,68 ± 0,14 | **21,80 ± 1,54** | **0,0986** | **0,1 %** | 64,6 | 10,6 | **0/5 (0 %)** |

### 2.2 Experimento Bonus — Régimen de Pocas Etiquetas (10 % = 7.843 filas etiquetadas)

Preentrenamiento auto-supervisado con el **100 % de las filas de `train` sin etiquetas** (reutilizando los codificadores congelados de Exp 3 y Exp 4B) y ajuste supervisado únicamente sobre el **10 % estratificado** de etiquetas, evaluando en el mismo conjunto de test completo ($9{,}805$ filas):

| Modelo (10 % Etiquetas) | Semillas | Params Codificador | Accuracy Test (%) | ROC-AUC Test | Δ vs MLP Base (10 %) | Δ vs XGBoost (10 %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (10 %)** | 5 | — | **70,19 ± 0,18** | **0,7741 ± 0,0011** | +9,51 pp | 0,00 pp |
| **MLP Base sin preentrenar (10 %)** | 5 | — | 60,68 ± 0,38 | 0,6537 ± 0,0039 | 0,00 pp | -9,51 pp |
| **MLP + T-JEPA + SADL (1,81M, 10 %)** | 5 | 1.810.304 | 65,81 ± 1,49 | 0,7230 ± 0,0191 | **+5,13 pp** | -4,38 pp |
| **MLP + T-JEPA Diminuto + SADL (67K, 10 %)** | 5 | 66.912 | **66,32 ± 0,46** | **0,7236 ± 0,0065** | **+5,64 pp** | **-3,87 pp** |

---

## 3. Gráficos de Rendimiento y Dinámica Anti-Colapso

![Comparativa de Accuracy y ROC-AUC en Higgs (100% y 10% etiquetas)](../results/figures/higgs_benchmark_comparison.png)

![Dinámica de Oferta vs Demanda de SADL y Salud Interna de Embeddings](../results/figures/sadl_collapse_dynamics.png)

---

## 4. Respuestas Explícitas a las 3 Preguntas del Protocolo

### 1. ¿Se reprodujo el colapso en el Experimento 2?
**Sí, de forma total y sistemática (5/5 semillas, 100 % de colapso).**
- En el Experimento 2 (`T-JEPA Original`, `d_model=128`, `8` capas, `1.810.304` parámetros, con 1 token `[REG]`), todas las semillas colapsaron a predecir la clase mayoritaria: **`Accuracy = 52,86 ± 0,00 %`** y **`ROC-AUC = 0,5235 ± 0,0191`**.
- Los diagnósticos internos confirman un colapso geométrico severo: **`RankMe (pooled) = 1,06 ± 0,01`** (de 128 posibles), **`RankMe (flat) = 1,33 ± 0,04`**, varianza media por dimensión de apenas **`3,73 × 10⁻⁵`**, **`89,4 %` de dimensiones muertas**, fracción de energía de excitación $f_Z = 3{,}61 \times 10^{-5}$ y similitud coseno media entre muestras de **`0,99996`**.
- *Nota de auditoría científica:* Al inspeccionar el repositorio oficial `jose-melo/t-jepa`, observamos que sus archivos guardados `results/higgs_HI/{mlp,dcnv2,autoint,ft_transformer}/output_*.json` (que daban `0,517 ± 0,08`) se ejecutaron accidentalmente con `mock=True, epochs=1`. No obstante, nuestro Experimento 2 demuestra que en entrenamiento real completo sobre los 78.439 ejemplos de Higgs, T-JEPA **efectivamente colapsa** al ~52,86 % cuando la profundidad Post-LN supera el efecto estabilizador del token `[REG]`.

### 2. ¿SADL rescató el colapso en los Experimentos 3 y 4?
**Sí, eliminando por completo el colapso (0/5 semillas fallidas tanto en Exp 3 como en Exp 4B) y mejorando drásticamente la salud de las representaciones y la estabilidad entre semillas.**
- **Experimento 3 (Mismo tamaño — Test A/B puro, 1,81M params):**
  - `Accuracy`: sube de `52,86 ± 0,00 %` a **`71,74 ± 0,20 %`** (**+18,88 pp** vs Exp 2; **+1,07 pp** sobre MLP base `70,67 %`).
  - `ROC-AUC`: sube de `0,5235 ± 0,0191` a **`0,7963 ± 0,0024`** (**+0,2729** vs Exp 2; **+0,0174** sobre MLP base).
  - Salud interna: `RankMe (flat)` aumenta **50,7×** (`1,33 → 67,24`), `RankMe (pooled)` sube de `1,06 → 3,78` (`64,45` centrado), la varianza por dimensión crece **~882×** (`3,73e-5 → 0,0329`) y las dimensiones muertas bajan de **`89,4 % → 0,0 %`** en las 5 semillas.
- **Ablaciones clave de Exp 3:**
  - **Sin tokens `[REG]` (Exp 3b, `n_cls_tokens = 0`):** logra **`71,83 ± 0,18 %`** (`ROC-AUC 0,7957`, `RankMe flat = 73,46`, `0,0 %` dims muertas), demostrando que **SADL sustituye completamente la necesidad de tokens `[REG]`**.
  - **Sin puente de suministro SADL (Exp 3c, solo `VISReg` con $\lambda_S = 0$):** cae a **`60,16 ± 0,85 %`** (`ROC-AUC 0,6476`, `74,8 %` dims muertas, varianza `8,56e-5`, oferta del codificador atascada en $k \approx 0{,}04$ pese a demanda $q \approx 0{,}90$). Esto valida directamente la tesis central de SADL: **regularizar solo el extremo $Z$ no evita el colapso del codificador $H$; el puente de suministro $\mathcal{S}(H, \text{sg}(Z))$ aporta +11,58 pp de precisión y elimina el 74,8 % de dimensiones muertas**.
- **Experimento 4 (Codificador Diminuto — 66.912 params, compresión 27,1×):**
  - Sin SADL (**Exp 4A**): altamente inestable (**`69,99 ± 3,43 %`**, cayendo hasta `65,07 %` en semilla 3 y `67,70 %` en semilla 2; `ROC-AUC 0,7748 ± 0,0339`, `RankMe flat = 3,19`, **`42,2 %` dimensiones muertas**).
  - Con SADL (**Exp 4B**): alcanza **`72,21 ± 0,35 %`** (**+2,21 pp** de media y **10× menor desviación estándar** frente al control), **`ROC-AUC = 0,8033 ± 0,0034`**, `RankMe (flat) = 21,80` (**6,8× mayor**), varianza `0,0986` y apenas **`0,1 %` dimensiones muertas**, preentrenando en solo **`64,6 s`** (2,6× más rápido que el modelo estándar). Sorprendentemente, el codificador diminuto estabilizado con SADL **supera al modelo estándar en +0,47 pp de precisión y +0,0070 de ROC-AUC**, confirmando la promesa central de SADL para codificadores compactos.

### 3. ¿Cómo queda frente a XGBoost?
- **Con el 100 % de las etiquetas:**
  - **XGBoost (Exp 1A):** `72,53 ± 0,14 %` Accuracy | `0,8033 ± 0,0007` ROC-AUC.
  - **T-JEPA + SADL Estándar (Exp 3, 1,81M):** `71,74 ± 0,20 %` Accuracy → brecha de **`-0,79 pp`** en Accuracy (`-0,0070` en ROC-AUC). Sin `[REG]` (Exp 3b): brecha de **`-0,69 pp`**.
  - **T-JEPA + SADL Diminuto (Exp 4B, 67K):** `72,21 ± 0,35 %` Accuracy → brecha de solo **`-0,32 pp`** en Accuracy, con **empate virtual en ROC-AUC (`0,80332` vs `0,80334`, brecha `-0,00002`)** (y en 2 de las 5 semillas individuales, semillas 1 y 2/4, el codificador diminuto supera en ROC-AUC o Accuracy al promedio de XGBoost). Frente al MLP base sin preentrenar (`-1,86 pp` debajo de XGBoost), SADL cierra el **83 % de la brecha** entre MLP y XGBoost.
- **En el Bonus con el 10 % de las etiquetas (7.843 filas etiquetadas):**
  - **XGBoost (10 %):** `70,19 ± 0,18 %` Accuracy | `0,7741 ± 0,0011` ROC-AUC.
  - **MLP Base (10 %):** `60,68 ± 0,38 %` Accuracy (`-9,51 pp` frente a XGBoost).
  - **T-JEPA + SADL Estándar (10 %):** `65,81 ± 1,49 %` Accuracy → ganancia de **`+5,13 pp`** sobre MLP base (`+0,0694` ROC-AUC), brecha de **`-4,38 pp`** frente a XGBoost.
  - **T-JEPA Diminuto + SADL (10 %):** `66,32 ± 0,46 %` Accuracy → ganancia de **`+5,64 pp`** sobre MLP base (`+0,0699` ROC-AUC), reduciendo la brecha frente a XGBoost en un 59 % (de `-9,51 pp` a **`-3,87 pp`**), aunque XGBoost mantiene el liderazgo en este régimen de bajas etiquetas.

---

## 5. Decisiones Técnicas de Integración (Documentación de la Sección 4)

1. **Acoplamiento sin cambios de arquitectura (`0` parámetros extra):** En `t-jepa/src/encoder.py`, `TabularEncoder` ya cuenta con una etapa troncal `transformer → dropout1 → layernorm1` seguida de una proyección final `fc → dropout2 → layernorm2`. Se capturó `H` mediante un *forward hook* sobre `layernorm1` y se usó la salida `Z` de `layernorm2` como extremo de demanda de `CanonicalCapacityMatching` (importado directamente de `SADL/src/model/collapse_study/regularizers.py`).
2. **Tokens vs Mean-Pooling y vista sin máscara (`full_tokens`):**
   - Durante el diagnóstico inicial comprobamos que aplicar SADL sobre `context_encoder(batch, masks_enc)` (máscaras aleatorias distintas por muestra) permite que la varianza combinatoria de muestreo de columnas engañe a $k_{\text{exc}}$ y a `SIGReg`, manteniendo el colapso al evaluar sin máscara (`f_Z = 0,0017`).
   - Asimismo, forzar varianza unitaria sobre el *mean pooling* de los 29 tokens induce correlación artificial entre columnas y degrada la pérdida JEPA.
   - La solución óptima y limpia (sin alterar el brazo predictivo de T-JEPA) fue evaluar SADL sobre una sub-muestra sin máscara `batch[:256]` a nivel de **todos los tokens por columna** (`Z_full.transpose(0, 1)` de forma `[T, B, D]`), donde cada columna $t$ es idéntica a través del batch $B$, garantizando que toda varianza medida sea 100 % dependiente de los datos y geométricamente compatible con `LayerNorm2`.
3. **Selección del *Demand Regularizer* (`VISRegularizer`, `eps=1e-12`):**
   - Como T-JEPA utiliza `LayerNorm` en lugar de un proyector `BatchNorm1d`, `SIGReg` queda atrapado en su punto silla en $Z \approx 0$ ($\nabla_Z \text{SIGReg}(0) = 0$), impidiendo que la demanda $q$ supere 0 y desactivando el puente SADL.
   - Reemplazar `SIGReg` por `VISRegularizer` (incluido oficialmente en `SADL/src/model/collapse_study/regularizers.py`, con `eps=1e-12` para evitar la zona muerta del `clamp_min`) aporta un gradiente de transporte cuantil $O(1)$ desde el primer paso, activando el puente SADL ($\lambda_D = 0{,}2$, $\lambda_S = 0{,}05$, $\alpha = 0{,}5$, $\text{ridge} = 10^{-3}$, $\text{SNR} = 9{,}0$).
4. **Protocolo Downstream:** Se empleó la arquitectura MLP de `t-jepa/src/models/mlp.py` (`4` capas, `hidden_dim=256`, `dropout=0,1`, `BatchNorm1d`, `AdamW`, `CosineAnnealingLR`, *early stopping* por `val_loss`) con el adaptador `linear_per_feature` (el mismo seleccionado en `t-jepa/src/benchmark/tuned_config/higgs/mlp_higgs_tuned.json`), idéntico en todos los experimentos con embeddings congelados.

---

## 6. Reproducibilidad y Artefactos Generados

- **Entorno:** `.venv` gestionado con `uv` (Python 3.12, PyTorch 2.14.1+cu126) definido en `pyproject.toml`.
- **Particiones fijas:** `data_splits/higgs_split.npz`, `data_splits/adult_split.npz`, `data_splits/splits_summary.json`.
- **Código del protocolo:**
  - `experiments/prepare_splits.py` — generación de particiones estratificadas fijas.
  - `experiments/data.py` — carga y preprocesado sin fuga de datos.
  - `experiments/metrics.py` — cálculo de RankMe, varianza, dimensiones muertas, $f_Z$, accuracy y ROC-AUC.
  - `experiments/tjepa_sadl.py` — integración limpia de `t-jepa` y `SADL`.
  - `experiments/downstream.py` — evaluadores XGBoost y MLP.
  - `experiments/smoke_test_adult.py` — prueba de humo y verificación de equivalencia numérica en `adult`.
  - `experiments/run_all_experiments.py` — runner completo multi-semilla con guardado incremental.
  - `experiments/generate_plots.py` — generación de figuras en `results/figures/`.
- **Métricas y resultados:** `results_summary.json`, `results_summary.csv`, y logs individuales en `results/per_run/`.
- **Extensión de generalización (6 datasets oficiales de T-JEPA):** Ver [`REPORTE_GENERALIZACION_6_DATASETS_ES.md`](REPORTE_GENERALIZACION_6_DATASETS_ES.md), `../results_generalization.json` y `../results_generalization.csv`.
