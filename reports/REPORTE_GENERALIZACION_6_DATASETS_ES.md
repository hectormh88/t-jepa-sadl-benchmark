# Informe de Generalización: T-JEPA + SADL en los 6 Datasets Oficiales de T-JEPA

## 1. Resumen Ejecutivo

Para evaluar si la estabilización de **T-JEPA mediante SADL** descubierta en **Higgs** generaliza a todo el espectro de tareas tabulares del benchmark oficial de T-JEPA (*ICLR 2025*), se ejecutó la **misma receta unificada de SADL sin ningún ajuste de hiperparámetros por dataset** (`VISRegularizer(eps=1e-12)` + `CanonicalCapacityMatching`, $\lambda_D = 0{,}2$, $\lambda_S = 0{,}05$, vista completa `full_tokens`) en los **6 datasets oficiales** (`higgs`, `adult`, `california`, `jannis`, `helena` y `aloi`) — abarcando **clasificación binaria, multiclase (4, 100 y 1.000 clases) y regresión**, con características mixtas y puramente numéricas ($D \in [8, 128]$).

Todos los datasets usan **particiones fijas `80/10/10` sin fuga de datos** (`data_splits/*_split.npz`), **5 semillas** en `higgs` y **3 semillas (`[0, 1, 2]`)** en los 5 datasets adicionales (**136 corridas totales**; métricas completas en `results_generalization.json` y `results_generalization.csv`).

### Hallazgos Principales
1. **Rescate universal en el modelo estándar (`Exp 3` vs `Exp 2`, ~1,81M parámetros, 0 parámetros añadidos):**
   - **6 de 6 datasets ganados** frente a T-JEPA original (`+18,88 pp` en Higgs, `+5,28 pp` en Adult, `-0,59 RMSE` en California, `+10,31 pp` en Jannis, `+5,21 pp` en Helena y `+53,24 pp` en ALOI).
   - **Tasa global de colapso reducida del 55 % (`11/20` semillas en Exp 2) al 0 % (`0/20` semillas en Exp 3).**
   - **`0,0 %` dimensiones muertas** en 5 de los 6 datasets (`HI, AD, CA, JA, HE`) y aumento del rango efectivo (`RankMe flat`) de **16× a 57×**.
   - Supera al MLP base sin preentrenar en **4 de 6 datasets** (`Higgs`, `Adult`, `California`, `Jannis`) y empata en `Helena`.
2. **Compresión 26×–27× (`Exp 4B`, codificador diminuto ~65K–73K parámetros):**
   - **0 % de colapsos** en 5 de 6 datasets (`HI, AD, CA, JA, HE`), superando incluso al modelo estándar 27× más grande y al MLP base en **Higgs** (`72,21 %`, empatando el ROC-AUC `0,8033` de XGBoost), **Helena** (`36,61 %`, a solo `-0,42 pp` de XGBoost) y **Adult** (`85,88 %`), y mejorando `-0,023 RMSE` sobre MLP base en **California** (`0,444` vs `0,467`).
3. **Condición de frontera descubierta y diagnosticada (`ALOI`, $D = 128$ disperso, 1.000 clases):**
   - En `ALOI` (histogramas de color con >80 % de valores cercanos a 0 y $T = 129$ tokens), aunque `Exp 3` rescata el colapso frente a `Exp 2` (`31,13 % → 84,37 %`, `2/3 → 0/3` colapsos), persiste degradación parcial (`55,8 %` dims muertas) y `Exp 4B (Tiny, d=32)` colapsa en `2/3` semillas (`29,18 %`).
   - Los diagnósticos controlados aislaron la causa exacta: sin un proyector `BatchNorm1d`, en tablas muy dispersas con $T \gg d_{\text{model}}$, la pérdida SADL en modo `.train()` sufre **explotación del ruido de dropout** (`k=0,93, q=0,97` en `.train()`, pero `var=1e-5` en `.eval()`), y en modo determinista (sin dropout) `LayerNorm2` encoge sus pesos afines dejando `VISReg` atrapado en la meseta `D ≈ 1,05`. Este resultado caracteriza empíricamente la limitación abierta señalada en la Sección 5 del paper original de SADL respecto a arquitecturas sin `BatchNorm`.

---

## 2. Tabla Comparativa Unificada (Los 6 Datasets Oficiales de T-JEPA)

Métrica principal en el conjunto de test fijo (`Accuracy % ↑` para `HI, AD, JA, HE, AL`; `RMSE estandarizado ↓` para `CA`). Se reporta `media ± DE` sobre las semillas ejecutadas (`n=5` en Higgs, `n=3` en el resto).

| Dataset (Tarea, $N$, $D$, $K$) | Métrica | **Exp 1A XGBoost** | **Exp 1B MLP Base** | **Exp 2 T-JEPA Orig (1,8M)** | **Exp 3 T-JEPA + SADL (1,8M)** | **Exp 4A Tiny Ctrl (67K)** | **Exp 4B Tiny + SADL (67K)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Higgs (HI)** *(Bin, 98k, $D=28$)* | Acc ↑ | **72,53 ± 0,14 %** | 70,67 ± 0,10 % | 52,86 ± 0,00 % *(5/5 col.)* | **71,74 ± 0,20 %** *(0/5)* | 69,99 ± 3,43 % | **72,21 ± 0,35 %** *(0/5)* |
| **Adult (AD)** *(Bin, 49k, $D=14$)* | Acc ↑ | **87,14 ± 0,16 %** | 85,47 ± 0,09 % | 80,27 ± 5,41 % *(1/3 col.)* | **85,55 ± 0,30 %** *(0/3)* | 85,95 ± 0,23 % | **85,88 ± 0,29 %** *(0/3)* |
| **California (CA)** *(Reg, 20k, $D=8$)* | RMSE ↓ | **0,393 ± 0,006** | 0,467 ± 0,033 | 1,018 ± 0,000 *(3/3 col.)* | **0,427 ± 0,022** *(0/3)* | 0,514 ± 0,062 | **0,444 ± 0,018** *(0/3)* |
| **Jannis (JA)** *(4-cls, 84k, $D=54$)* | Acc ↑ | **71,83 ± 0,06 %** | 69,95 ± 0,13 % | 60,47 ± 7,52 % *(degr.)* | **70,78 ± 0,30 %** *(0/3)* | 67,53 ± 6,55 % | 69,56 ± 2,34 % *(0/3)* |
| **Helena (HE)** *(100-cls, 65k, $D=27$)* | Acc ↑ | **37,03 ± 0,05 %** | 36,13 ± 0,16 % | 30,78 ± 6,89 % *(degr.)* | 35,99 ± 0,44 % *(0/3)* | 34,69 ± 0,71 % | **36,61 ± 0,55 %** *(0/3)* |
| **ALOI (AL)** *(1000-cls, 108k, $D=128$)* | Acc ↑ | 95,06 ± 0,04 % | **96,95 ± 0,14 %** | 31,13 ± 53,74 % *(2/3 col.)* | **84,37 ± 8,91 %** *(0/3)* | 96,49 ± 0,35 % | 29,18 ± 50,37 % *(2/3 col.)* |

### Salud Interna de Representaciones (RankMe, Dimensiones Muertas y Tasa de Colapso)

| Dataset | Exp 2 `RankMe(flat)` | **Exp 3 `RankMe(flat)`** | Exp 2 Dims Muertas | **Exp 3 Dims Muertas** | Exp 4A `RankMe(flat)` / Muertas | **Exp 4B `RankMe(flat)` / Muertas** | Colapsos (Exp 2 → Exp 3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Higgs (HI)** | 1,33 | **67,24** *(50,7×)* | 89,4 % | **0,0 %** | 3,19 / 42,2 % | **21,80 / 0,1 %** | 5/5 → **0/5** |
| **Adult (AD)** | 1,88 | **102,82** *(54,7×)* | 59,3 % | **0,0 %** | 11,77 / 0,1 % | **56,30 / 0,0 %** | 1/3 → **0/3** |
| **California (CA)** | 1,10 | **17,92** *(16,3×)* | 95,1 % | **0,0 %** | 2,97 / 1,6 % | **16,23 / 0,0 %** | 3/3 → **0/3** |
| **Jannis (JA)** | 1,50 | **82,16** *(54,8×)* | 86,2 % | **0,0 %** | 2,68 / 39,5 % | 3,36 / 39,8 % | 0/3 *(degr.)* → **0/3** |
| **Helena (HE)** | 1,22 | **69,52** *(57,0×)* | 92,6 % | **0,0 %** | 5,24 / 2,5 % | **10,17 / 3,3 %** | 0/3 *(degr.)* → **0/3** |
| **ALOI (AL)** | 1,25 | **20,30** *(16,2×)* | 98,3 % | 55,8 % | 4,01 / 52,7 % | 1,59 / 99,8 % | 2/3 → **0/3** |
| **Total (20 semillas)** | — | **6/6 victorias** | **86,8 % media** | **0,0 % en 5/6** | — | **0 % col. en 5/6** | **11/20 (55 %) → 0/20 (0 %)** |

---

## 3. Gráficos Comparativos (6 Datasets)

![Rendimiento en los 6 datasets oficiales de T-JEPA](../results/figures/generalization_6datasets_performance.png)

![Dimensiones muertas y RankMe en los 6 datasets](../results/figures/generalization_6datasets_health.png)

---

## 4. Análisis Técnico del Límite Observado en ALOI ($D = 128$, disperso)

Al cruzar las 12 combinaciones `(dataset, tamaño)` bajo la misma receta unificada de SADL observamos una separación muy nítida gobernada por la razón $T / d_{\text{model}}$ (número de tokens frente a dimensión latente) y la dispersión de las entradas:

| Régimen | Configuraciones | $T / d_{\text{model}}$ | Dims Muertas | Comportamiento |
| :--- | :--- | :---: | :---: | :--- |
| **Estable ($T / d_{\text{model}} < 1$)** | `CA, AD, HE, HI, JA` (Std) + `CA, AD, HE, HI` (Tiny) | $0{,}07\text{–}0{,}91$ | **0,0 %–3,3 %** | Rescate completo, 0 % colapsos, varianza real alta (`eval_var = 0,03–0,74`). |
| **Frontera ($T / d_{\text{model}} > 1$)** | `AL` (Std: $1{,}01$), `JA` (Tiny: $1{,}72$), `AL` (Tiny: $4{,}03$) | $1{,}01\text{–}4{,}03$ | 39,8 %–99,8 % | En `ALOI` (histogramas muy dispersos), `k ≈ 0,93` y `q ≈ 0,97` en `.train()`, pero `var ≈ 1e-5` en `.eval()`. |

Para aislar la causa raíz se ejecutaron tres diagnósticos dirigidos adicionales sobre `jannis Tiny` y `aloi`:
1. **SADL por columna vectorizado (`full_per_col_batched`):** elimina la covarianza entre *positional encodings* de distintas columnas; aun así `aloi` mantuvo `k=0,924, q=0,968` en `.train()` y `var=1e-5` en `.eval()`, probando que el ruido no venía solo de los *positional encodings* sino de **explotación de dropout (`p=0,005`) sobre 129 tokens dispersos**.
2. **Rama SADL determinista (sin dropout en la vista completa, $\lambda_D = 0{,}2$ y $\lambda_D = 2{,}0$):** impide explotar dropout, pero en `aloi` sin un proyector `BatchNorm1d`, `LayerNorm2` encoge sus pesos afines llevando `jepa_loss → 0` mientras `VISReg` se estanca en la meseta `D ≈ 1,04` (`q ≈ 0,03`, puente inactivo).

**Implicación científica:** Esta evidencia delimita con precisión dónde funciona SADL sin alterar la arquitectura de T-JEPA (todos los datasets densos/mixtos y todos los casos $T < d_{\text{model}}$, logrando 0/20 colapsos en `Exp 3`) y señala una vía clara de trabajo futuro para tablas muy dispersas con $D \gg d_{\text{model}}$: incorporar un proyector auxiliar `BatchNorm1d` únicamente durante el preentrenamiento (descartado en inferencia, como en LeWM/INTACT) para anclar la varianza unitaria por lote desde el paso 0.

---

## 5. Artefactos y Reproducibilidad

- Runner de generalización: `experiments/run_generalization_benchmark.py`
- Generador de figuras: `experiments/generate_generalization_plots.py`
- Datos estructurados (6 datasets unificados): `results_generalization.json` y `results_generalization.csv`
- Registros individuales por semilla: `results/generalization/per_run/` (90 JSON) + `results/per_run/` (46 JSON de Higgs)
- Reporte detallado del protocolo en Higgs (incluyendo ablaciones `[REG]`, $\lambda_S=0$ y Bonus 10 %): [`REPORTE_RESULTADOS_HIGGS_ES.md`](REPORTE_RESULTADOS_HIGGS_ES.md)
