# Experimental Results & Analysis (3-Seed Benchmark)

All metrics below are **held-out Test** results averaged across **3 random seeds (`42, 123, 2026`)** on `130,448` drive-day snapshots (`1,614` unique drives, `146` failed drives).

---

## 1. Main Benchmark: Strict Datacenter SLA (`Drive FAR <= 1%`)

| Model | Test ROC-AUC | Test PR-AUC | Drive FDR (%) | Drive FAR (%) | Drive F1 (%) | Lead Time (Days) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Smartd_Default` *(static rule)* | 0.8095 | 0.1114 | 76.03% | **5.04%** *(violates SLA)* | 67.07% | 10.86 |
| `LogReg` | 0.8387 | 0.3086 | 43.15% | 1.09% | 56.00% | 8.65 |
| `RandomForest` | **0.8533** | 0.2856 | **49.09%** | 1.00% | **61.69%** | 10.31 |
| `XGBoost` | 0.8240 | 0.3040 | 46.35% | 1.02% | 59.18% | 10.08 |
| `MLP_Matched` *(3,649 params)* | 0.8379 | 0.3106 | 43.15% | 1.25% | 55.37% | 8.78 |
| `MLP_Large` *(13,505 params)* | 0.8301 | 0.3310 | 37.67% | 0.89% | 51.13% | 8.29 |
| **`BSplineKAN`** *(3,392 params)* | 0.8500 | 0.3295 | **48.17%** | 1.16% | **60.29%** | 8.86 |
| **`ChebyKAN`** *(2,384 params)* | 0.8528 | 0.3165 | 42.92% | **1.00%** | 55.91% | 8.33 |
| **`FastKAN`** *(3,056 params)* | 0.8498 | **0.3354** | 47.03% | 1.09% | 59.50% | 8.69 |

### Balanced Operating Point (`thr_f1` — Max Validation F1)
- **`FastKAN`** achieves **`61.19%` Drive FDR** (`68.30%` Drive F1, `1.77%` Drive FAR, `9.65` days lead time), outperforming `RandomForest` (`57.08%` FDR), `XGBoost` (`57.53%` FDR), and `MLP_Matched` (`59.36%` FDR).
- **`BSplineKAN`** achieves **`57.31%` Drive FDR** (`66.14%` Drive F1, `1.59%` Drive FAR, `9.66` days lead time).

---

## 2. Linux Daemon Systems Efficiency Profile

| Model | Trainable Params | Serialized Size (KB) | Single-Drive CPU Latency (µs) | Batch-1024 CPU Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `RandomForest` | — *(200 trees)* | 6,610.2 KB | 59,310.2 µs *(59.3 ms)* | 73.1 ms |
| `XGBoost` | — *(200 trees)* | 271.1 KB | 375.0 µs | 1.9 ms |
| `MLP_Large` | 13,505 | 57.4 KB | 138.9 µs | 0.4 ms |
| `MLP_Matched` | 3,649 | 17.8 KB | **98.1 µs** | 0.3 ms |
| **`BSplineKAN`** | 3,392 | 16.8 KB | 984.7 µs | 2.8 ms |
| **`FastKAN`** | 3,056 | 15.1 KB | **262.6 µs** | 0.8 ms |
| **`ChebyKAN`** | **2,384** | **12.0 KB** | 350.2 µs | 1.0 ms |

---

## 3. Ablation Studies (Seed 42)

### Ablation 1: Imbalance Loss Function (`ChebyKAN` & `FastKAN` @ `FAR <= 1%`)
- `FastKAN + WeightedBCE` achieved **`51.37%` Drive FDR** (`1.09%` FAR, `0.3246` PR-AUC).
- `ChebyKAN + BCE` achieved **`46.58%` Drive FDR** (`0.95%` FAR, `0.3390` PR-AUC).
- `Focal_g2` (`gamma=2.0`) over-suppressed confident positives under strict `FAR <= 1%` thresholding (`36.99%`–`40.41%` FDR), whereas `WeightedBCE` and `Focal_g1` balanced precision and recall better.

### Ablation 2: Parameter Compactness (`ChebyKAN` vs `MLP` across widths `8, 16, 32`)
- `ChebyKAN` at width `8` (`1,192` params) achieved `0.3255` PR-AUC and `45.89%` Drive FDR; increasing width to `32` (`4,768` params) degraded PR-AUC to `0.2699` due to overfitting on rare failure modes, confirming **compact KANs generalize best**.

---

## 4. Four Headline Empirical Findings for the Dissertation Paper
1. **Why Static Linux `smartd` Fails:** `Smartd_Default` triggers `5.04%` Drive FAR (~14,600 false drive replacements per quarter in a 290k-drive fleet) and `0.1114` PR-AUC.
2. **KANs vs. Tree Ensembles:** `FastKAN` achieves **#1 Test PR-AUC (`0.3354`)** while being **438× smaller** (`15.1 KB` vs `6,610 KB`) and **226× faster** (`262.6 µs` vs `59,310 µs`) than `RandomForest`, and **18× smaller** and **1.4× faster** than `XGBoost` with higher ROC-AUC (`0.850` vs `0.824`).
3. **KANs vs. MLPs:** `FastKAN` (`3,056` params) beats `MLP_Matched` (`3,649` params) on PR-AUC (`0.3354` vs `0.3106`), ROC-AUC (`0.8498` vs `0.8379`), and strict-SLA Drive FDR (`47.03%` vs `43.15%`), and even beats 4.4× larger `MLP_Large` (`13,505` params) on PR-AUC, ROC-AUC, and Drive FDR (`47.03%` vs `37.67%`).
4. **Intrinsic Physical Interpretability (`fig4`):** KAN 1D sensor curves autonomously rediscover the **USENIX FAST '07 Bathtub Failure Curve** on `SMART 9` (Power-On Hours), the **>40°C Thermal Degradation Knee** on `SMART 194` (Temperature), and smooth nonlinear risk escalation on `SMART 5/197/198`.
