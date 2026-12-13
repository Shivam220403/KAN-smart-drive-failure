# Experiment Design & Engineering Decisions

This note documents **every technical decision** made while building the Backblaze Q1 2024 SMART failure prediction benchmark, **why** each choice was made, and **what pitfalls were avoided**.

---

## 1. Dataset & Cohort Selection
- **Source:** Official Backblaze Q1 2024 Drive Stats archive (`data_Q1_2024.zip`, `959.8 MB` compressed, `91` daily CSVs, `25,189,213` total drive-day rows across `291,331` unique drives and `978` failed drives).
- **Streaming Without Full Extraction:** Rather than extracting `~10 GB` of raw CSVs onto disk, `src/data_pipeline.py` streams `data_Q1_2024.zip` directly via `zipfile.ZipFile` in two passes.
- **10:1 Healthy-to-Failed Drive Cohort:** We retained **all `978` failed drives** and a deterministic stratified random sample (`seed=42`) of **`9,780` healthy drives** (`10,758` unique drives total).
  - *Why:* Preserves realistic severe class imbalance (`~1.49%` positive snapshots) across all drive models while keeping 3-seed CPU training fast (~40 min total for 8 models × 3 seeds + 2 ablations) on a 12-thread laptop CPU.

## 2. Feature Engineering (Universal SMART Sensors + Daemon Velocity)
- **14 Universal SMART Raw Attributes (`>=96.89%` fleet-wide coverage):**
  `smart_1_raw` (Read Error Rate), `smart_3_raw` (Spin-Up Time), `smart_4_raw` (Start/Stop Count), `smart_5_raw` (Reallocated Sectors), `smart_7_raw` (Seek Error Rate), `smart_9_raw` (Power-On Hours), `smart_10_raw` (Spin Retry Count), `smart_12_raw` (Power Cycle Count), `smart_192_raw` (Power-Off Retract Count), `smart_193_raw` (Load Cycle Count), `smart_194_raw` (Temperature °C), `smart_197_raw` (Current Pending Sectors), `smart_198_raw` (Offline Uncorrectable), `smart_199_raw` (UDMA CRC Error Count).
  - *Why:* Using universal attributes avoids vendor-specific `NaN` bias (e.g., `smart_187_raw` is Seagate-specific) and keeps every feature physically intuitive for a viva defense.
- **6 Temporal Rolling Features (`20` features total):**
  7-day rolling deltas (`diff(7)`) for `smart_1_raw`, `smart_5_raw`, `smart_7_raw`, `smart_197_raw`, `smart_198_raw`, plus 7-day rolling mean for `smart_194_raw` (Temperature).
  - *Why:* A lightweight stateful Linux daemon (`smartd`-style) can maintain a 7-day ring buffer per drive in a few bytes of RAM, giving models degradation velocity rather than only static snapshots.

## 3. Pre-Failure Windowing & Leak-Free Splitting
- **14-Day Pre-Failure Window (`target = 1`):** Snapshots within `[T_fail - 14 days, T_fail]` on failing drives are labeled `1` (*imminent failure*), following Botezatu et al. (KDD '16) and Han et al. (StreamDFP, IEEE TC '23).
- **15–30 Day Ambiguous Buffer Excluded:** Snapshots `(T_fail - 30d, T_fail - 15d]` on failing drives are dropped so early-degrading drives are not mislabeled as `0`.
- **Strict Drive-Level Split (`70% / 15% / 15%`):**
  - `Train`: `614,156` rows (`9,180` pos = `1.49%`), `7,530` drives (`685` failed).
  - `Val`: `131,559` rows (`1,955` pos = `1.49%`), `1,614` drives (`147` failed).
  - `Test`: `130,448` rows (`1,923` pos = `1.47%`), `1,614` drives (`146` failed).
  - *Why:* Programmatic `assert` checks guarantee **zero overlapping `serial_number`s** across Train, Val, and Test, eliminating temporal/identity data leakage.

## 4. KAN-Safe Preprocessing (`src/preprocessing.py`)
- Raw SMART counters span `0` to `10^8+` (`smart_1_raw`, `smart_7_raw`). Feeding raw values directly into KANs would push inputs outside B-spline knot grids `[-2.5, 2.5]`, saturate `ChebyKAN`'s `tanh(x) -> ±1`, or escape `FastKAN`'s Gaussian RBF centers.
- **Solution:** `signed_log1p(x) = sign(x) * log1p(|x|)` -> median imputation -> `StandardScaler` (**fit strictly on Train**) -> smooth `[-3.5, 3.5]` clipping.

## 5. Models, Losses & Operating Points
- **Vectorized PyTorch KANs (`src/kan_models.py`):** Implemented pure vectorized `BSplineKAN` (`3,392` params), `ChebyKAN` (`2,384` params), and `FastKAN` (`3,056` params) instead of unvectorized `pykan` (~10–20× faster on CPU).
- **Parameter-Matched & Large MLPs (`src/baselines.py`):** `MLP_Matched` (`(64, 32)`, `3,649` params) and `MLP_Large` (`(128, 64, 32)`, `13,505` params) with `LayerNorm + SiLU + Dropout` and identical `BinaryFocalLoss(alpha=0.75, gamma=2.0)` training.
- **Validation-Only Threshold Selection (`src/evaluate_and_plot.py`):**
  - `thr_f1`: Maximizes snapshot `F1-Score` on Validation.
  - `thr_far1`: Highest-recall threshold achieving **Drive-Level False Alarm Rate `FAR <= 1.0%`** on Validation (standard datacenter SLA).
