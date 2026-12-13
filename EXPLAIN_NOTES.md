# Panel & Viva Explanation Notes (`EXPLAIN_NOTES.md`)

12 likely panel/viva questions with concise 2-sentence answers backed by the paper's saved numbers. *(Not part of the paper.)*

---

### 1. Why test KANs instead of just using XGBoost or a small MLP?
Compact KANs (`ChebyKAN` 10.3 KB, `FastKAN` 13.4 KB) match `XGBoost` (22.3 KB) and `MLP-Matched` (15.7 KB) in footprint and single-thread speed while learning smooth 1D edge functions $\phi_{q,p}(z)$ that can be plotted directly without post-hoc approximations. However, at the strict 1.0% FAR SLA, they do not beat `XGBoost` or `RawRule-Sum`, so their main advantage is limited to balanced Max-$F_1$ recall (`68.7%`/`68.5%`) and direct edge inspectability.

### 2. Why does the simple `RawRule-Sum` heuristic tie or beat ML models at 1% FAR?
`RawRule-Sum` sums $\ln(1 + x_c)$ over the three strongest hardware failure counters (SMART 5, 197, 198), achieving `48.5 ± 7.4%` oracle 1%-FAR FDR and `0.77%` realized FAR in just `0.1 KB` and `2.3 µs`. Because reallocated and pending sector counts already dominate imminent-failure signal at very low false-alarm budgets, multivariate ML only separates from `RawRule-Sum` at the higher-recall Max-$F_1$ operating point (`68.7%` vs. `63.6%` Drive $F_1$).

### 3. Why did you downsample healthy drives 10:1, and how does that affect precision?
We retained all 978 failed drives and sampled 9,780 healthy drives (`10:1` drive ratio, 10,758 drives total) to keep 3-split CPU training and profiling tractable across all 11 models. Because `10:1` sampling inflates cohort precision to `~77–86%`, we convert realized `(FDR, FAR)` via Bayes' rule using full-fleet prevalence (`0.336%` quarterly; `0.094%` March one-month), yielding realistic fleet precision of `12–19%` on the 3-split benchmark and `5.0–15.0%` on March.

### 4. Why are the March holdout FARs (0.13–0.57%) much lower than 1.0%, and is March drive-disjoint?
The March threshold (`thr_far1`) is calibrated on Jan 1–Feb 29 healthy drives, which span two months of daily snapshots and therefore have higher per-drive maximum scores than a single-month March window, making the threshold conservative (`0.13–0.57%` FAR). Importantly, March is a temporal holdout rather than a drive-disjoint split: surviving test drives appear in Jan–Feb training as healthy rows.

### 5. Why do the partial-dependence curves flatten on the right side of SMART 5, 197, and 198?
That flat plateau is caused by our `[-3.0, 3.0]` z-score clipping boundary (around 20 reallocated, 4 pending, and 3 uncorrectable sectors), not by the model learning that higher counts are safe. Clipping keeps inputs inside the fixed B-spline knot grid and Gaussian RBF centers, at the cost of making the models blind to differences above $z = +3.0$.

### 6. Why did you choose Focal Loss ($\gamma = 2$) if WeightedBCE has higher Val PR-AUC on FastKAN?
In `scripts/02_run_experiments.py`, loss selection maximized a 3-seed validation composite (`Val PR-AUC + 0.35 × Val Exact-1% FDR`) averaged across `FastKAN` and `ChebyKAN`, where `Focal (γ=2)` scored highest (`0.5074` vs. `0.5072` `WeightedBCE`). Within overlapping 3-seed standard deviations, `WeightedBCE` and `Focal (γ=1, 2)` perform very similarly.

### 7. Why report PR-AUC in addition to AUROC?
On imbalanced data (`1.49%` positive snapshots in the cohort, `0.336%` drives in the fleet), AUROC rewards true negatives and stays clustered around `0.83–0.85` for most models. PR-AUC focuses directly on precision–recall trade-offs for the rare failing class, separating `BSplineKAN` (`0.332`) and `FastKAN` (`0.324`) from `RawRule-Binary` (`0.117`).

### 8. Why did you remove the paired $t$-test $p$-value across the 3 splits?
The three 70/15/15 random splits (`seeds 42, 123, 2026`) draw from the same 10,758-drive cohort, so their test sets overlap and are not statistically independent. With $n=3$ overlapping splits, a paired $t$-test understates variance, so we rely on split means ± SDs and drive-level bootstrap 95% CIs instead.

### 9. What does the `smartctl -A -j` CLI scorer actually demonstrate, and what is missing for production?
`scripts/smartctl_kan_scorer.py` parses live JSON from `smartctl -A -j`, maintains a 7-day rolling ring buffer, and scores a drive in `1.38 ms` using the `13.4 KB` pure-NumPy `FastKAN` export without PyTorch. It is a user-space prototype: production deployment would require porting it into C/C++ inside `smartd`, validating on SSD/NVMe drives, and adding vendor/model normalization.

### 10. Why does SMART 9 (Power-On Hours) show a dip then rise, while SMART 194 (Temperature) is mostly flat?
On SMART 9, the smooth KAN partial-dependence curve reflects higher early-life risk near 0 hours, a lower plateau around 10k hours, and a gradual wear-out rise from 10k–35k hours (matching classic bathtub hazard trends). On SMART 194, daily median temperatures of failing (`33 °C`) and healthy (`33 °C`) drives overlap across `22–40 °C`, so calibrated risk stays nearly flat (`~1.3–1.5%`) until the sparse `>42 °C` tail.

### 11. Why did you exclude vendor-normalized SMART values and SSD/NVMe drives?
Backblaze Q1 2024 CSVs are HDD-dominated and omit per-model ATA firmware threshold tables, while raw SMART 1 and 7 encodings vary across manufacturers. Excluding vendor/model features and SSDs keeps the 14-attribute pipeline uniform across drives, which we explicitly note as a limitation.

### 12. Why does the paper say "no state-of-the-art claim is made" in the prior-work comparison?
Prior studies like Lu et al. (380k proprietary drives with I/O and spatial features), Han et al. (multi-quarter Backblaze + Alibaba streams), and Botezatu et al. (IBM enterprise drives) use different fleets, horizons, and feature sets. Comparing numbers directly across different datasets would be invalid, so Table 10 contrasts scope and findings rather than claiming superiority.
