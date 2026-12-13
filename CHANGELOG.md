# Changelog

All edits to `report/latex/main.tex` and compiled PDFs (`report/latex/main.pdf`, `report/UG1_Dissertation_LaTeX.pdf`) are logged below with exact number sources.

---

## [Part 1 & Part 2] — 2026-12-13

### Scope Completed
Completed **Part 1 (Structure)** and **Part 2 (Fonts and Typography)** only. Parts 3–8 are pending user go-ahead.

---

### Part 1 — Structure (`report/latex/main.tex`)
- **Section numbering and titles:**
  - Changed `\thesection` from `\Roman{section}` to `\arabic{section}` (`1. Introduction`, `2. Literature`, `3. Proposed Methodology`, `4. Results and Discussion`, `5. Conclusion and Future Scope`, `6. References`).
  - Patched `thebibliography` so References renders as numbered section `6. References`.
  - Renamed `Literature Review` → `Literature`, `Models and Architectures` → `Model Discussion`, and `Evaluation Protocol and Metrics` → `Performance Metrics Used`.
- **Captions and automatic cross-references:**
  - Updated `\captionsetup` to `Table n:` above tables (`name=Table,position=top,labelsep=colon`) and `Figure n:` below figures (`name=Figure,position=bottom,labelsep=colon`).
  - Added `\label{...}` to all sections, subsections, tables, figures, and equations, and replaced all hardcoded `Table~I`–`VIII`, `Fig.~1`–`8`, `Section~II`–`V`, and `(6)`/`(9)` references with `\ref{...}` / `\eqref{...}`.
- **Acronyms lines:**
  - Added a short italic `Acronyms:` line directly beneath **every** table (`tab:lit_summary`, `tab:lit_scope`, `tab:baseline_settings`, `tab:splits`, `tab:main_far1`, `tab:max_f1`, `tab:temporal`, `tab:sys_prof`, `tab:ablation`, `tab:prior_comparison`).
- **Section 4 ordering and restored subsections:**
  - Ordered Section 4 as: `A.` Pre-Failure Shifts and Raw-Counter Trade-Off; `B.` Strict-SLA Detection Across Drive Splits; `C.` Balanced Max-$F_1$ and March Holdout; `D.` Footprint, Latency, and *smartctl* Scorer; `E.` Loss and Width Ablations; `F.` Partial Dependence and KAN Edge Curves; `G.` Answers to RQ1–RQ3 and Implications; `H.` Comparison with Prior Work and Study Contribution; `I.` Limitations and Reproducibility.
  - Added **4.G Answers to RQ1–RQ3 and Implications** summarizing evidence for RQ1–RQ3 and noting when a KAN is warranted over `RawRule-Sum`.
  - Restored **4.H Comparison with Prior Work and Study Contribution** with `Table~\ref{tab:prior_comparison}` ("Comparison of study scope and findings") containing rows for Lu et al. [4], Han et al. [5], Botezatu et al. [12], and `This work`, using the required caveat wording and a contribution paragraph explicitly making no state-of-the-art claim.
- **Course labels removed:**
  - Removed all `UG-1` and `UG-2` references from the abstract and body text (Section 1 and Section 5).
- **Preserved untouched:**
  - Kept `article` 10pt two-column class, `geometry`, `newtxtext,newtxmath`, and the exact author block (`[Student Full Name]`, affiliation, and `[student.email@dituniversity.edu.in]`).

---

### Part 2 — Fonts and Typography (`report/latex/main.tex`)
- **Model names vs. code tokens:**
  - Defined `\newcommand{\model}[1]{\textrm{#1}}` and replaced `\texttt{...}` on all model/method/loss names in prose (`BSplineKAN`, `ChebyKAN`, `FastKAN`, `RawRule-Binary`, `RawRule-Sum`, `LogReg`, `RF-Small`, `RandomForest`, `XGBoost`, `MLP-Matched`, `MLP-Large`, `Focal`, `BCE`, `WeightedBCE`) so they render in normal Times text font matching the tables.
  - Configured monospace font without Latin Modern Mono: `beramono` (`scaled=0.85`) under pdfLaTeX and `Nimbus Mono PS` (`Scale=0.85`, fallback `TeX Gyre Cursor`) under XeTeX/Tectonic.
  - Restricted `\texttt{...}` strictly to real code tokens, CLI commands, and filenames (`smartctl -A -j`, `cohort_serials.csv`, `c765389aa5572455`, `min_periods=1`, `StandardScaler`, `serial_number`, `n_jobs=1`, `threadpool_limits(1)`, `.npz`, `scripts/...`, `FastKAN_export.npz`, `src/`, `requirements.txt`), adding `\allowbreak` inside long tokens.
- **Hyperparameters table (`Table~\ref{tab:baseline_settings}`):**
  - Moved baseline hyperparameters out of Section 3.C running prose into compact `Table~\ref{tab:baseline_settings}` ("Baseline settings").
- **RawRule-Sum formula:**
  - Moved the `RawRule-Sum` formula out of running text into numbered equation `\eqref{eq:rawrule_sum}` ($s_{\text{sum}}(\bm{x}) = \sum_{c \in \{5, 197, 198\}} \ln(1 + x_c)$) and noted that $1 - \exp(-s_{\text{sum}}(\bm{x}))$ ranks drives identically.
- **Justification, headings, and math formatting:**
  - Removed inline `\sum` and inline fractions from running prose.
  - Formatted `10:1` ratios in math mode as `$10{:}1$`.
  - Standardized non-breaking `~` before units and `<`, consistent `\pm` spacing, `\le`, and math minus signs.
  - Added `\hyphenpenalty=10000\exhyphenpenalty=10000` to `\section`, `\subsection`, and `\subsubsection` `\titleformat` definitions to prevent hyphen-broken headings.
  - Converted `tab:main_far1` and `tab:max_f1` from `tabularx` (which lacked `X` columns) to `tabular*` to eliminate `tabularx` alignment underfull warnings, and raised `\emergencystretch=2.2em`.
  - Verified with `pdffonts`: all fonts embedded (`emb = yes`), zero Type 3 fonts, zero `LMMono` fonts. Zero `Overfull \hbox` and zero undefined reference warnings on `tectonic` build.

---

### Numbers Touched / Moved & Verified Sources
| Item | Numbers in Paper | Source File |
| :--- | :--- | :--- |
| Baseline settings (`tab:baseline_settings`) | `LogReg` (`max_iter=1000`, 21 params); `RF-Small` (20 trees, depth 8, min leaf 15); `RandomForest` (200 trees, depth 12, min leaf 15); `XGBoost` (250 trees, early stop 25, depth 4, `min_child_weight=25`, $\lambda=10$, `scale_pos_weight=12`, subsample 0.8, colsample 0.8, lr 0.04); `MLP-Matched` (64–32, dropout 0.1, 3,649 params); `MLP-Large` (128–64–32, dropout 0.1, 13,505 params) | `src/baselines.py`, `results/metrics_summary.csv` |
| `This work` row (`tab:prior_comparison`) & 4.G RQ1–RQ3 | 10,758 drives; 3-split PR-AUC up to `0.332`; Exact-1% FAR FDR `43.3–46.5%` (3-split) and `47.6–52.7%` (March); `RawRule-Sum` `48.5 ± 7.4%`, `0.1 KB`, `2.3 µs`; `ChebyKAN` `10.3 KB`, `167.8 µs`; `FastKAN` `13.4 KB`, `112.3 µs`; `MLP-Matched` `15.7 KB`, `97.5 µs`; `XGBoost` `22.3 KB`, `213.9 µs` | `results/metrics_summary.csv`, `results/temporal_holdout.csv` |

---

## [Part 3] — 2026-12-13

### Scope Completed
Completed **Part 3 (Tables)** on `report/latex/main.tex` and recompiled `report/latex/main.pdf` and `report/UG1_Dissertation_LaTeX.pdf`.

### Table & Float Updates (`report/latex/main.tex`)
- **Table 1 (`tab:lit_summary`) & Table 2 (`tab:lit_scope`):**
  - Fixed Lu et al. [4] dataset in Table 1 to `Data-center fleet, 380k drives, 64 sites (Private)` and `Public` in Table 2 to `No`.
  - Fixed Alter et al. [17] dataset in Table 1 to `Google 30k SSDs (Private)`.
  - Verified all other dataset cells against their source papers.
- **Table 4 (`tab:main_far1`, Strict-SLA benchmark):**
  - Formatted `†` as `\rlap{$^\dagger$}` superscript after SD in `Real. FAR (%)` and decimal-aligned all `mean ± SD` columns using `r@{$\,\pm\,$}l`.
  - Defined `Val-Cal FDR` and `Real. FAR` in the caption and stated the bolding rule: best value per column among rows satisfying the 1.00% FAR SLA (excluding every `†` row and `RawRule-Binary`).
  - Updated bolding strictly to SLA-compliant rows (`RawRule-Sum`, `LogReg`, `XGBoost`, `ChebyKAN`).
  - Updated Section 4.B prose fleet precision range from `13--19%` to `12--19%` (matching `RandomForest` `11.7%` to `RawRule-Sum` `19.2%`).
- **Table 5 (`tab:max_f1`, Balanced Max-$F_1$):**
  - Decimal-aligned all `mean ± SD` columns using `r@{$\,\pm\,$}l` and re-checked bolding against `results/metrics_summary.csv` (with ties-bolded rule noted).
- **Table 6 (`tab:temporal`, Causal March holdout):**
  - Promoted to `table*` (`[!t]`).
  - Renamed `Ex.-1% FDR` to `Oracle 1%-FAR FDR (test-ROC) (%) [95% CI]` and added `FDR at Val. Thr. (%) [95% CI]`.
  - Added 1,000-replicate drive-level bootstrap 95% CIs computed from saved March drive counts (`n_fail_drives=273`, `tp_drives`, `tp_drives_exact1` in `results/temporal_holdout.csv`).
  - Recomputed `Fleet P. (%)` using March one-month prevalence $273 / 291{,}331 \approx 0.094\%$ and validated-threshold `(FDR, FAR)` via `\eqref{eq:bayes_prec}`.
- **Table 8 (`tab:ablation`, 3-Seed Loss and Width Ablations):**
  - Promoted to `table*` (`[!t]`).
  - Added `± SD` values for all metrics and added the missing `MLP Width H=16` row (`1,313` params) from `results/ablation_summary.csv`.
  - Added `Val Comp.` ($\text{Val PR-AUC} + 0.35 \times \text{Val Exact-1\% FDR}$), matching `scripts/02_run_experiments.py` line 224, and documented the 2-model (`FastKAN` + `ChebyKAN`) mean composite in the caption (`0.5074` for `Focal (γ=2)` vs. `0.5072` `WeightedBCE`).
  - Defined `H` for MLP (`(2H, H)` architecture: `H=8` is 16–8, `H=16` is 32–16, `H=32` is 64–32) in the caption.
- **Page fullness & compilation:**
  - Verified with `pymupdf`: Pages 1–9 are 95.3%–100.7% full on both columns; Page 10 holds the References tail. Zero errors, zero `Overfull \hbox`, zero undefined references.

### Recomputed / Added Numbers & Sources
| Table | Metric / Row | Source File |
| :--- | :--- | :--- |
| Table 6 (`tab:temporal`) | Validated-threshold FDR `[95% CI]`, Oracle 1%-FAR FDR `[95% CI]`, March 1-mo `Fleet P.` ($\pi = 273 / 291{,}331 \approx 0.094\%$) | `results/temporal_holdout.csv`, `\eqref{eq:bayes_prec}` |
| Table 8 (`tab:ablation`) | 3-seed `± SD` for all rows, `MLP H=16` (`1,313` params, Val PR `0.335±0.002`, Val Comp. `0.490±0.010`, Test PR `0.338±0.010`, Oracle FDR `40.0±7.3%`), `Val Comp.` | `results/ablation_results.csv`, `results/ablation_summary.csv`, `scripts/02_run_experiments.py` |

---

## [Part 4 & Part 5] — 2026-12-13

### Scope Completed
Completed **Part 4 (Figures)** and **Part 5 (Make It Easier to Explain)**: regenerated all 6 vector PDF/PNG figures via `scripts/03_generate_plots.py`, updated `report/latex/main.tex`, recompiled `report/latex/main.pdf` and `report/UG1_Dissertation_LaTeX.pdf`, and created `EXPLAIN_NOTES.md`.

### Part 4 — Figures (`scripts/03_generate_plots.py` & `report/latex/main.tex`)
- **Typography & sizing:** Set `axes.titlesize=8.5`, `xtick/ytick.labelsize=8.0`, `legend.fontsize=7.5`, and annotations `>= 7.5 pt` at column (`3.50 in`) or page (`7.16 in`) width so all printed labels stay `>= 7 pt` with `pdf.fonttype=42` and serif fonts matching the body.
- **Subfigure tags & subcaptions:** Removed all `[(a) ...]` / `\n(a) ...` tags from axis labels (`set_xlabel`) and placed `(a)`, `(b)`, ... as left-aligned panel titles (`set_title(..., loc="left")`).
- **Legend overlaps & B/W printability:**
  - `fig2_roc_and_pr_curves`: added distinct markers alongside distinct linestyles.
  - `fig4_kan_learned_sensor_curves` (paper Figure 8): labeled y-axis `Cohort-calibrated score (%)`, moved the legend to a single 5-column horizontal figure-level legend above panels (a)–(e) (eliminating overlap with plateau curves), added distinct markers + linestyles, and labeled panel (f) with the exact largest-L1-norm hidden unit $q$ per sensor (`SMART 5: q=8`, `SMART 197: q=0`, `SMART 9: q=8`, `SMART 194: q=1`). Dropped the word `"unique"` in Section 4.F.
  - `fig5_ablation_loss_and_compactness` (paper Figure 7): moved panel (b) legend above the plot so it no longer covers the `ChebyKAN` curve.
  - `fig3_systems_pareto_size_latency` & `fig6_lead_time_and_detection`: adjusted legend `bbox_to_anchor` above panel titles so zero titles or bars are overlapped.

### Part 5 — Make It Easier to Explain (`report/latex/main.tex` & `EXPLAIN_NOTES.md`)
- **Abstract:** Rewrote in **175 words** (`<= 180`), covering problem, gap, data, compared methods, 3 headline findings with honest wording, and caveats, with zero inline code.
- **Introduction (`Section 1`):** Added `"In plain words."` paragraph explaining SMART, FDR, FAR, and KAN, plus `Table~\ref{tab:key_terms}` (`Key terms in plain words`) defining SMART, FDR, FAR, SLA, PR-AUC, KAN, Fleet precision, and Oracle threshold.
- **Symbol definitions (`Section 3.C` & `3.D`):** Restored symbol definitions after `\eqref{eq:bspline}` ($w_b, w_s, B_{i,k}, c_{q,p,i}$), `\eqref{eq:cheby}` ($T_n, c_{q,p,n}$), `\eqref{eq:fastkan}` ($\mu_g, h, w_{q,p,g}$), `\eqref{eq:focal}` ($p_t, \alpha_t, \gamma$), and `\eqref{eq:risk_curve}` ($\sigma, \bm{x}_{-j}, \tilde{v}_j, g_{\text{cal}}$), plus plain-English sentences after `\eqref{eq:risk_curve}` (partial dependence) and `\eqref{eq:bayes_prec}` (why fleet precision drops).
- **Results (`Section 4` & `4.G`):** Added 4-bullet `"Findings at a glance"` list at the start of Section 4 and `"When is a KAN worth it?"` paragraph in Section 4.G honestly noting `RawRule-Sum` (`0.1 KB`, `2.3 µs`) ties or beats KANs at strict 1% FAR and KANs' advantage is limited to Max-$F_1$ and edge inspectability.
- **Panel Q&A (`EXPLAIN_NOTES.md`):** Created `EXPLAIN_NOTES.md` with 12 likely panel/viva questions and 2-sentence answers grounded in saved results.

---

## [Part 6 & Part 7] — 2026-12-13

### Scope Completed
Completed **Part 6 (Claims Must Match the Tables)** and **Part 7 (Limitations and Reproducibility)** on `report/latex/main.tex` and recompiled `report/latex/main.pdf` and `report/UG1_Dissertation_LaTeX.pdf`.

### Part 6 — Claims & Citations (`report/latex/main.tex`)
- **Drive splits & March holdout:**
  - Replaced `"three disjoint drive splits"` with `"three random drive-level splits"` across Abstract, Section 3.B, `fig:pipeline_compact`, Table 4/5 captions, and Section 5, explicitly noting that test sets overlap across the three random seeds.
  - Explicitly described the March 2024 holdout as temporal, not drive-disjoint (surviving test drives appear in Jan–Feb training as healthy rows).
- **Design target & XGBoost tuning:**
  - Framed `FAR <= 1.0%` as an operational design target (consistent with [4], [5], [12]) in Section 1 and `tab:key_terms`.
  - Restricted `"tuned"` strictly to `XGBoost` and documented its 4-candidate validation tuning rule (`Val PR-AUC + 0.25 × AUROC`, early stopping on Val PR-AUC) in `tab:baseline_settings`.
- **Statistical & comparative wording:**
  - Removed the paired $t$-test `p = 0.032` (and `p > 0.30`) across $n=3$ overlapping splits.
  - Replaced `"overshoot slightly"` for forests (`1.43–1.64%` FAR) with `"exceed the 1.00% design target substantially (by 43–64% relative to the 1% budget)"`.
  - Removed `"clearer margin"` in Section 4.C; noted overlapping SDs and that `RandomForest` (`62.0 ± 6.9%` FDR) and `RF-Small` (`68.3%` Drive $F_1$) match the KANs.
  - Replaced `"outperform"` on the March holdout with `"attain higher point estimates"` within overlapping 95% CIs, and explicitly noted `FastKAN` (`47.6%`) trails tuned `XGBoost` and `LogReg` (`49.8%`).
- **Ablations & variance definitions:**
  - Aligned Section 4.E loss selection with `Table~\ref{tab:ablation}` (`Val Comp. = Val PR-AUC + 0.35 × Val Exact-1% FDR`, 2-model mean `0.5074` for `Focal (γ=2)` vs. `0.5072` `WeightedBCE`).
  - Stated explicitly that KAN hidden width `H=16` was fixed a priori and the width sweep is post-hoc.
  - Clarified in `tab:main_far1`, `tab:max_f1`, and `tab:ablation` captions whether `±` covers split/init seeds (`42, 123, 2026`) or initialization seeds on Split 42.
- **New references (`[27]`–`[31]`):**
  - Added and cited Platt (1999) `[27]`, Efron & Tibshirani (1993) `[28]`, `smartd(8)` manual page `[29]`, Paszke et al. (2019, PyTorch) `[30]`, and Pedregosa et al. (2011, scikit-learn) `[31]`, plus `[repository URL]` placeholder in Reproducibility.

### Part 7 — Limitations & Reproducibility (`Section 4.I`, `report/latex/main.tex`)
- Rewrote Section 4.I as 9 labelled bold run-in paragraphs covering:
  1. Single-quarter scope and right-censoring;
  2. Vendor encoding (raw SMART 1/7) and omitted drive/vendor features;
  3. Unmatched healthy cohort (no model/age matching);
  4. Clipping blindness (`[-3.0, 3.0]` clip above $\approx 20$ reallocated, $4$ pending, $3$ uncorrectable sectors);
  5. Oracle test-ROC thresholds;
  6. Non-disjoint March split and prevalence-dependent fleet precision (`0.336%` quarterly vs. `0.094%` one-month);
  7. Non-independent 3-seed splits;
  8. Prototype scope (Python/NumPy vs. native C `smartd`), SSD/NVMe gap, and no financial cost model;
  9. Reproducibility (`src/`, scripts, pinned `requirements.txt`, seed 42, `cohort_serials.csv` SHA-256 `c765389aa5572455`, `[repository URL]`).

---

## [Part 8 & Acceptance Checks] — 2026-12-13

### Part 8 — Diagnostics & Tier 1–3 Status
- **Tier 1 (LaTeX/text/figure-style edits):** Complete across Parts 1–7.
- **Tier 2 (Saved predictions/CSVs):**
  - March 1,000-replicate bootstrap 95% CIs, validated-threshold FDR, and one-month Fleet Precision ($\pi = 273 / 291{,}331 \approx 0.094\%$) computed from `results/temporal_holdout.csv` and added to Table 6 (`tab:temporal`).
  - `MLP H=16` row, 3-seed `± SD`, and `Val Comp.` added to Table 8 (`tab:ablation`) from `results/ablation_results.csv` and `results/ablation_summary.csv`.
  - **Bootstrap CI audit (`src/evaluate_and_plot.py` lines 204–210 & `results/bootstrap_ci_seed42.json`):** Confirmed that `bootstrap_drive_ci` re-estimates the 99th-percentile healthy cutoff `thr_ex` inside each of the 1,000 bootstrap replicates (`nh=1,468`, `max_fp=14`). Because failing-drive scores are discrete (`nf=146`), both `FastKAN` and `XGBoost` hit `89/146 = 60.9589%` (`61.0%`) at the 97.5th percentile across replicates; fixed-threshold CIs are `[41.8%, 58.2%]` (`FastKAN`) and `[44.5%, 59.6%]` (`XGBoost`). Documented this in Section 4.B.
- **Tier 3 (Deferred / TODO — documented in Section 4.I Limitations):**
  - **TODO:** Clip ablation (`±3.0` vs. `±5.0` with matching spline/RBF grid) to quantify tail-severity sensitivity above ~20 reallocated / 4 pending / 3 uncorrectable sectors.
  - **TODO:** Vendor/model feature and model/age-matched healthy cohort sampling.

### Final Acceptance Checks (All Passed)
- **Compilation:** `.venv/bin/tectonic` compiled `report/latex/main.tex` to `report/latex/main.pdf` (copied to `report/UG1_Dissertation_LaTeX.pdf`) with zero errors and zero undefined references (`??`).
- **Fonts (`pdffonts`):** All fonts embedded (`emb=yes`), zero Type 3 fonts, zero `LMMono` fonts.
- **Layout (`pymupdf`):** 11 pages; Pages 1–10 are **97.3%–100.6% full** on both columns (no non-final page >25% empty); Page 11 holds the References tail.
- **Content & rules:** Abstract **177 words** ($\le 180$, zero `\texttt`); `[Student Full Name]` / affiliation / email preserved verbatim; zero `UG-1`/`UG-2`; zero hardcoded `Table~I`/`Fig.~1`; all 11 tables have italic `Acronyms:` lines; Section 4 includes `Comparison with Prior Work and Study Contribution` (`tab:prior_comparison`) and all 9 labelled Limitation paragraphs.
- **Deliverables:** `report/latex/main.tex`, `report/latex/main.pdf`, `report/UG1_Dissertation_LaTeX.pdf`, `CHANGELOG.md`, `EXPLAIN_NOTES.md`.
