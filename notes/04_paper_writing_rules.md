# Paper & Presentation Writing Rulebook (UG-1 Dissertation — Dec 18, 2026)

This rulebook reconciles all four official sources:
1. **UG-1 Course Syllabus:** Literature survey (20–25 papers) + novel proposal addressing research gaps + partial demonstration + report.
2. **Dec 18, 2026 B.Tech Evaluation Notice:** Individual dissertation (no groups); **8–10 page Report** + **5–6 slide Presentation** following Research Methodology (RM) formatting.
3. **Prof. Ishaan Dawar's Experimental RM Template (`TEMSMET_330.pdf`, 2025 IEEE TEMSMET):** Full structural blueprint for methodology diagram, paragraph-by-paragraph preprocessing, equation-formatted model section, performance parameter table, and results discussion.
4. **Prof. Ishaan Dawar's Review RM Template (`SCES2024_48`, Bathla, Dawar, & Garg, *2024 IEEE SCES*, DOI: `10.1109/SCES61914.2024.10652462`):** Recovered via IEEE/ResearchGate metadata + Prof. Dawar's WhatsApp structural rules for comprehensive 20–25 paper literature tables, dataset public/private provenance, and open challenges / future roadmap.

---

## 1. Exact Typography & Page Layout Rules (Mandatory RM Specs)

| Element | Font Family | Font Size | Style & Alignment |
| :--- | :--- | :---: | :--- |
| **Paper Title** | Times New Roman | **16 pt** | Bold / Title Case, Centered |
| **Author Name & Affiliation** | Times New Roman | **12 pt** | Centered, **Individual author only** (Name, School of Computing, DIT University, Dehradun, Uttarakhand, India, Email) |
| **Section & Sub-headings** | Times New Roman | **14 pt** | Roman numerals for main sections (`I. INTRODUCTION`), lettered subsections (`A. Dataset Description`), numbered sub-items (`1) Handling Missing Values`) |
| **Body Content** | Times New Roman | **12 pt** | **Justified alignment** throughout |
| **Table Titles (Above Table)** | Times New Roman | **10–11 pt** | Centered above table in Roman numerals (`TABLE I. ...`) |
| **Table Body Text** | Times New Roman | **9–10 pt** | Compact grid borders so 20–25 literature rows fit cleanly |
| **Acronym List Below Tables** | Times New Roman | **8 pt** | **Mandatory below EVERY table** that uses abbreviations (justified block defining `ACR: Full Term, ...`) |
| **Figure Captions (Below Fig.)** | Times New Roman | **10 pt** | Centered below figure (`Fig. 1. ...`) |
| **References Section** | Times New Roman | **10 pt** | Justified, IEEE `[1]`..`[N]` style with DOIs/URLs |
| **Total Report Length** | — | — | **Strictly 8 to 10 pages** (including figures, tables, and references) |

---

## 2. Section-by-Section Content & Writing Rules

### Abstract & Keywords (Top of Page 1)
- **Single paragraph (~180–220 words):** Context of Linux datacenter storage failures → limitations of `smartd` static thresholds and black-box models → evaluated baselines + proposed KAN variants (`BSplineKAN`, `ChebyKAN`, `FastKAN`) on Backblaze Q1 2024 S.M.A.R.T. telemetry → exact quantitative headline metrics (`PR-AUC`, `ROC-AUC`, `Drive FDR @ FAR ≤ 1%`, `Model Size in KB`, `CPU Latency in µs`) → practical Linux systems impact.
- **Keywords:** 4–5 lowercase italicized phrases separated by commas (`Keywords—storage reliability, S.M.A.R.T. telemetry, Kolmogorov-Arnold networks, Linux failure prediction, interpretable machine learning`).

### Section I. Introduction & Objectives (~1.2 Pages)
1. **Funnel Structure with Sequential Citations `[1]`–`[6]`:**
   - Paragraph 1–2: Datacenter & Linux storage reliability problem, cost of unexpected disk crashes, and how Linux `smartmontools` (`smartctl` / `smartd`) monitors hardware health.
   - Paragraph 3: Why static single-attribute thresholds fail in production (missing ~50% of failures or causing false-alarm floods) and why heavy black-box deep learning or 6 MB tree ensembles are undesirable inside lightweight OS daemons.
   - Paragraph 4: Introduction of **Kolmogorov-Arnold Networks (KANs)** (learnable 1D edge splines/polynomials/RBFs instead of fixed node activations) as a compact, interpretable alternative.
2. **Explicit Research Objectives (Mandatory per Dec 18 Notice):**
   - Bulleted list of 4 crisp, measurable objectives (22–25 paper survey & gap analysis; leak-free Backblaze Q1 2024 pipeline; cost-sensitive compact KAN proposal; partial demonstration comparing accuracy, KB footprint, µs CPU latency, and learned physical sensor curves).
3. **Paper Organization Paragraph (Mandatory per `TEMSMET_330.pdf`):**
   - Final paragraph of Section I explicitly mapping Sections II, III, IV, and V.

### Section II. Literature Review of 20–25 Papers (~2.8–3.0 Pages)
1. **Introductory Context Paragraph:** Frames the three waves of storage failure prediction research (field reliability studies → classical ML & GBDTs → sequential DL & modern KANs).
2. **`TABLE I` — Comprehensive Literature Survey (22 Reviewed Papers):**
   - Combines all mandatory columns from Prof. Dawar's RM rules:
     **`Ref. No. | Year | Dataset (Public/Private) | Summary / Work Done | Algorithm | Preprocessing | Metrics & Results`**
   - Citations inside `Table I` must be numbered sequentially (`[7]` through `[25]` / `[26]`) with zero skipped numbers.
   - **Mandatory 8 pt Times New Roman Acronym Footer** directly underneath `Table I` expanding every abbreviation (`SMART`, `HDD`, `SSD`, `FDR`, `FAR`, `SVM`, `RF`, `GBDT`, `RNN`, `LSTM`, `KAN`, `RBF`, `MLP`, `AUC`, etc.).
3. **Post-Table Critical Discussion & Research Gaps (Mandatory per `SCES2024_48` & Syllabus):**
   - 2–3 paragraphs critically analyzing patterns across `Table I` (public Backblaze dominance vs. private traces, class-imbalance bottlenecks, tree jaggedness vs. neural black-box opacity) and isolating the **3 exact research gaps** our proposed KAN methodology solves.

### Section III. Proposed Methodology (~2.2 Pages — Exact `TEMSMET_330.pdf` Blueprint)
1. **Overview + Proposed Methodology Block Diagram (`Fig. 1`):**
   - Custom high-resolution architectural workflow diagram styled after `Fig. 2` of `TEMSMET_330.pdf` (*Backblaze Q1 2024 Database → 14 Selected Universal SMART Sensors → 7-Day Rolling Feature Engineering → KAN-Safe Preprocessing [Signed Log1p, Median Imputation, Train-Only Z-Score Scaling & Clipping] → Strict Serial-Number Split [70:15:15] → Baselines vs. Proposed KANs → Predictive & Daemon Efficiency Metrics*).
2. **`A. Dataset Description`:**
   - Detailed description of Backblaze Q1 2024 archive (`25,189,213` drive-days, `291,331` drives, `978` failed drives; `10,758`-drive benchmark cohort; `876,163` processed rows), physical meaning of the 14 universal SMART attributes, and pre-failure degradation trajectory plot (`Fig. 2`).
3. **`B. Pre-processing Techniques` (Paragraph-by-paragraph numbered `1)` to `5)`):**
   - `1) Pre-Failure Window Labeling and Buffer Exclusion` (14-day lookahead window, 15–30 day buffer exclusion).
   - `2) Handling Heavy-Tailed Distributions and Outliers` (`signed_log1p` + `[-3.5, 3.5]` z-clipping).
   - `3) Handling Missing Values` (train-only median imputation).
   - `4) Data Standardization for KAN Basis Domains` (train-only zero-mean unit-variance scaling to prevent spline grid escape and `tanh` saturation).
   - `5) Temporal Feature Engineering and Leak-Free Drive Splitting` (7-day rolling deltas + strict `serial_number` 70:15:15 split).
4. **`C. Model Discussion` (With Native Equation Formatter & Citations):**
   - Every core equation must be written using native **Equation Formatter** (Word OMML / Typst math, never plain text), numbered `(1)`, `(2)`, ..., cited, and followed by `"Where ..."` symbol definitions:
     - `1) Baseline Models` (`smartd` Static Rule, Cost-Sensitive LogReg, Random Forest, XGBoost, Parameter-Matched MLP).
     - `2) B-Spline Kolmogorov-Arnold Network (BSplineKAN)` — Eq. (1).
     - `3) Chebyshev Polynomial KAN (ChebyKAN)` — Eq. (2).
     - `4) Gaussian Radial Basis FastKAN` — Eq. (3).
     - `5) Imbalance-Aware Focal and Cost-Sensitive Loss` — Eq. (4).
5. **`D. Performance Metrics Used` (`TABLE II`):**
   - Structured 3-column table (`Parameters | Definition | Equation`) identical to `TABLE II` of `TEMSMET_330.pdf`, defining `Precision`, `Recall / FDR`, `FAR`, `F1-Score`, `PR-AUC`, plus `Model Size (KB)` and `CPU Latency (µs)`, followed by an **8 pt TNR Acronym Footer**.

### Section IV. Results and Discussion (Partial Demonstration) (~1.8 Pages)
1. **Tabular Benchmark Results (`TABLE III`):**
   - 3-seed mean test performance across all baselines and KAN variants (`ROC-AUC`, `PR-AUC`, `Drive FDR`, `Drive FAR`, `Drive F1`, `Lead Time`, `Size KB`, `Latency µs`), with **bold best values** and **8 pt TNR Acronym Footer**.
2. **Visual Evidence (`Fig. 3`–`Fig. 5`):**
   - Embed the cleanest, highest-impact figures from our experiment: (a) Test ROC & PR Curves, (b) Linux Daemon Footprint/Latency Pareto Frontier, and (c) **Learned 1D KAN Physical Sensor Risk Curves** (showing the rediscovered FAST '07 Bathtub Curve on `SMART 9` and >40°C Thermal Knee on `SMART 194`).
3. **Analytical Model-by-Model Discussion:**
   - Explain *why* `Smartd_Default` suffers a `5.04%` false-alarm flood, *why* `FastKAN` (`15.1 KB`, `262.6 µs`) beats `RandomForest` (`6,610 KB`, `59,310 µs`) and `XGBoost` (`271 KB`) on `PR-AUC`, *why* compact KANs outperform `MLP_Matched` and `MLP_Large`, and summarize the Loss/Width ablation insight.

### Section V. Conclusion, Open Challenges, and Future Scope (~0.6 Pages)
- Synthesizes key empirical takeaways, notes open multi-vendor SMART challenges, and lays out the concrete **UG-2 (8th Semester) Future Roadmap** (integrating `FastKAN` C++/PyTorch inference into a live Linux `smartd` plugin, extending to NVMe SSD wear telemetry, and online concept-drift adaptation).

### Section VI. References (~1.2 Pages)
- **Font:** `Times New Roman, 10 pt`, justified.
- **Count:** **24–26 real, verified references** (satisfying the *"20–25 papers"* requirement) in strict `[1]`..`[N]` order of appearance in the text, formatted in IEEE style with DOIs/URLs.

---

## 3. Strict Prose & Quality Hygiene Rules
1. **Zero Hallucinated Numbers or Citations:** Every metric in the text and tables must match `results/metrics_summary.csv` and `results/ablation_results.csv` to the exact decimal; every reference must come from our verified `references/references.bib`.
2. **Third-Person Academic Tone:** Never use *"I"*, *"we ran on my laptop"*, or casual blog phrasing. Write *"Experiments were conducted on a 12-thread AMD Ryzen 5 7530U Linux workstation..."*.
3. **Strict Citation Ordering:** Citations `[1], [2], ..., [N]` must appear in monotonic ascending order on first mention.
4. **Acronym Discipline:** Define every acronym on first mention in Abstract, on first mention in main body, and in **`8 pt Times New Roman` below every table** where it appears.
5. **Presentation Synchronization (5–6 Slides `.pptx`):** Matching terminology, Times New Roman / clean academic styling, and exact 6-slide coverage required by the Dec 18 announcement (*Title & Intro → Objectives & Gaps → Concise 22-Paper Literature Synthesis → Dataset & KAN Methodology Diagram → Partial Demo Results & KAN Curves → Future Roadmap for UG-2*).
