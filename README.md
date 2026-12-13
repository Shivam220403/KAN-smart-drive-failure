# Lightweight & Interpretable Linux Storage Drive Failure Prediction Using Kolmogorov-Arnold Networks (KANs)

## Project Structure
- `references/references.bib` — 24 verified BibTeX citations (USENIX FAST/ATC, IEEE TC/MSST, ACM KDD/SYSTOR, ICLR 2025 KANs).
- `notes/01_literature_notes.md` — Literature survey notes & Research Gap Matrix.
- `notes/02_experiment_design_and_decisions.md` — Dataset, preprocessing, splitting, and model design decisions.
- `notes/03_results_and_analysis.md` — Complete 3-seed benchmark, systems profiling, and ablation results.
- `src/` — `data_pipeline.py`, `preprocessing.py`, `losses.py`, `kan_models.py`, `baselines.py`, `evaluate_and_plot.py`.
- `scripts/` — `01_inspect_raw_archive.py`, `02_run_experiments.py`, `03_generate_plots.py`.
- `results/` — `metrics_summary.csv`, `metrics_per_seed.csv`, `ablation_results.csv`, and 6 figures in `results/figures/`.

## Reproduction Commands
```bash
.venv/bin/python scripts/01_inspect_raw_archive.py
.venv/bin/python src/data_pipeline.py
.venv/bin/python scripts/02_run_experiments.py
.venv/bin/python scripts/03_generate_plots.py
```
