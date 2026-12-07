# Share the Mapping, Not the Error: Concentration-Robust Network Calibration of Low-Cost PM2.5 Sensors

[![Paper PDF](https://img.shields.io/badge/Paper-IEEE%20PDF-b31b1b.svg)](paper/main.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **TL;DR:** Single-reference network calibration for low-cost optical PM2.5 sensors fails when deployed nodes experience different concentrations than the reference node (`170.7 µg/m³` RMSE—worse than uncalibrated predictions). Broadcasting an **online causal linear calibration map** instead of raw error reduces decoupled RMSE by **90%** to **`17.6 µg/m³`** across 12 cross-aerosol transfer pairs ($p < 0.001$), and **gain-shift data augmentation** fixes tree-ensemble extrapolation failure (cutting GBR error by **74%** under co-location).

---

## Overview

Low-cost optical particulate sensors (such as the Sensirion SPS30) enable dense urban air-quality networks, but their response depends strongly on particle composition and size distribution. On the [Tryner et al. (2020)](https://doi.org/10.25675/10217/207239) chamber benchmark, identical SPS30 units read **0.50–0.60×** the TEOM reference concentration for Urban PM, Arizona road dust, and Ammonium sulfate, yet **1.73×** for Wood smoke.

Sousan et al. (2025) proposed keeping a single **reference group** beside a reference instrument and broadcasting its live error $r_e'(t)$ to remote groups so they can correct their readings when the aerosol changes. This repository benchmarks that paradigm and introduces two fixes for real-world deployment:

1. **Diagnosing Co-location Optimism:** Via a no-learning ablation (`Direct additive`), we show that co-located error-transfer accuracy largely reflects inter-group agreement rather than calibration skill (`11.5` vs `11.8 µg/m³`, $p = 0.79$), and masks tree-model extrapolation failure (`~110 µg/m³` RMSE).
2. **Concentration-Decoupled Protocol & Mapping Transfer (MT):** Under a lagged evaluation where remote groups measure different concentrations of the same aerosol, additive error transfer collapses (`170.7 µg/m³`). With **Mapping Transfer**, the reference group broadcasts a causal, expanding-window least-squares map $(a_t, b_t)$ instead of its raw error, keeping RMSE at **`17.6 µg/m³`** ($R^2 = 0.97$, better in all 12 pairs, $p < 0.001$).
3. **Gain-Shift Augmentation:** Synthesizing log-uniform gain-shifted copies of the known environment ($k \sim \text{log-}\mathcal{U}[0.25, 4.0]$ with 5% per-sensor jitter) allows Random Forest (RF) and Gradient Boosting (GBR) to extrapolate outside training error bounds, reducing GBR RMSE from `110.2 → 28.5 µg/m³` (co-located) and reaching `31.9 µg/m³` with MT (decoupled).

<p align="center">
  <img src="paper/figures/fig1_concept.png" alt="Additive error transfer vs Mapping Transfer under co-located and decoupled protocols" width="90%">
</p>

---

## Key Results

Mean RMSE (`µg/m³`) across **12 ordered aerosol transfer pairs** (`Urban PM`, `Ammonium sulfate`, `Arizona road dust`, `Wood smoke`), scheme `R` (`10 groups × 3 sensors`, 100 random groupings for LR/GBR, 30 for RF):

| Method | Co-located LR | Co-located RF | Co-located GBR | Decoupled LR | Decoupled RF | Decoupled GBR |
|---|---:|---:|---:|---:|---:|---:|
| Raw sensors (uncalibrated) | 100.8 | – | – | 100.8 | – | – |
| Before (trained on source aerosol) | 128.9 | 121.4 | 122.0 | 128.9 | 121.4 | 122.0 |
| Additive error transfer (Sousan et al., 2025) | 11.8 | 109.9 | 110.2 | 170.7 | 119.4 | 120.0 |
| Additive + shift augmentation | 11.5 | 27.5 | 28.5 | 173.7 | 146.0 | 147.2 |
| Direct additive (no learned model) | 11.5 | **8.2** | **9.4** | 172.8 | 165.2 | 165.0 |
| Mapping Transfer (learned harmoniser) | 11.4 | 72.7 | 71.9 | **17.6** | 74.5 | 73.9 |
| Mapping Transfer + shift augmentation | 11.9 | 27.0 | 27.0 | 17.9 | 31.8 | 31.9 |
| **Mapping Transfer (identity harmoniser)** | **11.3** | **11.3** | **11.3** | **17.6** | **17.6** | **17.6** |
| Ideal (in-environment oracle, upper bound) | 9.4 | 5.0 | 5.0 | 9.4 | 5.0 | 5.0 |

<p align="center">
  <img src="paper/figures/fig2_rmse_methods.png" alt="Mean RMSE across methods and protocols" width="90%">
</p>

<p align="center">
  <img src="paper/figures/fig3_lag_sweep.png" alt="RMSE degradation across temporal concentration lag" width="52%">
</p>

*Full statistical tests (paired Wilcoxon signed-rank with 10,000-resample bootstrap CIs), per-pair tables, and sensitivity analyses are in [`results/phase2/tables/ALL_PHASE2_TABLES.md`](results/phase2/tables/ALL_PHASE2_TABLES.md) and [`paper/main.pdf`](paper/main.pdf).*

---

## Repository Structure

```text
├── configs/default.yaml              # Centralized experiment parameters, seeds, and hyperparameters
├── data/
│   ├── README.md                     # Instructions to download raw Tryner et al. (2020) files
│   └── processed/tryner_sps30_1min.csv  # Preprocessed 1-minute aligned dataset (1,665 rows)
├── src/
│   ├── build_dataset.py              # Raw 3-s MegunoLink log parsing, glitch filtering, UTC & TEOM alignment
│   ├── preprocess.py                 # MICE imputation + MinMaxScaler fitted strictly on source aerosol
│   ├── grouping.py                   # With-replacement (R) and disjoint (NR) sensor group sampling
│   ├── models.py                     # Linear Regression, Random Forest, and Gradient Boosting wrappers
│   ├── calibration.py                # Baseline additive error-transfer implementation (OOF residuals)
│   ├── transfer.py                   # Gain-shift augmentation, concentration decoupling, causal online mapping
│   ├── metrics.py                    # Pearson r², SSE-based R², RMSE, and between-group CV
│   ├── run_experiments.py            # Baseline co-located cross-aerosol benchmark
│   ├── run_phase2.py                 # Full benchmark: co-located vs. decoupled, augmentation, mapping transfer
│   ├── run_sensitivity.py            # Lag sweep (0 to n/2) and augmentation gain-range sensitivity
│   ├── diagnose_extrapolation.py     # Tree extrapolation bottleneck diagnostic
│   ├── diagnose_mapping.py           # Intermediate-lag extrapolation diagnostic for online mapping
│   ├── make_tables_figures.py        # Generates baseline tables and figures
│   ├── make_phase2_tables_figures.py # Generates final tables, Wilcoxon tests, and publication figures
│   └── utils.py                      # Config and path helpers
├── notebooks/walkthrough.ipynb       # Step-by-step walkthrough of prediction and calibration equations
├── results/                          # Reproducible CSV/Markdown tables and high-DPI figures
└── paper/                            # IEEEtran LaTeX source (main.tex) and compiled paper (main.pdf)
```

---

## Reproducibility & Quickstart

The cleaned 1-minute dataset (`data/processed/tryner_sps30_1min.csv`) is included so all experiments run immediately without downloading the raw logs.

### 1. Environment Setup (Python 3.10+)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Quick Smoke Test (~2–3 minutes)

```bash
python src/run_phase2.py --quick --jobs 4
```

### 3. Full Benchmark & Paper Artifacts

```bash
python src/run_phase2.py --jobs 6              # Main benchmark -> results/phase2/tables/runs_long.csv.gz
python src/run_sensitivity.py --jobs 6         # Lag sweep & gain-range sensitivity
python src/diagnose_mapping.py                 # Intermediate-lag diagnostic
python src/make_phase2_tables_figures.py       # All CSV/Markdown tables, Wilcoxon tests, and figures
```

To also rebuild the baseline co-located reproduction or re-parse raw data from scratch:

```bash
python src/build_dataset.py                    # Requires raw Tryner et al. (2020) files in data/raw/
python src/run_experiments.py
python src/diagnose_extrapolation.py
python src/make_tables_figures.py
```

---

## Paper & Citation

Read the full technical paper in [`paper/main.pdf`](paper/main.pdf).

```bibtex
@misc{abbas2026mapping,
  title  = {Share the Mapping, Not the Error: Concentration-Robust Network Calibration of Low-Cost PM2.5 Sensors},
  author = {Ibn-e-Abbas, Zain and Zainab, Dua},
  year   = {2026},
  note   = {Technical report and reproducible benchmark}
}
```

### References
- **Method baseline:** Sousan, S., Wu, R., Popoviciu, C., Fresquez, S., & Park, Y. M. (2025). Advancing low-cost air quality monitor calibration with machine learning methods. *Environmental Pollution, 374*, 126191. https://doi.org/10.1016/j.envpol.2025.126191
- **Public dataset:** Tryner, J., Mehaffy, J., Miller-Lionberg, D., & Volckens, J. (2020). *Effects of aerosol type and simulated aging on performance of low-cost PM sensors* [Data set]. Colorado State University. https://doi.org/10.25675/10217/207239
