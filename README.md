# UAV Swarm Resilience Assessment and Fault Localization (PCA-GMM-DBN)

Source code, a cooperative reconnaissance simulation benchmark, and selected experiment scripts for **Resilience Assessment for Unmanned Aerial Vehicle Swarms Using Dynamic Bayesian Networks**.

## Overview

This repository implements a compact three-layer ("System–Activity–Capability") Dynamic Bayesian Network (DBN) framework for online performance tracking, integral resilience assessment, and inverse fault localization of UAV swarms under collinear continuous telemetry:

- **Simulation Environment (`src/simulator/`)**: Independent discrete-time cooperative reconnaissance simulator ($T = 72$ steps, $N_R = 120$ target regions, $N = 15$ continuous telemetry indicators across Communication, Computing & Sensing, and Energy & Platform subsystems) under three disturbance scenarios (electromagnetic link jamming, platform node attrition, and staged rerouting recovery) plus secondary shocks.
- **Preprocessing (`src/preprocessing/`)**: Subsystem-bounded grouped PCA with positive-reference sign alignment, KMO/Bartlett collinearity diagnostics, and 1D-GMM pure-likelihood virtual evidence calibration.
- **Models (`src/models/`)**:
  - Proposed **PCA-GMM-DBN** (compact 2TBN, fixed-emission structured EM, 27-state activity-layer joint posterior readout with empirical Bayes shrinkage)
  - **Raw Full-CPT DBN** baseline
  - **Raw Noisy-MAX DBN** baseline
  - **PCA + Hard-Threshold DBN** ablation
  - **Unconstrained Direct-Regression LSTM** reference (`src/models/rnn_baselines.py`)
  - Exact `pyAgrum` junction-tree cross-verification backend (`src/models/pyagrum_backend.py`)
- **Evaluation & Diagnostics (`src/evaluation/`)**: Tracking RMSE/MAE, integral resilience $R$, $|\Delta R|$, signed bias, trough fault localization (complete and single-subsystem missing telemetry explaining-away), and paired Wilcoxon signed-rank tests.

## Quick Start

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Linux / macOS:
# .venv/bin/python -m pip install -r requirements.txt
```

### Run Core Experiment Pipeline

```bash
python -m experiments.run_all
```

Or run individual stages:

| Command | Description |
| :--- | :--- |
| `python -m experiments.run_01_generate_data` | Generate 500 training and 120 test trajectories with the default configuration |
| `python -m experiments.run_02_eda_and_pca` | Run KMO/Bartlett tests, grouped PCA, sign alignment, and 1D-GMM calibration |
| `python -m experiments.run_03_main_comparison` | Compare the proposed 27-state activity readout, three graphical baselines and the direct-regression LSTM |
| `python -m experiments.run_04_small_sample` | Evaluate small-sample convergence across $K \in \{50, 100, 200, 500\}$ (5 seeds) |
| `python -m experiments.run_05_diagnosis` | Evaluate complete telemetry and paired single-subsystem masks at fixed trough times |

### Manuscript figures and saved results

The five-stage pipeline (`experiments/run_all.py`) regenerates the simulation archives under `data/` and writes fresh comparison, small-sample, and diagnosis tables under `outputs/`.

- `scripts/generate_en_sci_figures.py` regenerates Figures 1, 4, 5, and 6 from the saved tables in `results/`.

For Tables 4–6, `results/main_and_stress/main120_*.csv` stores the three graphical baselines while `results/readout_and_lstm/` stores the proposed 27-state activity readout and direct-regression LSTM tables. The small-sample runs use nested subsets for the graphical baselines and shared size-specific subsets for the proposed model and LSTM. The single-run $K=100$ comparison is distinct from the five-seed means.

For Table 7 and Figure 6, the diagnosis time $t^*$ is the minimum of the complete-telemetry performance curve within the disturbance window. The paired analysis masks either the failed subsystem or a non-failed control and conditions inverse inference on mission failure ($C(t^*) = S_2$). The saved structural stress tests and Dirichlet sensitivity tables in `results/main_and_stress/` use uniform three-state capability readouts to isolate feature-grouping and structural effects.

### Run Unit Tests

```bash
pytest -q
```

## Repository Structure

```text
├── configs/          # YAML configurations for simulation and sensitivity runs
├── src/              # Simulator, grouped PCA, 1D-GMM, DBN/EM, LSTM, evaluation
├── experiments/      # End-to-end 5-stage experiment runner
├── scripts/          # Publication figure generation script
├── tests/            # Unit tests (no-leakage, EM convergence, virtual evidence, pyAgrum)
├── results/
│   ├── main_and_stress/  # Main comparison, diagnosis, and stress-test tables (CSV/JSON)
│   └── readout_and_lstm/ # 27-state activity readout and LSTM benchmark tables (CSV)
├── requirements.txt
└── LICENSE           # MIT License
```

## License

This project is released under the [MIT License](LICENSE).
