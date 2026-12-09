# UAV Swarm Resilience Assessment and Fault Attribution (Hybrid CLG-DBN)

Source code, a cooperative reconnaissance simulation benchmark, and experiment scripts for **Resilience Assessment and Fault Attribution for Unmanned Aerial Vehicle Swarms Using Dynamic Bayesian Networks**.

## Overview

This repository implements a compact three-layer ("System–Activity–Capability") Grouped Hybrid Conditional Linear Gaussian Dynamic Bayesian Network (Hybrid CLG-DBN / SLDS) for online performance tracking, integral resilience assessment, and inverse fault localization of UAV swarms under collinear continuous telemetry:

- **Simulation Environment (`src/simulator/`)**: Independent discrete-time cooperative reconnaissance simulator ($T = 72$ steps, $N_R = 120$ target regions, $N = 15$ continuous telemetry indicators across Communication, Computing & Sensing, and Energy & Platform subsystems) under three disturbance scenarios (electromagnetic link jamming, platform node attrition, and staged rerouting recovery) plus secondary shocks.
- **Preprocessing (`src/preprocessing/`)**: Subsystem-bounded grouped PCA with positive-reference sign alignment, KMO/Bartlett collinearity diagnostics, and 1D-GMM pure-likelihood virtual evidence calibration.
- **Models (`src/models/`)**:
  - Proposed **Hybrid CLG-DBN** (`src/models/pca_dbn_gmm.py`, `src/models/hybrid_clg_readout.py`): compact 2TBN, fixed-emission structured EM, causal 1D per-subsystem Kalman filters, and 27-state activity-layer posterior-gated switching CLG readout with empirical Bayes ridge shrinkage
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
| `python -m experiments.run_03_main_comparison` | Compare the proposed Hybrid CLG-DBN, progressive readout ablations, three graphical baselines, and the direct-regression LSTM |
| `python -m experiments.run_04_small_sample` | Evaluate small-sample convergence across $K \in \{50, 100, 200, 500\}$ (unified nested 5 seeds) |
| `python -m experiments.run_05_diagnosis` | Evaluate complete telemetry and paired single-subsystem masks at Hybrid CLG-DBN trough times $t^*$ |
| `python -m experiments.run_06_cmapss_validation` | Run external degradation-tracking validation on the public NASA C-MAPSS FD001 benchmark (100 test engines) |
| `python -m experiments.run_07_stress_tests` | Run cross-subsystem coupling and multi-factor ($k_g=2$) Hybrid CLG-DBN stress tests (Tables 8–9) |

### Manuscript figures and saved results

The five-stage pipeline (`experiments/run_all.py`) regenerates the simulation archives under `data/` and writes fresh comparison, small-sample, and diagnosis tables under `outputs/`.

- `scripts/generate_en_sci_figures.py` regenerates Figures 1, 4, 5, and 6 from the saved tables in `results/`.
- `experiments/run_06_cmapss_validation.py` regenerates Figure 7 and `results/external_cmapss/` (requires NASA C-MAPSS `FD001` files under `data/external/cmapss/`).

For Tables 4–6, `results/main_and_stress/main120_*.csv` stores the three graphical baselines while `results/readout_and_lstm/` stores the proposed Hybrid CLG-DBN, progressive readout ablation, and direct-regression LSTM tables. The small-sample runs use unified nested subsets across all five models. The single-run $K=100$ comparison is distinct from the five-seed means.

For Table 7 and Figure 6, the diagnosis time $t^*$ is the minimum of the complete-telemetry Hybrid CLG-DBN performance curve within the disturbance window. The paired analysis masks either the failed subsystem or a non-failed control and conditions inverse inference on mission failure ($C(t^*) = S_2$). Tables 8–9 are reproduced by `experiments/run_07_stress_tests.py` using the full Hybrid CLG-DBN framework.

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
