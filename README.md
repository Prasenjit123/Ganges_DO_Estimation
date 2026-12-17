# Ganges River Dissolved Oxygen Estimation

**Extended SA-CRE experiments | CPCB NWMP 2013–2024 | Temporal development and held-out 2024 evaluation**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-recurrent%20ensemble-orange) ![Dataset](https://img.shields.io/badge/Dataset-384%20records-green) ![Status](https://img.shields.io/badge/Status-experiments%20pending-lightgrey)

This repository supports a new study of annual dissolved oxygen (DO) extrema in the Ganges River using a station-aware calibrated recurrent ensemble (SA-CRE). It extends the 2013–2020 study ([original archive](https://github.com/Prasenjit123/Water_research)) with CPCB annual records through 2024. It is a new PyTorch implementation, not an exact numerical reproduction of the original TensorFlow/Keras C38 code. No new performance claims are made before the full experiment is run.

## Dataset and temporal protocol

| Region | Stations | Raw records | Training sequences | Validation | Test |
|---|---:|---:|---:|---:|---:|
| Uttar Pradesh | 5 | 120 | 90 | 10 | 10 |
| Bihar | 5 | 120 | 90 | 10 | 10 |
| West Bengal | 6 | 144 | 108 | 12 | 12 |
| **Total** | **16** | **384** | **288** | **32** | **32** |

```mermaid
flowchart LR
    A[2013–2022 source records] --> B[2014–2022 training targets]
    B --> C[2023 validation and temporal calibration]
    C --> D[Freeze selected configurations and predictions]
    D --> E[2024 test scoring]
```

2013 is initial lag context for two-year sequences. 2023 is used for configuration selection and calibration, not recurrent network fitting in the final fit. 2024 DO is masked in development. Current-year **covariates** are used for estimation, not ahead-of-time forecasting. The annual inverse-extrema pairs are constructed from independently reported extrema and are not simultaneous measurements. All models are region-specific.

**Data quality gate:** the source audit flags changes in location descriptions for eight station codes. Review `data/provenance/station_continuity_review.csv` against official coordinates and document decisions **before** freezing the study. Exclude unresolved sites if continuity cannot be established; update the sample counts accordingly. The default all-station analysis is exploratory until this check is completed. The source token `BDL` is preserved in the raw CSV and explicitly mapped to 0 during computation (a lower-bound assumption). 2025 is excluded because the supplied report concerned the Yamuna.

## Methods

- 13 original individual models: MLR, PR, SVR, MLP, RBFN, GRNN, RNN, GRU, GRU-LSTM, Bi-GRU, DRNN, LSTM and AT-LSTM.
- Additional controls: ridge regression, random forest and gradient boosting (16 individual learners in total).
- SA-CRE: RNN, GRU, GRU-LSTM and bidirectional GRU, equal averaging, composite member/ensemble MSE training objective, extrema-specific affine calibration and shrunk station residual corrections. Six network configurations and 36 calibration candidates by default.
- Independently selected ensemble mean, uncoupled ensemble, raw, bias-only and affine-only ablations; calibrated MLR, ridge and validation-selected best individual model (if distinct).
- Historical regional/category mean, station/category mean and prior-year persistence. Historical controls use information available before each target year.
- Ten repeated seeds; per-seed metrics, station-paired exact sign-permutation signed-rank tests with state-wise Holm correction, station-bootstrap summaries, threshold diagnostics and actual versus estimated figures.
- Optional development-only sensitivity: lag length 1–4 on common target years, no IQR replacement, joint extrema representation, five predictors including total coliform, and exploratory leave-one-station-out diagnostics.

## Repository layout

```text
├── configs/experiment.json           # Central temporal and model settings
├── data/
│   ├── Ganga_River_CPCB_2013_2024.csv # Primary dataset
│   └── provenance/                   # Source audit, new records, continuity review
├── docs/                            # Data dictionary, methodology, protocol, QA
├── notebooks/Ganges_DO_2024_Kaggle.ipynb
├── src/                             # Data, models, calibration, reporting, pipeline
├── scripts/                         # Dataset validation and sensitivity analysis
├── tests/                           # Leakage, calibration and metric tests
├── results/                         # Generated results (not yet populated)
├── figures/                         # Publication figure notes
├── run_pipeline.py                  # Development / test entry point
├── requirements.txt
├── SHA256SUMS.txt
└── README.md
```

## Quick start (local Python or Kaggle)

Use Python 3.10+ and a compatible PyTorch environment. On Kaggle enable a GPU; the implementation uses one GPU if available. CPU mode is supported. See the included notebook for repository setup and commands. Full search fits many models; use the smoke command to test installation first.

```bash
python -m pip install -r requirements.txt
python scripts/validate_dataset.py
python -m unittest discover -s tests -v
python run_pipeline.py develop --smoke --out results/smoke
```

The smoke command uses one seed, one epoch and a reduced search. It does **not** release real test outcomes and is not research evidence.

After reviewing station continuity and freezing the design (edit `configs/experiment.json` if justified):

```bash
python run_pipeline.py develop --out results/experiment_2024
```

This writes development predictions, selection scores, selected configurations, preprocessing, timings and target-free frozen 2024 predictions. The directory must not already exist. Optional diagnostics should be run **before** test release:

```bash
python scripts/sensitivity.py --run results/experiment_2024 --out results/sensitivity_2023
# Optional additional (more expensive) spatial diagnostic: add --loso
```

Review development results, station decisions and freeze manifest. Only when the design is finalized, explicitly release the test scores:

```bash
python run_pipeline.py test --out results/experiment_2024 --acknowledge-station-review
```

The flag records the user's acknowledgment; it is not automatic geographical verification. The evaluation checks the frozen dataset, code and prediction hashes. Do not retune after inspecting 2024 scores. Since raw data are openly available, this procedural safeguard cannot establish that the investigators never previously inspected 2024 DO. Describe the evaluation honestly.

## Outputs

| File | Contents |
|---|---|
| `development_summary.csv` | Training and 2023 validation scores, mean and SD across seeds |
| `configuration_search.csv` | Candidate configurations and development MSE |
| `oof_predictions.csv` | Expanding-window predictions used for calibration |
| `selected_configurations.json` | Frozen model and calibration settings |
| `complexity.csv` | Parameter counts (neural models), fit and batch prediction timings |
| `frozen_test_predictions.csv` | 2024 predictions without DO labels |
| `freeze_manifest.json` | Dataset / source / output hashes and runtime versions |
| `test_summary.csv` | Final 2024 metrics per model, after release |
| `station_wilcoxon_holm.csv` | Station-paired exploratory tests |
| `station_bootstrap.csv` | Conditional descriptive station-resampling RMSE intervals |
| `environmental_metrics.csv` | 4 and 5 mg/L threshold counts, extrema errors and crossing counts |
| `figures/*.png` | Observed versus estimated station extrema (300 dpi) |

All outputs are generated locally; no experimental results are bundled. The current version includes tests of data handling and a reduced development smoke run, not full neural training or scientific validation. Detailed protocol: [METHODS](docs/METHODS.md) · [VALIDATION_PROTOCOL](docs/VALIDATION_PROTOCOL.md) · [DATA_DICTIONARY](docs/DATA_DICTIONARY.md) · [QA](docs/QA.md).

## Data source and attribution

Central Pollution Control Board (CPCB), National Water Quality Monitoring Programme: <https://cpcb.gov.in/activities/nwmp-data/>. Annual-report file names, PDF pages, original location labels and extrema are preserved in the provenance directory. Check the applicable CPCB terms for data redistribution and citation. The supplied annual PDFs are not redistributed here. No software license has been selected by the investigators; add an appropriate license after confirming ownership and permissions.
