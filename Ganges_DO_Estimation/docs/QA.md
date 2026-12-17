# Implementation verification

## Checks completed
- All 384 supplied data records retained; dataset SHA-256 recorded in the root manifest.
- Data validation: 16 station codes, 12 years, exactly two extrema records per station-year, 288/32/32 two-year train/validation/test sequences; 2024 DO masked.
- Five automated unit tests passed: partitioning, invariance of development features/targets/scaling to changed 2024 DO, forward-only calibration, signed-rank calculation and PBIAS convention.
- Reduced actual-data development smoke run passed in all three states; 2024 targets were not scored.
- Synthetic-target reduced end-to-end run passed, including test release, station tests and bootstrap, environmental outputs and plots. Synthetic test outputs are not included.
- Reduced development-only sensitivity and optional LOSO paths executed successfully; not scientific results.
- Notebook schema validated; Python source compiled. The Kaggle GPU path and full 10-repetition hyperparameter search have not been executed here.

## Tested local environment
- Python 3.13.5
- PyTorch 2.10.0+cpu (CUDA available: False)
- NumPy 2.3.5; pandas 2.2.3; SciPy 1.17.0; scikit-learn 1.8.0; Matplotlib 3.10.8; nbformat 5.10.4

## Limits
Station-location continuity and CPCB source accuracy are not certified by the software tests. Full model performance and numerical equivalence to the earlier C38 implementation have not been established. This is a newly implemented pipeline; use the resulting data and metrics only after investigator verification and full execution.
