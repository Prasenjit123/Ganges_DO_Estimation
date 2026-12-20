# Additional analyses for the Ganges DO study

From the repository root, use Python 3.12 and run

```bash
python -m pip install -r analysis/requirements.txt
python analysis/verify_release.py --analysis
```

The verification script checks the release files and reruns the seven original scripts in a fresh working directory. It compares the archived and regenerated CSV files with absolute and relative tolerances of 1e-8. Run `python reproduce.py` separately to rebuild the nine core results files. The archived training run used Python 3.13.18. The additional analyses and the independent release check used Python 3.12.16 and the versions pinned here.

The core input is [commit 902929f](https://github.com/Prasenjit123/Ganges_DO_Estimation/tree/902929f77fa535296b7c4027b7770e42571f946d). All necessary input files are included. The [supplement](../supplementary/Ganges_DO_Supplement.pdf) uses SA-CRE v3.3.

## Main tables and figures

The diagnostics script reconstructs the fixed 2022 fit and checks 640 estimates for 2023 and 2024 across ten seeds. It also fits the two comparison forests and scores the blend. The scripts `tables.py` and `figures.py` generate the five main table fragments and three figures.

- fixed_fit.csv contains the apparent fitted values for 2017–2022, the subsequent estimates for 2023–2024 and the archive predictions.
- diagnostics.csv reports pooled and endpoint errors for the full estimator, historical controls, predecessor and equal blend.
- forest.csv contains predictions and losses for both additional forest comparisons.
- gain.csv reports squared errors averaged across seeds and their signed differences from persistence.
- influence.csv reports RMSE after scoring omission of one code at a time, with zero denoting the full set. All periods end in 2024.
- audit.txt records summary calculations. In the final forest summary, sq and ae denote RMSE and MAE respectively.

The supplemental forest and blend experiments were undertaken after reviewing the archived results. They are outside the 96 reported tests. The 2017–2024 data were used in method development.

## Supplementary tables and figures

The extended analysis checks all 96 paired comparisons and computes screening counts and uncertainty summaries. The clipping experiment refits the estimator. The last two scripts generate Tables S2–S8 and S10–S13 and Figs. S1 and S2. The PDF contains two manually assembled tables. Table S1 draws on the station audit and location review. Table S9 preserves six historical rows. Its two current rows come from `extended_metrics.csv` for 2020 and both endpoints in each state.

- counts.csv records the source rows. summary.csv and correlations.csv distinguish the two DO endpoints. A minimum DO row always carries predictor maxima. A BOD value below the detection limit is omitted in these two summaries.
- ridge_check.csv and iqr_rules.csv document the separate state-specific auxiliary ridge experiment. Average MSE across the years requested in each block of Table S4. Applying the older mean replacement to paired inputs can reverse their order. iqr_crossings.csv records each occurrence by fold and source station-year. The direct sensitivity run clips raw values to preserve order. iqr_refit_predictions.csv and iqr_refit_summary.csv compare the refit with the archived estimates. All periods in that summary end in 2024.
- station_estimates.csv supplies the means and sample SDs across ten runs for each station, endpoint and year. low_do.csv scores the unrounded minimum estimate averaged over seeds. Cutoffs are strict. Undefined precision and sensitivity are blank.
- extended_per_seed.csv and extended_metrics.csv include errors, index of agreement, percent bias and between-seed variation. Positive signed error means overestimation. Positive percent bias means underestimation.
- resampling.csv contains the paired station percentiles. The gain is comparator RMSE minus estimator RMSE, each computed per seed before averaging. In each analysis the same stations are drawn for the two methods. All years, both endpoints where applicable and all runs remain together. This measures sensitivity to weighting the observed stations.
- signed_rank.csv gives 96 current comparisons. The script verifies archived wins, losses, ties, mean gains, exact two-sided probabilities and the entire Holm adjustment. A positive difference favors v3.3. The 51 tests from the old manuscript belong to a different analysis.

The clipping checks, low-DO summaries, resampling and additional models are retrospective. None changes the primary specification. No new independent test year was used. The historical four-network results are attributed to the earlier manuscript and its supplied tables.
