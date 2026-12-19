# SA-CRE v3.3 | Ganges annual dissolved oxygen extrema

**Decision.** Advance v3.3 as a candidate for independent evaluation. The retrospective gains are small, repeatable across seeds and sensitive to which stations are included. The recurrent component remains unproven.

| Period | v3.1 RMSE | v3.3 RMSE | v3.1 MAE | v3.3 MAE |
|---|---:|---:|---:|---:|
| 2017–22 | 0.83574 | 0.82702 | 0.61620 | 0.60376 |
| 2023 | 0.65661 | 0.63800 | 0.48459 | 0.47849 |
| 2024 | 0.80845 | 0.79923 | 0.57076 | 0.55808 |
| 2023–24 | 0.73646 | 0.72312 | 0.52768 | 0.51828 |
| 2017–24 | 0.81206 | 0.80231 | 0.59407 | 0.58239 |

All errors are in mg/L. Pooled RMSE and MAE improved in six years and rose in 2018 and 2021. Recent minimum RMSE fell from 0.46904 to 0.45542, maximum from 0.92991 to 0.91565. In 2024 persistence still won for minimum DO (0.37666 versus 0.46960). The nonrecurrent v3.3 variant has lower 2023–24 RMSE (0.71993) but higher MAE (0.52069) than the full model. The full model has no established architectural advantage.

## Estimator

Using v3.1 estimates p and the preceding three observations per site and endpoint, let C subtract the cross-station mean within the same state. For annual minimum DO, add 0.5 C(history mean − p) to p. This averages the predicted local deviation and the recent local deviation while preserving the predicted state mean before order enforcement. For annual maximum DO, use w × last DO + (1 − w) × p, where w = exp(−population SD / 0.2 mg/L). The stability scale comes from v3. Project outputs to nonnegative ordered pairs. The input code MAX_MIN denotes minimum DO. MIN_MAX denotes maximum DO.

## Selection history and limitations

The retrospective search compared 245 history and ridge configurations, 76 refinements and their 76 half blends per endpoint. Some predictions can coincide. The screening table uses seed-averaged predictions. The initial 2017–22 RMSE + MAE leaders did poorly in recent years. The final combination uses recentlocal for minimum and std-0.2-only for maximum. It was selected after inspecting 2023–24 and 2024 scores. Thus its scores are subject to model selection optimism. There is no independent test. Freeze this version before scoring a new year with unseen DO.

Sequential switches is a separate sensitivity check within the final pair of choices. For each endpoint use v3.1 unless v3.3 has lower cumulative MSE over prior folds through the fit cutoff. This picks v3.3 for both endpoints in 2023 and 2024 and yields 0.80887 RMSE over 2017–24. The two choices were identified retrospectively, so this check cannot undo the selection bias.

Folds start from 2013 and fit through min(target year − 1, 2022). Observed lags update through the preceding year, including 2023 for the 2024 estimate. Target-year temperature, pH, EC and BOD extrema are required. This is conditional estimation at known sites. Annual extrema need not be simultaneous. A single BDL entry uses zero in the main run and prior site-endpoint BOD in sensitivity analysis.

## Uncertainty

Metrics pool station-endpoint rows within a seed then average seeds 1042–1051. N counts targets once. Pooled R² includes between-endpoint variation. Station-level differences average squared error over years, endpoints and seeds. Positive gain favors v3.3. Two-sided exact signed-rank tests use midranks after rounding differences to 12 decimals and dropping zeros. Holm adjustment covers 96 reported contrasts, excluding the search. Spatial dependence, selection and overlapping periods limit inference. Full-period wins were 13/16 against v3.1 (raw p = 0.02496, adjusted p = 1). Recent wins were 10/16 (raw p = 0.25223, adjusted p = 1).

Omitting each station individually from scoring preserved the pooled gain. Excluding all eight codes flagged for unverified location continuity changed 2023–24 RMSE from 0.55685 for v3.1 to 0.56163 for v3.3. Full-period unflagged RMSE improved from 0.77437 to 0.76747. These are scoring subsets without retraining.

