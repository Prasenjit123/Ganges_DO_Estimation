## Retrospective estimation of annual dissolved oxygen extrema

### Monitoring data and evaluation design

We extended the analysis to 2013–2024 using annual water quality summaries from the Central Pollution Control Board's National Water Quality Monitoring Programme. The panel comprised 16 monitoring stations in Uttar Pradesh (5), Bihar (5) and West Bengal (6). Each of the 192 station-years contributed a minimum and a maximum dissolved oxygen (DO) value. The model used annual extrema of water temperature, pH, electrical conductivity and biochemical oxygen demand. These summaries need not represent simultaneous measurements. Because the predictors include observations from the target year, the task was retrospective estimation of DO at known sites.

We evaluated eight annual folds from 2017 to 2024. Models for 2017–2022 were fitted through the preceding year. For 2023 and 2024, fitted parameters were held fixed at the 2022 cutoff. Historical inputs included observations through the preceding year, so the 2024 estimates used 2023 DO. The persistence baseline carried forward the previous year's corresponding extremum at the same station. One biochemical oxygen demand value below the detection limit was coded as zero for comparability with the earlier implementation. A sensitivity analysis substituted the preceding observation at the same station and endpoint.

### Endpoint-specific corrections

Let $p_{s,t}^{e}$ denote the SA-CRE v3.1 estimate for station $s$, year $t$ and endpoint $e$. For minimum DO, we averaged the estimated local deviation and the observed local deviation over the previous three years. With $\bar d_{r,t}$ denoting the mean of $d_{s,t}$ across stations in state $r$, the correction was

$$d_{s,t}=\frac{1}{3}\sum_{k=1}^{3}y^{\min}_{s,t-k}-p^{\min}_{s,t},\qquad
\hat y^{\min}_{s,t}=p^{\min}_{s,t}+\frac{d_{s,t}-\bar d_{r,t}}{2}.$$

This adjustment preserves the estimated state mean before enforcing physical bounds. For maximum DO, the weight assigned to the previous observation increased as the population standard deviation $\sigma_{s,t}$ of the preceding three annual maxima decreased.

$$w_{s,t}=\exp\left(-\frac{\sigma_{s,t}}{0.2\,\mathrm{mg/L}}\right),\qquad
\hat y^{\max}_{s,t}=w_{s,t}y^{\max}_{s,t-1}+(1-w_{s,t})p^{\max}_{s,t}.$$

The final estimates were constrained to satisfy $0\leq\hat y^{\min}_{s,t}\leq\hat y^{\max}_{s,t}$. We calculated each error metric within each of ten runs and averaged the run-level metrics. The runs shared the same observations.

## Performance against historical persistence

Across 2017–2024, SA-CRE v3.3 reduced pooled root mean squared error (RMSE) by 17.15% relative to persistence and by 1.20% relative to v3.1. The improvement over v3.1 occurred in six of the eight years. Errors increased in 2018 and 2021.

**Table 1.** Retrospective performance for the two DO extrema combined. RMSE and mean absolute error (MAE) are in mg/L. Each period contains 32 observations per year.

| Period | Estimator | RMSE | MAE | $R^2$ |
|:---|:---|---:|---:|---:|
| 2017–2024 | Persistence | 0.9684 | 0.6955 | 0.8378 |
| 2017–2024 | SA-CRE v3.1 | 0.8121 | 0.5941 | 0.8859 |
| 2017–2024 | SA-CRE v3.3 | 0.8023 | 0.5824 | 0.8886 |
| 2023–2024 | Persistence | 1.0143 | 0.6563 | 0.7653 |
| 2023–2024 | SA-CRE v3.1 | 0.7365 | 0.5277 | 0.8763 |
| 2023–2024 | SA-CRE v3.3 | 0.7231 | 0.5183 | 0.8807 |

The advantage depended on the endpoint. In 2024, persistence estimated minimum DO more accurately than v3.3 (RMSE of 0.3767 versus 0.4696 mg/L). For maximum DO, v3.3 reduced RMSE from 1.3344 to 1.0281 mg/L. Removing the recurrent component lowered the pooled 2023–2024 RMSE from 0.7231 to 0.7199 mg/L but raised MAE from 0.5183 to 0.5207 mg/L. These results provide limited evidence for the incremental value of recurrence.

### Statistical comparisons and limitations

We averaged squared errors within each station across years, endpoints and runs. For 2017–2024, v3.3 had lower mean squared error than persistence at 15 of 16 stations (two-sided Wilcoxon signed-rank test, Holm-adjusted $p=0.0293$). The corresponding comparison for 2023–2024 was inconclusive (12 of 16 stations, adjusted $p=1.000$). The adjusted comparison with v3.1 was also inconclusive over 2017–2024 ($p=1.000$).

The Holm adjustment covered 96 reported contrasts. The search examined 397 alternatives per endpoint and used recent outcomes to select the final corrections. The tests are exploratory because this selection was outside the correction family and nearby stations may be dependent. Excluding all eight stations with unresolved location histories from scoring reversed the small 2023–2024 RMSE advantage over v3.1 (0.5616 versus 0.5568 mg/L). Independent evaluation of the fixed model on a new year is needed.

### Data and code availability

The annual monitoring summaries originate from the Central Pollution Control Board's National Water Quality Monitoring Programme (https://cpcb.gov.in/activities/nwmp-data). The accompanying software archive, *Ganges DO Estimation, SA-CRE v3.3*, contains the compiled panel, source records, Python implementation, candidate comparisons, verification tests and station-level predictions.
