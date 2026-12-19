# Ganges DO Estimation | SA-CRE v3.3

This study estimates annual minimum and maximum dissolved oxygen at 16 monitoring stations in Uttar Pradesh, Bihar and West Bengal. It uses annual water quality summaries from 2013–2024. Same-year water quality extrema are inputs, so the estimates describe conditions retrospectively.

## Reproduce the results

Use Python 3.12 in a fresh environment. From the repository root run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python reproduce.py
```

The CPU pipeline rebuilds all nine CSV outputs in `reproduction/results/` and compares them with the archived [results](results/) using absolute and relative tolerances of 1e-8. The original files remain unchanged. The [self-contained Kaggle notebook](notebooks/SA_CRE_v33_CPU.ipynb) also runs offline with the dependencies installed. Its embedded sources use a flat directory layout.

## Results

| Estimator | 2017–24 RMSE | 2017–24 MAE | 2023–24 RMSE | 2023–24 MAE |
|---|---:|---:|---:|---:|
| Previous-year persistence | 0.9684 | 0.6955 | 1.0143 | 0.6563 |
| SA-CRE v3.1 | 0.8121 | 0.5941 | 0.7365 | 0.5277 |
| SA-CRE v3.3 | 0.8023 | 0.5824 | 0.7231 | 0.5183 |

Errors are in mg/L. Each fold uses DO through the preceding year. Fitting stops at 2022 for both 2023 and 2024. The candidate search used recent results, so the comparisons are exploratory. Persistence gave a lower minimum DO RMSE in 2024. See [evaluation and selection history](docs/EVALUATION.md).

![Annual minimum and maximum DO errors](figures/annual_rmse.png)

To regenerate the figure, install Matplotlib 3.10.8 and run `python figures/plot.py`.

## Files

- [Data dictionary](docs/DATA_DICTIONARY.md), [compiled panel](data/Ganga_River_CPCB_2013_2024.csv), [source audit](data/provenance/) and [station review](data/station_continuity_review.csv)
- [Endpoint corrections](src/sacre_v33.py), [experiment](src/run.py), [evaluation](src/report33.py) and [tests](tests/)
- [Archived v3.1 outputs](reference/reference.csv) for verification and candidate screening. The main model fit does not use them.
- [Summary metrics](results/metrics.csv), [station tests](results/paired.csv), [candidate screen](results/screen.csv) and [scored predictions](results/scored.csv)
- [Manuscript extension](manuscript/extension.md), [editable Word version](manuscript/SA_CRE_v33_Manuscript.docx) and [LaTeX source](manuscript/extension.tex). The LaTeX fragment uses amsmath, longtable and booktabs.

## Data and citation

The panel was compiled from [CPCB National Water Quality Monitoring Programme reports](https://cpcb.gov.in/activities/nwmp-data). The audit identifies source reports and pages. The [earlier archive](https://github.com/Prasenjit123/Water_research) covers the original study. Cite the data provider and identify this software as *Ganges DO Estimation, SA-CRE v3.3*, including the exact release URL or commit used. Third-party data remain subject to their source terms.
