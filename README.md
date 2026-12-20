# Ganges DO Estimation | SA-CRE v3.3

This study estimates annual minimum and maximum dissolved oxygen at 16 monitoring stations in Uttar Pradesh, Bihar and West Bengal. It uses annual water quality summaries from 2013–2024. Same-year water quality extrema are inputs, so the estimates describe conditions retrospectively.

## Study and supplemental material

*When Does Persistence Misestimate Annual Dissolved Oxygen Extrema in the Ganges River?*  
Prasenjit Dey, Sudip Kumar Adhikari, Priyadarsini Moharana and Suman Koner

- [Supplemental material, 14 pages](supplementary/Ganges_DO_Supplement.pdf) with Tables S1–S13 and Figs. S1–S2
- [Analysis scripts and 19 numerical tables](analysis/) with a [guide to the outputs](analysis/README.md)
- [Core code and results as originally evaluated](https://github.com/Prasenjit123/Ganges_DO_Estimation/tree/902929f77fa535296b7c4027b7770e42571f946d)

This release retains the core data, model, notebook and results at the linked commit. The additional analyses cover the fixed fit, forest comparisons, low-oxygen screening, clipping, station resampling and paired tests. The files under `manuscript/` are earlier technical notes. Use the linked PDF for the current supplement.

## Verify the archive

From an unmodified extracted ZIP, run `python analysis/verify_release.py`. This checks the SHA-256 digest of every file listed in `SHA256SUMS.txt`, including the supplement. The manifest lists the distributed study files and excludes itself. A checkout that changes line endings can also change file hashes.

## Reproduce the results

Use Python 3.12 in a fresh environment. From the repository root run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python reproduce.py
```

The CPU pipeline rebuilds all nine CSV outputs in `reproduction/results/` and compares them with the archived [results](results/) using absolute and relative tolerances of 1e-8. The original files remain unchanged. The [self-contained Kaggle notebook](notebooks/SA_CRE_v33_CPU.ipynb) also runs offline with the dependencies installed. Its embedded sources use a flat directory layout.

## Reproduce the additional analyses

Use Python 3.12 from the repository root. The analysis requirements include the core dependencies.

```bash
python -m pip install -r analysis/requirements.txt
python analysis/verify_release.py --analysis
```

This command reads the archived core results, regenerates and compares all 19 analysis CSV files and writes the figures, LaTeX table fragments and logs to a fresh folder under `reproduction/`. Run the core pipeline above to check the underlying predictions independently. Table S1 uses the station records. The first six rows of Table S9 reproduce historical values from the earlier study.

## Results

| Estimator | 2017–24 RMSE | 2017–24 MAE | 2023–24 RMSE | 2023–24 MAE |
|---|---:|---:|---:|---:|
| Previous-year persistence | 0.9684 | 0.6955 | 1.0143 | 0.6563 |
| SA-CRE v3.1 | 0.8121 | 0.5941 | 0.7365 | 0.5277 |
| SA-CRE v3.3 | 0.8023 | 0.5824 | 0.7231 | 0.5183 |

Errors are in mg/L. The 2017–2024 pooled RMSE decreased by 17.15% relative to persistence. For minima below 4 mg/L, persistence detected one of seven cases and SA-CRE v3.3 detected none. Each fold uses DO through the preceding year. Fitting stops at 2022 for both 2023 and 2024. The candidate search used recent results, so the comparisons are exploratory. Persistence gave a lower minimum DO RMSE in 2024. See [evaluation and selection history](docs/EVALUATION.md).

![Annual minimum and maximum DO errors](figures/annual_rmse.png)

To regenerate the figure, install Matplotlib 3.10.8 and run `python figures/plot.py`.

## Files

- [Data dictionary](docs/DATA_DICTIONARY.md), [compiled panel](data/Ganga_River_CPCB_2013_2024.csv), [source audit](data/provenance/) and [station review](data/station_continuity_review.csv)
- [Endpoint corrections](src/sacre_v33.py), [experiment](src/run.py), [evaluation](src/report33.py) and [tests](tests/)
- [Archived v3.1 outputs](reference/reference.csv) for verification and candidate screening. The main model fit does not use them.
- [Summary metrics](results/metrics.csv), [station tests](results/paired.csv), [candidate screen](results/screen.csv) and [scored predictions](results/scored.csv)
- Earlier technical notes in [Markdown](manuscript/extension.md), [editable Word version](manuscript/SA_CRE_v33_Manuscript.docx) and [LaTeX source](manuscript/extension.tex). The LaTeX fragment uses amsmath, longtable and booktabs.

## Data and citation

The panel was compiled from [CPCB National Water Quality Monitoring Programme reports](https://cpcb.gov.in/activities/nwmp-data). The audit identifies source reports and pages. The [earlier archive](https://github.com/Prasenjit123/Water_research) covers the original study. Cite the data provider and identify this software as *Ganges DO Estimation, SA-CRE v3.3*, including the exact release URL or commit used. Third-party data remain subject to their source terms.
