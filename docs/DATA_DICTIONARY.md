# Data dictionary

The consolidated CSV retains the original column order and values. Each station-year has two rows. The provenance file stores the separately reported minimum and maximum values, source filenames, PDF page numbers and reported location labels.

| Column | Meaning | Units / values |
|---|---|---|
| Station_Code | CPCB station identifier | integer |
| Station_Name | Canonical station name used in the original dataset | text |
| State | Region | Uttar Pradesh, Bihar, West Bengal |
| Year | Reporting year | 2013–2024 |
| Extrema_Type | Inverse-extrema pairing convention | MIN_MAX or MAX_MIN |
| Temperature | Water temperature extremum | °C |
| pH | pH extremum | dimensionless |
| EC | Electrical conductivity extremum | µS/cm |
| BOD | Biochemical oxygen demand extremum | mg/L or BDL |
| TC | Total coliform extremum | MPN/100 mL |
| DO | Dissolved oxygen target extremum | mg/L |

`MIN_MAX`: minimum predictor extrema paired with maximum DO. `MAX_MIN`: maximum predictor extrema paired with minimum DO. TC is retained in the dataset but not one of the four original recurrent predictors. These are constructed annual pairs rather than contemporaneous observations.

## Data quality and provenance

- Expected station-year combinations: 192; expected paired records: 384.
- One 2020 BOD observation is recorded as `BDL` (below detection limit). Do not silently interpret it as measured zero. Any numerical substitution must be explicit and justified.
- The 2013 and 2014 uploaded source PDFs are cropped horizontally; historical TC values in the provenance file are from the original repository CSV rather than independently re-extracted from those PDFs.
- Station-location continuity requires confirmation for the records flagged in the provenance file. A station code alone is insufficient to establish unchanged geographical sampling location.
- The uploaded 2025 report was for the Yamuna and is excluded.
- `SHA256SUMS.txt` records the exact bytes in this starter package; it is not a certificate of measurement accuracy.
