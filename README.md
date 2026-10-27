# Lisan seismite sampling repository

This repository contains the data, scripts, and archived outputs used to quantify preservation and sampling completeness of Lisan Formation seismites. It was reorganized so that the workflow is easier to inspect and reproduce.

## Main folders

- `data/outcrop_data_files/` - vertical outcrop and ICDP-5017 stratigraphic CSV files.
- `data/horizontal_sections/` - horizontal section CSV files used for the 7-cm hit/miss sampling model.
- `scripts/` - main analysis scripts with descriptive names.
- `scripts/legacy_exploratory/` - older exploratory scripts retained for transparency. These are not the recommended entry points.
- `figures/archive/` - previously generated figures and diagnostic outputs.
- `docs/` - repository guide, file tree, rename log, and duplicate-removal log.

## Recommended entry points

1. `scripts/stratigraphic_boxcar_plotting.py` - shared utilities for loading outcrop CSV files and generating boxcar representations.
2. `scripts/horizontal_section_hit_probability.py` - horizontal-section hit/miss probability analysis.
3. `scripts/icdp_5017_probability_model.py` - ICDP-5017 probability analysis.
4. `scripts/linear_missing_seismite_regression_model.py` - standardized linear regression model for predicted vs. observed missing seismites.
5. `scripts/outcrop_correlation_distance_analysis.py` - correlation and distance analysis among outcrops.
6. `scripts/sedimentation_rate_age_depth_model.py` - age-depth sedimentation-rate calculation.

## Linear regression model

The missing-seismite linear regression model is in:

`./scripts/linear_missing_seismite_regression_model.py`

The associated archived model figures are in:

`./figures/archive/probabilistic_linear_regression_model/`

Archived figures describe earlier runs; they are not regenerated or validated by this update.

Run from the repository root:

```sh
python -m pip install -r requirements.txt
python scripts/linear_missing_seismite_regression_model.py --no-show
```

The default input is `data/outcrop_data_files/`. Use `--data-dir "path/to/csv-folder"`
to analyse a different copy, and `--output-dir "path/to/results"` to choose the export
folder. Omit `--no-show` to display the original plots. Each of the two existing
analysis blocks prints and exports its weights, including the intercept, to
`results/linear_regression/linear_regression_weights_block_1.csv` and
`linear_regression_weights_block_2.csv`. Predictors dropped because they are wholly
missing are omitted from the exported labels too.

### Corrected CSV interpretation

The shared reader matches measurement headers, including repeated headers. It
keeps layer type (`L`, `L+G`, `S.number`, `SA...`) separate from lamina density.
`L+G` is treated as laminated sediment, as confirmed from field observations.
Older seven-column files have length and vergence but no dip; the ICDP core has
core-bottom depth instead of dip. These quantities are never substituted for one
another. The headerless outcrop 10 file has an explicit eight-column mapping.
Unknown headers or layouts raise an error rather than silently assigning columns.

Hyphen-separated measurements are averaged: `8-10` becomes 9 and `22-33-10`
becomes 21.6667. Approximation/footnote marks are accepted: `~7.5*` becomes 7.5.
Blank, invalid and nonfinite measurements remain missing. Invalid thicknesses and
unknown layer types are skipped with warnings. Returned records retain raw fields,
source rows, parsing issues and numeric conversions for inspection. Deformation
degree is read as recorded; historical degree-scale labels are not recalibrated.

The existing regression uses mean imputation for partly missing predictors and
standardizes predictors before fitting. A coefficient expresses percentage-point
change in the model-estimated missing fraction per one standard deviation of a
predictor. Regression formulas and both original calculation blocks are retained.
Corrected column interpretation changes earlier coefficients, particularly dip;
matching archived coefficients is not evidence of correct reading. Input data
versions also matter: this update changes code, not the archived CSV files.
The checked-in dataset still contains the M4 layer-type entry `6`, which is warned
about and skipped. The author's corrected Desktop CSVs produce different results.
For a local copy of that dataset, run:

```sh
python scripts/linear_missing_seismite_regression_model.py --no-show --data-dir "C:/Users/Parthonaax/Desktop/Lisan/outcrop data files"
```

Verification during this update: the checked-in CSVs give R-squared approximately
0.894; the corrected Desktop CSVs give approximately 0.899 and mean-density,
density-variability, deformation-degree and dip weights of -13.027740, +4.795316,
-6.648477 and -0.351815 respectively. These checks describe input versions at the
time of this update, not guarantees for subsequently edited data.

Run reader regression checks with:

```sh
python -m unittest discover -s tests -v
```

## Reproducibility note

Several scripts were originally written as exploratory research scripts and may still require local path checking before re-running. The repository was cleaned by removing exact duplicates, renaming scripts, preserving data and outputs, and retaining legacy scripts separately for transparency.
