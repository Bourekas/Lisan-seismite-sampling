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

Important outputs include `linear_model_weights_with_icdp.png` and `linear_regression_fit_quality_R2_0913.png`.

## Reproducibility note

Several scripts were originally written as exploratory research scripts and may still require local path checking before re-running. The repository was cleaned by removing exact duplicates, renaming scripts, preserving data and outputs, and retaining legacy scripts separately for transparency.
