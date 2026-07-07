# Repository guide for Reviewer 2

## Overview
This repository contains the data, code, and archived figures used for the Lisan seismite sampling-completeness analysis. The uploaded repository was reorganized to remove duplicate files, replace unclear script names with descriptive names, and separate main reproducibility scripts from older exploratory work.

## Directory structure
- `data/outcrop_data_files/`: vertical outcrop and ICDP-5017 CSV tables.
- `data/horizontal_sections/`: horizontal section CSV files.
- `scripts/`: recommended analysis scripts.
- `scripts/legacy_exploratory/`: older exploratory scripts kept for transparency but not recommended as primary entry points.
- `figures/archive/`: archived generated outputs.
- `docs/`: this guide, file tree, rename log, and duplicate-removal log.

## Main scripts

- `stratigraphic_boxcar_plotting.py` - Core loading and plotting utilities for vertical outcrop tables. Converts stratigraphy CSV files into layer dictionaries and boxcar-style time/thickness representations.

- `vertical_boxcar_utilities.py` - Utility functions for vertical boxcar representations, spectral/correlation operations, filtering, and plotting used in early vertical-record analyses.

- `horizontal_section_hit_probability.py` - Processes horizontal-section CSV files and estimates the probability that a 7-cm core intersects a horizontal seismite segment.

- `icdp_5017_event_rate_figures.py` - Generates ICDP-5017 and marginal-outcrop event-rate comparison figures, including recurrence/event-count plots.

- `icdp_5017_probability_model.py` - Implements the ICDP-5017 probability model and comparison between expected and observed core hits.

- `outcrop_correlation_distance_analysis.py` - Computes cross-correlation among outcrop records and compares correlation/event-rate metrics against distance and source-direction assumptions.

- `sedimentation_rate_age_depth_model.py` - Computes the simple age-depth sedimentation-rate fit. The rate 0.00053 m/yr corresponds to 0.53 mm/yr.

- `vertical_deformation_fraction_analysis.py` - Analyzes the relative contribution of each deformation degree within vertical outcrop records and plots DD fractions.

- `linear_missing_seismite_regression_model.py` - Builds per-outcrop geological predictors and fits a standardized linear regression for percent missing seismites. This is the script containing model coefficients/weights and the fit-quality plot.


## Legacy/exploratory scripts retained for transparency

- `horizontal_section_full_legacy_analysis.py` - Older full horizontal-section workflow including probability fits, alpha scans, and correlation matrices.

- `horizontal_hit_probability_nonlinear_fit.py` - Grid-search nonlinear hit-probability model of the form 1-exp[-alpha (ell/L)^beta].

- `horizontal_hit_probability_theory_fit.py` - Tests theoretical horizontal hit/miss curves against all horizontal sections.

- `horizontal_deformation_degree_distribution.py` - Exploratory DD distribution analysis for horizontal sections.

- `outcrop_bootstrap_count_model.py` - Bootstrap resampling model for uncertainty in outcrop seismite counts.

- `icdp_binomial_hit_test.py` - Clean replacement name for the previously profanity-named script; evaluates a binomial hit-count test for ICDP-5017.

- `icdp_poisson_count_model.py` - Poisson count simulation for ICDP-5017 core events.

- `poisson_probability_toy_model.py` - Small toy model for Poisson event probabilities.

- `correlation_wavenumber_distance_analysis.py` - Exploratory directional/wavenumber-distance correlation analysis.

- `amplitude_response_analysis_legacy.py` - Legacy amplitude/correlation/spectral analysis script.

- `frequency_analysis_v2_legacy.py` - Legacy frequency-analysis workflow, version 2.

- `frequency_analysis_v3_legacy.py` - Legacy frequency-analysis workflow, version 3.

- `outcrop_frequency_analysis.py` - Frequency analysis applied to outcrop records.

- `vertical_boxcar_frequency_analysis.py` - Large exploratory vertical boxcar and frequency-analysis workflow.

- `stratigraphy_plot_maker.py` - Stratigraphic plotting utilities and early visualizations.

- `thesis_summary_figures.py` - Figure-generation script for thesis-style summary panels.

- `outcrop_raw_signal_analysis.py` - Exploratory raw outcrop signal analysis.

- `attenuation_toy_model.py` - Small attenuation toy model.

- `outcrop_location_map_pygmt.py` - PyGMT outcrop-location map.

- `thesis_map_generation.py` - Thesis map-generation workflow using outcrop coordinate files.

- `outcrop_coordinate_map_contextily.py` - Alternative map workflow using GeoPandas/contextily.


## Linear model location
The linear regression model that produces standardized model weights and a predicted-vs-observed fit-quality figure is now clearly located at `scripts/linear_missing_seismite_regression_model.py`. The associated archived figures are in `figures/archive/probabilistic_linear_regression_model/`, especially `linear_model_weights_with_icdp.png` and `linear_regression_fit_quality_R2_0913.png`.


## Duplicate removal and renaming
Exact duplicate files were removed. The original profanity-named script was renamed to `scripts/legacy_exploratory/icdp_binomial_hit_test.py`. A full mapping from original names to new names is provided in `docs/rename_log.csv`, and removed duplicates are listed in `docs/removed_duplicates.txt`.
