# Wearable electrocardiogram and motion for predicting heat production in growing pigs: a two-cohort study

This directory contains the code for numerical reproduction from archived inputs. It does not contain the supporting datasets or change their access terms. The repository's MIT license applies to the code.

## Setup and scope

Tested with CPython 3.12.10 on Windows. In a virtual environment run `python -m pip install -r requirements.txt`. From a directory where the archives have been extracted (the folder names below are defaults; flags accept any relative or absolute location):

```sh
python GitHub_code/reproduce_sat_20261203.py verify-cohort2 --data Cohort2_data
python GitHub_code/reproduce_sat_20261203.py reproduce --data Two_cohort_reproduction_INTERNAL --out results
```

The first command validates the standalone second-cohort bundle. The second requires author-approved access to the two-cohort input. It checks matched window keys and indirect-calorimetry reference values; verifies pig separation and fold assignment; re-applies the early-reference calibration to the direct predictions; recomputes the six training/test comparisons and pooled results; recomputes the four modality ablations and their pig-level paired intervals; and makes manuscript Figures 2–4 as RGB LZW TIFFs (600 dpi) and PNGs. Figure 1 (hardware) is not generated. Exact raster appearance can vary with available fonts/platform; numerical tables are checked against the archived outputs. The existing archived intervals for pooled-versus-single and calibration comparators are in the paired reference tables; the portable command recomputes the equal-pig point estimates for the specified same-fold comparisons, not those other bootstrap intervals.

This is **results reproduction from frozen predictions**, not a turnkey retraining pipeline. The internal combined bundle contains the exact model-ready fields, fold assignments and selected model/feature manifests for inspection, but this release does not ship the original fitting runners, full candidate search, weights, raw waveform/IMU, source commercial workbooks, weight workbook, or source conversion software. It cannot reproduce the raw-to-window feature engineering or automatically refit the article models. Supported input endpoints are the audited equivalent HP values; do not substitute the historic nominal HP label.

## Data boundaries

- `Cohort2_data`: derived analysis data and selected measured weight anchors from cohort 2 only, prepared for author approval as a separate dataset record. Not a raw recording archive.
- `Two_cohort_reproduction_INTERNAL`: 6,415 rows and archive results from both cohorts, for controlled review. **Do not add this archive to a public GitHub release or open data record without a separate author decision.**
- The separate source records are [cohort 1](https://doi.org/10.57760/sciencedb.00zyg) and [cohort 2](https://doi.org/10.57760/sciencedb.01b5e) at ScienceDB. A DOI does not imply public file access or access to the controlled combined analysis inputs. The original single-cohort analysis code remains at the repository root.

## Citation and permissions

See the [two-cohort software citation](../CITATION.cff). Cite the ScienceDB data records separately when using their data.
