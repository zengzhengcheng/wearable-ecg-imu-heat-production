# Wearable electrocardiogram and motion for predicting heat production in growing pigs: a two-cohort study

## Model training and primary sensor ablation

This code-only candidate is an extension to the separate results/figure-reproduction package. `actual_core.py` and `actual_helpers.py` extract the actual fitting, fold parsing, preprocessing, candidate and calibration routines used in the study. `model_spec.json` preserves the ordered features for all four branches, original 17-candidate settings, seeds and feature-family classifications read from the audited run. `sat_training_20261203.py` adapts them to the sanitized, study-relative input and separates train, transfer and conditional ablation commands.

### Inputs and environment

Install the pinned versions from `requirements.txt` in a Python environment (tested with CPython 3.12.10 on Windows). The training input is the separate, controlled `Two_cohort_reproduction_INTERNAL` data archive. **Do not distribute that data in this repository.** It supplies the 6,415 audited feature/target windows, their fixed folds, the original fitted-component settings and the archived direct predictions needed as the full reference in ablation. The second-cohort standalone data ZIP alone does not contain the full set of archived inner/outer folds and is not a supported substitute. There are no workbooks, raw waveforms, IMU streams, raw animal identifiers, model weights, credentials or native source paths in this code package.

From a directory where both folders have been extracted, install and run:

```sh
python -m pip install -r GitHub_training/requirements.txt
python GitHub_training/sat_training_20261203.py validate --data Two_cohort_reproduction_INTERNAL
python GitHub_training/sat_training_20261203.py train --data Two_cohort_reproduction_INTERNAL --arm pooled --smoke --fold 4 --out smoke_pooled
python GitHub_training/sat_training_20261203.py ablate --data Two_cohort_reproduction_INTERNAL --smoke --fold 4 --out smoke_ablation
```

### Full-run commands (longer; not newly executed end to end for this package)

```sh
python GitHub_training/sat_training_20261203.py train --data Two_cohort_reproduction_INTERNAL --arm pooled --out pooled_fit
python GitHub_training/sat_training_20261203.py train --data Two_cohort_reproduction_INTERNAL --arm first_native --transfer --out first_fit
python GitHub_training/sat_training_20261203.py train --data Two_cohort_reproduction_INTERNAL --arm second_native --transfer --out second_fit
python GitHub_training/sat_training_20261203.py train --data Two_cohort_reproduction_INTERNAL --arm first_projected --out first_same_fold_fit
python GitHub_training/sat_training_20261203.py train --data Two_cohort_reproduction_INTERNAL --arm second_projected --out second_same_fold_fit
python GitHub_training/sat_training_20261203.py ablate --data Two_cohort_reproduction_INTERNAL --out pooled_ablation
```

Commands write only to new directories. `train` uses all five outer pig-held-out folds, with three pre-existing inner pig-grouped partitions per outer training set. There are 66 allowed branch–candidate pairs per outer training set. The pooled inner out-of-fold R² on the normalized target ranks components; the best three distinct estimator families are refitted with seeds 13, 42 and 2026 and averaged equally. The training target is equivalent HP / (6 × body weight^0.75); the numerical factor 6 cancels in the inverse transform. It does not restore the old nominal HP label. All preprocessing is fitted within the active training fold. For `--transfer`, native source folds are fitted/selected with source pigs only. Prediction of the other cohort uses the mean of the five source-fold outputs. It is computed in memory; no model weights are persisted by this port.

Full `train` outputs inner rankings, selected components, per-fold direct predictions and full-window direct/optional calibrated predictions and metrics. Calibration uses only eligible phases 0/1 of the same pig and chamber visit before phases 2–4, with fixed alpha=0.5 and application to phases 2/3 only. It does not change direct predictions. The matching of early support is in study-relative time; no scheduling depends on a recovered absolute calendar date.

Full `ablate` reuses the original direct full-model held-out predictions as the comparison, fixes each original pooled-fold component, estimator parameters, branch and seeds, then refits with ECG, IMU or both removed by dependency. Preprocessing is fitted anew; no component search or calibration is conducted. Predicted windows, actual retained/removed fields and the four aggregate rows are emitted. The paired MAE interval uses 20,000 pig resamples stratified by cohort and holds fitted predictions fixed.

### What was checked

The shipped code has a full data/fold/feature contract validation, a one-fold reduced training smoke, a one-source-fold transfer smoke, a one-fold original-configuration ablation with one seed, a single exact original component replay, and a calibration replay on stored predictions. Smoke outputs are labelled `SMOKE_NOT_FULL_RUN` and are not article results. Numerical reproducibility across machines, estimator builds or all full searches was not established. This package does not implement raw-sensor decoding, upstream source/calorimetry reconstruction or the paper's sample-screening preparation; those inputs are already represented in the audited analysis data. Article result reproduction from archived predictions remains the separately tested `GitHub_code` package.

See the [two-cohort software citation](../CITATION.cff) and the repository's [MIT License](../../../LICENSE). Access to the separately held analysis inputs is not provided by this code.
