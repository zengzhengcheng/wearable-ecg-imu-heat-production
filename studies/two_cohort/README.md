# Wearable electrocardiogram and motion for predicting heat production in growing pigs: a two-cohort study

This directory contains the two-cohort analysis code (software version `2.0.0`). The original single-cohort entry, predictions, software attribution and separate data notice are retained. This addition does not alter the existing `data/analysis/` or `reference_results/` assets.

- [`GitHub_training/`](GitHub_training/README.md): actual four-branch nested model selection, full fitting, frozen transfer and conditional modality ablation, adapted to the audited analysis-ready data format.
- [`GitHub_code/`](GitHub_code/README.md): reproduce manuscript metrics and Figures 2–4 from archived predictions; does not fit models.

The full two-cohort workflows require separately supplied combined analysis inputs. The [cohort 2 analysis archive](data/README.md) contains 2,768 windows for the second cohort only; it is not a substitute for the combined training or figure input. The root [MIT License](../../LICENSE) covers code only. The original single-cohort analysis assets retain their separate [data notice](../../DATA_LICENSE.md).

- ScienceDB source records: [cohort 1](https://doi.org/10.57760/sciencedb.00zyg) and [cohort 2](https://doi.org/10.57760/sciencedb.01b5e). Public DOI resolution for cohort 2 was not yet confirmed at this code update. Consult ScienceDB for the files' access terms. Neither DOI describes the controlled combined analysis table used by the two-cohort workflows.

Files were checked on the study's archived analysis inputs. This version was not independently rerun end-to-end for all folds and hyperparameters; the training package documents the scope of the validation. Neither workflow reconstructs windows from the proprietary calorimetry or raw wearable instrument files.
