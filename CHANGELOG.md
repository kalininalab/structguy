# Changelog

## 1.0.2 - legacy-oct12-v1 (2026-11-23)

Joined release `legacy-oct12-v1` of StructMAn, StructGuy and StructGuy_evaluation. It reproduces the StructGuy model with
the code state of 12 October 2026 (last commit before: 646d85f, 2026-09-18), trained on the goldstandard
`goldstandard_strict_v5_2_df`. The model and its features are unchanged against 646d85f. The commits on top only make that
code read the current StructMAn output and run with the current libraries:

- StructMAn compatibility and bug fixes, ported from later commits (4736079):
  - `categorize_feat_by_name`: token-based parsing of the `mc`/`sc` profile columns (from d8c0a77)
  - `consts`: the new StructMAn feature names `Degree` and `WeightSum` (from d8c0a77)
  - `base_classes`: `'nan'` counts as a missing value (from d8c0a77)
  - `class_utils`: int64 feature id vectors (from d8c0a77)
  - `trainForest`: `booster_list_predict` with std returned the mean SHAP contribution instead of the prediction (from d8c0a77)
  - `sequence_feature_generation`: one mmseqs fasta per process, return code check, continue on empty results (from d8c0a77)
  - `util.setByString`: int to float (from f0c3786)
- numpy 2.4 compatibility: structman's msgpack encoder for object and non-contiguous arrays (cc46038), and a pickle
  fallback when the SampleSpace cannot be packed (946a726), which `loadProcessedDump` now reads as well (c7296f4)
- Ray is started explicitly before feature generation, because structman disables Ray's auto-init (3a4273e)
- Prediction on datasets without target values (ProteinGym ClinVar) no longer crashes when writing the protein-wise
  results (6d50d6d)
- Installation, so that a fresh install gives the environment of the release runs:
  - `setup.py`: numpy is no longer pinned to 1.26.4 (that pin downgraded the numpy 2 of StructMAn), scikit-learn,
    shap, xgboost, rmm-cu12 and biopython (1.85; `Bio.Align.Applications` is gone in 1.86) are pinned to the versions of
    the runs, `requests` and `ray[train]` (2.60.0; `structguy_main` imports `ray.train`) are declared
  - `install.sh`: installs cupy 13.6 (imported by the GPU code but missing before), DataSAIL 1.3.0 (was 1.2.1), the
    compilers, make and git for PSIC and the xgboost build; finds the StructGuy package and the Python version itself;
    new option `-D` to skip the search databases and `-a` for the CUDA architectures; the StructMAn check tested the
    wrong variable
  - `install_xgboost_rmm.sh`: builds xgboost v3.4.1 against CUDA 12.9 and RMM 26.02 (option `-t`, was the newest
    upstream release and any CUDA version); the fallback CUDA architectures include the V100 (sm_70)
  - `containers/run_matrix.sh`: installation test in bare Linux containers with one GPU, ending with a prediction that
    is compared to the released one
  - `containers/Containerfile.release`, `containers/build_release_image.sh`: the pre-installed container image of the
    Zenodo record (Ubuntu 24.04, StructMAn and StructGuy of this release, without the search databases)

Not included, on purpose: everything after 646d85f that changes features or the model, e.g. structural-alignment MSAs,
the interaction-profile (IP) and expanded features, structural DCA, mutant-model features, the newer feature filters, the
DataSAIL regrouping, the measurement and function-type sample splitting and all HPO changes. Hyperparameter keys that this
code does not know (for example `local_features_N` and `feat_impact_z`) are ignored.

### Known issues
- GEMME writes all-zero scores for MSA folders whose name contains a dot (e.g. RefSeq IDs like `NP_000049.2`):
  the JET trace is 0 for those. Affected are the `gpw_close`/`gpw_distant` GEMME features. StructGuy_evaluation reruns
  GEMME in dotless folders for ProteinGym ClinVar (`datasets/ProteinGym_ClinVar/Output/pg_clinvar_legacy/gemme_rerun`).
- `ray_init(stop_existing=True)` of StructMAn calls `ray stop`, which kills every other Ray job of the same user on the
  machine. Never run two StructGuy jobs on one machine at the same time.
- `structguy predict` with `target_values` in the project configuration but without `Path_to_multi_savs_table` stops
  without output and with exit code 0 at the first variant that has no target value (e.g. a synonymous one). Give a
  multi-SAV table (its header is enough), as the configurations of StructGuy_evaluation do.
- StructMAn merges input entries with identical sequences (see the StructMAn changelog of this release). For ProteinGym
  this concerns 54 of the 217 assays; StructGuy_evaluation predicts and benchmarks them from a table split into one entry
  per assay.
