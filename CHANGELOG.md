# Changelog

## Unreleased (after 1.1.0)

### Fixed
- `structguy predict` with a multi-SAV table: the column `Tree STD` of the predictions and the column
  `Error-STD-Correlation` of the protein-wise results were on the wrong rows. The STD of a single SAV without a target
  value (measured only as part of multi SAVs) still entered the STD column, while its row did not. Every following STD
  shifted by one row, and multi-SAV rows got an STD, too. In release 1.1.0 this concerns the ProteinGym predictions
  (92,267 such single SAVs), not the ClinVar ones (no multi-SAV table). Predicted values, Spearman and AUC were not
  affected (db27e71, as on main). Note: `Tree STD` is not a spread over trees. It is the standard deviation of a
  sample's SHAP contributions over the features, averaged over the boosters of the model.
- `structguy predict` with target values: the rows of `predictions_..._with_eval.tsv` and `..._full_eval.tsv` held
  the `Tree STD` after the prediction, while their headers have no such column. Every column after the prediction
  was one off, and `True value` held the STD (f1c740e, as on main).

### Added
- `--no_interaction` for `build_model` and `build_lasso`: an ablation without the interaction features, the groups
  `PPI contacts` (123 features: contacts to other chains and homomers) and `non-PPI contacts` (411 features: ligands,
  ions, metals, sugars, DNA, RNA, peptides). Like `--ablation` and `--no_evo`, it filters while parsing the feature
  table, so use it with `--overwrite`. Models get the suffix `_no_interaction` (113f2d1).

## 1.1.0 - legacy-oct12-v1 (2026-12-03)

Joined release `legacy-oct12-v1` of StructMAn, StructGuy and StructGuy_evaluation. It is the StructGuy model with the
code state of 12 October 2026 (last commit before: 646d85f, 2026-09-18), trained on the goldstandard
`goldstandard_strict_v5_2_df`, plus the structural-alignment MSA features and the bug fixes listed below.

### Changes to the model of 646d85f
- Structural-alignment MSA features, ported from the main code (28e5c5b): PSIC, GEMME and amino acid rates computed on
  the structure alignments that StructMAn 3.0.0 writes with `--fetch_alignments` (`alignments_<search mode>/` next to
  its feature file, or the project configuration key `Path_to_structman_alignments_folder`). The 17 `... MSA structural`
  features belong to the group `structural conservation`: `--ablation` drops them, `--no_evo` keeps them. Without the
  alignments folder, StructGuy computes the features of 646d85f only.
- `--slice_by_slice` training: the finished first sub-slice task stayed in Ray's wait list and was collected again for
  every following sub-slice, so the model averaged the first sub-slice booster four times next to the three others
  (4 of 7 weights). Every sub-slice booster now enters the model once (15ee575).
- `structguy predict`: a category the model was not trained with (e.g. a `structural_classification` absent from the
  training set, 71 % of the ProteinGym rows) is a missing value. Before, it got a new code past the trained ones and
  went down arbitrary branches (c5a194e, from 75bb5ec).
- Refit of a trained model on new data (the supervised ProteinGym benchmark):
  - gamma 0 and min_child_weight at most 5 instead of the trained values. The trained gamma (4.5) blocked every split
    on the [0, 1] targets of a single assay, so early stopping ended the refit at round 0 (a249dcb).
  - At most 1000 boosting rounds instead of 200; the early-stopping patience stays 20 % of the maximum (a147130).
  - The targets of each assay are moved onto the mean and standard deviation of the model's own predictions on the same
    samples. With the raw targets each fold's refit also learned a shift of scale, and the pooled test predictions of
    the five folds were offset against each other (4450c35).
- GEMME:
  - Inputs whose path contains a dot (e.g. RefSeq IDs like `NP_000049.2`) are run in a dotless copy of their folder.
    GEMME writes all-zero scores for them otherwise (28e5c5b).
  - Every alignment runs under a timeout, the project configuration key `gemme_timeout` (seconds, default 7200,
    `None` for none). JET can loop forever on alignments that its filter reduces to about 10 sequences. Such an
    alignment gets no GEMME scores, and the container continues with the next one (57d6a9f, from main 357bb3a).

### Compatibility with the current StructMAn output and libraries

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

### Not included
On purpose, everything else after 646d85f that changes features or the model, e.g. the interaction-profile (IP) and
expanded features, structural DCA, mutant-model features, the newer feature filters, the
DataSAIL regrouping, the measurement and function-type sample splitting and all HPO changes. Hyperparameter keys that this
code does not know (for example `local_features_N` and `feat_impact_z`) are ignored.

### Known issues
- The `Tree STD` of predictions with a multi-SAV table is on the wrong rows (fixed after 1.1.0, see above).
- `ray_init(stop_existing=True)` of StructMAn calls `ray stop`, which kills every other Ray job of the same user on the
  machine. Never run two StructGuy jobs on one machine at the same time.
- `structguy predict` with `target_values` in the project configuration but without `Path_to_multi_savs_table` stops
  without output and with exit code 0 at the first variant that has no target value (e.g. a synonymous one). Give a
  multi-SAV table (its header is enough), as the configurations of StructGuy_evaluation do.
- StructMAn merges input entries with identical sequences (see the StructMAn changelog of this release). For ProteinGym
  this concerns 54 of the 217 assays; StructGuy_evaluation predicts and benchmarks them from a table split into one entry
  per assay.
