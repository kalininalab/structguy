# StructGuy

## Release legacy-oct12-v1
This branch (`legacy_oct12`, StructGuy 1.1.0) is the StructGuy part of the joined release `legacy-oct12-v1`: the code
state of 12 October 2026, made compatible with the current StructMAn output and libraries. On top of that state it has
the structural-alignment MSA features, bug fixes of the training, the prediction and the refit, and a timeout for GEMME;
it has none of the other later feature or model changes. See [CHANGELOG.md](CHANGELOG.md) for what differs from that
state. The same tag marks the matching commits
in the three repositories:

| Repository | Tag | Content |
|---|---|---|
| [StructMAn](https://github.com/kalininalab/StructMAn) | `legacy-oct12-v1` | StructMAn 3.0.0 (also tagged `3.0.0`) |
| [structguy](https://github.com/kalininalab/structguy) | `legacy-oct12-v1` | StructGuy 1.1.0 (this branch) |
| [StructGuy_evaluation](https://github.com/kalininalab/StructGuy_evaluation) | `legacy-oct12-v1` | Configurations, scripts and results of the legacy benchmarks |

Install StructMAn from the public repository [kalininalab/StructMAn](https://github.com/kalininalab/StructMAn) at the tag
first, then StructGuy at the tag into the same environment (section *Installation*, with `git checkout legacy-oct12-v1`
after cloning each repository). The trained model `StructGuy_trained_on_goldstandard_strict_v5_2_df_legacy_ot.dump`,
its hyperparameters and the processed feature tables of the training set and of the benchmark datasets are on
Zenodo: [10.5281/zenodo.24501886](https://doi.org/10.5281/zenodo.24501886). The runs of this release used Python 3.12 with numpy 2.4.6,
xgboost 3.4.1 (built with RMM support, `install_xgboost_rmm.sh`), cupy 13.6, CUDA 12.9, RMM 26.02, ray 2.60.0,
scikit-learn 1.5.0, shap 0.48.0 and DataSAIL 1.3.0; `install.sh` installs these versions. The complete environment is
listed in [release/legacy-oct12-v1_conda_env.txt](release/legacy-oct12-v1_conda_env.txt).

The legacy model was trained and applied with these calls (GPU, the hyperparameters from
`StructGuy_evaluation/configs_and_parameters/hp_legacy_oct12.conf`):
```
structguy generate_features -i [name_of_dataset.structguy_project.conf] -n [number of threads]
structguy build_model -i [goldstandard.structguy_project.conf] --nocv --nohpo --gpu 1 --extmem --vram 0.7 --slice_by_slice --hp [hp_legacy_oct12.conf] -n [number of threads]
structguy predict -i [name_of_dataset.structguy_project.conf] -m [model.dump] -n [number of threads] --gpu 1
```
* `--gpu 1` Trains and predicts on one GPU.
* `--extmem` Builds XGBoost's training matrix as an external-memory QuantileDMatrix.
* `--vram 0.7` Fraction of the GPU memory StructGuy may use.
* `--slice_by_slice` Trains the boosters of the model one after the other, each with the full GPU share, instead of in parallel.
* `--hp` Hyperparameter file; keys unknown to this version are ignored.

The structural-alignment MSA features need the structure alignments of StructMAn: run StructMAn with
`--fetch_alignments`, which writes `alignments_<search mode>/` next to its feature file. `structguy generate_features`
finds that folder by itself; the project configuration key `Path_to_structman_alignments_folder` sets another one.
Without the alignments, StructGuy does not compute the structural MSA features. The key `gemme_timeout` limits every GEMME
run to that many seconds (default 7200, `None` for no limit).

Results of the release model (StructGuy_evaluation, tag `legacy-oct12-v1`):

| Benchmark | Result |
|---|---|
| ProteinGym zero-shot, 217 assays | mean Spearman 0.5356 (median 0.5495) |
| ProteinGym supervised, refit on the random, modulo and contiguous folds, 217 assays | mean Spearman 0.6180 (random 0.6970, modulo 0.5896, contiguous 0.5673; 0.5307 without refit) |
| ProteinGym clinical substitutions, 2,525 proteins | mean protein-wise ROC AUC 0.9066 (pooled 0.9239) |

StructGuy_evaluation (tag `legacy-oct12-v1`, `README.md`, section *Legacy release*) has the project configurations and
run scripts of all legacy benchmarks, and describes how to rerun the training and the predictions from the Zenodo files.

## Installation
>[!WARNING]
>StructGuy is designed for the application on high performance computing machines. The installation includes the download of UniRef50 and UniRef90 and the calculation of their search index tables with MMseqs2 requires **1 Tb of disc space and 800 Gb of memory**. StructGuy can still be installed on regular computers that can provide the disc space, however we do not suggest to run a full model training.

### Requirements
* An installation of [StructMAn](https://github.com/kalininalab/StructMAn) in a conda environment (its `install.sh` creates one, named `structman` by default).
* An NVIDIA GPU with a driver for CUDA 12 for `structguy build_model` and `structguy predict`: StructGuy loads cupy and RMM at start and trains and predicts with XGBoost on the GPU. The release runs used a Tesla V100 with 16 GB; the training needs about 11 GB of GPU memory.
* Docker with the image `elodielaine/gemme:gemme` for the GEMME features of `structguy generate_features`.
* Internet access during the installation (conda packages, the xgboost sources from GitHub, UniRef from UniProt).

### Step 1:
* Clone the repository:
 ```
 git clone https://github.com/kalininalab/structguy.git
 ```
* Navigate into repo folder
  Cloning the repo will create a folder named `structguy` that contains the installation script `install.sh`
  ```
  cd structguy
  ```

### Step 2:
Call the installation script with conda initialised in the shell (e.g. `source ~/miniforge3/etc/profile.d/conda.sh`):

```
./install.sh -e [name of StructMAn environment] -s [path to storage folder] -v
```
* `-e` Name of the conda environment that contains an installation of StructMAn
* `-s` Path to download the search tables, **needs to provide 1 Tb of disc space!** (default: `<environment>/share/structguy`)
* `-D` Skips the download of the search tables. Enough to train and predict from given feature tables (e.g. those of the Zenodo record); `structguy generate_features` needs them.
* `-a` CUDA architectures for the xgboost build, e.g. `"70;80"` (default: the GPU of the machine, or a fixed set of common architectures without one)
* `-o` Removes the downloaded search tables before downloading them again
* `-r` Splits the search tables again, even if they were downloaded before
* `-v` Activates verbose Output

The script installs the dependencies into the environment (DataSAIL, cupy, the compilers, CUDA 12.9 and RMM), then StructGuy itself, builds xgboost 3.4.1 from source with RMM support (`install_xgboost_rmm.sh`, about 30 minutes) and compiles PSIC.
>[!WARNING]
>In addition to downloading the search tables, this script splits them for the [MMSEQS2](https://github.com/soedinglab/MMseqs2) searches. Dependant on the available number of CPUs, **this step can take multiple hours**.

### Container image
The Zenodo record [10.5281/zenodo.24501886](https://doi.org/10.5281/zenodo.24501886) also has an image with StructMAn 3.0.0 and StructGuy 1.1.0 installed by their installers (`structguy_legacy-oct12-v1_image.tar.zst`, built with `containers/build_release_image.sh` from `containers/Containerfile.release`). It has no UniRef databases, so it runs StructMAn and the training and prediction from feature tables, but not `structguy generate_features`. xgboost in the image is built for the CUDA architectures 70 to 90 (V100 and newer). Load it and run StructGuy with one GPU:
```
zstd -dc structguy_legacy-oct12-v1_image.tar.zst | docker load
docker run --rm --gpus all -u $(id -u):$(id -g) -v $PWD:$PWD -w $PWD localhost/structguy:legacy-oct12-v1 \
    structguy predict -i [name_of_dataset.structguy_project.conf] -m [model.dump] -n [number of threads] --gpu 1
```
With podman: `zstd -dc ... | podman load`, then `podman run --rm --device nvidia.com/gpu=all --userns=keep-id --user $(id -u):$(id -g) ...` (NVIDIA container toolkit with CDI). The image activates the conda environment `structman` for every command; without a command it starts a shell.

### Testing the installation
`containers/run_matrix.sh` installs StructMAn and StructGuy with their installers in bare Linux containers (podman, one GPU) and predicts two ProteinGym assays with the model of the Zenodo record, compared to the released predictions. See the header of the script for its options.
For release `legacy-oct12-v1` it passed on Ubuntu 22.04 and 24.04, Debian 12, Rocky Linux 8 and 9 and Fedora 45 (13 to 18
minutes each on a V100 host; the predictions matched the released ones exactly).

## Usage

### Feature Generation
Whether to train on or to predict a dataset, a respective feature table has to be calculated. The first step to do so is the calculation of structural features by applying the [StructMAn](https://github.com/kalininalab/StructMAn) annotation pipeline. Therefor a dataset needs to be prepared to be processable by StructMAn, which is explained in this [tutorial](https://structman.readthedocs.io/en/main/input_formats.html#inputs-dedicated-for-further-procession-with-structguy).
#### Calling StructMAn:
```
structman -i [path to dataset] -n [number of threads]
```
* `-i` Path to a StructMAn-readable dataset file.
* `-n` Provides the maximal number of threads that should be used.

StructMAn generates a config file named `[name of dataset].structguy_project.conf` in the corresponding output directory. \
**It is required for the subsequent callings of StructGuy.**
#### Calling of non-structural features generation script:
```
structguy generate_features -i [path to structguy_project.conf] -n [number of threads]
```
* `-i` Path to the structuguy_project.conf file that got produced by StructMAn.
* `-n` Provides the maximal number of threads that should be used.

### Model Training
>[!TIP]
>Easiest way to use StructGuy is to download the trained model of release `legacy-oct12-v1`, `StructGuy_trained_on_goldstandard_strict_v5_2_df_legacy_ot.dump`, from [Zenodo](https://doi.org/10.5281/zenodo.24501886).

#### Without Hyperparameter Optimization

```
structguy build_model -i [path to name_of_dataset.structguy_project.conf] --nocv --nohpo -n [number of threads] --gpu 1
```
* `-i` Path to the structuguy_project.conf file that got produced by StructMAn.
* `--nocv` Skips any cross-validation setups and directly trains on the full dataset.
* `--nohpo` Skips the hyperparameter optimization.
* `-n` Provides the maximal number of threads that should be used.
* `--gpu 1` Trains on one GPU.
* `--hp` Optional, a hyperparameter file (e.g. `StructGuy_evaluation/configs_and_parameters/hp_legacy_oct12.conf`), else the defaults of the code.

#### With Hyperparameter Optimization

>[!WARNING]
>This will consume great amounts of computing resources and time.

```
structguy build_model -i [path to name_of_dataset.structguy_project.conf] -n [number of threads] --gpu 1
```

* `-i` Path to the structuguy_project.conf file that got produced by StructMAn.
* `-n` Provides the maximal number of threads that should be used.
* `--gpu 1` Trains on one GPU.

### Applying a Model

```
structguy predict -i [path to name_of_dataset.structguy_project.conf] -m [path to model.dump file] -n [number of threads] --gpu 1
```

* `-i` Path to the structuguy_project.conf file that got produced by StructMAn.
* `-m` Path to an already trained model, either generated by `structguy build_model` or downloaded from [Zenodo](https://doi.org/10.5281/zenodo.24501886).
* `-n` Provides the maximal number of threads that should be used.
* `--gpu 1` Predicts on one GPU.
