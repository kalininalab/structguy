# StructGuy

## Release legacy-oct12-v1
This branch (`legacy_oct12`, StructGuy 1.0.2) is the StructGuy part of the joined release `legacy-oct12-v1`: the code
state of 12 October 2026, made compatible with the current StructMAn output and libraries, without any later feature or
model changes. See [CHANGELOG.md](CHANGELOG.md) for what differs from that state. The same tag marks the matching commits
in the three repositories:

| Repository | Tag | Content |
|---|---|---|
| [StructMAn](https://github.com/kalininalab/StructMAn) | `legacy-oct12-v1` | StructMAn 3.0.0 (also tagged `3.0.0`) |
| [structguy](https://github.com/kalininalab/structguy) | `legacy-oct12-v1` | StructGuy 1.0.2 (this branch) |
| [StructGuy_evaluation](https://github.com/kalininalab/StructGuy_evaluation) | `legacy-oct12-v1` | Configurations, scripts and results of the legacy benchmarks |

Install StructMAn from the public repository [kalininalab/StructMAn](https://github.com/kalininalab/StructMAn) at the tag
first, then StructGuy at the tag into the same environment (steps below, with `git checkout legacy-oct12-v1` after cloning
each repository). The trained model `StructGuy_trained_on_goldstandard_strict_v5_2_df_legacy_ot.dump` is attached
to the GitHub release of this tag. The runs of this release used Python 3.12 with numpy 2.4.6, xgboost 3.4.1 (built with
RMM support, `install_xgboost_rmm.sh`), ray 2.60.0, scikit-learn 1.5.0, shap 0.48.0 and DataSAIL 1.3.0; the complete
environment is listed in [release/legacy-oct12-v1_conda_env.txt](release/legacy-oct12-v1_conda_env.txt).

The legacy model was trained and applied with these calls (GPU, the hyperparameters from
`StructGuy_evaluation/configs_and_parameters/hp_for_ptt_xgb.conf`):
```
structguy generate_features -i [name_of_dataset.structguy_project.conf] -n [number of threads]
structguy build_model -i [goldstandard.structguy_project.conf] --nocv --nohpo --gpu 1 --extmem --vram 0.7 --slice_by_slice --hp [hp_for_ptt_xgb.conf]
structguy predict -i [name_of_dataset.structguy_project.conf] -m [model.dump] -n 64 --gpu 1
```
* `--gpu 1` Trains and predicts on one GPU.
* `--extmem` Builds XGBoost's training matrix as an external-memory QuantileDMatrix.
* `--vram 0.7` Fraction of the GPU memory StructGuy may use.
* `--slice_by_slice` Trains the boosters of the model one after the other, each with the full GPU share, instead of in parallel.
* `--hp` Hyperparameter file; keys unknown to this version are ignored.

StructGuy_evaluation (tag `legacy-oct12-v1`, `README.md`, section *Legacy release*) has the project configurations and
run scripts of all legacy benchmarks.

## Installation
>[!WARNING]
>StructGuy is designed for the application on high performance computing machines. The installation includes the download of UniRef50 and UniRef90 and the calculation of their search index tables with MMseqs2 requires **1 Tb of disc space and 800 Gb of memory**. StructGuy can still be installed on regular computers that can provide the disc space, however we do not suggest to run a full model training.  

### Step 0:
StructGuy needs to be installed on top of [StructMAn](https://github.com/kalininalab/StructMAn). 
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
Go into the cloned repository and call the installation script:

* `-e` Name of the conda environment that contains an installation of StructMAn
* `-s` Path to download the search tables, **needs to provide 1 Tb of disc space!**
* `-v` Activates verbose Output

>[!WARNING]
>**You need to be in conda base environment to call the install.sh script.**

```
./install.sh -e [name of StructMAn environment] -s [path to storage folder] -v
```
>[!WARNING]
>In addition to downloading the search tables, this script uses [MMSEQS2](https://github.com/soedinglab/MMseqs2) to calculate indices tables for them. Dependant on the available number of CPUs, **this step can take multiple hours**. 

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
>Easiest way to use StructGuy is by downloading the model we trained in (add_link_to_publication_later) from [Hugging Face](https://huggingface.co/AGress/StructGuy/blob/main/StructGuy_trained_on_goldstandard.dump)

#### Without Hyperparameter Optimization

```
structguy build_model -i [path to name_of_dataset.structguy_project.conf] --nocv --nohpo -n [number of threads]
```
* `-i` Path to the structuguy_project.conf file that got produced by StructMAn.
* `--nocv` Skips any cross-validation setups and directly trains on the full dataset.
* `--nohpo` Skips the hyperparameter optimization.
* `-n` Provides the maximal number of threads that should be used.

#### With Hyperparameter Optimization

>[!WARNING]
>This will consume great amounts of computing resources and time.

```
structguy build_model -i [path to name_of_dataset.structguy_project.conf] -n [number of threads]
```

* `-i` Path to the structuguy_project.conf file that got produced by StructMAn.
* `-n` Provides the maximal number of threads that should be used.

### Applying a Model

```
structguy predict -i [path to name_of_dataset.structguy_project.conf] -m [path to model.dump file] -n [number of threads]
```

* `-i` Path to the structuguy_project.conf file that got produced by StructMAn.
* `-m` Path to an already trained model, either generated by `structguy build_model` or downloaded from [Hugging Face](https://huggingface.co/AGress/StructGuy/blob/main/StructGuy_trained_on_goldstandard.dump).
* `-n` Provides the maximal number of threads that should be used.
