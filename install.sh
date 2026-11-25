#!/bin/bash
#
# Installs StructGuy into a conda environment that already contains StructMAn (install StructMAn first, with its
# install.sh). Installs the dependencies with the versions of release legacy-oct12-v1, builds xgboost with RMM support
# (install_xgboost_rmm.sh), compiles PSIC and downloads and splits the search databases UniRef50 and UniRef90.
#
#   ./install.sh -e <StructMAn environment> [-s <storage folder>] [-D] [-o] [-r] [-a <CUDA archs>] [-v]
#
#   -e  name of the conda environment that contains StructMAn (required)
#   -s  folder for the search databases, needs about 1 TB (default: <environment>/share/structguy)
#   -D  skip the download of the search databases (e.g. to only predict from given feature tables, or when they are
#       added later with -r)
#   -o  remove the downloaded .gz files in the storage folder before downloading them again
#   -r  split the databases again, even if they were downloaded before
#   -a  CUDA architectures for the xgboost build (default: the GPU of this machine, or 75;80;86;89;90 without one)
#   -v  verbose output

# Absolute path to this script.
SCRIPT=$(readlink -f "$0")
# Absolute path this script is in.
SCRIPTPATH=$(dirname "$SCRIPT")

# Versions of release legacy-oct12-v1 (see release/legacy-oct12-v1_conda_env.txt)
DATASAIL_VERSION="1.3.0"
SCIP_VERSION="9.0.0"
CUPY_VERSION="13.6"
GCC_VERSION="13"
XGBOOST_TAG="v3.4.1"

username=$(whoami)

#Init default arguments
env_name=""
storage_folder=""
cuda_archs=""

verbose=false
overwrite=false
rewrite=false
skip_dbs=false

#Parse arguments
while getopts s:e:a:vorD flag
do
    case "${flag}" in
        e) env_name=${OPTARG};;
        s) storage_folder=${OPTARG};;
        a) cuda_archs=${OPTARG};;
        v) verbose=true;;
        o) overwrite=true;;
        r) rewrite=true;;
        D) skip_dbs=true;;
        *) echo "unknown option, see the header of $0"; exit 2;;
    esac
done

verbose_stdout=3
verbose_stderr=4

if [ "$verbose" = true ]; then
    eval "exec $verbose_stdout>&1"
    eval "exec $verbose_stderr>&2"
else
    eval "exec $verbose_stdout>/dev/null"
    eval "exec $verbose_stderr>/dev/null"
fi

if [ -z "$env_name" ]
then
    echo "Please give the conda environment that contains StructMAn with -e."
    exit 1
fi

if ! command -v conda >/dev/null 2>&1
then
    echo "conda not found. Initialise conda in this shell first (e.g. source <conda>/etc/profile.d/conda.sh)."
    exit 1
fi

#Check if conda environment exists
if ! conda env list | awk '/^[^#]/{print $1}' | grep -qx "$env_name"
then
    echo "Conda environment with name $env_name not in current environment list, please provide a valid environment including a StructMAn installation"
    exit 1
fi

#Locate conda source to activate conda inside bash script shell
conda_base_path=$(conda info --base)
conda_bash_path="$conda_base_path"/etc/profile.d/conda.sh

#activate the environment
{
    echo "Activating environment inside shell ..."
    source "$conda_bash_path"
    while [ -n "${CONDA_DEFAULT_ENV:-}" ] && [ "${CONDA_DEFAULT_ENV}" != "base" ]
    do
        conda deactivate
    done
    conda activate "$env_name"
    echo "$env_name activated"
} >&$verbose_stdout 2>&$verbose_stderr

if [ "${CONDA_DEFAULT_ENV:-}" != "$env_name" ]
then
    echo "Could not activate the conda environment $env_name."
    exit 1
fi
new_env_path="$CONDA_PREFIX"

if ! (cd / && python -I -c "import structman") >/dev/null 2>&1
then
    echo "StructMAn seems not be installed in $env_name environment, please provide a valid environment including a StructMAn installation"
    exit 1
fi

if ! command -v mamba >/dev/null 2>&1
then
    conda install -y -c conda-forge mamba >&$verbose_stdout 2>&$verbose_stderr
fi

#install dependencies: compilers, make and git for PSIC and the xgboost build, cupy for the GPU code, DataSAIL
echo "Installing the dependencies (DataSAIL, cupy, compilers) ..."
mamba install -y -c conda-forge -c kalininalab -c bioconda -c mosek \
    "scip==$SCIP_VERSION" "datasail==$DATASAIL_VERSION" "cupy=$CUPY_VERSION" "cuda-version=12.9" \
    "gcc=$GCC_VERSION" "gxx=$GCC_VERSION" make git >&$verbose_stdout 2>&$verbose_stderr
if [ $? -ne 0 ]
then
    echo "Installing the dependencies with mamba failed, run again with -v to see why."
    exit 1
fi
# The compiler packages set CC/CXX in their activation scripts
conda deactivate >&$verbose_stdout 2>&$verbose_stderr
conda activate "$env_name" >&$verbose_stdout 2>&$verbose_stderr

pip install grakel >&$verbose_stdout 2>&$verbose_stderr

#install the main package
echo "Installing StructGuy source code using pip ..."
pip install "$SCRIPTPATH" >&$verbose_stdout 2>&$verbose_stderr
if [ $? -ne 0 ]
then
    echo "pip install of StructGuy failed, run again with -v to see why."
    exit 1
fi

#build and install xgboost from source with RMM support, replacing the
#plain PyPI wheel pulled in above
xgboost_args=(-e "$env_name" -t "$XGBOOST_TAG")
[ -z "$cuda_archs" ] || xgboost_args+=(-a "$cuda_archs")
[ "$verbose" = true ] && xgboost_args+=(-v)
"$SCRIPTPATH"/install_xgboost_rmm.sh "${xgboost_args[@]}"

if [ $? -ne 0 ]
then
    echo "Building xgboost with RMM support failed, aborting installation."
    exit 1
fi
conda activate "$env_name" >&$verbose_stdout 2>&$verbose_stderr

#install psic
echo "Compiling PSIC ..."
# Outside the source tree, so the installed package is found and not the cloned one
structguy_package_path=$(cd / && python -I -c "import os, structguy; print(os.path.dirname(structguy.__file__))")
psic_folder_path="$structguy_package_path"/resources/psic/
pushd "$psic_folder_path" >&$verbose_stdout
make psic >&$verbose_stdout 2>&$verbose_stderr
popd >&$verbose_stdout
if ! [ -x "$psic_folder_path/psic" ]
then
    echo "Compiling PSIC failed, run again with -v to see why."
    exit 1
fi

if [ -z "$storage_folder" ]
then
    storage_folder="$new_env_path"/share/structguy
fi
mkdir -p "$storage_folder"
storage_folder=$(realpath "$storage_folder")

if ! [ -d "$storage_folder/$username" ]
then
    mkdir "$storage_folder/$username"
    echo "Needed to create a user-specific folder on scratch to locate the tmp folder:"
    echo "   $storage_folder/$username"
fi

tmp_folder_path="$storage_folder/$username/tmp"
if ! [ -d "$tmp_folder_path" ]
then
    mkdir "$tmp_folder_path"
    echo "Needed to create the tmp folder:"
    echo "   $tmp_folder_path"
fi

download() {
    if command -v wget >/dev/null 2>&1
    then
        wget "$1"
    else
        curl -fLO "$1"
    fi
}

#Download and split the search databases UniRef50 and UniRef90
resources_folder_path=$(dirname "$structguy_package_path")/
pushd "$storage_folder" >&$verbose_stdout
if [ "$skip_dbs" = true ]
then
    echo "Skipping the search databases (-D); without them StructGuy cannot compute MSAs for new proteins."
else
    if [ "$overwrite" = true ]; then
        rm -rf ./*.gz
    fi

    for ref in 50 90
    do
        do_ref=false
        if [ "$rewrite" = true ] || ! [ -f uniref$ref.fasta.gz ]
        then
            do_ref=true
        fi
        if [ $do_ref = true ]
        then
            if ! [ -f uniref$ref.fasta.gz ]
            then
                echo "Downloading UniRef$ref ..."
                download https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref$ref/uniref$ref.fasta.gz
            fi
            echo "Splitting UniRef$ref (this can take hours) ..."
            split_fasta_db uniref$ref.fasta.gz "$tmp_folder_path"
        fi
    done
fi

echo "search_db_folder=$storage_folder" > "$resources_folder_path"search_db_settings.conf
popd >&$verbose_stdout

echo "StructGuy successfully installed, please activate the right conda environment before using it:"
echo "    conda activate $env_name"

exit 0
