#!/bin/bash
# Runs inside a test container (containers/run_matrix.sh): installs StructMAn from /structman and StructGuy from
# /structguy with their installers, as a new user would, checks the GPU stack and predicts a small slice of the
# ProteinGym feature table of release legacy-oct12-v1 with the released model, compared to the released predictions.
set -o pipefail

step() { echo; echo "##### $* ($(date +%H:%M:%S))"; }
fail() { echo "SMOKE FAIL: $*"; exit 1; }

step "System"
grep -E '^PRETTY_NAME=' /etc/os-release
echo "user $(id -un), $(nproc) cores"
nvidia-smi -L || fail "no GPU visible in the container"

step "StructMAn install.sh"
cp -r /structman ~/StructMAn
cd ~/StructMAn
start=$(date +%s)
STRUCTMAN_INSTALL_LOG=~/structman_install.log ./install.sh -y || { tail -n 40 ~/structman_install.log; fail "StructMAn install.sh failed"; }
echo "STRUCTMAN_INSTALL_SECONDS $(( $(date +%s) - start ))"

step "StructGuy install.sh"
cp -r /structguy ~/structguy
cd ~/structguy
# shellcheck disable=SC1090
source ~/miniforge3/etc/profile.d/conda.sh
conda activate base
start=$(date +%s)
./install.sh -e structman -D -v > ~/structguy_install.log 2>&1 || { tail -n 60 ~/structguy_install.log; fail "StructGuy install.sh failed"; }
tail -n 5 ~/structguy_install.log
echo "STRUCTGUY_INSTALL_SECONDS $(( $(date +%s) - start ))"

step "Environment"
conda activate structman
cd ~
python -I - <<'PY' || fail "the environment check failed"
import os, numpy, xgboost, cupy, rmm, sklearn, shap, structman, structguy
from structguy._version import __version__ as sg_version
from structman._version import __version__ as sm_version
print("structman", sm_version, "structguy", sg_version)
print("numpy", numpy.__version__, "xgboost", xgboost.__version__, "cupy", cupy.__version__, "rmm", rmm.__version__,
      "scikit-learn", sklearn.__version__, "shap", shap.__version__)
info = xgboost.build_info()
print("xgboost USE_CUDA", info.get("USE_CUDA"), "USE_RMM", info.get("USE_RMM"))
assert info.get("USE_CUDA") and info.get("USE_RMM"), "xgboost is not the RMM build"
print("cupy GPUs", cupy.cuda.runtime.getDeviceCount())
psic = os.path.join(os.path.dirname(structguy.__file__), "resources", "psic", "psic")
assert os.access(psic, os.X_OK), "psic is not compiled"
PY
echo "conda packages:"; conda list --export | grep -vE "^#"

step "Waiting for a free GPU"
for i in $(seq 1 720); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1)
    [ "$free" -ge 4000 ] && break
    [ $(( i % 30 )) -eq 1 ] && echo "free GPU memory: $free MiB, waiting"
    sleep 60
done

step "Predict"
mkdir -p ~/run
cp /testdata/slice_structguy_features_processed.tsv /testdata/sequences.fasta /testdata/multi_savs.tsv ~/run/
cat > ~/run/slice.structguy_project.conf <<CONF
target_values = #effect
dataset_name = slice
outfolder = $HOME/run
Path_to_sequences_file = $HOME/run/sequences.fasta
Path_to_multi_savs_table = $HOME/run/multi_savs.tsv
path_to_processed_features_file = $HOME/run/slice_structguy_features_processed.tsv
CONF
cd ~/run
start=$(date +%s)
structguy predict -i ~/run/slice.structguy_project.conf -m /testdata/model.dump -n 4 --gpu 1 --verbosity 3 > ~/run/predict.log 2>&1 \
    || { echo "exit code $?"; grep -v DEBUG ~/run/predict.log | tail -n 40; tail -n 60 "$(ls -t ~/run/main_log_*.log | head -n 1)"; nvidia-smi; fail "structguy predict failed"; }
echo "PREDICT_SECONDS $(( $(date +%s) - start ))"
pred=$(ls ~/run/predictions_by_*.tsv 2>/dev/null | grep -v '_eval' | head -n 1)
if [ -z "$pred" ]; then
    ls -la ~/run
    grep -v "DEBUG" ~/run/predict.log | tail -n 40
    tail -n 60 "$(ls -t ~/run/main_log_*.log | head -n 1)"
    fail "no predictions file"
fi
python -I - "$pred" /testdata/expected_predictions.tsv <<'PY' || fail "the predictions differ from the released ones"
import sys
import pandas as pd
cols = ['Protein ID', 'SAV', 'Predicted effect value']
a = pd.read_csv(sys.argv[1], sep='\t', usecols=cols)
b = pd.read_csv(sys.argv[2], sep='\t', usecols=cols)
m = a.merge(b, on=['Protein ID', 'SAV'], suffixes=('', '_released'))
d = (m['Predicted effect value'] - m['Predicted effect value_released']).abs()
print(f"predicted {len(a)}, released {len(b)}, matched {len(m)}, max abs diff {d.max():.3g}")
assert len(m) == len(b) == len(a) and d.max() < 1e-4
PY

echo
echo "SMOKE OK"
