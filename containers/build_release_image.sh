#!/usr/bin/env bash
# Builds the image of release legacy-oct12-v1 (Containerfile.release), tests it with one GPU on two ProteinGym assays
# against the released predictions, and saves it as a zstd-compressed docker archive.
#
#   containers/build_release_image.sh -S STRUCTMAN_REPO -z ZENODO_DIR -p PREDICTIONS [-t TAG] [-o OUT_DIR]
#
#   -S DIR    clone of https://github.com/kalininalab/StructMAn
#   -t TAG    StructMAn tag (default: legacy-oct12-v1); StructGuy is this working tree
#   -z, -p    as for run_matrix.sh (Zenodo files of the release, released ProteinGym predictions)
#   -o DIR    where to write structguy_legacy-oct12-v1_image.tar.zst (default: current folder)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")
IMAGE=localhost/structguy:legacy-oct12-v1

structman_repo=""; structman_tag=legacy-oct12-v1; zenodo=""; predictions=""; out_dir=$PWD
while getopts "S:t:z:p:o:" flag; do
    case "$flag" in
        S) structman_repo=$(realpath "$OPTARG");;
        t) structman_tag=$OPTARG;;
        z) zenodo=$(realpath "$OPTARG");;
        p) predictions=$(realpath "$OPTARG");;
        o) out_dir=$(realpath "$OPTARG");;
        *) exit 2;;
    esac
done
[ -n "$structman_repo" ] && [ -n "$zenodo" ] && [ -n "$predictions" ] || { sed -n '2,12p' "$0"; exit 2; }

work=$(mktemp -d -t structguy_image.XXXXXX)
trap 'rm -rf "$work"' EXIT
mkdir "$work/context" "$work/context/structman" "$work/context/structguy" "$work/testdata"
git -C "$structman_repo" archive "$structman_tag" | tar -xf - -C "$work/context/structman"
(cd "$REPO" && git ls-files -z --cached --others --exclude-standard -- . ':!:containers' \
    | xargs -0 -I{} sh -c 'test -e "{}" && echo "{}"' \
    | tar -cf - -T -) | tar -xf - -C "$work/context/structguy"
cp "$HERE/os_prereqs.sh" "$HERE/entrypoint.sh" "$work/context/"

echo "==> build $IMAGE ($(date +%T))"
podman build --format docker -t "$IMAGE" -f "$HERE/Containerfile.release" "$work/context"
podman image ls "$IMAGE"

echo "==> test ($(date +%T))"
assays="B2L11_HUMAN_Dutta_2010_binding-Mcl-1 GLPA_HUMAN_Elazar_2016"
pattern=$(echo "$assays" | tr ' ' '\n' | awk '{printf "%s\"%s\"", (NR > 1 ? "||$1==" : "$1=="), $0}')
cp "$zenodo/StructGuy_trained_on_goldstandard_strict_v5_2_df_legacy_ot.dump" "$work/testdata/model.dump"
cp "$zenodo/proteingym_substitutions_legacy_217.protein_sequences.fasta" "$work/testdata/sequences.fasta"
gzip -dc "$zenodo/proteingym_substitutions_legacy_217_structguy_features_processed.tsv.gz" \
    | awk -F'\t' "NR==1 || $pattern" > "$work/testdata/slice_structguy_features_processed.tsv"
gzip -dcf "$predictions" | awk -F'\t' "NR==1 || $pattern" > "$work/testdata/expected_predictions.tsv"
# With target values and without a multi-SAV table, predict stops (sys.exit) at the first variant without a target
gzip -dc "$zenodo/proteingym_substitutions_legacy_217.multi_savs.tsv.gz" | awk -F'\t' "NR==1 || $pattern" > "$work/testdata/multi_savs.tsv"
printf 'target_values = #effect\ndataset_name = slice\noutfolder = /home/structguy/run\nPath_to_sequences_file = /home/structguy/run/sequences.fasta\nPath_to_multi_savs_table = /home/structguy/run/multi_savs.tsv\npath_to_processed_features_file = /home/structguy/run/slice_structguy_features_processed.tsv\n' \
    > "$work/testdata/slice.structguy_project.conf"
if command -v nvidia-ctk >/dev/null 2>&1; then
    nvidia-ctk cdi generate --format=json --output="$work/nvidia_cdi.json" >/dev/null 2>&1
    mapfile -t gpu_args < <(python3 "$HERE/cdi_to_podman_args.py" "$work/nvidia_cdi.json")
else
    gpu_args=(--device nvidia.com/gpu=all)
fi
# Once as the image user, once as the calling user (like docker run -u $(id -u):$(id -g))
for user_args in "" "--userns=keep-id --user $(id -u):$(id -g)"; do
echo "    user: ${user_args:-image user}"
# shellcheck disable=SC2086
podman run --rm --shm-size=8g "${gpu_args[@]}" $user_args --security-opt=label=disable -v "$work/testdata:/testdata:ro" "$IMAGE" bash -c '
    set -e
    mkdir -p ~/run && cp /testdata/slice* /testdata/sequences.fasta /testdata/multi_savs.tsv ~/run/
    sed -i "s#/home/structguy/run#$HOME/run#" ~/run/slice.structguy_project.conf
    structguy predict -i ~/run/slice.structguy_project.conf -m /testdata/model.dump -n 4 --gpu 1 > ~/run/predict.log 2>&1 || { tail -n 40 ~/run/predict.log; exit 1; }
    python -I - ~/run/predictions_by_model.tsv /testdata/expected_predictions.tsv <<PY
import sys, pandas as pd
cols = ["Protein ID", "SAV", "Predicted effect value"]
a = pd.read_csv(sys.argv[1], sep="\t", usecols=cols); b = pd.read_csv(sys.argv[2], sep="\t", usecols=cols)
m = a.merge(b, on=["Protein ID", "SAV"], suffixes=("", "_released"))
d = (m["Predicted effect value"] - m["Predicted effect value_released"]).abs()
print(f"predicted {len(a)}, released {len(b)}, matched {len(m)}, max abs diff {d.max():.3g}")
assert len(m) == len(a) == len(b) and d.max() < 1e-4
PY
'
done
echo "IMAGE TEST OK"

echo "==> save ($(date +%T))"
out="$out_dir/structguy_legacy-oct12-v1_image.tar.zst"
podman save --format docker-archive "$IMAGE" | zstd -T0 -19 -q -o "$out"
ls -la "$out"
md5sum "$out"
echo "IMAGE DONE ($(date +%T))"
