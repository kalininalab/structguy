#!/usr/bin/env bash
# Tests the StructMAn + StructGuy installation on bare Linux distributions with podman and one GPU.
#
#   containers/run_matrix.sh -S STRUCTMAN_REPO -z ZENODO_DIR -p PREDICTIONS [-t TAG] [-a 'assay ...'] [os ...]
#
# os: rocky8 rocky9 ubuntu22 ubuntu24 debian12 fedora (default: ubuntu24 rocky9). For every one, an image with only
# the prerequisites of the StructMAn installer is built (Containerfile, os_prereqs.sh). The container installs
# StructMAn (STRUCTMAN_REPO at TAG, default legacy-oct12-v1) and this StructGuy working tree with their installers
# (StructGuy without the search databases, -D), checks the GPU stack and predicts some ProteinGym assays of release
# legacy-oct12-v1 with the released model (container_test.sh). One log per os goes to containers/logs/.
#
#   -S DIR    clone of https://github.com/kalininalab/StructMAn
#   -t TAG    StructMAn tag to install (default: legacy-oct12-v1)
#   -z DIR    folder with the downloaded files of the Zenodo record of legacy-oct12-v1 (model, ProteinGym table)
#   -p FILE   released ProteinGym predictions (StructGuy_evaluation:
#             benchmarks/legacy_oct12/proteingym_substitutions_predicted_by_structguy_legacy.tsv.gz)
#   -a LIST   ProteinGym assays of the test slice (default: two small ones)
#
# Needs podman and the NVIDIA container toolkit (nvidia-ctk). The containers share a podman volume
# with the conda and pip package caches and run one after the other.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")

declare -A IMAGES=(
    [rocky8]=docker.io/rockylinux/rockylinux:8
    [rocky9]=docker.io/rockylinux/rockylinux:9
    [ubuntu22]=docker.io/library/ubuntu:22.04
    [ubuntu24]=docker.io/library/ubuntu:24.04
    [debian12]=docker.io/library/debian:12
    [fedora]=registry.fedoraproject.org/fedora:latest
)
CACHE_VOLUME=structguy-test-cache

structman_repo=""
structman_tag=legacy-oct12-v1
zenodo=""
predictions=""
assays="B2L11_HUMAN_Dutta_2010_binding-Mcl-1 GLPA_HUMAN_Elazar_2016"
while getopts "S:t:z:p:a:" flag; do
    case "$flag" in
        S) structman_repo=$(realpath "$OPTARG");;
        t) structman_tag=$OPTARG;;
        z) zenodo=$(realpath "$OPTARG");;
        p) predictions=$(realpath "$OPTARG");;
        a) assays=$OPTARG;;
        *) exit 2;;
    esac
done
shift $((OPTIND - 1))
[ -n "$structman_repo" ] && [ -n "$zenodo" ] && [ -n "$predictions" ] || { sed -n '2,20p' "$0"; exit 2; }
oses=("$@")
[ ${#oses[@]} -gt 0 ] || oses=(ubuntu24 rocky9)
for os in "${oses[@]}"; do
    [ -n "${IMAGES[$os]:-}" ] || { echo "unknown os $os (one of ${!IMAGES[*]})" >&2; exit 2; }
done

stamp=$(date +%Y%m%d_%H%M%S)
log_dir="$HERE/logs"
mkdir -p "$log_dir"
work=$(mktemp -d -t structguy_matrix.XXXXXX)
trap 'rm -rf "$work"' EXIT
mkdir "$work/structman" "$work/structguy" "$work/testdata"

echo "==> StructMAn $structman_tag"
git -C "$structman_repo" archive "$structman_tag" | tar -xf - -C "$work/structman"

echo "==> StructGuy working tree"
# Tracked files plus new ones that are not ignored, as they are now (uncommitted changes included).
(cd "$REPO" && git ls-files -z --cached --others --exclude-standard -- . ':!:containers' \
    | xargs -0 -I{} sh -c 'test -e "{}" && echo "{}"' \
    | tar -cf - -T -) | tar -xf - -C "$work/structguy"

echo "==> test slice: $assays"
cp "$zenodo/StructGuy_trained_on_goldstandard_strict_v5_2_df_legacy_ot.dump" "$work/testdata/model.dump"
cp "$zenodo/proteingym_substitutions_legacy_217.protein_sequences.fasta" "$work/testdata/sequences.fasta"
pattern=$(echo "$assays" | tr ' ' '\n' | awk '{printf "%s\"%s\"", (NR > 1 ? "||$1==" : "$1=="), $0}')
gzip -dc "$zenodo/proteingym_substitutions_legacy_217_structguy_features_processed.tsv.gz" \
    | awk -F'\t' "NR==1 || $pattern" > "$work/testdata/slice_structguy_features_processed.tsv"
gzip -dcf "$predictions" | awk -F'\t' "NR==1 || $pattern" > "$work/testdata/expected_predictions.tsv"
# With target values and without a multi-SAV table, predict stops (sys.exit) at the first variant without a target
gzip -dc "$zenodo/proteingym_substitutions_legacy_217.multi_savs.tsv.gz" | awk -F'\t' "NR==1 || $pattern" > "$work/testdata/multi_savs.tsv"
echo "    $(( $(wc -l < "$work/testdata/slice_structguy_features_processed.tsv") - 1 )) feature rows, $(( $(wc -l < "$work/testdata/expected_predictions.tsv") - 1 )) released predictions"
cp "$HERE/container_test.sh" "$work/"

podman volume exists "$CACHE_VOLUME" || podman volume create "$CACHE_VOLUME" >/dev/null

# GPU: with nvidia-ctk, translate a fresh CDI spec into plain podman arguments (works with old podman versions and
# stale system CDI specs); otherwise use the system CDI device.
if command -v nvidia-ctk >/dev/null 2>&1; then
    nvidia-ctk cdi generate --format=json --output="$work/nvidia_cdi.json" >"$work/cdi.log" 2>&1 \
        || { cat "$work/cdi.log"; exit 1; }
    mapfile -t gpu_args < <(python3 "$HERE/cdi_to_podman_args.py" "$work/nvidia_cdi.json")
else
    gpu_args=(--device nvidia.com/gpu=all)
fi

declare -A result seconds
for os in "${oses[@]}"; do
    log="$log_dir/$os-$stamp.log"
    echo "==> $os (${IMAGES[$os]}), log: $log"
    start=$(date +%s)
    if ! podman build -q -t "structguy-test-$os" --build-arg "BASE_IMAGE=${IMAGES[$os]}" -f "$HERE/Containerfile" "$HERE" >"$log" 2>&1; then
        result[$os]="image build failed"
    elif podman run --rm --shm-size=8g "${gpu_args[@]}" --security-opt=label=disable \
            -v "$work/structman:/structman:ro" -v "$work/structguy:/structguy:ro" -v "$work/testdata:/testdata:ro" \
            -v "$work/container_test.sh:/container_test.sh:ro" -v "$CACHE_VOLUME:/home/tester/cache" \
            -e CONDA_PKGS_DIRS=/home/tester/cache/conda_pkgs -e PIP_CACHE_DIR=/home/tester/cache/pip \
            "structguy-test-$os" bash /container_test.sh >>"$log" 2>&1; then
        result[$os]=OK
    else
        result[$os]="FAILED: $(grep -m1 -E 'SMOKE FAIL' "$log" || tail -n 1 "$log")"
    fi
    seconds[$os]=$(( $(date +%s) - start ))
    echo "    ${result[$os]} ($(( seconds[$os] / 60 )) min)"
done

echo
echo "Summary ($stamp)"
printf '%-10s %-8s %s\n' os minutes result
for os in "${oses[@]}"; do
    printf '%-10s %-8s %s\n' "$os" "$(( seconds[$os] / 60 ))" "${result[$os]}"
done
