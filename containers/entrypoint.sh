#!/bin/bash
# Activates the conda environment with StructMAn and StructGuy, then runs the given command. Run with another user ID
# (docker run -u ...), the image's home folder is not writable; Ray and the caches then get their own home under /tmp.
if [ ! -w "$HOME" ]; then
    export HOME=/tmp/home-$(id -u)
    mkdir -p "$HOME"
fi
source /home/structguy/miniforge3/etc/profile.d/conda.sh
conda activate structman
exec "$@"
