#!/bin/sh
# The documented prerequisites of install.sh (README: bash, curl or wget, tar, gzip) and nothing
# else, so a test container is as bare as a fresh system. Runs as root while the image is built.
set -e
if command -v apt-get >/dev/null; then
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends bash ca-certificates curl tar gzip
    rm -rf /var/lib/apt/lists/*
elif command -v dnf >/dev/null; then
    # curl-minimal of the base images is enough; installing curl would conflict with it.
    command -v curl >/dev/null || dnf install -y curl
    dnf install -y bash tar gzip shadow-utils
    dnf clean all
elif command -v zypper >/dev/null; then
    zypper --non-interactive install bash curl tar gzip shadow
    zypper clean --all
else
    echo "no supported package manager" >&2
    exit 1
fi
