#!/usr/bin/env bash
# Reproduce a Linux ds_hub artifact from any host that runs Docker.
#
# Usage: packaging/linux/build-container.sh [amd64|arm64]   (default: this host's arch)
#
# The container is python:3.13-slim-bookworm, which is where the artifact's
# glibc floor (2.36) comes from. `binutils` is a build-time dependency of
# PyInstaller on Linux (it reads the ELF headers of the collected binaries)
# and ships nothing into the artifact. A foreign architecture is emulated by
# binfmt/QEMU, so the amd64 build on an arm64 Mac is correct but slow.
#
# The repository is mounted, not copied, so the artifact lands in dist/linux.
# The build environment lives under /tmp (UV_PROJECT_ENVIRONMENT) so a
# container run never rewrites the host .venv or uv.lock, and the output is
# chowned back to the calling user because the container runs as root.
set -euo pipefail

arch="${1:-}"
case "$arch" in
  "") arch="" ;;
  amd64 | x86_64) arch="amd64" ;;
  arm64 | aarch64) arch="arm64" ;;
  *)
    echo "usage: $(basename "$0") [amd64|arm64]" >&2
    exit 2
    ;;
esac
if [ -z "$arch" ]; then
  case "$(uname -m)" in
    x86_64 | amd64) arch="amd64" ;;
    arm64 | aarch64) arch="arm64" ;;
    *)
      echo "build-container: unsupported host architecture $(uname -m); pass amd64 or arm64" >&2
      exit 1
      ;;
  esac
fi

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
image="python:3.13-slim-bookworm"

docker run --rm \
  --platform "linux/$arch" \
  -e HOST_UID="$(id -u)" \
  -e HOST_GID="$(id -g)" \
  -e HOME=/tmp/ds-hub-home \
  -e UV_PYTHON=3.13 \
  -e UV_PROJECT_ENVIRONMENT=/tmp/ds-hub-venv \
  -e UV_CACHE_DIR=/tmp/ds-hub-uv-cache \
  -e UV_LINK_MODE=copy \
  -e UV_FROZEN=1 \
  -v "$repo_root:/src" \
  -w /src \
  "$image" \
  bash -c "set -euo pipefail
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends binutils >/dev/null
    python -m pip install --quiet --disable-pip-version-check uv
    ./packaging/linux/build.sh $arch
    chown -R \"\$HOST_UID:\$HOST_GID\" dist/linux build/linux"
