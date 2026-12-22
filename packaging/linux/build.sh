#!/usr/bin/env bash
# Build the standalone ds_hub binary for one Linux architecture.
#
# Usage: packaging/linux/build.sh <amd64|arm64>
#
# PyInstaller does not cross-compile, so this script refuses to run unless the
# host reports the requested architecture. Both architectures are produced by
# packaging/linux/build-container.sh, which runs this script
# inside python:3.13-slim-bookworm (glibc 2.36); the base image is the
# artifact's glibc floor. A newer build image raises that floor and makes the
# artifact fail on older distributions, so do not change it casually.
# The emitted path is printed as the last line.
set -euo pipefail

arch="${1:-}"
case "$arch" in
  amd64 | arm64) ;;
  *)
    echo "usage: $(basename "$0") <amd64|arm64>" >&2
    exit 2
    ;;
esac

host_machine="$(uname -m)"
case "$host_machine" in
  amd64) host_machine="x86_64" ;;
  arm64 | aarch64) host_machine="aarch64" ;;
esac
case "$arch" in
  amd64) want_machine="x86_64" ;;
  arm64) want_machine="aarch64" ;;
esac
if [ "$host_machine" != "$want_machine" ]; then
  echo "build: host is $host_machine but the artifact targets $arch;" \
    "run on a $arch host or through packaging/linux/build-container.sh $arch" >&2
  exit 1
fi

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$repo_root"

# PyInstaller builds a Mach-O on macOS, so a native run on the Mac would
# produce a file named linux-<arch> that is not Linux at all.
if [ "$(uname -s)" != "Linux" ]; then
  echo "build: this script builds Linux artifacts and must run on Linux;" \
    "use packaging/linux/build-container.sh $arch" >&2
  exit 1
fi

pyinstaller_version="6.22.3"
out_dir="dist/linux"
work_dir="build/linux"

version="$(awk -F'"' '/^\[project\]/{in_project=1; next} /^\[/{in_project=0} in_project && /^version = "/{print $2; exit}' pyproject.toml)"
if [ -z "$version" ]; then
  echo "build: no version in pyproject.toml" >&2
  exit 1
fi
target="$out_dir/ds_hub-$version-linux-$arch"

rm -rf "$work_dir" "$target"

# Same pin and the same invocation as packaging/macos/build.sh; uv is used
# when it is installed, otherwise a prepared environment already holding the
# pinned PyInstaller (the container recipe installs one).
if command -v uv >/dev/null 2>&1; then
  pyinstaller=(uv run --with "pyinstaller==$pyinstaller_version" pyinstaller)
else
  pyinstaller=(python -m PyInstaller)
  python -c "import PyInstaller, sys; sys.exit(PyInstaller.__version__ != '$pyinstaller_version')" || {
    echo "build: PyInstaller $pyinstaller_version required, found $(python -c 'import PyInstaller; print(PyInstaller.__version__)')" >&2
    exit 1
  }
fi

"${pyinstaller[@]}" \
  --noconfirm \
  --clean \
  --onefile \
  --name ds_hub \
  --copy-metadata dualstate-hub \
  --add-data "$repo_root/LICENSE:." \
  --collect-data certifi \
  --distpath "$out_dir" \
  --workpath "$work_dir" \
  --specpath "$work_dir" \
  packaging/ds_hub_entry.py

mv "$out_dir/ds_hub" "$target"

printf '%s\n' "$target"
