#!/usr/bin/env bash
# Build the standalone ds_hub binary for this macOS host.
#
# PyInstaller does not cross-compile, so the artifact targets the
# architecture of the machine that runs this script (arm64 or x86_64).
# Set DS_HUB_SIGN_IDENTITY to a Developer ID to sign for distribution;
# without it the artifact carries PyInstaller's ad-hoc signature.
# The emitted path is printed as the last line.
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$repo_root"

pyinstaller_version="6.22.3"
out_dir="dist/macos"
work_dir="build/macos"
sign_identity="${DS_HUB_SIGN_IDENTITY:-}"

version="$(uv run python -c 'import pathlib, tomllib; print(tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]["version"])')"
arch="$(uname -m)"
target="$out_dir/ds_hub-$version-$arch"

rm -rf "$work_dir" "$target"

sign_args=()
if [ -n "$sign_identity" ]; then
  sign_args+=(--codesign-identity "$sign_identity")
fi

# macOS system bash is 3.2, where expanding an empty array under `set -u` is
# itself an unbound-variable error. The `${arr[@]+...}` form is the portable
# spelling; the CI job has no identity, so this is its normal path.
uv run --with "pyinstaller==$pyinstaller_version" pyinstaller \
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
  ${sign_args[@]+"${sign_args[@]}"} \
  packaging/ds_hub_entry.py

mv "$out_dir/ds_hub" "$target"

# Notarization requires the hardened runtime flag and a secure timestamp,
# and a one-file bundle is a single Mach-O, so it can be re-signed whole.
if [ -n "$sign_identity" ]; then
  codesign --force --options runtime --timestamp --sign "$sign_identity" "$target"
fi

printf '%s\n' "$target"
