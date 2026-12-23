#!/usr/bin/env bash
# Smoke gate for a built ds_hub artifact.
#
# Usage: packaging/smoke.sh [path-to-artifact]
# Defaults to the newest artifact for this platform and architecture.
#
# Platform-aware on purpose: the same gate runs on the macOS and the Linux
# artifact, and asserts that the binary reports the host platform and the
# architecture its filename claims. It deliberately needs nothing but bash,
# coreutils and grep, so it can run inside a clean container that has no
# Python and no project environment: the only interpreter involved is the
# one bundled into the artifact.
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

# What this host can execute. A Linux artifact is named with the docker
# architecture (amd64, arm64), while the frozen interpreter reports the
# uname-style machine (x86_64, aarch64); macOS uses the uname name for both.
case "$(uname -s)" in
  Darwin)
    platform_prefix="macOS"
    artifact_suffix="$(uname -m)"
    machine_token="$(uname -m)"
    ;;
  Linux)
    platform_prefix="Linux"
    case "$(uname -m)" in
      x86_64 | amd64) artifact_suffix="amd64" machine_token="x86_64" ;;
      aarch64 | arm64) artifact_suffix="arm64" machine_token="aarch64" ;;
      *)
        echo "smoke: unsupported host architecture $(uname -m)" >&2
        exit 1
        ;;
    esac
    ;;
  *)
    echo "smoke: unsupported host $(uname -s)" >&2
    exit 1
    ;;
esac

binary="${1:-}"
if [ -z "$binary" ]; then
  # Only this platform's artifacts: on a build Mac both dist trees exist and
  # the Linux ones are the newer files, but they cannot run here.
  case "$platform_prefix" in
    macOS) binary="$(ls -t dist/macos/ds_hub-*-"$artifact_suffix" 2>/dev/null | head -1 || true)" ;;
    Linux) binary="$(ls -t dist/linux/ds_hub-*-linux-"$artifact_suffix" 2>/dev/null | head -1 || true)" ;;
  esac
fi
if [ -z "$binary" ] || [ ! -x "$binary" ]; then
  echo "smoke: no executable at '${binary:-dist/*/ds_hub-*-$artifact_suffix}'" >&2
  exit 1
fi

case "$binary" in
  *-"$artifact_suffix") ;;
  *)
    echo "smoke: '$binary' is not a $artifact_suffix artifact for this $platform_prefix host" >&2
    exit 1
    ;;
esac

# The name carries the platform too, so a Linux file handed to the macOS gate
# fails with a sentence instead of the kernel's "cannot execute binary file".
if [ "$platform_prefix" = "macOS" ]; then
  case "$binary" in
    *-linux-*)
      echo "smoke: '$binary' is a Linux artifact; run the gate in a Linux container" >&2
      exit 1
      ;;
  esac
else
  case "$binary" in
    *-linux-*) ;;
    *)
      echo "smoke: '$binary' is not a Linux artifact" >&2
      exit 1
      ;;
  esac
fi

# The version comes from pyproject.toml, never from the artifact, so a stale
# _version.py literal cannot agree with itself.
version="$(awk -F'"' '/^\[project\]/{in_project=1; next} /^\[/{in_project=0} in_project && /^version = "/{print $2; exit}' pyproject.toml)"
if [ -z "$version" ]; then
  echo "smoke: no version in pyproject.toml" >&2
  exit 1
fi

# A bundle without the distribution metadata falls back to the literal in
# _version.py, so the metadata has to be found inside the one-file archive
# itself, in the TOC of the appended CArchive.
if ! grep -a -q "dualstate_hub-$version.dist-info/METADATA" "$binary"; then
  echo "smoke: dualstate_hub-$version.dist-info/METADATA missing from the bundle" >&2
  exit 1
fi

# The binary must not rely on the project environment, an installed
# interpreter, or the developer's ~/.dualstatehub.
tmp_home="$(mktemp -d)"
trap 'rm -rf "$tmp_home"' EXIT
clean_env=(
  env -i
  "PATH=/usr/bin:/bin:/usr/sbin:/sbin"
  "HOME=$tmp_home"
  "DS_HUB_HOME=$tmp_home/home"
  "DS_CACHE_DIR=$tmp_home/cache"
)

actual_version="$("${clean_env[@]}" "$binary" version)"
expected_version="dualstate-hub $version"
if [ "$actual_version" != "$expected_version" ]; then
  echo "smoke: version '$actual_version' != '$expected_version'" >&2
  exit 1
fi

env_json="$("${clean_env[@]}" "$binary" env --json)"
case "$env_json" in
  *'"frozen": true'*) ;;
  *)
    echo "smoke: frozen is not true in 'env --json'" >&2
    printf '%s\n' "$env_json" >&2
    exit 1
    ;;
esac

reported_platform="$(printf '%s\n' "$env_json" | sed -n 's/^[[:space:]]*"platform": "\(.*\)",\{0,1\}$/\1/p')"
case "$reported_platform" in
  "$platform_prefix"*) ;;
  *)
    echo "smoke: platform '$reported_platform' does not start with $platform_prefix" >&2
    exit 1
    ;;
esac
case "$reported_platform" in
  *"$machine_token"*) ;;
  *)
    echo "smoke: platform '$reported_platform' does not report $machine_token" >&2
    exit 1
    ;;
esac

# Typer resolves command groups lazily: a missing hidden import fails only
# when the group is loaded, so every group gets asked for its help.
for group in "" auth repo download upload search cache orgs run checkpoint verify env version; do
  # shellcheck disable=SC2086
  if ! "${clean_env[@]}" "$binary" $group --help >/dev/null 2>"$tmp_home/help.err"; then
    echo "smoke: 'ds_hub $group --help' failed" >&2
    cat "$tmp_home/help.err" >&2
    exit 1
  fi
done

# certifi is the only trust store in the frozen process, and no offline
# check would notice its absence.
if ! "${clean_env[@]}" "$binary" search models --limit 1 >/dev/null; then
  echo "smoke: anonymous TLS read (search models) failed" >&2
  exit 1
fi

echo "smoke: ok $binary ($platform_prefix $machine_token, frozen, $version)"
