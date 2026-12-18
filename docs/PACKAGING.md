# Packaging: the standalone `ds_hub` binaries

`ds_hub` is also distributed as self-contained executables, built with PyInstaller in
one-file mode, so the CLI runs on machines without a Python installation. The PyPI
wheel remains the library distribution; the binaries are attached to GitHub releases
alongside a `SHA256SUMS` file.

This page is the contributor runbook for building, signing, notarizing, and
verifying the artifacts. Placeholders in angle brackets (`<APPLE_ID>`, `<TEAM_ID>`,
`<KEYCHAIN_PROFILE>`) are the machine- and account-specific values you fill in.

| Asset | Platform | Signing |
| :-- | :-- | :-- |
| `ds_hub-<version>-arm64` | macOS, Apple Silicon | Developer ID signature plus notarization ticket |
| `ds_hub-<version>-linux-amd64` | Linux, x86_64 | None (Linux has no signature equivalent here) |
| `ds_hub-<version>-linux-arm64` | Linux, aarch64 | None |

## What the scripts do

| File | Role |
| :-- | :-- |
| `packaging/ds_hub_entry.py` | Frozen entry script, because `src/dualstate_hub/cli.py` has no `__main__` block. Shared by all platforms. |
| `packaging/macos/build.sh` | PyInstaller in one-file mode with `--copy-metadata dualstate-hub` and `--collect-data certifi`; optional Developer ID signing via `DS_HUB_SIGN_IDENTITY`; prints the artifact path. |
| `packaging/linux/build.sh` | The same build for one Linux architecture (`amd64` or `arm64`); refuses to run on a host of the other architecture. |
| `packaging/linux/build-container.sh` | The container recipe: `docker run --platform linux/<arch>` on `python:3.13-slim-bookworm`, installs `binutils` plus `uv`, then runs `build.sh`. |
| `packaging/smoke.sh` | The shared smoke gate: version, bundled metadata, `frozen` flag, reported platform and architecture, every command group's `--help`, and one anonymous TLS read, all under `env -i`. Needs only bash, coreutils, and grep, so it runs inside a container with no Python. |

`build.sh` reads the version from `pyproject.toml`, so the artifact is always named
after the version in the tree. PyInstaller does not cross-compile: the macOS artifact
targets the architecture of the machine that runs the script, and the Linux scripts
refuse a host whose architecture differs from the target.

## Prerequisites

- `uv` for the Python environment and the pinned PyInstaller version (a build-time
  tool; it never ships in the artifact or in `[project] dependencies`).
- Docker for the Linux container builds (any working daemon; a foreign architecture
  runs under QEMU, which is a speed cost only since every dependency ships a
  manylinux wheel).
- For a distributable macOS artifact: a Developer ID Application certificate in the
  login keychain, and a notarization credential (an app-specific password stored in a
  keychain profile, or an App Store Connect API key).

Check what is available before building:

```bash
security find-identity -v -p codesigning                 # Developer ID Application identity
xcrun notarytool history --keychain-profile <KEYCHAIN_PROFILE>   # stored notarization credential
```

If the notarization profile is missing, store it once. The password is a generated
app-specific password from appleid.apple.com, never the Apple ID password:

```bash
xcrun notarytool store-credentials <KEYCHAIN_PROFILE> \
  --apple-id <APPLE_ID> --team-id <TEAM_ID>
```

An App Store Connect API key is the alternative: use `--key <key-file>.p8
--key-id <id> --issuer <uuid>` on every `notarytool` call instead of
`--keychain-profile`.

## Build: macOS

```bash
DS_HUB_SIGN_IDENTITY="Developer ID Application: <NAME> (<TEAM_ID>)" \
  ./packaging/macos/build.sh
```

The artifact lands at `dist/macos/ds_hub-<version>-<arch>`. Without
`DS_HUB_SIGN_IDENTITY` the artifact carries PyInstaller's ad-hoc signature: it runs
locally and is rejected on download, so never distribute an ad-hoc build. With the
identity, the bootloader is signed before the archive is appended and the finished
bundle is re-signed with the hardened runtime and a secure timestamp, which
notarization requires.

## Build: Linux

On a Linux host of the target architecture:

```bash
./packaging/linux/build.sh amd64    # or arm64
```

From any machine with a working Docker daemon, the container recipe builds either
architecture inside `python:3.13-slim-bookworm` (glibc 2.36), which is what keeps
the glibc floor at the measured 2.35 instead of lifting it to the host's:

```bash
./packaging/linux/build-container.sh arm64
./packaging/linux/build-container.sh amd64
```

CI uses the same recipe: native jobs per architecture (`ubuntu-latest` for `amd64`,
`ubuntu-24.04-arm` for `arm64`), so nothing is emulated and the runner's own Ubuntu
never sets the floor.

## The glibc floor

A one-file binary links the glibc of its build image, and newer glibc does not run on
older distributions. The floor is set by the base image, and the real constraint is
the bundled libraries, not the outer executable: `objdump -T` on the executable
reports only the PyInstaller bootloader (`GLIBC_2.17`). The bundled `libpython` and
`libgcc_s` are what actually require **glibc 2.35**, which is inside the `bookworm`
2.36 base. The artifacts therefore run on Debian 12, Ubuntu 22.04, and newer;
`bullseye` (2.31) fails with `version 'GLIBC_2.35' not found`.

Raise the base image only as a deliberate floor bump: it is a user-visible break, and
the README, this page, and the release notes must move together.

## One-file extraction

Both platforms' bootloaders unpack into `$TMPDIR` or `/tmp` before running. A
`noexec` mount there, or a hardened container that removes write access to `/tmp`,
kills the artifact with an extraction error. That is a limit of one-file mode, not of
the CLI; users who need a `noexec` `/tmp` use the `pip` or `uv` installation instead.

## Smoke gate

A binary that answers `--help` is not evidence that the bundle works. The shared
gate checks the built artifact:

```bash
./packaging/smoke.sh                     # newest artifact for this platform
./packaging/smoke.sh path/to/binary      # or an explicit artifact
```

It proves:

- `ds_hub version` matches the version in `pyproject.toml`, with the dist-info
  verified inside the one-file archive (found in the CArchive TOC, so a stale
  `_version.py` fallback cannot pass).
- `ds_hub env --json` reports `frozen: true`, the host platform, and the
  architecture the artifact's filename claims.
- Every command group (`auth`, `repo`, `download`, `upload`, `search`, `cache`,
  `orgs`, `verify`, `env`, `version`) loads and answers `--help`. Typer resolves
  groups lazily, so a missing hidden import fails only when the group loads.
- One anonymous read over TLS succeeds (`search models --limit 1`), proving the
  bundled `certifi` trust store works from a clean environment.
- The whole run happens under `env -i` with a temporary home, so a fallback to an
  installed interpreter cannot hide a missing module.

A Linux artifact cannot run on a macOS host; run the gate inside a container with no
Python, which is exactly what the "no Python installation required" claim means in
practice:

```bash
docker run --rm -v "$PWD:/src" -w /src debian:bookworm-slim \
  ./packaging/smoke.sh dist/linux/ds_hub-<version>-linux-<arch>
```

## Notarize (macOS)

```bash
ditto -c -k --keepParent dist/macos/ds_hub-<version>-arm64 /tmp/ds_hub-notarize.zip
xcrun notarytool submit /tmp/ds_hub-notarize.zip \
  --keychain-profile <KEYCHAIN_PROFILE> --wait --output-format json
```

`"status":"Accepted"` is the success line; keep the submission `id`. A rejection
returns `Invalid`, and `xcrun notarytool log <id> --keychain-profile <KEYCHAIN_PROFILE>`
names the offending file.

A bare executable cannot be stapled (`stapler` works on bundles, disk images, and
installer packages), so Gatekeeper looks the ticket up online on first run. The
uploaded bytes must therefore be the notarized bytes: never repack or re-sign after
submission, and a rebuild is a new submission.

## Verify that a download would run

Verification is a quarantined execution, not `spctl`: `spctl -a -t exec` answers
`rejected (the code is valid but does not seem to be an app)` for any bare
command-line tool, signed or not, so it cannot judge this artifact.

```bash
cp dist/macos/ds_hub-<version>-arm64 /tmp/ds_hub-probe
xattr -w com.apple.quarantine "0081;00000000;Safari;" /tmp/ds_hub-probe
/tmp/ds_hub-probe version
```

Exit code `0` means Gatekeeper accepted the quarantined file. An unnotarized copy is
killed.

## Release

The assets are attached to the GitHub release of the tag, next to the wheel, and the
release also carries a `SHA256SUMS` file covering every asset:

```bash
sha256sum -c SHA256SUMS    # verify a downloaded asset
```

`.github/workflows/publish.yml` builds the Linux assets on every published release
(no signing gate, since Linux has no signature equivalent) and writes `SHA256SUMS`
from whatever the release carries. The macOS asset job is gated on the repository
variable `MACOS_SIGNING` being `true` together with the certificate and notarization
secrets, so an ad-hoc, Gatekeeper-blocked build can never land on a release over a
good one.

## Troubleshooting

| Symptom | Cause | Fix |
| :-- | :-- | :-- |
| `ds_hub version` prints a stale number | dist-info missing from the bundle | Rebuild with `--copy-metadata dualstate-hub`; `smoke.sh` checks the archive. |
| `CodeDirectory ... flags=0x2(adhoc)` | `DS_HUB_SIGN_IDENTITY` unset | Export the Developer ID identity. |
| `spctl`: `does not seem to be an app` | `spctl` cannot judge a bare CLI | Use the quarantine test above. |
| `notarytool` answers `HTTP 401` | Wrong credential type | Use an app-specific password, or an App Store Connect API key. |
| A downloaded copy is killed | Not notarized, or bytes changed after notarization | Resubmit; never repack the artifact. |
| `sign_args[@]: unbound variable` | macOS system bash 3.2 makes expanding an empty array under `set -u` an error | Keep the `${sign_args[@]+"${sign_args[@]}"}` spelling in `build.sh`. |
| `objdump is required` during a Linux build | PyInstaller on Linux needs `binutils` | The container recipe installs it; add it to any other build host. |
| `exec format error` | Artifact architecture differs from the host | Build per architecture, or run the gate with `--platform linux/<arch>`. |
| `version 'GLIBC_2.35' not found` | Host glibc is older than the build floor | Use Debian 12, Ubuntu 22.04, or newer, or use the wheel; do not raise the base image. |
| The Linux build is very slow | A foreign architecture under QEMU | Expected when emulating; use a native runner. |
| The artifact unpacks and dies in a hardened container | `/tmp` is `noexec` or read-only | Use the `pip` or `uv` installation for that environment. |
| `smoke.sh` refuses the artifact | Wrong platform or architecture for this host | Run it on the matching platform, or in a container of the artifact's platform. |