# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `dualstate-hub` (`dualstate_hub` or
`ds_hub`), please report it privately rather than opening a public GitHub issue.

- **Email:** `security@dualstate.ai`
- **Response target:** Initial acknowledgment within 72 hours, followed by
  coordinated remediation and disclosure once a fix is ready.

Please include:

- A clear description of the issue and the affected component or version.
- Minimal reproduction steps or proof-of-concept details.
- Any suggested mitigation or patch.

## Security Posture

The client is a network client for a model and artifact registry. Its security
properties are about credentials, integrity, and the fact that it never executes
what it fetches:

1. **Credential handling:**
   - Hub tokens are stored in `~/.dualstatehub/credentials.json` with `0600`
     permissions inside a `0700` home directory, created atomically with
     `os.open(..., 0o600)` so no window exists with looser permissions.
   - Tokens travel as `Authorization: Bearer` headers. The client never emits a
     `?token=` query parameter for registry or control-plane calls.
   - The client reads only its own `DS_HUB_*` and `DS_*` environment variables. It
     never reads `HF_TOKEN` or any other `HF_*` variable, so a Hugging Face login on
     the same machine cannot leak into DualState Hub requests.
2. **Content integrity (SHA-256):**
   - Every file is identified by its SHA-256 digest, and downloads are digest
     verified before the file is promoted into the cache. A size mismatch or a digest
     mismatch fails the transfer; partial `.incomplete` files are re-verified, never
     trusted.
   - Uploads are chunked and finalized with the digest, so the server verifies the
     exact bytes that were sent.
3. **TLS posture:**
   - All default endpoints are HTTPS (`registry.dualstate.eu`, `oci.dualstate.eu`,
     `hub.dualstate.eu`). The standalone binaries bundle `certifi` as their trust
     store.
   - When the server redirects a download to a generated URL (HTTP 302/307 to object
     storage), the client fetches the redirect target without the `Authorization`
     header.
4. **No execution of fetched content:**
   - Container repositories are listed, uploaded, downloaded, and managed as
     registry artifacts. No layer is ever executed, on any platform.
   - The client spawns no subprocesses of downloaded content and has no runtime
     dependency on `git`, `git-lfs`, `oras`, `docker`, or `crane`; the OCI protocol
     is implemented natively over `httpx`.
5. **Zero telemetry:**
   - Neither the library nor the CLI sends usage analytics or phone-home telemetry.
6. **Offline mode:**
   - `DS_HUB_OFFLINE=1` (or `--local-files-only` per call) hard-fails any network
     request with `OfflineError`, which supports air-gapped and reproducible runs
     from the local cache.

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.3.x` | Yes |
| `0.1.x` | No |