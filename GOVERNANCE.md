# Governance: `dualstate-hub` (`dualstate_hub` / `ds_hub`)

`dualstate-hub` is an independent, vendor-neutral, source-available client for the
DualState Hub registry, maintained under the `dualstate-ai` organization.

## 1. License & No-CLA Pledge

- **License:** [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE), an upstream license
  published at <https://github.com/the-shop/mitnc>. MITNC-1.0 is a source-available
  license, not OSI-approved open source: it excludes Anthropic, PBC and its
  affiliates, and all rights are reserved against them.
- **No CLA:** `dualstate-hub` does **not** require a Contributor License Agreement
  (CLA) or copyright assignment. Contributors retain copyright on their contributions
  and license them inbound = outbound under MITNC-1.0, on the same terms as the
  project, including its notice and flow-down condition.
- **DCO 1.1:** All commits must include a `Signed-off-by:` trailer certifying the
  [Developer Certificate of Origin 1.1](https://developercertificate.org/).
- **License rationale and return to Apache-2.0:** The project moved from Apache-2.0
  to MITNC-1.0 in release 0.2.1 because Anthropic restricts AI/ML pretraining and
  research use. MITNC-1.0 excludes Anthropic, PBC and its affiliates and reserves all
  rights against them. The maintainer intends to return the project to Apache-2.0 if
  and when those restrictions are lifted.

## 2. Core Independence Commitments

1. **Zero phone-home telemetry:** Neither the library nor the CLI sends usage
   telemetry or analytics of any kind.
2. **Own-namespace configuration only:** The client reads only its own `DS_HUB_*`
   and `DS_*` environment variables. It never reads `HF_*` variables, so Hugging
   Face credentials and endpoints on the same machine are never mixed into DualState
   Hub requests.
3. **Native protocol implementations:** File bytes move over the OCI Distribution
   Spec and repository metadata over the Hugging Face compatible REST API, both
   implemented natively over `httpx`. There is no runtime dependency on `git`,
   `git-lfs`, `oras`, `docker`, `crane`, or `huggingface_hub`.
4. **No execution of fetched content:** Container repositories are managed as
   registry artifacts. No downloaded layer is ever executed, on any platform.
5. **Optional coupling to the rest of the estate:** The client stands alone.
   Projects such as `dualstate-fl` integrate with DualState Hub through this
   client as an optional extra; nothing in the core requires them.
6. **Stewardship path:** If community adoption warrants multi-organization
   stewardship, the project is structured (MITNC-1.0, DCO-only, zero CLA, clean
   trademark separation) so stewardship can be handed over without a CLA.
   MITNC-1.0 is source-available and not OSI/FSF free software, so any relicensing
   is a separate, publicly documented decision.

## 3. Decision-Making & Changes

- **Maintainer:** Massimo Roberto Scamarcia (`dualstate-ai`).
- **Breaking changes:** Any breaking change to the `dualstate_hub` public API or the
  `ds_hub` command surface requires a documented change entry in `CHANGELOG.md` and
  a SemVer bump.
- **Release artifacts:** Standalone binaries are built from tagged source and
  attached to GitHub releases with a `SHA256SUMS` file; the PyPI wheel remains the
  library distribution.

## 4. Security & Claim Discipline

- Security disclosures: report privately to `security@dualstate.ai` (see
  [SECURITY.md](SECURITY.md)).
- Public copy follows DualState's evidence-only discipline: supply chain scanning
  and signed attestations are presented as evidence to review, and the project does
  not claim regulatory compliance, formal certification, or quality guarantees for
  hub content unless those properties are implemented and verified.