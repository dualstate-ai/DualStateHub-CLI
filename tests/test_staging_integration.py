"""Opt-in staging integration suite.

Skipped unless the DS_HUB_ENDPOINT, DS_HUB_OCI, DS_HUB_ACCOUNT_ENDPOINT and
DS_HUB_TOKEN environment variables are set. Exercises a live registry and OCI
plane end to end: login, repo creation, multi-part OCI upload, commit
materialization, single-file resolve, snapshot pull, and cleanup.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from dualstate_hub.api import DualStateApi

_REQUIRED = [
    "DS_HUB_ENDPOINT",
    "DS_HUB_OCI",
    "DS_HUB_ACCOUNT_ENDPOINT",
    "DS_HUB_TOKEN",
]

pytestmark = pytest.mark.skipif(
    not all(os.environ.get(v) for v in _REQUIRED),
    reason=(
        "Staging integration suite requires DS_HUB_ENDPOINT, DS_HUB_OCI, "
        "DS_HUB_ACCOUNT_ENDPOINT and DS_HUB_TOKEN."
    ),
)


def test_staging_round_trip(tmp_path: Path) -> None:
    token = os.environ["DS_HUB_TOKEN"]
    api = DualStateApi(token=token)

    identity = api.whoami()
    namespace = (identity.get("name") or identity.get("fullname") or "").lower()
    assert namespace, "whoami did not report a username to namespace the test repo under"
    repo_id = f"{namespace}/dshub-staging-{int(time.time())}"

    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text('{"hidden_size": 128}', encoding="utf-8")
    (src / "weights.bin").write_bytes(b"weights-payload-" * 4096)

    try:
        api.create_repo(repo_id, repo_type="model", private=True)

        push = api.upload_folder(
            src, repo_id, repo_type="model", commit_message="staging round trip"
        )
        assert push.get("sha") or push.get("digest")

        single = api.ds_hub_download(repo_id, "config.json")
        assert single.read_text(encoding="utf-8") == '{"hidden_size": 128}'

        snap = api.snapshot_download(repo_id, repo_type="model")
        assert (snap / "config.json").exists()
        assert (snap / "weights.bin").read_bytes() == b"weights-payload-" * 4096
    finally:
        try:
            api.delete_repo(repo_id, repo_type="model")
        except Exception:
            pass
