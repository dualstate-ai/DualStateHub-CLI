"""Tests for training-run SDK methods, manifest builders and push_checkpoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

import httpx
import pytest

from dualstate_hub import (
    CheckpointManifestError,
    DualStateApi,
    TrainingRunNotFound,
    ValidationError,
)
from dualstate_hub.api import _split_repo_id
from dualstate_hub.checkpoint import (
    DEFAULT_KIND_BY_SUFFIX,
    build_run_manifest,
    build_upload_manifest,
    collect_checkpoint_files,
    infer_kind,
    manifest_to_json,
    next_round_label,
    sha256_hex,
    stage_checkpoint_upload,
    validate_label,
    validate_node_id,
)
from dualstate_hub.models import CheckpointFile, RepoRef, TrainingRun

RUN_ID = "run_01jf4t9k3m8x2cqa5v7b6n0d2e"


def _run_payload(**overrides: object) -> dict:
    payload: dict = {
        "id": RUN_ID,
        "namespace": "alice",
        "owner": "alice",
        "title": "SmolLM2 FL simulation",
        "status": "active",
        "mode": "simulation",
        "framework": "flower",
        "baseModel": {"namespace": "dualstate-ai", "name": "smollm2-135m", "revision": "main"},
        "datasets": [{"namespace": "dualstate-ai", "name": "flower-tune", "revision": "main"}],
        "metadata": {"rounds": 20},
        "members": [
            {"username": "alice", "role": "owner"},
            {"username": "bob", "role": "participant"},
        ],
        "repos": [
            {
                "namespace": "alice",
                "name": "ckpt",
                "latestLabel": "round-0001",
                "uploadCount": 1,
                "totalBytes": 1024,
                "securityState": "safe",
            }
        ],
        "createdAt": "2026-12-22T10:00:00Z",
        "updatedAt": "2026-12-22T10:42:11Z",
    }
    payload.update(overrides)
    return payload


def test_training_run_methods_and_error_mapping() -> None:
    seen: list[tuple[str, str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content.decode()) if request.content else None
        seen.append((request.method, path, body))
        if request.method == "POST" and path == "/api/training-runs":
            return httpx.Response(201, json=_run_payload())
        if request.method == "GET" and path == "/api/training-runs":
            return httpx.Response(200, json=[_run_payload()], headers={"X-Total-Count": "1"})
        if request.method == "GET" and path == f"/api/training-runs/{RUN_ID}":
            return httpx.Response(200, json=_run_payload())
        if request.method == "GET" and path == "/api/training-runs/run_missing":
            return httpx.Response(404, json={"detail": "training run not found"})
        if request.method == "PATCH" and path == f"/api/training-runs/{RUN_ID}":
            payload = _run_payload()
            if body:
                payload.update(body)
            return httpx.Response(200, json=payload)
        if request.method == "DELETE" and path == f"/api/training-runs/{RUN_ID}":
            return httpx.Response(200, json={"detached": ["alice/ckpt"]})
        if request.method == "POST" and path == f"/api/training-runs/{RUN_ID}/join":
            return httpx.Response(200, json=_run_payload())
        if request.method == "POST" and path == f"/api/training-runs/{RUN_ID}/leave":
            return httpx.Response(200, json={"detached": []})
        if request.method == "GET" and path == f"/api/training-runs/{RUN_ID}/members":
            return httpx.Response(
                200, json={"members": [{"username": "bob", "role": "participant"}]}
            )
        if request.method == "DELETE" and path == f"/api/training-runs/{RUN_ID}/members/bob":
            return httpx.Response(200, json={"removed": "bob", "detached": []})
        if request.method == "POST" and path == f"/api/training-runs/{RUN_ID}/repos":
            return httpx.Response(200, json={"namespace": "alice", "name": "ckpt"})
        if request.method == "DELETE" and path == f"/api/training-runs/{RUN_ID}/repos/alice/ckpt":
            return httpx.Response(200, json={"detached": "alice/ckpt"})
        if request.method == "POST" and path == "/api/repos/create":
            return httpx.Response(201, json={"id": "alice/ckpt"})
        return httpx.Response(404, json={"detail": f"unhandled {request.method} {path}"})

    api = DualStateApi(
        token="dshub_test",
        transport=httpx.MockTransport(handler),
    )

    created = api.create_training_run(
        title="SmolLM2 FL simulation",
        mode="simulation",
        framework="flower",
        base_model=RepoRef(namespace="dualstate-ai", name="smollm2-135m", revision="main"),
        datasets=[{"namespace": "dualstate-ai", "name": "flower-tune"}],
        metadata={"rounds": 20},
    )
    assert created.id == RUN_ID
    create_body = seen[0][2]
    assert create_body["mode"] == "simulation"
    assert create_body["base_model"]["name"] == "smollm2-135m"
    assert create_body["datasets"] == [{"namespace": "dualstate-ai", "name": "flower-tune"}]

    assert len(api.list_training_runs(scope="joined", status="active")) == 1
    assert [run.id for run in api.iter_training_runs(limit=10)] == [RUN_ID]
    assert api.get_training_run(RUN_ID).baseModel is not None

    with pytest.raises(TrainingRunNotFound):
        api.get_training_run("run_missing")

    updated = api.update_training_run(RUN_ID, title="renamed")
    assert updated.id == RUN_ID
    assert seen[-1][0] == "PATCH"
    assert seen[-1][2] == {"title": "renamed"}
    assert api.archive_training_run(RUN_ID).status == "archived"
    assert seen[-1][2] == {"status": "archived"}
    assert api.delete_training_run(RUN_ID) == {"detached": ["alice/ckpt"]}

    assert api.join_training_run(RUN_ID).id == RUN_ID
    assert api.leave_training_run(RUN_ID) == {"detached": []}
    members = api.training_run_members(RUN_ID)
    assert members[0].username == "bob"
    assert api.remove_training_run_member(RUN_ID, "bob")["removed"] == "bob"
    assert api.attach_checkpoint_repo(RUN_ID, "alice/ckpt") == {
        "namespace": "alice",
        "name": "ckpt",
    }
    assert seen[-1][2] == {"namespace": "alice", "name": "ckpt"}
    assert api.detach_checkpoint_repo(RUN_ID, "alice/ckpt") == {"detached": "alice/ckpt"}

    api.create_checkpoint_repo("alice/ckpt", run_id=RUN_ID, exist_ok=True)
    assert seen[-1][2] == {
        "type": "checkpoint",
        "name": "ckpt",
        "exists_ok": True,
        "organization": "alice",
        "private": True,
        "run_id": RUN_ID,
    }
    with pytest.raises(ValueError):
        api.create_repo("alice/m", repo_type="model", run_id=RUN_ID)


def test_validate_node_id_accepts_safe_ids_and_rejects_paths() -> None:
    assert validate_node_id("client-0") == "client-0"
    assert validate_node_id("Site_1.A") == "Site_1.A"
    assert validate_node_id("a" * 64) == "a" * 64
    for bad in (
        "",
        "..",
        "../client",
        "client/0",
        "client 0",
        "-client",
        ".client",
        "a..b",
        "a..",
        "a...b",
        "a" * 65,
    ):
        with pytest.raises(CheckpointManifestError):
            validate_node_id(bad)


def test_manifest_helpers_and_validation(tmp_path: Path) -> None:
    assert infer_kind("round-0001/adapter.safetensors") == "checkpoint"
    assert infer_kind("round-0001/config.json") == "config"
    assert infer_kind("round-0001/metrics.csv") == "metric"
    assert infer_kind("round-0001/loss.png") == "diagram"
    assert infer_kind("round-0001/notes.bin", "log") == "checkpoint"
    assert infer_kind("round-0001/README.md") == "log"
    assert infer_kind("round-0001/notes.markdown") == "log"
    assert infer_kind("round-0001/NOTES.MD") == "log"
    assert validate_label("round-0003") == "round-0003"
    for bad in ("main", "Round-1", "-bad", "has space", "a" * 65):
        with pytest.raises(CheckpointManifestError):
            validate_label(bad)

    assert next_round_label([]) == "round-0001"
    assert next_round_label(["round-0001", "round-0004", "other"]) == "round-0005"
    for suffix in (".joblib", ".pkl", ".pickle", ".skops", ".npz", ".onnx"):
        assert DEFAULT_KIND_BY_SUFFIX[suffix] == "checkpoint"

    weights = tmp_path / "weights.safetensors"
    weights.write_bytes(b"abc123")
    digest, size = sha256_hex(weights)
    assert digest == hashlib.sha256(b"abc123").hexdigest()
    assert size == 6

    manifest = build_upload_manifest(
        "round-0001",
        [
            CheckpointFile(
                path="round-0001/weights.safetensors", kind="checkpoint", bytes=6, sha256=digest
            )
        ],
        metrics={"loss": 1.2, "skip": True, "name": "run"},
    )
    assert manifest.round == 1
    assert manifest.metrics == {"loss": 1.2, "name": "run"}
    assert manifest.files[0].sha256 == digest
    nested = build_upload_manifest(
        "round-0001",
        [
            CheckpointFile(
                path="round-0001/nodes/client-0/history.csv",
                kind="metric",
                bytes=6,
                sha256=digest,
            ),
            CheckpointFile(
                path="round-0001/nodes/client-0/summary.json",
                kind="metric",
                bytes=6,
                sha256=digest,
            ),
        ],
    )
    assert [entry.path for entry in nested.files] == [
        "round-0001/nodes/client-0/history.csv",
        "round-0001/nodes/client-0/summary.json",
    ]
    serialized_legacy = json.loads(manifest_to_json(manifest))
    assert "primary_metric" not in serialized_legacy
    assert "metric_meta" not in serialized_legacy

    meta = {
        "mean_token_accuracy": {
            "label": "Token accuracy",
            "role": "accuracy",
            "split": "train",
            "direction": "higher",
        },
        "val_log_loss": {"label": "Validation log loss", "role": "loss", "split": "val"},
    }
    contracted = build_upload_manifest(
        "round-0001",
        [
            CheckpointFile(
                path="round-0001/weights.safetensors", kind="checkpoint", bytes=6, sha256=digest
            )
        ],
        metrics={"val_accuracy": 0.97},
        primary_metric="  val_accuracy  ",
        metric_meta=meta,
    )
    assert contracted.primary_metric == "val_accuracy"
    assert contracted.metric_meta == meta
    serialized = json.loads(manifest_to_json(contracted))
    assert serialized["primary_metric"] == "val_accuracy"
    assert serialized["metric_meta"] == meta

    blank = build_upload_manifest("round-0001", [], primary_metric="   ", metric_meta={})
    assert blank.primary_metric is None
    assert blank.metric_meta is None
    blank_json = json.loads(manifest_to_json(blank))
    assert "primary_metric" not in blank_json
    assert "metric_meta" not in blank_json

    for bad_kwargs in (
        {"primary_metric": "x" * 129},
        {"primary_metric": "val\naccuracy"},
        {"metric_meta": {"": {"role": "loss"}}},
        {"metric_meta": {"loss": {"bogus": 1}}},
        {"metric_meta": {"loss": {"role": "metric"}}},
        {"metric_meta": {"loss": {"split": "dev"}}},
        {"metric_meta": {"loss": {"direction": "up"}}},
        {"metric_meta": {"loss": {"label": "x" * 65}}},
        {"metric_meta": {"loss": {"role": []}}},
        {"metric_meta": {"loss": {"split": {}}}},
        {"metric_meta": {"loss": {"direction": []}}},
        {"metric_meta": {"loss": {"label": []}}},
        {"metric_meta": {f"m{i}": {"role": "loss"} for i in range(65)}},
        {"metric_meta": {f"metric_{i}": {"label": "é" * 64} for i in range(64)}},
    ):
        with pytest.raises(CheckpointManifestError):
            build_upload_manifest("round-0001", [], **bad_kwargs)

    redacted_manifest = build_upload_manifest(
        "round-0001",
        [
            CheckpointFile(
                path="round-0001/weights.safetensors", kind="checkpoint", bytes=6, sha256=digest
            )
        ],
        metrics={
            "hub_token": "not-a-real-token",
            "tokens_per_second": 125.0,
            "note": "hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh",
        },
    )
    assert redacted_manifest.metrics == {
        "hub_token": "<REDACTED>",
        "tokens_per_second": 125.0,
        "note": "<REDACTED>",
    }

    bypass_meta = {
        "hub_token": {
            "label": "Token throughput",
            "role": "count",
            "split": "train",
            "direction": "higher",
        }
    }
    bypass_manifest = build_upload_manifest("round-0001", [], metric_meta=bypass_meta)
    assert bypass_manifest.metric_meta == bypass_meta
    assert json.loads(manifest_to_json(bypass_manifest))["metric_meta"] == bypass_meta

    with pytest.raises(CheckpointManifestError):
        build_upload_manifest(
            "round-0001",
            [CheckpointFile(path="round-0001/x.bin", kind="bogus", bytes=1, sha256=digest)],
        )
    with pytest.raises(CheckpointManifestError):
        build_upload_manifest(
            "round-0001",
            [CheckpointFile(path="other/x.bin", kind="checkpoint", bytes=1, sha256=digest)],
        )

    run = TrainingRun.model_validate(_run_payload())
    run_manifest = build_run_manifest(
        run,
        "alice/ckpt",
        tool="dualstate-hub/test",
    )
    assert run_manifest.run_id == RUN_ID
    assert run_manifest.namespace == "alice"
    assert run_manifest.name == "ckpt"
    assert run_manifest.base_model is not None
    assert run_manifest.base_model.revision == "main"
    assert run_manifest.datasets[0].name == "flower-tune"

    local = tmp_path / "local"
    local.mkdir()
    (local / "round-0001").mkdir()
    (local / "round-0001" / "metrics.json").write_text("{}", encoding="utf-8")
    entries = collect_checkpoint_files(local)
    assert entries[0][1] == "round-0001/metrics.json"
    assert entries[0][2] == "config"
    staged = stage_checkpoint_upload(
        run,
        "alice/ckpt",
        "round-0001",
        entries,
        metrics={"loss": 1.0},
        primary_metric="val_accuracy",
        metric_meta={"val_accuracy": {"role": "accuracy", "split": "val", "direction": "higher"}},
        tool="dualstate-hub/test",
    )
    assert (staged.root / "run.json").is_file()
    assert (staged.root / "round-0001" / "manifest.json").is_file()
    assert staged.manifest.files[0].path == "round-0001/round-0001/metrics.json"
    written = json.loads((staged.root / "round-0001" / "manifest.json").read_text("utf-8"))
    assert written["primary_metric"] == "val_accuracy"
    assert written["metric_meta"] == {
        "val_accuracy": {"role": "accuracy", "split": "val", "direction": "higher"}
    }


def _push_handler(
    manifests: dict[str, dict],
    blobs: dict[str, bytes],
    calls: list[tuple[str, str, object]],
    *,
    existing_summary: dict | None = None,
    run_mode: str = "simulation",
) -> httpx.MockTransport:
    uploads: dict[str, bytearray] = {}
    state: dict[str, object] = {"n": 0, "tags": [], "labels": set()}

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        path = request.url.path
        body = (
            json.loads(request.content.decode())
            if request.content and host == "registry.dualstate.eu"
            else None
        )
        calls.append((request.method, path, body))

        if host == "oci.dualstate.eu":
            if path == "/v2/":
                return httpx.Response(
                    401,
                    headers={
                        "WWW-Authenticate": 'Bearer realm="https://oci.dualstate.eu/token",service="dualstate-oci"'
                    },
                )
            if path == "/token":
                return httpx.Response(200, json={"token": "oci_bearer"})
            if request.method == "HEAD" and "/blobs/" in path:
                return httpx.Response(404)
            if request.method == "POST" and path.endswith("/blobs/uploads/"):
                state["n"] = int(state["n"]) + 1
                uid = f"u{state['n']}"
                uploads[uid] = bytearray()
                return httpx.Response(
                    202,
                    headers={"Location": f"/v2/checkpoints/alice/ckpt/blobs/uploads/{uid}"},
                )
            if request.method == "PATCH" and "/blobs/uploads/" in path:
                uid = path.split("/blobs/uploads/")[-1]
                uploads[uid].extend(request.content)
                return httpx.Response(
                    202,
                    headers={"Location": f"/v2/checkpoints/alice/ckpt/blobs/uploads/{uid}"},
                )
            if request.method == "PUT" and "/blobs/uploads/" in path:
                uid = path.split("/blobs/uploads/")[-1]
                digest = request.url.params["digest"]
                blobs[digest] = bytes(uploads.pop(uid))
                return httpx.Response(201)
            if request.method == "PUT" and "/manifests/" in path:
                ref = path.split("/manifests/")[-1]
                manifests[ref] = json.loads(request.content.decode())
                if ref != "main":
                    cast(set[str], state["labels"]).add(ref)
                return httpx.Response(
                    201,
                    headers={
                        "X-DualStateHub-Materialized": "ckptcommit",
                        "Docker-Content-Digest": "sha256:manifest",
                    },
                )
            if request.method == "GET" and "/manifests/" in path:
                ref = path.split("/manifests/")[-1]
                if ref not in manifests:
                    return httpx.Response(404, json={"errors": [{"code": "MANIFEST_UNKNOWN"}]})
                return httpx.Response(200, json=manifests[ref])

        if host == "registry.dualstate.eu":
            if path == "/api/whoami-v2":
                return httpx.Response(200, json={"name": "alice"})
            if path == f"/api/training-runs/{RUN_ID}":
                return httpx.Response(200, json=_run_payload(mode=run_mode))
            if path == "/api/checkpoints/alice/ckpt":
                if existing_summary is None:
                    return httpx.Response(404, json={"detail": "Repository not found"})
                return httpx.Response(
                    200, json={"id": "alice/ckpt", "checkpoint": existing_summary}
                )
            if path == "/api/repos/create":
                return httpx.Response(201, json={"id": "alice/ckpt"})
            if path == f"/api/training-runs/{RUN_ID}/repos":
                return httpx.Response(200, json={"namespace": "alice", "name": "ckpt"})
            if path == "/api/checkpoints/alice/ckpt/refs":
                return httpx.Response(
                    200,
                    json={
                        "branches": [{"name": "main", "targetCommit": "ckptcommit"}],
                        "tags": [{"name": name} for name in state["tags"]],
                    },
                )
            if path == "/api/checkpoints/alice/ckpt/tree/main":
                return httpx.Response(
                    200,
                    json=[
                        {"type": "directory", "path": label}
                        for label in sorted(cast(set[str], state["labels"]))
                    ],
                )
            if request.method == "POST" and path.startswith("/api/checkpoints/alice/ckpt/tag/"):
                cast(list[str], state["tags"]).append(str(body and body.get("tag")))
                return httpx.Response(200, json={"tag": body and body.get("tag")})

        return httpx.Response(404, json={"detail": f"unhandled {request.method} {request.url}"})

    return httpx.MockTransport(handler)


def test_push_checkpoint_builds_manifests_and_uploads(tmp_path: Path) -> None:
    src = tmp_path / "out"
    src.mkdir()
    (src / "adapter.safetensors").write_bytes(b"weights-bytes")
    (src / "metrics.json").write_text('{"loss": 0.5}', encoding="utf-8")
    (src / "train.log").write_text("step 1 loss 0.5\n", encoding="utf-8")

    manifests: dict[str, dict] = {}
    blobs: dict[str, bytes] = {}
    calls: list[tuple[str, str, object]] = []
    api = DualStateApi(
        token="dshub_test",
        transport=_push_handler(manifests, blobs, calls),
    )

    upload = api.push_checkpoint(
        RUN_ID,
        local_dir=tmp_path,
        artifacts={
            "out/adapter.safetensors": "checkpoint",
            "out/metrics.json": "metric",
            "out/train.log": "log",
        },
        repo="alice/ckpt",
        kind="checkpoint",
        metrics={"loss": 0.5},
        primary_metric="val_accuracy",
        metric_meta={"val_accuracy": {"role": "accuracy", "split": "val", "direction": "higher"}},
    )
    assert upload.label == "round-0001"
    assert upload.repo_id == "alice/ckpt"
    assert upload.round == 1
    assert upload.metrics == {"loss": 0.5}
    assert upload.primary_metric == "val_accuracy"
    assert upload.metric_meta == {
        "val_accuracy": {"role": "accuracy", "split": "val", "direction": "higher"}
    }
    assert {entry.path for entry in upload.files} == {
        "round-0001/out/adapter.safetensors",
        "round-0001/out/metrics.json",
        "round-0001/out/train.log",
    }
    assert (
        "POST",
        "/api/repos/create",
        {
            "type": "checkpoint",
            "name": "ckpt",
            "exists_ok": True,
            "organization": "alice",
            "private": True,
            "run_id": RUN_ID,
        },
    ) in calls
    assert (
        "POST",
        f"/api/training-runs/{RUN_ID}/repos",
        {"namespace": "alice", "name": "ckpt"},
    ) in calls

    assert "round-0001" in manifests
    pushed = manifests["round-0001"]
    assert pushed["artifactType"] == "application/vnd.dualstatehub.checkpoint.v1+json"
    titles = {
        layer["annotations"]["org.opencontainers.image.title"]: blobs[layer["digest"]]
        for layer in pushed["layers"]
    }
    assert "run.json" in titles
    assert "round-0001/manifest.json" in titles
    run_manifest = json.loads(titles["run.json"].decode())
    assert run_manifest["run_id"] == RUN_ID
    assert run_manifest["base_model"] == {
        "namespace": "dualstate-ai",
        "name": "smollm2-135m",
        "revision": "main",
    }
    assert run_manifest["datasets"] == [
        {"namespace": "dualstate-ai", "name": "flower-tune", "revision": "main"}
    ]
    upload_manifest = json.loads(titles["round-0001/manifest.json"].decode())
    assert upload_manifest["label"] == "round-0001"
    assert upload_manifest["round"] == 1
    assert upload_manifest["metrics"] == {"loss": 0.5}
    assert upload_manifest["primary_metric"] == "val_accuracy"
    assert upload_manifest["metric_meta"] == {
        "val_accuracy": {"role": "accuracy", "split": "val", "direction": "higher"}
    }
    by_path = {entry["path"]: entry for entry in upload_manifest["files"]}
    assert by_path["round-0001/out/adapter.safetensors"]["kind"] == "checkpoint"
    assert by_path["round-0001/out/adapter.safetensors"]["bytes"] == len(b"weights-bytes")
    assert (
        by_path["round-0001/out/adapter.safetensors"]["sha256"]
        == hashlib.sha256(b"weights-bytes").hexdigest()
    )
    assert any(
        method == "POST" and "/api/checkpoints/alice/ckpt/tag/" in path for method, path, _ in calls
    )


def test_push_checkpoint_accepts_nested_node_metric_paths(tmp_path: Path) -> None:
    src = tmp_path / "out"
    node_dir = src / "nodes" / "client-0"
    node_dir.mkdir(parents=True)
    (src / "history.csv").write_bytes(b"step,epoch,loss\n1,1,0.5\n")
    payload = b"step,epoch,loss\n1,1,0.4\n"
    (node_dir / "history.csv").write_bytes(payload)
    (node_dir / "summary.json").write_bytes(b'{"total_steps": 1}\n')

    manifests: dict[str, dict] = {}
    blobs: dict[str, bytes] = {}
    calls: list[tuple[str, str, object]] = []
    api = DualStateApi(
        token="dshub_test",
        transport=_push_handler(manifests, blobs, calls),
    )
    upload = api.push_checkpoint(
        RUN_ID,
        local_dir=src,
        repo="alice/ckpt",
        metrics={"loss": 0.5},
        artifacts={
            "history.csv": "metric",
            "nodes/client-0/history.csv": "metric",
            "nodes/client-0/summary.json": "metric",
        },
    )
    assert upload.label == "round-0001"
    assert {entry.path for entry in upload.files} == {
        "round-0001/history.csv",
        "round-0001/nodes/client-0/history.csv",
        "round-0001/nodes/client-0/summary.json",
    }
    manifest = _pushed_manifest(manifests, blobs, "round-0001")
    assert manifest["metrics"] == {"loss": 0.5}
    by_path = {entry["path"]: entry for entry in manifest["files"]}
    assert set(by_path) == {
        "round-0001/history.csv",
        "round-0001/nodes/client-0/history.csv",
        "round-0001/nodes/client-0/summary.json",
    }
    assert by_path["round-0001/nodes/client-0/history.csv"] == {
        "path": "round-0001/nodes/client-0/history.csv",
        "kind": "metric",
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    assert all(entry["kind"] == "metric" for entry in by_path.values())


def test_push_checkpoint_uses_next_label_and_rejects_reuse(tmp_path: Path) -> None:
    (tmp_path / "adapter.safetensors").write_bytes(b"weights")
    existing = {
        "valid": True,
        "run_id": RUN_ID,
        "uploads": [{"label": "round-0001", "kind": "checkpoint"}],
        "latest_label": "round-0001",
    }
    manifests: dict[str, dict] = {}
    blobs: dict[str, bytes] = {}
    calls: list[tuple[str, str, object]] = []
    api = DualStateApi(
        token="dshub_test",
        transport=_push_handler(manifests, blobs, calls, existing_summary=existing),
    )

    upload = api.push_checkpoint(
        RUN_ID,
        local_dir=tmp_path,
        artifacts={"adapter.safetensors": "checkpoint"},
        repo="alice/ckpt",
    )
    assert upload.label == "round-0002"
    assert "round-0002" in manifests

    with pytest.raises(CheckpointManifestError):
        api.push_checkpoint(
            RUN_ID,
            local_dir=tmp_path,
            artifacts={"adapter.safetensors": "checkpoint"},
            repo="alice/ckpt",
            label="round-0001",
        )


def _pushed_manifest(manifests: dict[str, dict], blobs: dict[str, bytes], label: str) -> dict:
    titles = {
        layer["annotations"]["org.opencontainers.image.title"]: blobs[layer["digest"]]
        for layer in manifests[label]["layers"]
    }
    return json.loads(titles[f"{label}/manifest.json"].decode())


def test_push_checkpoint_local_mode_defaults_to_upload_labels(tmp_path: Path) -> None:
    (tmp_path / "model.pt").write_bytes(b"weights")
    manifests: dict[str, dict] = {}
    blobs: dict[str, bytes] = {}
    calls: list[tuple[str, str, object]] = []
    api = DualStateApi(
        token="dshub_test",
        transport=_push_handler(manifests, blobs, calls, run_mode="local"),
    )
    upload = api.push_checkpoint(
        RUN_ID,
        local_dir=tmp_path,
        artifacts={"model.pt": "checkpoint"},
        repo="alice/ckpt",
    )
    assert upload.label == "upload-000001"
    assert upload.round is None
    manifest = _pushed_manifest(manifests, blobs, "upload-000001")
    assert manifest["label"] == "upload-000001"
    assert manifest.get("round") is None

    existing = {
        "valid": True,
        "run_id": RUN_ID,
        "uploads": [{"label": "upload-000001", "kind": "checkpoint"}],
        "latest_label": "upload-000001",
    }
    second_manifests: dict[str, dict] = {}
    second_blobs: dict[str, bytes] = {}
    second_api = DualStateApi(
        token="dshub_test",
        transport=_push_handler(
            second_manifests,
            second_blobs,
            [],
            existing_summary=existing,
            run_mode="local",
        ),
    )
    second = second_api.push_checkpoint(
        RUN_ID,
        local_dir=tmp_path,
        artifacts={"model.pt": "checkpoint"},
        repo="alice/ckpt",
    )
    assert second.label == "upload-000002"


def test_push_checkpoint_uses_live_tree_when_summary_is_stale(tmp_path: Path) -> None:
    (tmp_path / "model.pt").write_bytes(b"weights")
    manifests: dict[str, dict] = {}
    blobs: dict[str, bytes] = {}
    calls: list[tuple[str, str, object]] = []
    api = DualStateApi(
        token="dshub_test",
        transport=_push_handler(manifests, blobs, calls, run_mode="local"),
    )
    first = api.push_checkpoint(
        RUN_ID,
        local_dir=tmp_path,
        artifacts={"model.pt": "checkpoint"},
        repo="alice/ckpt",
    )
    assert first.label == "upload-000001"
    second = api.push_checkpoint(
        RUN_ID,
        local_dir=tmp_path,
        artifacts={"model.pt": "checkpoint"},
        repo="alice/ckpt",
    )
    assert second.label == "upload-000002"
    assert "upload-000001" in manifests
    assert "upload-000002" in manifests


def test_push_checkpoint_explicit_round_for_site_suffixed_labels(tmp_path: Path) -> None:
    (tmp_path / "model.pt").write_bytes(b"weights")
    manifests: dict[str, dict] = {}
    blobs: dict[str, bytes] = {}
    calls: list[tuple[str, str, object]] = []
    api = DualStateApi(
        token="dshub_test",
        transport=_push_handler(manifests, blobs, calls, run_mode="simulation"),
    )
    upload = api.push_checkpoint(
        RUN_ID,
        local_dir=tmp_path,
        artifacts={"model.pt": "checkpoint"},
        repo="alice/ckpt",
        label="site1-round-0001",
        round=3,
        step=50,
    )
    assert upload.label == "site1-round-0001"
    assert upload.round == 3
    assert upload.step == 50
    manifest = _pushed_manifest(manifests, blobs, "site1-round-0001")
    assert manifest["round"] == 3
    assert manifest["step"] == 50


def test_list_training_frameworks_reads_catalogue() -> None:
    catalogue = [
        {
            "id": "trl",
            "name": "Hugging Face transformers + TRL",
            "description": "callback",
            "attribution": "DualState Hub",
            "links": [{"label": "TRL", "url": "https://huggingface.co/docs/trl"}],
        },
        {
            "id": "federated",
            "name": "Federated learning",
            "description": "federated",
            "attribution": "DualState Hub",
            "links": [],
            "integrations": [
                {
                    "id": "flower",
                    "name": "Flower",
                    "description": "flower",
                    "attribution": "Flower Labs",
                    "links": [{"label": "Flower", "url": "https://flower.ai/docs/framework/"}],
                }
            ],
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/api/training-runs/frameworks":
            return httpx.Response(200, json={"frameworks": catalogue})
        return httpx.Response(404, json={"detail": "unhandled"})

    api = DualStateApi(token="dshub_test", transport=httpx.MockTransport(handler))
    entries = api.list_training_frameworks()
    assert [entry["id"] for entry in entries] == ["trl", "federated"]
    assert entries[1]["integrations"][0]["id"] == "flower"

    def bare_list_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=catalogue)

    bare_api = DualStateApi(token="dshub_test", transport=httpx.MockTransport(bare_list_handler))
    assert [entry["id"] for entry in bare_api.list_training_frameworks()] == ["trl", "federated"]

    def malformed_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"frameworks": "broken"})

    malformed_api = DualStateApi(
        token="dshub_test", transport=httpx.MockTransport(malformed_handler)
    )
    with pytest.raises(ValidationError):
        malformed_api.list_training_frameworks()


def test_list_checkpoint_uploads_parses_summary() -> None:
    summary = {
        "valid": True,
        "run_id": RUN_ID,
        "uploads": [
            {
                "label": "round-0001",
                "kind": "checkpoint",
                "round": 1,
                "step": 100,
                "created_at": "2026-12-22T10:00:00Z",
                "bytes": 2048,
                "metrics": {"loss": 1.2},
                "primary_metric": "val_accuracy",
                "metric_meta": {
                    "val_accuracy": {"role": "accuracy", "split": "val", "direction": "higher"}
                },
            }
        ],
        "latest_label": "round-0001",
        "next_upload_seq": 1,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/checkpoints/alice/ckpt":
            return httpx.Response(200, json={"id": "alice/ckpt", "checkpoint": summary})
        return httpx.Response(404, json={"detail": "nope"})

    api = DualStateApi(token="dshub_test", transport=httpx.MockTransport(handler))
    uploads = api.list_checkpoint_uploads("alice/ckpt")
    assert len(uploads) == 1
    assert uploads[0].label == "round-0001"
    assert uploads[0].metrics == {"loss": 1.2}
    assert uploads[0].primary_metric == "val_accuracy"
    assert uploads[0].metric_meta == {
        "val_accuracy": {"role": "accuracy", "split": "val", "direction": "higher"}
    }

    with pytest.raises(ValueError):
        api.list_checkpoint_uploads("alice/ckpt", repo_type="model")

    assert _split_repo_id("alice/ckpt") == ("alice", "ckpt")
