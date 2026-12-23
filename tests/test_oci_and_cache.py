"""Tests for OCI upload/download, resolve download, and cache management."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx

from dualstate_hub.api import DualStateApi
from dualstate_hub.cache import delete_cache, scan_cache


def test_upload_folder_and_snapshot_download_oci(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_model"
    src_dir.mkdir()
    weights_file = src_dir / "weights.bin"
    config_file = src_dir / "config.json"
    weights_file.write_bytes(b"weights-payload-1234")
    config_file.write_text('{"hidden_size": 128}', encoding="utf-8")

    blobs: dict[str, bytes] = {}
    uploads: dict[str, bytearray] = {}
    manifests: dict[str, dict] = {}
    upload_seq = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        path = request.url.path

        if host == "oci.dualstate.eu":
            if path == "/v2/":
                return httpx.Response(
                    401,
                    headers={
                        "WWW-Authenticate": 'Bearer realm="https://oci.dualstate.eu/token",service="dualstate-oci"'
                    },
                )
            if path == "/token":
                return httpx.Response(200, json={"token": "oci_bearer_tok"})

            # Blob HEAD
            if request.method == "HEAD" and "/blobs/" in path:
                digest = path.split("/blobs/")[-1]
                if digest in blobs:
                    return httpx.Response(200, headers={"Content-Length": str(len(blobs[digest]))})
                return httpx.Response(404)

            # Blob POST initiate
            if request.method == "POST" and path.endswith("/blobs/uploads/"):
                upload_seq["n"] += 1
                uid = f"u{upload_seq['n']}"
                uploads[uid] = bytearray()
                return httpx.Response(
                    202,
                    headers={
                        "Location": f"/v2/ns/mymodel/blobs/uploads/{uid}",
                        "OCI-Chunk-Min-Length": "5242880",
                    },
                )

            # Blob PATCH chunk
            if request.method == "PATCH" and "/blobs/uploads/" in path:
                uid = path.split("/blobs/uploads/")[-1]
                uploads[uid].extend(request.content)
                return httpx.Response(
                    202,
                    headers={"Location": f"/v2/ns/mymodel/blobs/uploads/{uid}"},
                )

            # Blob PUT finalize
            if request.method == "PUT" and "/blobs/uploads/" in path:
                uid = path.split("/blobs/uploads/")[-1]
                digest = request.url.params["digest"]
                data = bytes(uploads.pop(uid))
                assert f"sha256:{hashlib.sha256(data).hexdigest()}" == digest
                blobs[digest] = data
                return httpx.Response(201)

            # Manifest PUT
            if request.method == "PUT" and "/manifests/" in path:
                ref = path.split("/manifests/")[-1]
                manifests[ref] = json.loads(request.content.decode("utf-8"))
                return httpx.Response(
                    201,
                    headers={
                        "X-DualStateHub-Materialized": "abc123commit",
                        "Docker-Content-Digest": "sha256:manifestdigest",
                    },
                )

            # Manifest GET
            if request.method == "GET" and "/manifests/" in path:
                ref = path.split("/manifests/")[-1]
                if ref not in manifests:
                    return httpx.Response(
                        404,
                        json={
                            "errors": [{"code": "MANIFEST_UNKNOWN", "message": "manifest unknown"}]
                        },
                    )
                return httpx.Response(200, json=manifests[ref])

            # Blob GET -> 307 to presigned URL
            if request.method == "GET" and "/blobs/" in path:
                digest = path.split("/blobs/")[-1]
                return httpx.Response(
                    307,
                    headers={"Location": f"https://cdn.dualstate.eu/presigned/{digest}"},
                )

        if host == "cdn.dualstate.eu" and path.startswith("/presigned/"):
            digest = path.split("/presigned/")[-1]
            assert "Authorization" not in request.headers
            return httpx.Response(200, content=blobs[digest])

        if host == "registry.dualstate.eu" and path == "/api/models/ns/mymodel/revision/main":
            return httpx.Response(200, json={"id": "ns/mymodel", "sha": "abc123commit"})

        return httpx.Response(404, json={"error": f"Unhandled {request.method} {request.url}"})

    cache_dir = tmp_path / "cache"
    api = DualStateApi(
        token="dshub_test",
        cache_dir=cache_dir,
        transport=httpx.MockTransport(handler),
    )

    push_res = api.upload_folder(src_dir, "ns/mymodel", commit_message="Initial commit")
    assert push_res["sha"] == "abc123commit"
    assert "main" in manifests
    assert manifests["main"]["artifactType"] == "application/vnd.dualstatehub.model.v1+json"

    # Pull into HF-compatible cache
    snap_path = api.snapshot_download("ns/mymodel", revision="main")
    assert snap_path == cache_dir / "hub" / "models--ns--mymodel" / "snapshots" / "abc123commit"
    assert (snap_path / "weights.bin").read_bytes() == b"weights-payload-1234"
    assert (snap_path / "config.json").read_text(encoding="utf-8") == '{"hidden_size": 128}'

    # Verify cache scan and delete
    scan = scan_cache(cache_dir)
    assert len(scan.repos) == 1
    assert scan.repos[0].repo_id == "ns/mymodel"
    assert scan.repos[0].revisions[0].refs == ["main"]

    # Delete a file via OCI manifest update
    api.delete_file("config.json", "ns/mymodel")
    titles = [
        layer["annotations"]["org.opencontainers.image.title"]
        for layer in manifests["main"]["layers"]
    ]
    assert titles == ["weights.bin"]

    # Clean cache by pattern
    del_res = delete_cache(cache_dir, pattern="ns/*")
    assert del_res["deleted_count"] == 1
    assert scan_cache(cache_dir).repos == []


def test_checkpoint_oci_upload_and_snapshot_download(tmp_path: Path) -> None:
    src_dir = tmp_path / "round-0001"
    src_dir.mkdir()
    (src_dir / "adapter_model.safetensors").write_bytes(b"adapter-payload")
    (src_dir / "metrics.json").write_text('{"loss": 1.25}', encoding="utf-8")

    blobs: dict[str, bytes] = {}
    uploads: dict[str, bytearray] = {}
    manifests: dict[str, dict] = {}
    upload_seq = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        path = request.url.path

        if host == "oci.dualstate.eu":
            if path == "/v2/":
                return httpx.Response(
                    401,
                    headers={
                        "WWW-Authenticate": 'Bearer realm="https://oci.dualstate.eu/token",service="dualstate-oci"'
                    },
                )
            if path == "/token":
                return httpx.Response(200, json={"token": "oci_bearer_tok"})
            if request.method == "HEAD" and "/blobs/" in path:
                digest = path.split("/blobs/")[-1]
                if digest in blobs:
                    return httpx.Response(200, headers={"Content-Length": str(len(blobs[digest]))})
                return httpx.Response(404)
            if request.method == "POST" and path.endswith("/blobs/uploads/"):
                upload_seq["n"] += 1
                uid = f"u{upload_seq['n']}"
                uploads[uid] = bytearray()
                return httpx.Response(
                    202,
                    headers={
                        "Location": f"/v2/checkpoints/ns/ckpt/blobs/uploads/{uid}",
                        "OCI-Chunk-Min-Length": "5242880",
                    },
                )
            if request.method == "PATCH" and "/blobs/uploads/" in path:
                uid = path.split("/blobs/uploads/")[-1]
                uploads[uid].extend(request.content)
                return httpx.Response(
                    202,
                    headers={"Location": f"/v2/checkpoints/ns/ckpt/blobs/uploads/{uid}"},
                )
            if request.method == "PUT" and "/blobs/uploads/" in path:
                uid = path.split("/blobs/uploads/")[-1]
                digest = request.url.params["digest"]
                data = bytes(uploads.pop(uid))
                blobs[digest] = data
                return httpx.Response(201)
            if request.method == "PUT" and "/manifests/" in path:
                ref = path.split("/manifests/")[-1]
                manifests[ref] = json.loads(request.content.decode("utf-8"))
                return httpx.Response(
                    201,
                    headers={
                        "X-DualStateHub-Materialized": "ckptcommit1",
                        "Docker-Content-Digest": "sha256:ckptmanifest",
                    },
                )
            if request.method == "GET" and "/manifests/" in path:
                ref = path.split("/manifests/")[-1]
                if ref not in manifests:
                    return httpx.Response(404, json={"errors": [{"code": "MANIFEST_UNKNOWN"}]})
                return httpx.Response(200, json=manifests[ref])
            if request.method == "GET" and "/blobs/" in path:
                digest = path.split("/blobs/")[-1]
                return httpx.Response(
                    307,
                    headers={"Location": f"https://cdn.dualstate.eu/presigned/{digest}"},
                )

        if host == "cdn.dualstate.eu" and path.startswith("/presigned/"):
            digest = path.split("/presigned/")[-1]
            return httpx.Response(200, content=blobs[digest])

        if (
            host == "registry.dualstate.eu"
            and path == "/api/checkpoints/ns/ckpt/revision/round-0001"
        ):
            return httpx.Response(200, json={"id": "ns/ckpt", "sha": "ckptcommit1"})

        return httpx.Response(404, json={"error": f"Unhandled {request.method} {request.url}"})

    cache_dir = tmp_path / "cache"
    api = DualStateApi(
        token="dshub_test",
        cache_dir=cache_dir,
        transport=httpx.MockTransport(handler),
    )

    push_res = api.upload_folder(src_dir, "ns/ckpt", repo_type="checkpoint", revision="round-0001")
    assert push_res["sha"] == "ckptcommit1"
    assert "round-0001" in manifests
    assert manifests["round-0001"]["artifactType"] == (
        "application/vnd.dualstatehub.checkpoint.v1+json"
    )

    snap_path = api.snapshot_download("ns/ckpt", repo_type="checkpoint", revision="round-0001")
    assert snap_path == (cache_dir / "hub" / "checkpoints--ns--ckpt" / "snapshots" / "ckptcommit1")
    assert (snap_path / "metrics.json").read_text(encoding="utf-8") == '{"loss": 1.25}'


def test_basic_only_oci_challenge_uses_hub_token() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/v2/":
            return httpx.Response(401, headers={"WWW-Authenticate": 'Basic realm="registry"'})
        return httpx.Response(404)

    api = DualStateApi(token="dshub_test", transport=httpx.MockTransport(handler))
    bearer = api.oci.get_bearer_token("checkpoints/ns/ckpt", actions="pull,push")
    assert bearer == "dshub_test"
    assert seen == ["/v2/"]


def test_ds_hub_download_resolve_redirect(tmp_path: Path) -> None:
    content = b"single-file-lfs-content"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "registry.dualstate.eu":
            if request.url.path == "/ns/repo/resolve/main/model.bin":
                if request.method == "HEAD":
                    return httpx.Response(
                        200,
                        headers={
                            "X-Repo-Commit": "deadbeef1234",
                            "X-Linked-Etag": '"oid9999"',
                            "X-Linked-Size": str(len(content)),
                        },
                    )
                if request.method == "GET":
                    return httpx.Response(
                        302,
                        headers={"Location": "https://cdn.dualstate.eu/blob/oid9999"},
                    )
        if request.url.host == "cdn.dualstate.eu":
            assert "Authorization" not in request.headers
            return httpx.Response(200, content=content)
        return httpx.Response(404)

    cache_dir = tmp_path / "cache"
    api = DualStateApi(
        token="dshub_test",
        cache_dir=cache_dir,
        transport=httpx.MockTransport(handler),
    )
    out = api.ds_hub_download("ns/repo", "model.bin")
    assert out.read_bytes() == content
    assert "snapshots/deadbeef1234/model.bin" in out.as_posix()
