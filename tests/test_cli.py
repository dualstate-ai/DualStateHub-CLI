"""Tests for the ds_hub Typer CLI."""

from __future__ import annotations

import json
import re
from pathlib import Path

from typer.testing import CliRunner

from dualstate_hub import __version__
from dualstate_hub.cli import app

runner = CliRunner()

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _plain(text: str) -> str:
    """Return CLI output without ANSI escapes.

    Typer renders usage errors through Rich, which injects colour codes and
    syntax-highlighting spans. Whether colour is emitted depends on the runner
    environment, and those spans can land inside the very phrase an assertion
    is looking for, so colour must be stripped before substring checks.
    """
    return _ANSI_RE.sub("", text)


def test_cli_version_and_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DS_HUB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DS_CACHE_DIR", str(tmp_path / "cache"))

    res_ver = runner.invoke(app, ["version"])
    assert res_ver.exit_code == 0
    assert __version__ in res_ver.stdout

    res_env = runner.invoke(app, ["env", "--json"])
    assert res_env.exit_code == 0
    data = json.loads(res_env.stdout)
    assert data["endpoint"] == "https://registry.dualstate.eu"
    assert data["oci_endpoint"] == "https://oci.dualstate.eu"
    assert data["hub_cache_dir"] == str(tmp_path / "cache" / "hub")
    assert data["frozen"] is False


def test_cli_cache_commands(monkeypatch, tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("DS_CACHE_DIR", str(cache_dir))

    res_dir = runner.invoke(app, ["cache", "dir"])
    assert res_dir.exit_code == 0
    assert res_dir.stdout.strip() == str(cache_dir / "hub")

    res_scan = runner.invoke(app, ["cache", "scan-cache", "--json"])
    assert res_scan.exit_code == 0
    scan_data = json.loads(res_scan.stdout)
    assert scan_data["repos"] == []

    res_del = runner.invoke(app, ["cache", "delete-cache", "--json", "--yes"])
    assert res_del.exit_code == 0
    assert json.loads(res_del.stdout)["freed_bytes"] == 0


class _StubApi:
    """In-memory stub for DualStateApi used to test CLI wiring and output formatting."""

    def __init__(self, *, fail: Exception | None = None) -> None:
        self.fail = fail
        self.calls: list[tuple[str, tuple, dict]] = []
        self.verify_payload: dict | None = None

    def __enter__(self) -> _StubApi:
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def _record(self, _op: str, *args: object, **kwargs: object) -> None:
        self.calls.append((_op, args, kwargs))
        if self.fail is not None:
            raise self.fail

    def whoami(self) -> dict:
        self._record("whoami")
        return {"name": "alice", "auth": {"accessToken": {"role": "write"}}}

    def create_repo(self, repo_id: str, **kwargs: object) -> dict:
        self._record("create_repo", repo_id, **kwargs)
        return {"id": repo_id, "url": f"https://hub.dualstate.eu/{repo_id}"}

    def delete_repo(self, repo_id: str, **kwargs: object) -> dict:
        self._record("delete_repo", repo_id, **kwargs)
        return {"deleted": True, "repo_id": repo_id}

    def repo_info(self, repo_id: str, **kwargs: object):
        from dualstate_hub.models import RepoInfo

        self._record("repo_info", repo_id, **kwargs)
        return RepoInfo(id=repo_id, sha="abc123", private=True, downloads=7, tags=["pytorch"])

    def list_repo_tree(self, repo_id: str, **kwargs: object):
        from dualstate_hub.models import RepoFile

        self._record("list_repo_tree", repo_id, **kwargs)
        return [RepoFile(type="file", path="README.md", size=42)]

    def list_repo_refs(self, repo_id: str, **kwargs: object):
        from dualstate_hub.models import RefItem, RepoRefs

        self._record("list_repo_refs", repo_id, **kwargs)
        return RepoRefs(
            branches=[RefItem(name="main", targetCommit="abc123")],
            tags=[RefItem(name="v1", targetCommit="abc123")],
        )

    def create_tag(self, repo_id: str, tag: str, **kwargs: object) -> dict:
        self._record("create_tag", repo_id, tag, **kwargs)
        return {"tag": tag}

    def create_branch(self, repo_id: str, branch: str, **kwargs: object) -> dict:
        self._record("create_branch", repo_id, branch, **kwargs)
        return {"branch": branch}

    def delete_file(self, path_in_repo: str, repo_id: str, **kwargs: object) -> dict:
        self._record("delete_file", path_in_repo, repo_id, **kwargs)
        return {"sha": "commitdel1"}

    def ds_hub_download(self, repo_id: str, filename: str, **kwargs: object) -> Path:
        self._record("ds_hub_download", repo_id, filename, **kwargs)
        return Path("/tmp/fake-file") / filename

    def snapshot_download(self, repo_id: str, **kwargs: object) -> Path:
        self._record("snapshot_download", repo_id, **kwargs)
        return Path("/tmp/fake-snapshot")

    def upload_file(self, path: Path, path_in_repo: str, repo_id: str, **kwargs: object) -> dict:
        self._record("upload_file", path, path_in_repo, repo_id, **kwargs)
        return {"sha": "commitfile1"}

    def upload_folder(self, folder: Path, repo_id: str, **kwargs: object) -> dict:
        self._record("upload_folder", folder, repo_id, **kwargs)
        return {"sha": "commitdir1"}

    def list_models(self, **kwargs: object):
        from dualstate_hub.models import RepoInfo

        self._record("list_models", **kwargs)
        return [RepoInfo(id="ns/m1", downloads=10, private=False)]

    def list_datasets(self, **kwargs: object):
        from dualstate_hub.models import RepoInfo

        self._record("list_datasets", **kwargs)
        return [RepoInfo(id="ns/d1", downloads=3, private=True)]

    def list_containers(self, **kwargs: object):
        from dualstate_hub.models import RepoInfo

        self._record("list_containers", **kwargs)
        return [RepoInfo(id="ns/c1", downloads=5, private=False)]

    def list_checkpoints(self, **kwargs: object):
        from dualstate_hub.models import RepoInfo

        self._record("list_checkpoints", **kwargs)
        return [RepoInfo(id="ns/ckpt", downloads=1, private=True)]

    def semantic_search(self, query: str, **kwargs: object) -> list[dict]:
        self._record("semantic_search", query, **kwargs)
        return [{"id": "ns/m1", "downloads": 10, "private": False, "score": 0.83}]

    def list_orgs(self) -> list[dict]:
        self._record("list_orgs")
        return [{"slug": "acme", "name": "Acme Labs"}]

    def create_org(self, slug: str, **kwargs: object) -> dict:
        self._record("create_org", slug, **kwargs)
        return {"slug": slug}

    def org_members(self, org: str) -> list[dict]:
        self._record("org_members", org)
        return [{"username": "alice", "role": "admin"}]

    def verify_attestation(self, repo_id: str, **kwargs: object) -> dict:
        self._record("verify_attestation", repo_id, **kwargs)
        if self.verify_payload is not None:
            return self.verify_payload
        return {"repo_id": repo_id, "attested": True}

    def list_training_frameworks(self) -> list[dict]:
        self._record("list_training_frameworks")
        return [
            {
                "id": "trl",
                "name": "Hugging Face transformers + TRL",
                "description": "Callback uploads",
                "attribution": "DualState Hub",
                "links": [{"label": "TRL", "url": "https://huggingface.co/docs/trl"}],
            },
            {
                "id": "federated",
                "name": "Federated learning",
                "description": "Federated runtimes",
                "attribution": "DualState Hub",
                "links": [],
                "integrations": [
                    {
                        "id": "flower",
                        "name": "Flower",
                        "description": "Flower clients",
                        "attribution": "Flower Labs",
                        "links": [{"label": "Flower", "url": "https://flower.ai/docs/framework/"}],
                    },
                    {
                        "id": "nvflare",
                        "name": "NVIDIA FLARE",
                        "description": "FLARE clients",
                        "attribution": "NVIDIA",
                        "links": [
                            {"label": "NVIDIA FLARE", "url": "https://nvflare.readthedocs.io/"}
                        ],
                    },
                ],
            },
        ]

    def create_training_run(self, **kwargs: object):
        from dualstate_hub.models import TrainingRun

        self._record("create_training_run", **kwargs)
        return TrainingRun(id="run_01jf4t9k3m8x2cqa5v7b6n0d2e", namespace="alice", title="FL")

    def list_training_runs(self, **kwargs: object):
        from dualstate_hub.models import TrainingRun

        self._record("list_training_runs", **kwargs)
        return [
            TrainingRun(
                id="run_01jf4t9k3m8x2cqa5v7b6n0d2e",
                namespace="alice",
                title="FL",
                mode="simulation",
                status="active",
            )
        ]

    def get_training_run(self, run_id: str):
        from dualstate_hub.models import TrainingRun, TrainingRunMember, TrainingRunRepo

        self._record("get_training_run", run_id)
        return TrainingRun(
            id=run_id,
            namespace="alice",
            owner="alice",
            title="FL",
            baseModel={"namespace": "dualstate-ai", "name": "smollm2-135m", "revision": "main"},
            members=[TrainingRunMember(username="alice", role="owner")],
            repos=[TrainingRunRepo(namespace="alice", name="ckpt", latestLabel="round-0001")],
        )

    def archive_training_run(self, run_id: str):
        from dualstate_hub.models import TrainingRun

        self._record("archive_training_run", run_id)
        return TrainingRun(id=run_id, namespace="alice", status="archived")

    def delete_training_run(self, run_id: str) -> dict:
        self._record("delete_training_run", run_id)
        return {"detached": ["alice/ckpt"]}

    def join_training_run(self, run_id: str):
        from dualstate_hub.models import TrainingRun

        self._record("join_training_run", run_id)
        return TrainingRun(id=run_id, namespace="alice")

    def leave_training_run(self, run_id: str) -> dict:
        self._record("leave_training_run", run_id)
        return {"detached": ["alice/ckpt"]}

    def training_run_members(self, run_id: str):
        from dualstate_hub.models import TrainingRunMember

        self._record("training_run_members", run_id)
        return [TrainingRunMember(username="bob", role="participant")]

    def remove_training_run_member(self, run_id: str, username: str) -> dict:
        self._record("remove_training_run_member", run_id, username)
        return {"removed": username, "detached": []}

    def attach_checkpoint_repo(self, run_id: str, repo_id: str) -> dict:
        self._record("attach_checkpoint_repo", run_id, repo_id)
        return {"namespace": "alice", "name": "ckpt"}

    def detach_checkpoint_repo(self, run_id: str, repo_id: str) -> dict:
        self._record("detach_checkpoint_repo", run_id, repo_id)
        return {"detached": repo_id}

    def push_checkpoint(self, run_id: str, **kwargs: object):
        from dualstate_hub.models import CheckpointFile, CheckpointUpload

        self._record("push_checkpoint", run_id, **kwargs)
        return CheckpointUpload(
            repo_id=str(kwargs.get("repo") or "alice/ckpt"),
            label=str(kwargs.get("label") or "round-0001"),
            kind=str(kwargs.get("kind") or "checkpoint"),
            round=kwargs.get("round") if isinstance(kwargs.get("round"), int) else None,
            step=kwargs.get("step") if isinstance(kwargs.get("step"), int) else None,
            files=[CheckpointFile(path="round-0001/a.bin", kind="checkpoint")],
        )

    def download_checkpoint(self, repo_id: str, **kwargs: object) -> Path:
        self._record("download_checkpoint", repo_id, **kwargs)
        return Path("/tmp/fake-checkpoint")

    def list_checkpoint_uploads(self, repo_id: str, **kwargs: object):
        from dualstate_hub.models import CheckpointUpload

        self._record("list_checkpoint_uploads", repo_id, **kwargs)
        return [
            CheckpointUpload(
                repo_id=repo_id,
                label="round-0001",
                kind="checkpoint",
                created_at="2026-12-22T10:00:00Z",
                bytes=1024,
            )
        ]


def test_cli_auth_commands(monkeypatch) -> None:
    stub = _StubApi()
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: stub)
    monkeypatch.setattr(
        "dualstate_hub.cli.sdk_login",
        lambda token: {"name": "alice", "auth": {"accessToken": {"role": "write"}}},
    )
    monkeypatch.setattr("dualstate_hub.cli.sdk_logout", lambda: True)

    res_login = runner.invoke(app, ["auth", "login", "--token", "dshub_abc"])
    assert res_login.exit_code == 0
    assert "Logged in as alice (role: write)." in res_login.stdout

    res_whoami = runner.invoke(app, ["auth", "whoami"])
    assert res_whoami.exit_code == 0
    assert "user: alice" in res_whoami.stdout

    res_whoami_json = runner.invoke(app, ["auth", "whoami", "--json"])
    assert res_whoami_json.exit_code == 0
    assert json.loads(res_whoami_json.stdout)["name"] == "alice"

    res_logout = runner.invoke(app, ["auth", "logout"])
    assert res_logout.exit_code == 0
    assert "Logged out" in res_logout.stdout


def test_cli_repo_commands(monkeypatch) -> None:
    stub = _StubApi()
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: stub)

    res_create = runner.invoke(app, ["repo", "create", "demo", "--org", "ns", "--private"])
    assert res_create.exit_code == 0
    assert "ns/demo" in res_create.stdout

    res_info = runner.invoke(app, ["repo", "info", "ns/demo", "--json"])
    assert res_info.exit_code == 0
    assert json.loads(res_info.stdout)["sha"] == "abc123"

    res_files = runner.invoke(app, ["repo", "files", "ns/demo", "--recursive", "--json"])
    assert res_files.exit_code == 0
    assert json.loads(res_files.stdout)[0]["path"] == "README.md"

    res_tags = runner.invoke(app, ["repo", "tags", "ns/demo", "--json"])
    assert res_tags.exit_code == 0
    assert json.loads(res_tags.stdout)["tags"][0]["name"] == "v1"

    res_tag = runner.invoke(app, ["repo", "tag", "ns/demo", "v2"])
    assert res_tag.exit_code == 0

    res_branch = runner.invoke(app, ["repo", "branch", "ns/demo", "dev"])
    assert res_branch.exit_code == 0

    res_del = runner.invoke(app, ["repo", "delete", "ns/demo", "--yes"])
    assert res_del.exit_code == 0

    res_ckpt = runner.invoke(app, ["repo", "create", "ns/ckpt", "--repo-type", "checkpoint"])
    assert res_ckpt.exit_code == 0
    assert stub.calls[-1][0] == "create_repo"
    assert stub.calls[-1][2]["repo_type"] == "checkpoint"

    help_text = _plain(runner.invoke(app, ["repo", "create", "--help"]).stdout)
    assert "checkpoint" in help_text


def test_cli_run_and_checkpoint_commands(monkeypatch, tmp_path: Path) -> None:
    stub = _StubApi()
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: stub)

    res_create = runner.invoke(
        app,
        [
            "run",
            "create",
            "--title",
            "FL",
            "--mode",
            "simulation",
            "--framework",
            "flower",
            "--base-model",
            "dualstate-ai/smollm2-135m@main",
            "--dataset",
            "dualstate-ai/flower-tune",
            "--metadata",
            "rounds=20",
            "--metadata",
            "flower.fraction_fit=0.2",
        ],
    )
    assert res_create.exit_code == 0
    assert "run_01jf4t9k3m8x2cqa5v7b6n0d2e" in res_create.stdout
    call = stub.calls[-1]
    assert call[0] == "create_training_run"
    assert call[2]["base_model"].namespace == "dualstate-ai"
    assert call[2]["base_model"].revision == "main"
    assert call[2]["datasets"][0].name == "flower-tune"
    assert call[2]["metadata"] == {"rounds": 20, "flower": {"fraction_fit": 0.2}}

    res_create_json = runner.invoke(app, ["run", "create", "--json"])
    assert res_create_json.exit_code == 0
    assert json.loads(res_create_json.stdout)["id"] == "run_01jf4t9k3m8x2cqa5v7b6n0d2e"

    res_frameworks = runner.invoke(app, ["run", "frameworks"])
    assert res_frameworks.exit_code == 0
    assert "trl\tHugging Face transformers + TRL" in res_frameworks.stdout
    assert "  flower\tFlower" in res_frameworks.stdout
    assert "  nvflare\tNVIDIA FLARE" in res_frameworks.stdout
    res_frameworks_json = runner.invoke(app, ["run", "frameworks", "--json"])
    assert res_frameworks_json.exit_code == 0
    catalogue = json.loads(res_frameworks_json.stdout)
    assert [entry["id"] for entry in catalogue] == ["trl", "federated"]
    assert catalogue[1]["integrations"][1]["id"] == "nvflare"

    run_create_help = _plain(runner.invoke(app, ["run", "create", "--help"]).stdout)
    for framework_id in ("trl", "pytorch", "sklearn", "custom", "federated", "flower"):
        assert framework_id in run_create_help
    assert "choices" not in run_create_help.lower()

    res_list = runner.invoke(app, ["run", "list", "--scope", "mine", "--json"])
    assert res_list.exit_code == 0
    assert json.loads(res_list.stdout)[0]["status"] == "active"
    assert stub.calls[-1][2]["scope"] == "mine"

    res_show = runner.invoke(app, ["run", "show", "run_x"])
    assert res_show.exit_code == 0
    assert "member: alice\towner" in res_show.stdout
    assert "repo: alice/ckpt" in res_show.stdout

    res_members = runner.invoke(app, ["run", "members", "run_x", "--json"])
    assert res_members.exit_code == 0
    assert json.loads(res_members.stdout)[0]["username"] == "bob"

    for command in (["join", "run_x"], ["leave", "run_x"], ["archive", "run_x"]):
        res = runner.invoke(app, ["run", *command])
        assert res.exit_code == 0
    res_remove = runner.invoke(app, ["run", "remove", "run_x", "bob"])
    assert res_remove.exit_code == 0
    res_attach = runner.invoke(app, ["run", "attach", "run_x", "alice/ckpt"])
    assert res_attach.exit_code == 0
    res_detach = runner.invoke(app, ["run", "detach", "run_x", "alice/ckpt"])
    assert res_detach.exit_code == 0
    res_delete = runner.invoke(app, ["run", "delete", "run_x", "--yes"])
    assert res_delete.exit_code == 0
    assert "Detached: alice/ckpt." in res_delete.stdout

    round_dir = tmp_path / "round"
    round_dir.mkdir()
    (round_dir / "adapter.safetensors").write_bytes(b"weights")
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text('{"loss": 0.5}', encoding="utf-8")
    res_push = runner.invoke(
        app,
        [
            "checkpoint",
            "push",
            str(round_dir),
            "--run",
            "run_x",
            "--repo",
            "alice/ckpt",
            "--label",
            "round-0003",
            "--file",
            "checkpoint=adapter.safetensors",
            "--metrics",
            str(metrics_path),
            "--json",
        ],
    )
    assert res_push.exit_code == 0
    payload = json.loads(res_push.stdout)
    assert payload["label"] == "round-0003"
    push_call = stub.calls[-1]
    assert push_call[0] == "push_checkpoint"
    assert push_call[2]["artifacts"] == {"adapter.safetensors": "checkpoint"}
    assert push_call[2]["metrics"] == {"loss": 0.5}
    assert push_call[2]["round"] is None
    assert push_call[2]["step"] is None

    res_push_round = runner.invoke(
        app,
        [
            "checkpoint",
            "push",
            str(round_dir),
            "--run",
            "run_x",
            "--repo",
            "alice/ckpt",
            "--label",
            "site1-round-0004",
            "--file",
            "checkpoint=adapter.safetensors",
            "--round",
            "4",
            "--step",
            "250",
            "--json",
        ],
    )
    assert res_push_round.exit_code == 0
    round_payload = json.loads(res_push_round.stdout)
    assert round_payload["label"] == "site1-round-0004"
    assert round_payload["round"] == 4
    assert round_payload["step"] == 250
    assert stub.calls[-1][2]["round"] == 4
    assert stub.calls[-1][2]["step"] == 250

    push_help = _plain(runner.invoke(app, ["checkpoint", "push", "--help"]).stdout)
    assert "--round" in push_help
    assert "--step" in push_help
    assert "--primary-metric" in push_help
    assert "--metric-meta" in push_help

    meta_path = tmp_path / "metric_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "mean_token_accuracy": {
                    "label": "Token accuracy",
                    "role": "accuracy",
                    "split": "train",
                    "direction": "higher",
                }
            }
        ),
        encoding="utf-8",
    )
    res_push_metric_meta = runner.invoke(
        app,
        [
            "checkpoint",
            "push",
            str(round_dir),
            "--run",
            "run_x",
            "--repo",
            "alice/ckpt",
            "--label",
            "site1-round-0005",
            "--file",
            "checkpoint=adapter.safetensors",
            "--primary-metric",
            "val_accuracy",
            "--metric-meta",
            str(meta_path),
            "--json",
        ],
    )
    assert res_push_metric_meta.exit_code == 0
    metric_meta_call = stub.calls[-1][2]
    assert metric_meta_call["primary_metric"] == "val_accuracy"
    assert metric_meta_call["metric_meta"] == {
        "mean_token_accuracy": {
            "label": "Token accuracy",
            "role": "accuracy",
            "split": "train",
            "direction": "higher",
        }
    }

    both_stdin = runner.invoke(
        app,
        [
            "checkpoint",
            "push",
            str(round_dir),
            "--run",
            "run_x",
            "--metrics",
            "-",
            "--metric-meta",
            "-",
        ],
    )
    assert both_stdin.exit_code != 0

    res_pull = runner.invoke(app, ["checkpoint", "pull", "alice/ckpt", "--revision", "round-0001"])
    assert res_pull.exit_code == 0
    assert stub.calls[-1][0] == "download_checkpoint"
    assert stub.calls[-1][2]["revision"] == "round-0001"

    res_uploads = runner.invoke(app, ["checkpoint", "uploads", "alice/ckpt"])
    assert res_uploads.exit_code == 0
    assert "round-0001" in res_uploads.stdout

    uploads_json = runner.invoke(app, ["checkpoint", "uploads", "alice/ckpt", "--json"])
    assert uploads_json.exit_code == 0
    assert json.loads(uploads_json.stdout)[0]["label"] == "round-0001"

    help_run = _plain(runner.invoke(app, ["run", "--help"]).stdout)
    help_ckpt = _plain(runner.invoke(app, ["checkpoint", "--help"]).stdout)
    assert "attach" in help_run
    assert "push" in help_ckpt


def test_cli_download_and_upload_commands(monkeypatch, tmp_path: Path) -> None:
    stub = _StubApi()
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: stub)

    res_dl = runner.invoke(
        app,
        [
            "download",
            "ns/m",
            "--include",
            "*.json",
            "--exclude",
            "*.tmp",
            "--force-download",
            "--max-workers",
            "2",
        ],
    )
    assert res_dl.exit_code == 0
    assert stub.calls[-1][0] == "snapshot_download"
    assert stub.calls[-1][2]["force_download"] is True
    assert stub.calls[-1][2]["max_workers"] == 2

    single = tmp_path / "weights.bin"
    single.write_bytes(b"123")
    res_up_file = runner.invoke(app, ["upload", str(single), "ns/m"])
    assert res_up_file.exit_code == 0
    assert stub.calls[-1][0] == "upload_file"

    folder = tmp_path / "pkg"
    folder.mkdir()
    res_up_dir = runner.invoke(
        app,
        [
            "upload",
            str(folder),
            "ns/m",
            "--include",
            "*.bin",
            "--delete-patterns",
            "*",
            "--max-workers",
            "2",
        ],
    )
    assert res_up_dir.exit_code == 0
    assert stub.calls[-1][0] == "upload_folder"
    assert stub.calls[-1][2]["delete_patterns"] == ["*"]
    assert stub.calls[-1][2]["allow_patterns"] == ["*.bin"]
    assert stub.calls[-1][2]["max_workers"] == 2


def test_cli_search_orgs_verify_and_error_exit_code(monkeypatch) -> None:
    stub = _StubApi()
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: stub)

    res_sm = runner.invoke(app, ["search", "models", "bert", "--json"])
    assert res_sm.exit_code == 0
    assert json.loads(res_sm.stdout)[0]["id"] == "ns/m1"

    res_sd = runner.invoke(app, ["search", "datasets", "wiki", "--json"])
    assert res_sd.exit_code == 0
    assert json.loads(res_sd.stdout)[0]["id"] == "ns/d1"

    res_orgs = runner.invoke(app, ["orgs", "list", "--json"])
    assert res_orgs.exit_code == 0
    assert json.loads(res_orgs.stdout)[0]["slug"] == "acme"

    res_org_create = runner.invoke(app, ["orgs", "create", "acme", "--name", "Acme"])
    assert res_org_create.exit_code == 0
    assert "acme" in res_org_create.stdout

    res_members = runner.invoke(app, ["orgs", "members", "acme", "--json"])
    assert res_members.exit_code == 0
    assert json.loads(res_members.stdout)[0]["username"] == "alice"

    res_verify = runner.invoke(app, ["verify", "ns/m", "--json"])
    assert res_verify.exit_code == 0
    assert json.loads(res_verify.stdout)["attested"] is True

    # Error exit code handling
    from dualstate_hub.errors import AuthError, OfflineError, QuotaExceededError

    failing_stub = _StubApi(fail=AuthError("bad token", status_code=401))
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: failing_stub)
    res_err = runner.invoke(app, ["auth", "whoami"])
    assert res_err.exit_code == 1
    assert "Error: bad token" in _plain(res_err.output)
    assert "ds_hub auth login" in _plain(res_err.output)

    quota_stub = _StubApi(
        fail=QuotaExceededError(
            "monthly limit reached",
            resource="bandwidth",
            period="monthly",
            reset_at="2027-01-01T00:00:00Z",
            status_code=403,
        )
    )
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: quota_stub)
    res_quota = runner.invoke(app, ["repo", "info", "ns/m"])
    assert res_quota.exit_code == 1
    assert "resource=bandwidth" in _plain(res_quota.output)
    assert "period=monthly" in _plain(res_quota.output)
    assert "reset_at=2027-01-01T00:00:00Z" in _plain(res_quota.output)

    offline_stub = _StubApi(fail=OfflineError("offline mode"))
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: offline_stub)
    res_off = runner.invoke(app, ["download", "ns/m", "--local-files-only"])
    assert res_off.exit_code == 1
    assert "DS_HUB_OFFLINE" in _plain(res_off.output)


def test_cli_single_file_download_delete_file_and_path_in_repo(monkeypatch, tmp_path: Path) -> None:
    stub = _StubApi()
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: stub)

    res_single = runner.invoke(
        app,
        ["download", "ns/m", "config.json", "--revision", "v1", "--local-files-only"],
    )
    assert res_single.exit_code == 0
    assert stub.calls[-1][0] == "ds_hub_download"
    assert stub.calls[-1][1] == ("ns/m", "config.json")
    assert stub.calls[-1][2]["revision"] == "v1"
    assert stub.calls[-1][2]["local_files_only"] is True

    res_bad = runner.invoke(
        app,
        ["download", "ns/m", "config.json", "--include", "*.json"],
    )
    assert res_bad.exit_code != 0
    assert "--include and --exclude" in _plain(res_bad.output)

    res_del_no_yes = runner.invoke(app, ["repo", "delete-file", "ns/m", "weights/old.bin"])
    assert res_del_no_yes.exit_code != 0

    res_del_file = runner.invoke(
        app,
        [
            "repo",
            "delete-file",
            "ns/m",
            "weights/old.bin",
            "--revision",
            "dev",
            "--commit-message",
            "prune old",
            "--yes",
            "--json",
        ],
    )
    assert res_del_file.exit_code == 0
    assert json.loads(res_del_file.stdout)["sha"] == "commitdel1"
    assert stub.calls[-1][0] == "delete_file"
    assert stub.calls[-1][1] == ("weights/old.bin", "ns/m")
    assert stub.calls[-1][2]["revision"] == "dev"
    assert stub.calls[-1][2]["commit_message"] == "prune old"

    single = tmp_path / "local.bin"
    single.write_bytes(b"abc")
    res_up_file = runner.invoke(
        app, ["upload", str(single), "ns/m", "--path-in-repo", "nested/remote.bin"]
    )
    assert res_up_file.exit_code == 0
    assert stub.calls[-1][0] == "upload_file"
    assert stub.calls[-1][1][1] == "nested/remote.bin"

    folder = tmp_path / "dir_up"
    folder.mkdir()
    res_up_dir = runner.invoke(app, ["upload", str(folder), "ns/m", "--path-in-repo", "weights/v2"])
    assert res_up_dir.exit_code == 0
    assert stub.calls[-1][0] == "upload_folder"
    assert stub.calls[-1][2]["path_in_repo"] == "weights/v2"


def test_cli_main_keyboard_interrupt_exits_130(monkeypatch) -> None:
    import pytest

    from dualstate_hub.cli import main

    def _raise_kb() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("dualstate_hub.cli.app", _raise_kb)
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 130


def test_cli_root_version_flag(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DS_HUB_HOME", str(tmp_path / "home"))
    for flag in ("--version", "-V"):
        res = runner.invoke(app, [flag])
        assert res.exit_code == 0
        assert _plain(res.stdout).strip() == f"dualstate-hub {__version__}"


def test_cli_verify_summary_and_json(monkeypatch) -> None:
    digest = "sha256:" + "a" * 64
    stub = _StubApi()
    stub.verify_payload = {
        "digest": digest,
        "status": "scanned",
        "certificate": {
            "repo": "ns/m",
            "repoType": "model",
            "revision": "abc123def456",
            "status": "scanned",
            "subjectDigest": digest,
        },
        "evidence": {"filesScanned": 3},
        "attestation": {"signed": True, "keyid": "key-1"},
        "disclaimer": "Evidence only; no certificate is held.",
    }
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: stub)

    res = runner.invoke(app, ["verify", "ns/m"])
    assert res.exit_code == 0
    out = res.stdout
    assert "repository: ns/m" in out
    assert "revision: abc123def456" in out
    assert f"digest: {digest}" in out
    assert "status: scanned" in out
    assert "attestation: signed" in out
    assert "no certificate is held" in out

    res_json = runner.invoke(app, ["verify", "ns/m", "--json"])
    assert res_json.exit_code == 0
    assert json.loads(res_json.stdout)["digest"] == digest


def test_cli_repo_create_exist_ok_alias(monkeypatch) -> None:
    stub = _StubApi()
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: stub)
    for flag in ("--exist-ok", "--exists-ok"):
        res = runner.invoke(app, ["repo", "create", "ns/demo", flag])
        assert res.exit_code == 0
        assert stub.calls[-1][2]["exist_ok"] is True


def test_format_bytes_units() -> None:
    from dualstate_hub.cli import _format_bytes

    assert _format_bytes(0) == "0 B"
    assert _format_bytes(42) == "42 B"
    assert _format_bytes(1023) == "1023 B"
    assert _format_bytes(1024) == "1.0 KiB"
    assert _format_bytes(1536) == "1.5 KiB"
    assert _format_bytes(1024**2) == "1.0 MiB"
    assert _format_bytes(int(18.4 * 1024**2)) == "18.4 MiB"
    assert _format_bytes(1024**3) == "1.0 GiB"
    assert _format_bytes(1024**5) == "1.0 PiB"


def _make_cache_repo(cache_dir: Path) -> None:
    """Create a one-revision cache entry holding a single 2 KiB file."""
    repo_dir = cache_dir / "hub" / "models--ns--m"
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text("abc123", encoding="utf-8")
    snap = repo_dir / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "weights.bin").write_bytes(b"x" * 2048)


def test_cli_repo_files_human_sizes(monkeypatch) -> None:
    stub = _StubApi()
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: stub)

    res = runner.invoke(app, ["repo", "files", "ns/demo"])
    assert res.exit_code == 0
    assert "file\t42 B\tREADME.md" in res.stdout

    res_json = runner.invoke(app, ["repo", "files", "ns/demo", "--json"])
    assert res_json.exit_code == 0
    # --json keeps the exact integer byte count.
    assert json.loads(res_json.stdout)[0]["size"] == 42


def test_cli_scan_cache_human_sizes(monkeypatch, tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("DS_CACHE_DIR", str(cache_dir))
    _make_cache_repo(cache_dir)

    res = runner.invoke(app, ["cache", "scan-cache"])
    assert res.exit_code == 0
    assert "size_on_disk: 2.0 KiB" in res.stdout
    assert "model\tns/m\tsize=2.0 KiB\trevisions=1\tdangling=0" in res.stdout


def test_cli_delete_cache_dry_run_human_sizes(monkeypatch, tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("DS_CACHE_DIR", str(cache_dir))
    _make_cache_repo(cache_dir)

    res_dry = runner.invoke(app, ["cache", "delete-cache", "--dry-run", "--pattern", "ns/*"])
    assert res_dry.exit_code == 0
    assert "reclaimable_size: 2.0 KiB" in res_dry.stdout
    assert "size=2.0 KiB" in res_dry.stdout

    res_del = runner.invoke(app, ["cache", "delete-cache", "--pattern", "ns/*", "--yes"])
    assert res_del.exit_code == 0
    assert "freed 2.0 KiB" in res_del.stdout


def test_cli_search_containers_and_semantic(monkeypatch) -> None:
    stub = _StubApi()
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: stub)

    res = runner.invoke(app, ["search", "containers", "--json"])
    assert res.exit_code == 0
    assert json.loads(res.stdout)[0]["id"] == "ns/c1"
    assert stub.calls[-1][0] == "list_containers"

    res_human = runner.invoke(app, ["search", "models", "bert"])
    assert res_human.exit_code == 0
    assert "ns/m1\tdownloads=10\tprivate=False" in res_human.stdout

    res_sem = runner.invoke(app, ["search", "models", "bert", "--semantic", "--json"])
    assert res_sem.exit_code == 0
    assert json.loads(res_sem.stdout)[0]["score"] == 0.83
    assert stub.calls[-1][0] == "semantic_search"
    assert stub.calls[-1][1] == ("bert",)
    assert stub.calls[-1][2]["repo_type"] == "model"

    res_sem_human = runner.invoke(app, ["search", "datasets", "text", "--semantic"])
    assert res_sem_human.exit_code == 0
    assert "score=0.83" in res_sem_human.stdout

    res_no_query = runner.invoke(app, ["search", "models", "--semantic"])
    assert res_no_query.exit_code != 0
    assert "--semantic needs a search query" in _plain(res_no_query.output)

    res_conflict = runner.invoke(
        app, ["search", "models", "bert", "--semantic", "--filter", "license:mit"]
    )
    assert res_conflict.exit_code != 0
    assert "--filter cannot be combined" in _plain(res_conflict.output)


def test_cli_actionable_error_hints(monkeypatch) -> None:
    from dualstate_hub.errors import (
        AnonymousDownloadError,
        GatedRepoError,
        RateLimitError,
        RepositoryNotFoundError,
    )

    cases = [
        (
            AnonymousDownloadError("anonymous download not allowed", status_code=403),
            "ds_hub auth login",
        ),
        (RepositoryNotFoundError("repository not found", status_code=404), "namespace/name"),
        (RepositoryNotFoundError("repository not found", status_code=404), "--repo-type"),
        (GatedRepoError("gated repository", status_code=403), "gated"),
        (RateLimitError("too many requests", retry_after=30.0), "retry after 30 seconds"),
    ]
    for exc, needle in cases:
        stub = _StubApi(fail=exc)

        def _failing_api(_stub: _StubApi = stub, **kw: object) -> _StubApi:
            return _stub

        monkeypatch.setattr("dualstate_hub.cli._api", _failing_api)
        res = runner.invoke(app, ["download", "ns/m"])
        assert res.exit_code == 1
        assert needle in _plain(res.output)
