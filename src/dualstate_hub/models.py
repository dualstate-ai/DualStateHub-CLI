"""Pydantic schemas for DualState Hub registry and cache objects."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class LfsInfo(BaseModel):
    """LFS metadata attached to a repository file entry."""

    model_config = ConfigDict(extra="allow")

    size: int
    oid: str
    pointerSize: int | None = None


class RepoFile(BaseModel):
    """Repository tree or paths-info entry."""

    model_config = ConfigDict(extra="allow")

    type: str
    path: str
    oid: str | None = None
    size: int = 0
    lfs: LfsInfo | None = None


class SiblingFile(BaseModel):
    """Sibling file reference inside a RepoInfo payload."""

    model_config = ConfigDict(extra="allow")

    rfilename: str
    size: int | None = None
    blobId: str | None = None


class RepoInfo(BaseModel):
    """Repository metadata returned by the registry control plane."""

    model_config = ConfigDict(extra="allow")

    id: str
    author: str | None = None
    sha: str | None = None
    private: bool = False
    allowAnonymousDownload: bool | None = None
    gated: bool | str = False
    gatedConfig: dict[str, Any] | None = None
    accessRequests: dict[str, int] | None = None
    accessRequestCount: int = 0
    gatedAccess: dict[str, Any] | None = None
    namespaceClaimed: bool | None = None
    disabled: bool = False
    sourceHandle: str | None = None
    contentMode: str | None = None
    importState: str | None = None
    downloads: int = 0
    likes: int = 0
    tags: list[str] = Field(default_factory=list)
    pipeline_tag: str | None = None
    library_name: str | None = None
    cardData: dict[str, Any] | None = None
    createdAt: str | None = None
    lastModified: str | None = None
    siblings: list[SiblingFile] = Field(default_factory=list)
    checkpoint: dict[str, Any] | None = None


class AccessRequestUser(BaseModel):
    """Requester identity embedded in a gated access request record."""

    model_config = ConfigDict(extra="allow")

    user: str
    fullname: str | None = None
    email: str | None = None


class AccessRequest(BaseModel):
    """Gated repository access request returned by governance endpoints."""

    model_config = ConfigDict(extra="allow")

    user: AccessRequestUser
    status: str
    timestamp: str | None = None
    fields: dict[str, Any] | None = None
    decidedBy: str | None = None
    decidedAt: str | None = None
    decisionSource: str | None = None
    rejectionReason: str | None = None


class RefItem(BaseModel):
    """Git branch or tag reference."""

    model_config = ConfigDict(extra="allow")

    name: str
    ref: str | None = None
    targetCommit: str | None = None


class RepoRefs(BaseModel):
    """Repository branches, tags, converts, and pull requests."""

    model_config = ConfigDict(extra="allow")

    branches: list[RefItem] = Field(default_factory=list)
    converts: list[RefItem] = Field(default_factory=list)
    tags: list[RefItem] = Field(default_factory=list)
    pullRequests: list[dict[str, Any]] = Field(default_factory=list)


class CachedRevisionInfo(BaseModel):
    """Summary of a single cached snapshot revision."""

    commit_hash: str
    snapshot_path: str
    size_on_disk: int
    nb_files: int
    refs: list[str] = Field(default_factory=list)
    last_modified: float


class CachedRepoInfo(BaseModel):
    """Summary of a cached repository."""

    repo_id: str
    repo_type: str
    repo_path: str
    size_on_disk: int
    nb_files: int
    revisions: list[CachedRevisionInfo] = Field(default_factory=list)
    dangling_blobs: int = 0
    dangling_size: int = 0


class CacheScanResult(BaseModel):
    """Result of scanning the local HF-compatible cache."""

    cache_dir: str
    size_on_disk: int
    repos: list[CachedRepoInfo] = Field(default_factory=list)
    reclaimable_size: int = 0


class RepoRef(BaseModel):
    """A namespace/name reference to a hub repository."""

    model_config = ConfigDict(extra="allow")

    namespace: str
    name: str
    revision: str | None = None


class TrainingRunMember(BaseModel):
    """A member of a training run."""

    model_config = ConfigDict(extra="allow")

    username: str | None = None
    role: str = "participant"
    joinedAt: str | None = None


class TrainingRunRepo(BaseModel):
    """Compact checkpoint-repo summary attached to a training run."""

    model_config = ConfigDict(extra="allow")

    namespace: str
    name: str
    latestLabel: str | None = None
    uploadCount: int = 0
    totalBytes: int = 0
    securityState: str | None = None


class TrainingRun(BaseModel):
    """A training run record with its members and attached checkpoint repos."""

    model_config = ConfigDict(extra="allow")

    id: str
    namespace: str
    owner: str | None = None
    title: str | None = None
    status: str = "active"
    mode: str = "local"
    framework: str | None = None
    baseModel: RepoRef | None = None
    baseModelRef: str | None = None
    datasets: list[RepoRef] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    members: list[TrainingRunMember] = Field(default_factory=list)
    repos: list[TrainingRunRepo] = Field(default_factory=list)
    createdAt: str | None = None
    updatedAt: str | None = None


class TrainingRunCreate(BaseModel):
    """Request payload for creating a training run."""

    model_config = ConfigDict(extra="allow")

    title: str | None = None
    namespace: str | None = None
    organization: str | None = None
    mode: str = "local"
    framework: str | None = None
    base_model: RepoRef | None = None
    base_model_ref: str | None = None
    datasets: list[RepoRef] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TrainingRunUpdate(BaseModel):
    """Request payload for editing title, metadata or status of a run."""

    model_config = ConfigDict(extra="allow")

    title: str | None = None
    metadata: dict[str, Any] | None = None
    status: str | None = None


class CheckpointFile(BaseModel):
    """One file entry in a checkpoint upload manifest."""

    model_config = ConfigDict(extra="allow")

    path: str
    kind: str = "checkpoint"
    bytes: int = 0
    sha256: str = ""


class RunManifest(BaseModel):
    """The root ``run.json`` written into every checkpoint repository."""

    model_config = ConfigDict(extra="allow")

    schema_version: int = 1
    run_id: str
    namespace: str
    name: str
    base_model: RepoRef | None = None
    datasets: list[RepoRef] = Field(default_factory=list)
    created_at: str
    updated_at: str
    tool: str | None = None


class UploadManifest(BaseModel):
    """The per-upload ``<label>/manifest.json``."""

    model_config = ConfigDict(extra="allow")

    schema_version: int = 1
    label: str
    round: int | None = None
    step: int | None = None
    kind: str | None = None
    created_at: str
    tool: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    primary_metric: str | None = None
    metric_meta: dict[str, dict[str, Any]] | None = None
    files: list[CheckpointFile] = Field(default_factory=list)


class CheckpointUpload(BaseModel):
    """Result of a checkpoint push as reported to the caller."""

    model_config = ConfigDict(extra="allow")

    repo_id: str
    label: str
    kind: str = "checkpoint"
    round: int | None = None
    step: int | None = None
    created_at: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    primary_metric: str | None = None
    metric_meta: dict[str, dict[str, Any]] | None = None
    files: list[CheckpointFile] = Field(default_factory=list)
    commit: str | None = None
    manifest: UploadManifest | None = None
