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
