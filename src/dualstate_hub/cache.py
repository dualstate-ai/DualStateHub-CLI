"""HF-compatible content-addressed cache layout and management."""

from __future__ import annotations

import fnmatch
import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from filelock import FileLock

from dualstate_hub.config import load_config
from dualstate_hub.errors import DualStateHubError
from dualstate_hub.models import CachedRepoInfo, CachedRevisionInfo, CacheScanResult


def _lock_dir() -> Path:
    suffix = f"-{os.getuid()}" if hasattr(os, "getuid") else ""
    lock_root = Path(tempfile.gettempdir()) / f"dualstate-hub-locks{suffix}"
    lock_root.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(lock_root, 0o700)
    except OSError:
        pass
    return lock_root


@contextmanager
def locked(path: Path) -> Iterator[None]:
    """Hold an advisory per-path lock without polluting cache or output directories."""
    key = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()
    lock_path = _lock_dir() / f"{key}.lock"
    with FileLock(str(lock_path)):
        yield


def safe_join(base: Path, rel_path: str) -> Path:
    """Join a repository-relative path under base, rejecting traversal or absolute paths."""
    if not rel_path or "\x00" in rel_path:
        raise DualStateHubError(f"Invalid repository path: {rel_path!r}")
    normalized = rel_path.replace("\\", "/")
    if normalized.startswith("/"):
        raise DualStateHubError(f"Absolute path not permitted in repository: {rel_path!r}")
    parts = PurePosixPath(normalized).parts
    if not parts or any(part in ("..", "") for part in parts):
        raise DualStateHubError(f"Unsafe path traversal in repository path: {rel_path!r}")
    if ":" in parts[0]:
        raise DualStateHubError(f"Unsafe drive prefix in repository path: {rel_path!r}")
    base_resolved = base.resolve()
    target = Path(os.path.normpath(base_resolved / Path(*parts)))
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise DualStateHubError(f"Repository path escapes target directory: {rel_path!r}") from exc
    return base / Path(*parts)


_TYPE_DIR_PREFIX = {
    "model": "models",
    "dataset": "datasets",
    "container": "containers",
    "checkpoint": "checkpoints",
}
_PREFIX_TO_TYPE = {v: k for k, v in _TYPE_DIR_PREFIX.items()}


def get_hub_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Return the resolved $DS_CACHE_DIR/hub directory."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser() / "hub"
    return load_config().hub_cache_dir


def repo_cache_dir(
    repo_id: str,
    repo_type: str = "model",
    *,
    cache_dir: str | Path | None = None,
) -> Path:
    """Return .../models--{namespace}--{name} directory for a repository."""
    prefix = _TYPE_DIR_PREFIX.get(repo_type)
    if not prefix:
        raise ValueError(f"Unsupported repo_type: {repo_type}")
    folder_name = f"{prefix}--{repo_id.strip('/').replace('/', '--')}"
    return get_hub_cache_dir(cache_dir) / folder_name


def normalize_oid(oid: str) -> str:
    """Strip sha256: prefix if present and return hex digest."""
    if oid.startswith("sha256:"):
        return oid.split(":", 1)[1]
    return oid


def blob_path_for_oid(repo_dir: Path, oid: str) -> Path:
    """Return .../blobs/{first-two}/{rest} path for an oid."""
    clean = normalize_oid(oid)
    if len(clean) >= 3:
        return repo_dir / "blobs" / clean[:2] / clean[2:]
    return repo_dir / "blobs" / clean


def write_ref(repo_dir: Path, revision: str, commit_sha: str) -> Path:
    """Record a ref-to-commit mapping atomically in .../refs/{revision}."""
    ref_file = repo_dir / "refs" / revision
    ref_file.parent.mkdir(parents=True, exist_ok=True)
    with locked(ref_file):
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{ref_file.name}.",
            suffix=".tmp",
            dir=str(ref_file.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(commit_sha.strip())
            os.replace(tmp_path, ref_file)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    return ref_file


def read_ref(repo_dir: Path, revision: str) -> str | None:
    """Read a cached commit sha for a revision, if present."""
    ref_file = repo_dir / "refs" / revision
    if ref_file.is_file():
        val = ref_file.read_text(encoding="utf-8").strip()
        return val or None
    return None


def link_or_copy_blob(blob_path: Path, snapshot_file: Path) -> None:
    """Link snapshot_file to content-addressed blob_path, falling back to copy."""
    snapshot_file.parent.mkdir(parents=True, exist_ok=True)
    with locked(snapshot_file):
        if snapshot_file.exists() or snapshot_file.is_symlink():
            snapshot_file.unlink()
        try:
            rel_target = os.path.relpath(blob_path, start=snapshot_file.parent)
            os.symlink(rel_target, snapshot_file)
        except OSError:
            shutil.copy2(blob_path, snapshot_file)


def scan_cache(cache_dir: str | Path | None = None) -> CacheScanResult:
    """Scan the local hub cache and report repositories, revisions, and reclaimable bytes."""
    hub_dir = get_hub_cache_dir(cache_dir)
    if not hub_dir.exists():
        return CacheScanResult(cache_dir=str(hub_dir), size_on_disk=0, repos=[], reclaimable_size=0)

    repos: list[CachedRepoInfo] = []
    total_size = 0
    total_reclaimable = 0

    for entry in sorted(hub_dir.iterdir()):
        if not entry.is_dir() or "--" not in entry.name:
            continue
        parts = entry.name.split("--", 2)
        if len(parts) < 3 or parts[0] not in _PREFIX_TO_TYPE:
            continue

        repo_type = _PREFIX_TO_TYPE[parts[0]]
        repo_id = f"{parts[1]}/{parts[2]}"

        # Map commit -> list of ref names
        refs_by_commit: dict[str, list[str]] = {}
        refs_dir = entry / "refs"
        if refs_dir.is_dir():
            for ref_file in refs_dir.rglob("*"):
                if ref_file.is_file() and not ref_file.name.endswith((".lock", ".tmp")):
                    commit = ref_file.read_text(encoding="utf-8").strip()
                    rel_ref = ref_file.relative_to(refs_dir).as_posix()
                    refs_by_commit.setdefault(commit, []).append(rel_ref)

        referenced_blobs: set[Path] = set()
        revisions: list[CachedRevisionInfo] = []
        snapshots_dir = entry / "snapshots"
        repo_files_count = 0

        if snapshots_dir.is_dir():
            for snap in sorted(snapshots_dir.iterdir()):
                if not snap.is_dir():
                    continue
                commit_hash = snap.name
                snap_size = 0
                snap_files = 0
                latest_mtime = snap.stat().st_mtime

                for item in snap.rglob("*"):
                    if item.name.endswith((".lock", ".incomplete")):
                        continue
                    if item.is_symlink():
                        target = item.resolve()
                        snap_files += 1
                        if target.exists():
                            referenced_blobs.add(target)
                            snap_size += target.stat().st_size
                            latest_mtime = max(latest_mtime, target.stat().st_mtime)
                    elif item.is_file():
                        snap_files += 1
                        snap_size += item.stat().st_size
                        latest_mtime = max(latest_mtime, item.stat().st_mtime)

                repo_files_count += snap_files
                revisions.append(
                    CachedRevisionInfo(
                        commit_hash=commit_hash,
                        snapshot_path=str(snap),
                        size_on_disk=snap_size,
                        nb_files=snap_files,
                        refs=sorted(refs_by_commit.get(commit_hash, [])),
                        last_modified=latest_mtime,
                    )
                )

        # Calculate actual blob disk usage and dangling blobs
        blobs_dir = entry / "blobs"
        blob_bytes = 0
        dangling_blobs = 0
        dangling_size = 0
        if blobs_dir.is_dir():
            for blob_file in blobs_dir.rglob("*"):
                if blob_file.is_file() and not blob_file.name.endswith((".incomplete", ".lock")):
                    sz = blob_file.stat().st_size
                    blob_bytes += sz
                    if blob_file.resolve() not in referenced_blobs:
                        dangling_blobs += 1
                        dangling_size += sz

        # If snapshots used direct copies instead of symlinks, include non-symlink file sizes
        repo_disk_size = blob_bytes
        if blob_bytes == 0:
            repo_disk_size = sum(r.size_on_disk for r in revisions)

        total_size += repo_disk_size
        total_reclaimable += dangling_size

        repos.append(
            CachedRepoInfo(
                repo_id=repo_id,
                repo_type=repo_type,
                repo_path=str(entry),
                size_on_disk=repo_disk_size,
                nb_files=repo_files_count,
                revisions=revisions,
                dangling_blobs=dangling_blobs,
                dangling_size=dangling_size,
            )
        )

    return CacheScanResult(
        cache_dir=str(hub_dir),
        size_on_disk=total_size,
        repos=repos,
        reclaimable_size=total_reclaimable,
    )


def delete_cache(
    cache_dir: str | Path | None = None,
    *,
    pattern: str | None = None,
) -> dict[str, int | list[str]]:
    """Delete matching cached repositories or dangling blobs when no pattern is given."""
    scan = scan_cache(cache_dir)
    deleted_paths: list[str] = []
    freed_bytes = 0

    for repo in scan.repos:
        repo_path = Path(repo.repo_path)
        if pattern:
            if fnmatch.fnmatch(repo.repo_id, pattern) or fnmatch.fnmatch(repo_path.name, pattern):
                freed_bytes += repo.size_on_disk
                shutil.rmtree(repo_path, ignore_errors=True)
                deleted_paths.append(str(repo_path))
            continue

        # No pattern: remove dangling blobs only
        referenced: set[Path] = set()
        for rev in repo.revisions:
            snap = Path(rev.snapshot_path)
            if snap.is_dir():
                for item in snap.rglob("*"):
                    if item.name.endswith((".lock", ".incomplete")):
                        continue
                    if item.is_symlink():
                        referenced.add(item.resolve())

        blobs_dir = repo_path / "blobs"
        if blobs_dir.is_dir():
            for blob_file in list(blobs_dir.rglob("*")):
                if (
                    blob_file.is_file()
                    and not blob_file.name.endswith((".incomplete", ".lock"))
                    and blob_file.resolve() not in referenced
                ):
                    sz = blob_file.stat().st_size
                    blob_file.unlink(missing_ok=True)
                    freed_bytes += sz
                    deleted_paths.append(str(blob_file))

    return {
        "freed_bytes": freed_bytes,
        "deleted_count": len(deleted_paths),
        "deleted_paths": deleted_paths,
    }
