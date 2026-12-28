"""Typer CLI entry point for ds_hub."""

from __future__ import annotations

import fnmatch
import json
import platform
import sys
from pathlib import Path
from typing import Any, Literal, cast

import typer

from dualstate_hub import __version__
from dualstate_hub.api import REPORT_CATEGORIES, DualStateApi
from dualstate_hub.api import login as sdk_login
from dualstate_hub.api import logout as sdk_logout
from dualstate_hub.cache import delete_cache, get_hub_cache_dir, scan_cache
from dualstate_hub.checkpoint import parse_repo_ref, validate_kind
from dualstate_hub.config import load_config
from dualstate_hub.errors import (
    AnonymousDownloadError,
    AuthError,
    DisabledRepoError,
    DualStateHubError,
    GatedRepoError,
    OfflineError,
    QuotaExceededError,
    RateLimitError,
    RepositoryNotFoundError,
)

REPO_TYPE_CHOICE = ("model", "dataset", "container", "checkpoint")
_REPO_TYPE_HELP = f"Repository type: {', '.join(REPO_TYPE_CHOICE)}."
_GATED_REPO_TYPE_HELP = "Repository type: model, dataset, space."

app = typer.Typer(
    name="ds_hub",
    help="Command line client for DualState Hub: search, download, and upload repositories.",
    no_args_is_help=True,
)
auth_app = typer.Typer(help="Manage hub token authentication.", no_args_is_help=True)
repo_app = typer.Typer(help="Manage repositories, files, tags, and branches.", no_args_is_help=True)
access_app = typer.Typer(help="Manage gated repository access requests.", no_args_is_help=True)
search_app = typer.Typer(
    help="Search models, datasets, and containers on DualState Hub.", no_args_is_help=True
)
cache_app = typer.Typer(help="Inspect and clean the local hub cache.", no_args_is_help=True)
orgs_app = typer.Typer(help="Manage organizations and membership.", no_args_is_help=True)
runs_app = typer.Typer(
    help="Manage training runs: create, join, attach checkpoint repos.", no_args_is_help=True
)
checkpoint_app = typer.Typer(
    help="Push, pull, and list training checkpoint uploads.", no_args_is_help=True
)

app.add_typer(auth_app, name="auth")
app.add_typer(repo_app, name="repo")
repo_app.add_typer(access_app, name="access")
app.add_typer(search_app, name="search")
app.add_typer(cache_app, name="cache")
app.add_typer(orgs_app, name="orgs")
app.add_typer(runs_app, name="run")
app.add_typer(checkpoint_app, name="checkpoint")


def _emit_json(data: Any) -> None:
    typer.echo(json.dumps(data, indent=2, default=str))


def _format_bytes(num_bytes: int) -> str:
    """Format a byte count with binary units (1024-based) for human output."""
    size = float(num_bytes)
    units = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
    index = 0
    while size >= 1024.0 and index < len(units) - 1:
        size /= 1024.0
        index += 1
    unit = units[index]
    if unit == "B":
        return f"{int(num_bytes)} B"
    return f"{size:.1f} {unit}"


def _print_version_and_exit(value: bool) -> None:
    """Eager --version handler for the root command."""
    if value:
        typer.echo(f"dualstate-hub {__version__}")
        raise typer.Exit()


@app.callback()
def root_callback(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show the dualstate-hub version and exit.",
        callback=_print_version_and_exit,
        is_eager=True,
    ),
) -> None:
    """Root command; each operation lives in its own subcommand."""


def _handle_error(exc: Exception) -> None:
    typer.echo(f"Error: {exc}", err=True)
    if isinstance(exc, AuthError):
        typer.echo(
            "Hint: run 'ds_hub auth login' or set DS_HUB_TOKEN to authenticate.",
            err=True,
        )
    elif isinstance(exc, QuotaExceededError):
        details: list[str] = []
        if exc.resource:
            details.append(f"resource={exc.resource}")
        if exc.period:
            details.append(f"period={exc.period}")
        if exc.reset_at:
            details.append(f"reset_at={exc.reset_at}")
        if details:
            typer.echo(f"Quota details: {', '.join(details)}.", err=True)
        typer.echo(
            "Hint: wait for the quota period to reset or check your plan limits on DualState Hub.",
            err=True,
        )
    elif isinstance(exc, OfflineError):
        typer.echo(
            "Hint: unset DS_HUB_OFFLINE or omit --local-files-only to allow network requests.",
            err=True,
        )
    elif isinstance(exc, AnonymousDownloadError):
        typer.echo(
            "Hint: this repository requires authentication. Run 'ds_hub auth login' with a"
            " dshub_ token, or pass --token with a token that has access.",
            err=True,
        )
    elif isinstance(exc, RepositoryNotFoundError):
        typer.echo(
            "Hint: check the namespace/name spelling and --repo-type (model, dataset,"
            " container, or checkpoint), and that your token can see private repositories.",
            err=True,
        )
    elif isinstance(exc, DisabledRepoError):
        typer.echo(
            "Hint: this repository has been disabled. Contact security@dualstate.ai to appeal.",
            err=True,
        )
    elif isinstance(exc, GatedRepoError):
        typer.echo(
            "Hint: this repository is gated. Request access on its page in the DualState Hub"
            " web interface or run 'ds_hub repo access request <repo_id>', then try again.",
            err=True,
        )
    elif isinstance(exc, RateLimitError):
        if exc.retry_after is not None:
            typer.echo(f"The server asked for a retry after {exc.retry_after:g} seconds.", err=True)
        typer.echo("Hint: you are being rate limited. Wait, then run the command again.", err=True)
    raise typer.Exit(code=1)


_seen_warnings: set[str] = set()


def _cli_warning(message: str) -> None:
    """Emit a clean, session-deduplicated notice to stderr."""
    if message in _seen_warnings:
        return
    _seen_warnings.add(message)
    typer.echo(f"Warning: {message}", err=True)


def _api(*args: Any, **kwargs: Any) -> DualStateApi:
    """Build a DualStateApi that surfaces subscription notices cleanly in CLI mode."""
    kwargs.setdefault("warning_handler", _cli_warning)
    return DualStateApi(*args, **kwargs)


def _confirm_destructive(message: str, yes: bool) -> None:
    """Require --yes or an interactive confirmation for a destructive action."""
    if yes:
        return
    if not sys.stdin.isatty():
        raise typer.BadParameter(
            "Refusing destructive action in non-interactive mode; pass --yes to proceed."
        )
    if not typer.confirm(message):
        raise typer.Abort()


# ----------------------------------------------------------------------
# auth
# ----------------------------------------------------------------------
@auth_app.command("login")
def auth_login(
    token: str = typer.Option(
        ...,
        "--token",
        prompt=True,
        hide_input=True,
        help="Hub token (dshub_...) created in the DualState Hub web interface.",
    ),
) -> None:
    """Validate and store a hub token."""
    try:
        identity = sdk_login(token)
        name = identity.get("name") or identity.get("fullname") or "authenticated"
        role = ((identity.get("auth") or {}).get("accessToken") or {}).get("role", "")
        role_suffix = f" (role: {role})" if role else ""
        typer.echo(f"Logged in as {name}{role_suffix}.")
    except DualStateHubError as exc:
        _handle_error(exc)


@auth_app.command("logout")
def auth_logout() -> None:
    """Remove stored credentials from the local credentials file."""
    removed = sdk_logout()
    if removed:
        typer.echo("Logged out. Local credentials removed.")
    else:
        typer.echo("No stored credentials found.")


@auth_app.command("whoami")
def auth_whoami(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Display the currently authenticated user and token role."""
    try:
        with _api() as api:
            info = api.whoami()
        if json_output:
            _emit_json(info)
            return
        name = info.get("name") or info.get("fullname") or "unknown"
        role = ((info.get("auth") or {}).get("accessToken") or {}).get("role", "unknown")
        typer.echo(f"user: {name}")
        typer.echo(f"role: {role}")
    except DualStateHubError as exc:
        _handle_error(exc)


# ----------------------------------------------------------------------
# repo
# ----------------------------------------------------------------------
@repo_app.command("create")
def repo_create(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name or name)."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    private: bool = typer.Option(False, "--private", help="Create a private repository."),
    gated: str | None = typer.Option(
        None, "--gated", help="Enable gated access on creation: manual or auto."
    ),
    org: str | None = typer.Option(None, "--org", help="Organization namespace if not in repo_id."),
    exists_ok: bool = typer.Option(
        False,
        "--exists-ok",
        "--exist-ok",
        help="Succeed if the repository already exists.",
    ),
) -> None:
    """Create a repository on DualState Hub."""
    gated_value: Literal[False, "auto", "manual"] | None = None
    if gated is not None:
        normalized = gated.strip().lower()
        if normalized == "manual":
            gated_value = "manual"
        elif normalized == "auto":
            gated_value = "auto"
        else:
            raise typer.BadParameter("--gated must be 'manual' or 'auto'.")
    full_id = f"{org}/{repo_id}" if org and "/" not in repo_id else repo_id
    try:
        with _api() as api:
            res = api.create_repo(
                full_id,
                repo_type=repo_type,
                private=private,
                exist_ok=exists_ok,
                gated=gated_value,
            )
        typer.echo(res.get("url") or res.get("id") or full_id)
    except (DualStateHubError, ValueError) as exc:
        _handle_error(exc)


@repo_app.command("delete")
def repo_delete(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
) -> None:
    """Delete a repository from DualState Hub."""
    _confirm_destructive(f"Delete {repo_type} {repo_id}?", yes)
    try:
        with _api() as api:
            api.delete_repo(repo_id, repo_type=repo_type)
        typer.echo(f"Deleted {repo_type} {repo_id}.")
    except DualStateHubError as exc:
        _handle_error(exc)


@repo_app.command("info")
def repo_info(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    revision: str | None = typer.Option(None, "--revision", help="Branch, tag, or commit sha."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Show repository metadata."""
    try:
        with _api() as api:
            info = api.repo_info(repo_id, repo_type=repo_type, revision=revision)
        if json_output:
            _emit_json(info.model_dump())
            return
        typer.echo(f"id: {info.id}")
        typer.echo(f"sha: {info.sha or ''}")
        typer.echo(f"private: {info.private}")
        typer.echo(f"downloads: {info.downloads}")
        if info.gated:
            typer.echo(f"gated: {info.gated}")
            if isinstance(info.accessRequests, dict):
                total = info.accessRequests.get("total", 0)
                pending = info.accessRequests.get("pending", 0)
                typer.echo(f"access_requests: {total} (pending: {pending})")
            if isinstance(info.gatedAccess, dict) and info.gatedAccess.get("status"):
                typer.echo(f"access_status: {info.gatedAccess['status']}")
        if info.tags:
            typer.echo(f"tags: {', '.join(info.tags)}")
    except DualStateHubError as exc:
        _handle_error(exc)


@repo_app.command("files")
def repo_files(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    revision: str = typer.Option("main", "--revision", help="Branch, tag, or commit sha."),
    path: str | None = typer.Option(None, "--path", help="Subdirectory path."),
    recursive: bool = typer.Option(False, "--recursive", help="List files recursively."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List files in a repository."""
    try:
        with _api() as api:
            entries = api.list_repo_tree(
                repo_id,
                path=path,
                recursive=recursive,
                revision=revision,
                repo_type=repo_type,
            )
        if json_output:
            _emit_json([e.model_dump() for e in entries])
            return
        for entry in entries:
            typer.echo(f"{entry.type}\t{_format_bytes(entry.size)}\t{entry.path}")
    except DualStateHubError as exc:
        _handle_error(exc)


@repo_app.command("tags")
def repo_tags(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List refs and tags for a repository."""
    try:
        with _api() as api:
            refs = api.list_repo_refs(repo_id, repo_type=repo_type)
        if json_output:
            _emit_json(refs.model_dump())
            return
        for b in refs.branches:
            typer.echo(f"branch\t{b.name}\t{b.targetCommit or ''}")
        for t in refs.tags:
            typer.echo(f"tag\t{t.name}\t{t.targetCommit or ''}")
    except DualStateHubError as exc:
        _handle_error(exc)


@repo_app.command("tag")
def repo_tag(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    tag: str = typer.Argument(..., help="Tag name to create."),
    revision: str = typer.Option("main", "--revision", help="Target revision."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    message: str | None = typer.Option(None, "--message", help="Optional tag message."),
) -> None:
    """Create a tag on a repository revision."""
    try:
        with _api() as api:
            api.create_tag(repo_id, tag, revision=revision, message=message, repo_type=repo_type)
        typer.echo(f"Created tag {tag} on {repo_id}@{revision}.")
    except DualStateHubError as exc:
        _handle_error(exc)


@repo_app.command("branch")
def repo_branch(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    branch: str = typer.Argument(..., help="Branch name to create."),
    starting_point: str = typer.Option("main", "--starting-point", help="Starting revision."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
) -> None:
    """Create a branch on a repository."""
    try:
        with _api() as api:
            api.create_branch(repo_id, branch, starting_point=starting_point, repo_type=repo_type)
        typer.echo(f"Created branch {branch} from {starting_point} on {repo_id}.")
    except DualStateHubError as exc:
        _handle_error(exc)


@repo_app.command("settings")
def repo_settings(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    private: bool | None = typer.Option(
        None, "--private/--no-private", help="Set repository visibility."
    ),
    allow_anonymous: bool | None = typer.Option(
        None, "--allow-anonymous/--no-allow-anonymous", help="Allow anonymous downloads."
    ),
    gated: str | None = typer.Option(
        None, "--gated", help="Set gating mode: off, manual, or auto."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Update repository visibility, gating, and anonymous-download settings."""
    gated_value: Literal[False, "auto", "manual"] | None = None
    if gated is not None:
        normalized = gated.strip().lower()
        if normalized == "off":
            gated_value = False
        elif normalized == "manual":
            gated_value = "manual"
        elif normalized == "auto":
            gated_value = "auto"
        else:
            raise typer.BadParameter("--gated must be 'off', 'manual', or 'auto'.")
    if private is None and allow_anonymous is None and gated_value is None:
        raise typer.BadParameter(
            "Specify at least one setting (--private/--no-private, "
            "--allow-anonymous/--no-allow-anonymous, or --gated)."
        )
    try:
        with _api() as api:
            res = api.update_repo_settings(
                repo_id,
                repo_type=repo_type,
                private=private,
                allow_anonymous_download=allow_anonymous,
                gated=gated_value,
            )
        if json_output:
            _emit_json(res)
            return
        typer.echo(f"Updated settings for {repo_id}.")
    except (DualStateHubError, ValueError) as exc:
        _handle_error(exc)


def _parse_key_value_fields(items: list[str] | None) -> dict[str, str] | None:
    """Parse repeated ``key=value`` options for gated access request fields."""
    if not items:
        return None
    fields: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise typer.BadParameter(f"--field expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise typer.BadParameter(f"--field expects a non-empty key in {item!r}")
        fields[key] = value
    return fields


@access_app.command("request")
def repo_access_request(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    repo_type: str = typer.Option("model", "--repo-type", help=_GATED_REPO_TYPE_HELP),
    field: list[str] | None = typer.Option(
        None, "--field", help="Extra gate form field as key=value (repeatable)."
    ),
    accept_terms: bool = typer.Option(
        True,
        "--accept-terms/--no-accept-terms",
        help="Confirm acceptance of the repository license terms.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Request access to a gated repository."""
    parsed_fields = _parse_key_value_fields(field)
    try:
        with _api() as api:
            res = api.request_access(
                repo_id,
                repo_type=repo_type,
                accepted_terms=accept_terms,
                fields=parsed_fields,
            )
        if json_output:
            _emit_json(res)
            return
        status = (res.get("gatedAccess") or {}).get("status") or "submitted"
        typer.echo(f"Access request for {repo_id}: {status}.")
    except (DualStateHubError, ValueError) as exc:
        _handle_error(exc)


@access_app.command("withdraw")
def repo_access_withdraw(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    repo_type: str = typer.Option("model", "--repo-type", help=_GATED_REPO_TYPE_HELP),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Withdraw your pending access request for a gated repository."""
    try:
        with _api() as api:
            res = api.withdraw_access_request(repo_id, repo_type=repo_type)
        if json_output:
            _emit_json(res)
            return
        typer.echo(f"Withdrew access request for {repo_id}.")
    except (DualStateHubError, ValueError) as exc:
        _handle_error(exc)


@access_app.command("mine")
def repo_access_mine(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List your own gated repository access requests."""
    try:
        with _api() as api:
            items = api.my_access_requests()
        if json_output:
            _emit_json(items)
            return
        for item in items:
            repo_id = item.get("repo_id") or ""
            repo_type = item.get("repo_type") or "model"
            status = item.get("status") or ""
            reason = item.get("rejectionReason") or ""
            row = f"{repo_type}\t{repo_id}\t{status}"
            if reason:
                row += f"\treason={reason}"
            typer.echo(row)
    except DualStateHubError as exc:
        _handle_error(exc)


@access_app.command("list")
def repo_access_list(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    status: str = typer.Option(
        "pending", "--status", help="Request status: pending, accepted, or rejected."
    ),
    repo_type: str = typer.Option("model", "--repo-type", help=_GATED_REPO_TYPE_HELP),
    limit: int = typer.Option(50, "--limit", help="Maximum requests to return."),
    offset: int = typer.Option(0, "--offset", help="Pagination offset."),
    query: str | None = typer.Option(None, "--query", "-q", help="Filter by user, name, or email."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List gated access requests for a repository (requires governance role)."""
    if status not in ("pending", "accepted", "rejected"):
        raise typer.BadParameter("--status must be 'pending', 'accepted', or 'rejected'.")
    try:
        with _api() as api:
            items = api.list_access_requests(
                repo_id,
                status=status,
                repo_type=repo_type,
                limit=limit,
                offset=offset,
                q=query,
            )
        if json_output:
            _emit_json([item.model_dump() for item in items])
            return
        for item in items:
            parts = [item.user.user, item.status, item.timestamp or ""]
            if item.user.email:
                parts.append(item.user.email)
            if item.rejectionReason:
                parts.append(f"reason={item.rejectionReason}")
            typer.echo("\t".join(parts))
    except (DualStateHubError, ValueError) as exc:
        _handle_error(exc)


@access_app.command("accept")
def repo_access_accept(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    user: str = typer.Argument(..., help="Username of the requester."),
    repo_type: str = typer.Option("model", "--repo-type", help=_GATED_REPO_TYPE_HELP),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Accept a user's gated access request."""
    try:
        with _api() as api:
            res = api.accept_access_request(repo_id, user, repo_type=repo_type)
        if json_output:
            _emit_json(res)
            return
        typer.echo(f"Accepted access for {user} on {repo_id}.")
    except (DualStateHubError, ValueError) as exc:
        _handle_error(exc)


@access_app.command("reject")
def repo_access_reject(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    user: str = typer.Argument(..., help="Username of the requester."),
    reason: str | None = typer.Option(
        None, "--reason", help="Optional rejection reason (up to 200 characters)."
    ),
    repo_type: str = typer.Option("model", "--repo-type", help=_GATED_REPO_TYPE_HELP),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Reject a user's gated access request."""
    try:
        with _api() as api:
            res = api.reject_access_request(
                repo_id,
                user,
                repo_type=repo_type,
                rejection_reason=reason,
            )
        if json_output:
            _emit_json(res)
            return
        typer.echo(f"Rejected access for {user} on {repo_id}.")
    except (DualStateHubError, ValueError) as exc:
        _handle_error(exc)


@access_app.command("cancel")
def repo_access_cancel(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    user: str = typer.Argument(..., help="Username of the requester."),
    repo_type: str = typer.Option("model", "--repo-type", help=_GATED_REPO_TYPE_HELP),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Reset a user's access request back to pending."""
    try:
        with _api() as api:
            res = api.cancel_access_request(repo_id, user, repo_type=repo_type)
        if json_output:
            _emit_json(res)
            return
        typer.echo(f"Reset access request for {user} on {repo_id} to pending.")
    except (DualStateHubError, ValueError) as exc:
        _handle_error(exc)


@access_app.command("grant")
def repo_access_grant(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    user: str = typer.Argument(..., help="Username to grant access to."),
    repo_type: str = typer.Option("model", "--repo-type", help=_GATED_REPO_TYPE_HELP),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Directly grant a user access to a gated repository."""
    try:
        with _api() as api:
            res = api.grant_access(repo_id, user, repo_type=repo_type)
        if json_output:
            _emit_json(res)
            return
        typer.echo(f"Granted access to {user} on {repo_id}.")
    except (DualStateHubError, ValueError) as exc:
        _handle_error(exc)


@repo_app.command("report")
def repo_report(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    category: str = typer.Option(
        ...,
        "--category",
        help=f"Report category: {', '.join(REPORT_CATEGORIES)}.",
    ),
    description: str = typer.Option(
        ...,
        "--description",
        help="Detailed explanation of the issue (at least 10 characters).",
    ),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    evidence: list[str] | None = typer.Option(
        None, "--evidence", help="Supporting evidence URL (repeatable)."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Report a repository for policy, safety, or compliance review."""
    if category not in REPORT_CATEGORIES:
        raise typer.BadParameter(f"--category must be one of: {', '.join(REPORT_CATEGORIES)}.")
    try:
        with _api() as api:
            res = api.report_repo(
                repo_id,
                category=category,
                description=description,
                repo_type=repo_type,
                evidence_urls=evidence,
            )
        if json_output:
            _emit_json(res)
            return
        report_id = res.get("reportId")
        status = res.get("status") or "open"
        typer.echo(f"Reported {repo_id} (report_id={report_id}, status={status}).")
    except (DualStateHubError, ValueError) as exc:
        _handle_error(exc)


@repo_app.command("delete-tag")
def repo_delete_tag(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    tag: str = typer.Argument(..., help="Tag name to delete."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Delete a tag from a repository."""
    _confirm_destructive(f"Delete tag {tag} from {repo_id}?", yes)
    try:
        with _api() as api:
            res = api.delete_tag(repo_id, tag, repo_type=repo_type)
        if json_output:
            _emit_json(res)
            return
        typer.echo(f"Deleted tag {tag} from {repo_id}.")
    except DualStateHubError as exc:
        _handle_error(exc)


@repo_app.command("delete-branch")
def repo_delete_branch(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    branch: str = typer.Argument(..., help="Branch name to delete."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Delete a non-default branch from a repository."""
    _confirm_destructive(f"Delete branch {branch} from {repo_id}?", yes)
    try:
        with _api() as api:
            res = api.delete_branch(repo_id, branch, repo_type=repo_type)
        if json_output:
            _emit_json(res)
            return
        typer.echo(f"Deleted branch {branch} from {repo_id}.")
    except DualStateHubError as exc:
        _handle_error(exc)


@repo_app.command("delete-file")
def repo_delete_file(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    path_in_repo: str = typer.Argument(..., help="File path inside the repository."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    revision: str = typer.Option("main", "--revision", help="Target branch or tag."),
    commit_message: str | None = typer.Option(
        None, "--commit-message", help="Commit message annotation."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Delete a file from a repository revision."""
    # B608's SQL-keyword regex matched the English word "Delete" in this
    # confirmation prompt; no query is built here (the API call is).
    prompt = f"Delete {path_in_repo} from {repo_id}@{revision}?"  # nosec B608
    _confirm_destructive(prompt, yes)
    try:
        with _api() as api:
            res = api.delete_file(
                path_in_repo,
                repo_id,
                repo_type=repo_type,
                revision=revision,
                commit_message=commit_message,
            )
        if json_output:
            _emit_json(res)
            return
        sha = res.get("sha") or res.get("digest") or "ok"
        typer.echo(f"Deleted {path_in_repo} from {repo_id}@{revision} ({sha}).")
    except DualStateHubError as exc:
        _handle_error(exc)


# ----------------------------------------------------------------------
# download & upload
# ----------------------------------------------------------------------
@app.command("download")
def download_cmd(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    filename: str | None = typer.Argument(
        None, help="Optional single file path in the repository to download."
    ),
    revision: str = typer.Option("main", "--revision", help="Branch, tag, or commit sha."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    include: list[str] | None = typer.Option(None, "--include", help="Glob patterns to include."),
    exclude: list[str] | None = typer.Option(None, "--exclude", help="Glob patterns to exclude."),
    local_dir: Path | None = typer.Option(
        None, "--local-dir", help="Download into a plain local directory instead of the hub cache."
    ),
    token: str | None = typer.Option(None, "--token", help="Hub token override."),
    force_download: bool = typer.Option(
        False, "--force-download", help="Re-download files even if already present in cache."
    ),
    local_files_only: bool = typer.Option(
        False, "--local-files-only", help="Resolve from the local cache only."
    ),
    max_workers: int = typer.Option(4, "--max-workers", help="Concurrent transfer workers."),
) -> None:
    """Download a full repository snapshot, or a single file, into the local cache."""
    if filename is not None and (include or exclude):
        raise typer.BadParameter(
            "--include and --exclude cannot be used when downloading a single file."
        )
    try:
        with _api(token=token) as api:
            if filename is not None:
                out_path = api.ds_hub_download(
                    repo_id,
                    filename,
                    repo_type=repo_type,
                    revision=revision,
                    local_dir=local_dir,
                    force_download=force_download,
                    local_files_only=local_files_only,
                )
            else:
                out_path = api.snapshot_download(
                    repo_id,
                    repo_type=repo_type,
                    revision=revision,
                    local_dir=local_dir,
                    allow_patterns=include,
                    ignore_patterns=exclude,
                    force_download=force_download,
                    max_workers=max_workers,
                    local_files_only=local_files_only,
                )
        typer.echo(str(out_path))
    except DualStateHubError as exc:
        _handle_error(exc)


@app.command("upload")
def upload_cmd(
    folder: Path = typer.Argument(..., help="Local folder or file to upload."),
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    path_in_repo: str | None = typer.Option(
        None,
        "--path-in-repo",
        help="Target file path or subdirectory prefix in the repository.",
    ),
    revision: str = typer.Option("main", "--revision", help="Target branch or tag."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    commit_message: str | None = typer.Option(
        None, "--commit-message", help="Commit message annotation."
    ),
    include: list[str] | None = typer.Option(None, "--include", help="Glob patterns to include."),
    exclude: list[str] | None = typer.Option(None, "--exclude", help="Glob patterns to exclude."),
    delete_patterns: list[str] | None = typer.Option(
        None,
        "--delete-patterns",
        help="Glob patterns of remote files to prune before applying local files (e.g. '*').",
    ),
    max_workers: int = typer.Option(4, "--max-workers", help="Concurrent upload workers."),
    private: bool | None = typer.Option(
        None, "--private", help="Create repository as private if it does not exist."
    ),
    token: str | None = typer.Option(None, "--token", help="Hub token override."),
) -> None:
    """Upload a local folder or file to a repository."""
    try:
        with _api(token=token) as api:
            if private is not None:
                api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
            if folder.is_file():
                target_path = path_in_repo.strip("/") if path_in_repo else folder.name
                res = api.upload_file(
                    folder,
                    target_path,
                    repo_id,
                    repo_type=repo_type,
                    revision=revision,
                    commit_message=commit_message,
                )
            else:
                res = api.upload_folder(
                    folder,
                    repo_id,
                    path_in_repo=path_in_repo,
                    repo_type=repo_type,
                    revision=revision,
                    commit_message=commit_message,
                    allow_patterns=include,
                    ignore_patterns=exclude,
                    delete_patterns=delete_patterns,
                    max_workers=max_workers,
                )
        sha = res.get("sha") or res.get("digest") or "ok"
        typer.echo(f"Uploaded to {repo_id}@{revision} ({sha}).")
    except (DualStateHubError, FileNotFoundError) as exc:
        _handle_error(exc)


# ----------------------------------------------------------------------
# search
# ----------------------------------------------------------------------
def _search_row(item: Any) -> str:
    """Render one search result row; semantic rows additionally carry a score."""
    if isinstance(item, dict):
        parts = [str(item.get("id", ""))]
        if item.get("score") is not None:
            parts.append(f"score={item['score']}")
        parts.append(f"downloads={item.get('downloads', 0)}")
        parts.append(f"private={item.get('private', False)}")
        return "\t".join(parts)
    return f"{item.id}\tdownloads={item.downloads}\tprivate={item.private}"


def _run_search(
    query: str | None,
    filter_tags: list[str] | None,
    limit: int,
    semantic: bool,
    json_output: bool,
    repo_type: str,
    gated: bool | None = None,
) -> None:
    """Shared body for ds_hub search models, datasets, and containers."""
    if semantic and not query:
        raise typer.BadParameter("--semantic needs a search query.")
    if semantic and filter_tags:
        raise typer.BadParameter("--filter cannot be combined with --semantic.")
    if semantic and gated is not None:
        raise typer.BadParameter("--gated/--no-gated cannot be combined with --semantic.")
    try:
        with _api() as api:
            if semantic:
                items: Any = api.semantic_search(query or "", repo_type=repo_type, limit=limit)
            elif repo_type == "model":
                items = api.list_models(search=query, filter=filter_tags, gated=gated, limit=limit)
            elif repo_type == "dataset":
                items = api.list_datasets(
                    search=query, filter=filter_tags, gated=gated, limit=limit
                )
            else:
                items = api.list_containers(search=query, filter=filter_tags, limit=limit)
        if json_output:
            if semantic:
                _emit_json(items)
            else:
                _emit_json([item.model_dump() for item in items])
            return
        for item in items:
            typer.echo(_search_row(item))
    except DualStateHubError as exc:
        _handle_error(exc)


@search_app.command("models")
def search_models(
    query: str | None = typer.Argument(None, help="Search query."),
    filter_tags: list[str] | None = typer.Option(None, "--filter", help="Tag filter (tag:value)."),
    gated: bool | None = typer.Option(
        None, "--gated/--no-gated", help="Filter by gated repository status."
    ),
    limit: int = typer.Option(20, "--limit", help="Maximum results."),
    semantic: bool = typer.Option(
        False,
        "--semantic",
        help="Rank results by meaning across repository cards and READMEs, not just keywords.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Search model repositories."""
    _run_search(
        query=query,
        filter_tags=filter_tags,
        limit=limit,
        semantic=semantic,
        json_output=json_output,
        repo_type="model",
        gated=gated,
    )


@search_app.command("datasets")
def search_datasets(
    query: str | None = typer.Argument(None, help="Search query."),
    filter_tags: list[str] | None = typer.Option(None, "--filter", help="Tag filter (tag:value)."),
    gated: bool | None = typer.Option(
        None, "--gated/--no-gated", help="Filter by gated repository status."
    ),
    limit: int = typer.Option(20, "--limit", help="Maximum results."),
    semantic: bool = typer.Option(
        False,
        "--semantic",
        help="Rank results by meaning across repository cards and READMEs, not just keywords.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Search dataset repositories."""
    _run_search(
        query=query,
        filter_tags=filter_tags,
        limit=limit,
        semantic=semantic,
        json_output=json_output,
        repo_type="dataset",
        gated=gated,
    )


@search_app.command("containers")
def search_containers(
    query: str | None = typer.Argument(None, help="Search query."),
    filter_tags: list[str] | None = typer.Option(None, "--filter", help="Tag filter (tag:value)."),
    limit: int = typer.Option(20, "--limit", help="Maximum results."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Search container repositories."""
    _run_search(
        query=query,
        filter_tags=filter_tags,
        limit=limit,
        semantic=False,
        json_output=json_output,
        repo_type="container",
    )


# ----------------------------------------------------------------------
# cache
# ----------------------------------------------------------------------
@cache_app.command("dir")
def cache_dir_cmd() -> None:
    """Print the resolved hub cache directory."""
    typer.echo(str(get_hub_cache_dir()))


@cache_app.command("scan-cache")
def cache_scan_cmd(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Scan the local cache and report repositories, revisions, and reclaimable bytes."""
    result = scan_cache()
    if json_output:
        _emit_json(result.model_dump())
        return
    typer.echo(f"cache_dir: {result.cache_dir}")
    typer.echo(f"size_on_disk: {_format_bytes(result.size_on_disk)}")
    typer.echo(f"reclaimable_size: {_format_bytes(result.reclaimable_size)}")
    for repo in result.repos:
        typer.echo(
            f"{repo.repo_type}\t{repo.repo_id}"
            f"\tsize={_format_bytes(repo.size_on_disk)}"
            f"\trevisions={len(repo.revisions)}"
            f"\tdangling={repo.dangling_blobs}"
        )


@cache_app.command("delete-cache")
def cache_delete_cmd(
    pattern: str | None = typer.Option(
        None, "--pattern", help="Glob pattern matching repo_id or cache directory name."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Preview files and bytes without deleting."
    ),
) -> None:
    """Delete matching cached repositories or dangling blobs."""
    if dry_run:
        scan = scan_cache()
        if pattern:
            matched_repos = [
                repo
                for repo in scan.repos
                if fnmatch.fnmatch(repo.repo_id, pattern)
                or fnmatch.fnmatch(Path(repo.repo_path).name, pattern)
            ]
            reclaimable = sum(repo.size_on_disk for repo in matched_repos)
            if json_output:
                _emit_json(
                    {
                        "dry_run": True,
                        "pattern": pattern,
                        "reclaimable_size": reclaimable,
                        "repos": [r.model_dump() for r in matched_repos],
                    }
                )
                return
            typer.echo(f"cache_dir: {scan.cache_dir}")
            typer.echo(f"pattern: {pattern}")
            typer.echo(f"reclaimable_size: {_format_bytes(reclaimable)}")
            for repo in matched_repos:
                typer.echo(
                    f"{repo.repo_type}\t{repo.repo_id}\tsize={_format_bytes(repo.size_on_disk)}"
                )
            return

        if json_output:
            _emit_json(
                {
                    "dry_run": True,
                    "reclaimable_size": scan.reclaimable_size,
                    "repos": scan.model_dump()["repos"],
                }
            )
            return
        typer.echo(f"cache_dir: {scan.cache_dir}")
        typer.echo(f"reclaimable_size: {_format_bytes(scan.reclaimable_size)}")
        for repo in scan.repos:
            if repo.dangling_blobs:
                typer.echo(
                    f"{repo.repo_type}\t{repo.repo_id}"
                    f"\tdangling={repo.dangling_blobs}"
                    f"\tdangling_size={_format_bytes(repo.dangling_size)}"
                )
        return

    _confirm_destructive(
        "Delete matching cache entries"
        + (f" for pattern {pattern}" if pattern else " (dangling blobs)")
        + "?",
        yes,
    )
    result = delete_cache(pattern=pattern)
    if json_output:
        _emit_json(result)
        return
    freed = cast(int, result["freed_bytes"])
    typer.echo(f"Deleted {result['deleted_count']} entries, freed {_format_bytes(freed)}.")


# ----------------------------------------------------------------------
# orgs
# ----------------------------------------------------------------------
@orgs_app.command("list")
def orgs_list(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List organizations for the authenticated account."""
    try:
        with _api() as api:
            orgs = api.list_orgs()
        if json_output:
            _emit_json(orgs)
            return
        for org in orgs:
            slug = org.get("slug") or org.get("name") or ""
            name = org.get("name") or slug
            typer.echo(f"{slug}\t{name}")
    except DualStateHubError as exc:
        _handle_error(exc)


@orgs_app.command("create")
def orgs_create(
    slug: str = typer.Argument(..., help="Organization slug."),
    name: str | None = typer.Option(None, "--name", help="Organization display name."),
) -> None:
    """Create an organization."""
    try:
        with _api() as api:
            res = api.create_org(slug, name=name)
        typer.echo(res.get("slug") or slug)
    except DualStateHubError as exc:
        _handle_error(exc)


@orgs_app.command("members")
def orgs_members(
    org: str = typer.Argument(..., help="Organization slug."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List members of an organization."""
    try:
        with _api() as api:
            members = api.org_members(org)
        if json_output:
            _emit_json(members)
            return
        for member in members:
            username = member.get("username") or member.get("name") or member.get("email") or ""
            role = member.get("role") or ""
            typer.echo(f"{username}\t{role}")
    except DualStateHubError as exc:
        _handle_error(exc)


# ----------------------------------------------------------------------
# run (training runs)
# ----------------------------------------------------------------------
def _parse_metadata(items: list[str] | None) -> dict[str, Any]:
    """Parse repeated ``key=value`` options into a nested dict when dotted."""
    metadata: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise typer.BadParameter(f"--metadata expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        key = key.strip()
        if not key:
            raise typer.BadParameter(f"--metadata expects a non-empty key in {item!r}")
        try:
            value: Any = json.loads(raw)
        except ValueError:
            value = raw
        target = metadata
        parts = key.split(".")
        for part in parts[:-1]:
            nested = target.get(part)
            if not isinstance(nested, dict):
                nested = {}
                target[part] = nested
            target = nested
        target[parts[-1]] = value
    return metadata


def _parse_file_kinds(items: list[str] | None) -> dict[str, str] | None:
    """Parse repeated ``KIND=PATH`` options into a ``{path: kind}`` map."""
    if not items:
        return None
    artifacts: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise typer.BadParameter(f"--file expects KIND=PATH, got {item!r}")
        kind, path = item.split("=", 1)
        validate_kind(kind.strip())
        if not path.strip():
            raise typer.BadParameter(f"--file expects a path in {item!r}")
        artifacts[path.strip()] = kind.strip()
    return artifacts


def _read_json_object_option(value: str | None, flag: str) -> dict[str, Any]:
    """Read a JSON object from a file or ``-`` (stdin) for one CLI option."""
    if value is None:
        return {}
    if value == "-":
        raw = sys.stdin.read()
    else:
        try:
            raw = Path(value).read_text(encoding="utf-8")
        except OSError as exc:
            raise typer.BadParameter(f"could not read {flag} {value}: {exc}") from exc
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise typer.BadParameter(f"{flag} must contain a JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise typer.BadParameter(f"{flag} must contain a JSON object")
    return cast(dict[str, Any], parsed)


def _read_metrics_option(value: str | None) -> dict[str, Any]:
    """Read manifest metrics from a JSON file or ``-`` (stdin)."""
    return _read_json_object_option(value, "--metrics")


def _print_run(run: Any, *, verbose: bool = False) -> None:
    title = run.title or ""
    typer.echo(f"id: {run.id}")
    typer.echo(f"namespace: {run.namespace}")
    typer.echo(f"status: {run.status}")
    typer.echo(f"mode: {run.mode}")
    if title:
        typer.echo(f"title: {title}")
    if run.framework:
        typer.echo(f"framework: {run.framework}")
    if verbose:
        if run.baseModel is not None:
            ref = run.baseModel
            typer.echo(f"base_model: {ref.namespace}/{ref.name}@{ref.revision or 'main'}")
        for dataset in run.datasets:
            typer.echo(f"dataset: {dataset.namespace}/{dataset.name}@{dataset.revision or 'main'}")
        for member in run.members:
            typer.echo(f"member: {member.username}\t{member.role}")
        for repo in run.repos:
            typer.echo(
                f"repo: {repo.namespace}/{repo.name}\tuploads={repo.uploadCount}"
                f"\tlatest={repo.latestLabel or ''}"
            )


@runs_app.command("frameworks")
def run_frameworks(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List the training framework catalogue supported by the hub."""
    try:
        with _api() as api:
            frameworks = api.list_training_frameworks()
        if json_output:
            _emit_json(frameworks)
            return
        for entry in frameworks:
            framework_id = entry.get("id") or ""
            name = entry.get("name") or ""
            description = entry.get("description") or ""
            typer.echo(f"{framework_id}\t{name}\t{description}")
            for integration in entry.get("integrations") or []:
                if not isinstance(integration, dict):
                    continue
                integration_id = integration.get("id") or ""
                integration_name = integration.get("name") or ""
                integration_description = integration.get("description") or ""
                typer.echo(f"  {integration_id}\t{integration_name}\t{integration_description}")
    except DualStateHubError as exc:
        _handle_error(exc)


@runs_app.command("create")
def run_create(
    title: str | None = typer.Option(None, "--title", help="Human title for the run."),
    mode: str = typer.Option("local", "--mode", help="local, simulation, or federated."),
    framework: str | None = typer.Option(
        None,
        "--framework",
        help=("Catalogue id (trl, pytorch, sklearn, custom, federated) or legacy alias (flower)."),
    ),
    base_model: str | None = typer.Option(
        None, "--base-model", help="Base model ref as namespace/name[@revision]."
    ),
    dataset: list[str] | None = typer.Option(
        None, "--dataset", help="Dataset ref as namespace/name[@revision] (repeatable)."
    ),
    metadata: list[str] | None = typer.Option(
        None, "--metadata", help="Metadata key=value (repeatable; dotted keys nest)."
    ),
    organization: str | None = typer.Option(
        None, "--organization", "--org", help="Organization namespace owning the run."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Create a training run owned by your personal or organization namespace."""
    try:
        base_ref = parse_repo_ref(base_model) if base_model else None
        dataset_refs = [parse_repo_ref(item) for item in dataset or []]
        with _api() as api:
            run = api.create_training_run(
                title=title,
                mode=mode,
                framework=framework,
                organization=organization,
                base_model=base_ref,
                datasets=dataset_refs or None,
                metadata=_parse_metadata(metadata),
            )
        if json_output:
            _emit_json(run.model_dump())
            return
        _print_run(run)
    except (DualStateHubError, ValueError) as exc:
        _handle_error(exc)


@runs_app.command("list")
def run_list(
    scope: str | None = typer.Option(None, "--scope", help="mine, joined, or namespace."),
    status: str | None = typer.Option(None, "--status", help="active or archived."),
    namespace: str | None = typer.Option(None, "--namespace", help="Owning namespace."),
    limit: int = typer.Option(50, "--limit", help="Maximum runs to list."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List training runs visible to the authenticated account."""
    try:
        with _api() as api:
            runs = api.list_training_runs(
                scope=scope, status=status, namespace=namespace, limit=limit
            )
        if json_output:
            _emit_json([run.model_dump() for run in runs])
            return
        for run in runs:
            typer.echo(
                f"{run.id}\t{run.status}\t{run.mode}\t{run.title or ''}\t{run.updatedAt or ''}"
            )
    except DualStateHubError as exc:
        _handle_error(exc)


@runs_app.command("show")
def run_show(
    run_id: str = typer.Argument(..., help="Training run id (run_...)."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Show a training run with its members and attached checkpoint repos."""
    try:
        with _api() as api:
            run = api.get_training_run(run_id)
        if json_output:
            _emit_json(run.model_dump())
            return
        _print_run(run, verbose=True)
    except DualStateHubError as exc:
        _handle_error(exc)


@runs_app.command("join")
def run_join(run_id: str = typer.Argument(..., help="Training run id (run_...).")) -> None:
    """Join a training run as a participant."""
    try:
        with _api() as api:
            api.join_training_run(run_id)
        typer.echo(f"Joined {run_id}.")
    except DualStateHubError as exc:
        _handle_error(exc)


@runs_app.command("leave")
def run_leave(run_id: str = typer.Argument(..., help="Training run id (run_...).")) -> None:
    """Leave a training run, detaching your attached checkpoint repos."""
    try:
        with _api() as api:
            res = api.leave_training_run(run_id)
        detached = res.get("detached") or []
        typer.echo(f"Left {run_id}." + (f" Detached: {', '.join(detached)}." if detached else ""))
    except DualStateHubError as exc:
        _handle_error(exc)


@runs_app.command("members")
def run_members(
    run_id: str = typer.Argument(..., help="Training run id (run_...)."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List the members of a training run."""
    try:
        with _api() as api:
            members = api.training_run_members(run_id)
        if json_output:
            _emit_json([member.model_dump() for member in members])
            return
        for member in members:
            typer.echo(f"{member.username or ''}\t{member.role}")
    except DualStateHubError as exc:
        _handle_error(exc)


@runs_app.command("remove")
def run_remove(
    run_id: str = typer.Argument(..., help="Training run id (run_...)."),
    username: str = typer.Argument(..., help="Username of the member to remove."),
) -> None:
    """Remove a member from a run, detaching their attached repos."""
    try:
        with _api() as api:
            res = api.remove_training_run_member(run_id, username)
        detached = res.get("detached") or []
        typer.echo(
            f"Removed {username}." + (f" Detached: {', '.join(detached)}." if detached else "")
        )
    except DualStateHubError as exc:
        _handle_error(exc)


@runs_app.command("attach")
def run_attach(
    run_id: str = typer.Argument(..., help="Training run id (run_...)."),
    repo_id: str = typer.Argument(..., help="Checkpoint repository (namespace/name)."),
) -> None:
    """Attach one of your checkpoint repos to a training run."""
    try:
        with _api() as api:
            api.attach_checkpoint_repo(run_id, repo_id)
        typer.echo(f"Attached {repo_id} to {run_id}.")
    except (DualStateHubError, ValueError) as exc:
        _handle_error(exc)


@runs_app.command("detach")
def run_detach(
    run_id: str = typer.Argument(..., help="Training run id (run_...)."),
    repo_id: str = typer.Argument(..., help="Checkpoint repository (namespace/name)."),
) -> None:
    """Detach a checkpoint repo from a training run."""
    try:
        with _api() as api:
            api.detach_checkpoint_repo(run_id, repo_id)
        typer.echo(f"Detached {repo_id} from {run_id}.")
    except (DualStateHubError, ValueError) as exc:
        _handle_error(exc)


@runs_app.command("archive")
def run_archive(run_id: str = typer.Argument(..., help="Training run id (run_...).")) -> None:
    """Archive a training run, blocking joins and uploads."""
    try:
        with _api() as api:
            api.archive_training_run(run_id)
        typer.echo(f"Archived {run_id}.")
    except DualStateHubError as exc:
        _handle_error(exc)


@runs_app.command("delete")
def run_delete(
    run_id: str = typer.Argument(..., help="Training run id (run_...)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
) -> None:
    """Delete a training run; attached repos stay private in their namespaces."""
    _confirm_destructive(f"Delete training run {run_id}?", yes)
    try:
        with _api() as api:
            res = api.delete_training_run(run_id)
        detached = res.get("detached") or []
        typer.echo(
            f"Deleted {run_id}." + (f" Detached: {', '.join(detached)}." if detached else "")
        )
    except DualStateHubError as exc:
        _handle_error(exc)


# ----------------------------------------------------------------------
# checkpoint
# ----------------------------------------------------------------------
@checkpoint_app.command("push")
def checkpoint_push(
    local_dir: Path = typer.Argument(..., help="Local directory with this round's artifacts."),
    run_id: str = typer.Option(..., "--run", help="Training run id (run_...)."),
    repo: str | None = typer.Option(None, "--repo", help="Checkpoint repo (namespace/name)."),
    label: str | None = typer.Option(
        None,
        "--label",
        help=(
            "Upload label (default: next round-NNNN for federated/simulation runs, "
            "upload-NNNNNN for local runs)."
        ),
    ),
    kind: str = typer.Option("checkpoint", "--kind", help="Primary artifact kind."),
    file_kinds: list[str] | None = typer.Option(
        None, "--file", help="Declare KIND=PATH under LOCAL_DIR (repeatable)."
    ),
    metrics_file: str | None = typer.Option(
        None, "--metrics", help="JSON object file (or - for stdin) for manifest metrics."
    ),
    primary_metric: str | None = typer.Option(
        None,
        "--primary-metric",
        help="Metric key the trainer declares as primary (recorded as manifest primary_metric).",
    ),
    metric_meta_file: str | None = typer.Option(
        None,
        "--metric-meta",
        help=(
            "JSON object file (or - for stdin when --metrics is not -) mapping metric keys "
            "to label, role, split and direction."
        ),
    ),
    round_number: int | None = typer.Option(
        None,
        "--round",
        help="Round number recorded in the manifest (for site-suffixed labels).",
    ),
    step: int | None = typer.Option(None, "--step", help="Step number recorded in the manifest."),
    tags: bool = typer.Option(True, "--tags/--no-tags", help="Create the label tag after upload."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Upload one checkpoint round (files + manifests) to a training run."""
    try:
        validate_kind(kind)
        artifacts = _parse_file_kinds(file_kinds)
        if metrics_file == "-" and metric_meta_file == "-":
            raise typer.BadParameter("--metrics and --metric-meta cannot both read stdin")
        metrics = _read_metrics_option(metrics_file)
        metric_meta = (
            _read_json_object_option(metric_meta_file, "--metric-meta")
            if metric_meta_file is not None
            else None
        )
        with _api() as api:
            upload = api.push_checkpoint(
                run_id,
                local_dir=local_dir,
                repo=repo,
                label=label,
                kind=kind,
                metrics=metrics,
                primary_metric=primary_metric,
                metric_meta=metric_meta,
                artifacts=artifacts,
                round=round_number,
                step=step,
                tag=tags,
            )
        if json_output:
            _emit_json(upload.model_dump())
            return
        typer.echo(
            f"Uploaded {upload.label} to {upload.repo_id}"
            f" ({len(upload.files)} files, kind={upload.kind})."
        )
    except (DualStateHubError, FileNotFoundError, ValueError) as exc:
        _handle_error(exc)


@checkpoint_app.command("pull")
def checkpoint_pull(
    repo_id: str = typer.Argument(..., help="Checkpoint repository (namespace/name)."),
    revision: str = typer.Option("main", "--revision", help="Revision or round label."),
    local_dir: Path | None = typer.Option(
        None, "--local-dir", help="Download into a plain directory instead of the hub cache."
    ),
) -> None:
    """Download a checkpoint repository revision (for example a round label)."""
    try:
        with _api() as api:
            out = api.download_checkpoint(repo_id, revision=revision, local_dir=local_dir)
        typer.echo(str(out))
    except DualStateHubError as exc:
        _handle_error(exc)


@checkpoint_app.command("uploads")
def checkpoint_uploads(
    repo_id: str = typer.Argument(..., help="Checkpoint repository (namespace/name)."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List the validated uploads of a checkpoint repository."""
    try:
        with _api() as api:
            uploads = api.list_checkpoint_uploads(repo_id)
        if json_output:
            _emit_json([upload.model_dump() for upload in uploads])
            return
        for upload in uploads:
            extra = upload.model_extra or {}
            typer.echo(
                f"{upload.label}\t{upload.kind}\tbytes={extra.get('bytes', 0)}"
                f"\tcreated={upload.created_at or ''}"
            )
    except DualStateHubError as exc:
        _handle_error(exc)


# ----------------------------------------------------------------------
# verify, env, version
# ----------------------------------------------------------------------
def _print_verify_summary(result: dict[str, Any], requested_repo: str) -> None:
    """Print the readable attestation summary; --json carries the full payload."""
    certificate = result.get("certificate")
    cert = certificate if isinstance(certificate, dict) else {}
    attestation = result.get("attestation")
    if not isinstance(attestation, dict):
        attestation = cert.get("attestation")
    att = attestation if isinstance(attestation, dict) else {}

    repo = result.get("repo") or cert.get("repo") or result.get("repo_id") or requested_repo
    revision = result.get("revision") or cert.get("revision") or ""
    digest = result.get("digest") or cert.get("subjectDigest") or ""
    status = result.get("status") or cert.get("status") or ""

    typer.echo(f"repository: {repo}")
    if revision:
        typer.echo(f"revision: {revision}")
    if digest:
        typer.echo(f"digest: {digest}")
    if status:
        typer.echo(f"status: {status}")
    if "signed" in att:
        typer.echo(f"attestation: {'signed' if att['signed'] else 'not signed'}")
    else:
        typer.echo("attestation: no signed attestation recorded")
    disclaimer = result.get("disclaimer")
    if disclaimer:
        typer.echo(f"note: {disclaimer}")


@app.command("verify")
def verify_cmd(
    repo_id: str = typer.Argument(..., help="Repository ID (namespace/name)."),
    repo_type: str = typer.Option("model", "--repo-type", help=_REPO_TYPE_HELP),
    revision: str | None = typer.Option(None, "--revision", help="Revision to verify."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Read attestation evidence for a repository."""
    try:
        with _api() as api:
            result = api.verify_attestation(repo_id, repo_type=repo_type, revision=revision)
        if json_output:
            _emit_json(result)
            return
        if isinstance(result, dict):
            _print_verify_summary(result, repo_id)
        else:
            _emit_json(result)
    except DualStateHubError as exc:
        _handle_error(exc)


@app.command("env")
def env_cmd(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Print environment and configuration details."""
    cfg = load_config()
    data = {
        "dualstate_hub_version": __version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "frozen": bool(getattr(sys, "frozen", False)),
        "endpoint": cfg.endpoint,
        "oci_endpoint": cfg.oci_endpoint,
        "hub_endpoint": cfg.hub_endpoint,
        "home_dir": str(cfg.home_dir),
        "cache_dir": str(cfg.cache_dir),
        "hub_cache_dir": str(cfg.hub_cache_dir),
        "offline": cfg.offline,
    }
    if json_output:
        _emit_json(data)
        return
    for key, val in data.items():
        typer.echo(f"{key}: {val}")


@app.command("version")
def version_cmd() -> None:
    """Print the dualstate_hub version."""
    typer.echo(f"dualstate-hub {__version__}")


def main() -> None:
    """Console script entry point."""
    try:
        app()
    except KeyboardInterrupt:
        typer.echo("Interrupted.", err=True)
        raise SystemExit(130) from None
