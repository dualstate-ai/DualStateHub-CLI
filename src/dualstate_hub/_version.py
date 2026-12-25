"""Package version resolved from installed distribution metadata."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("dualstate-hub")
except PackageNotFoundError:
    __version__ = "0.4.0"
