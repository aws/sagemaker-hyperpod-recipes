"""Resolve the Recipes distribution identity recorded in contract provenance."""

from __future__ import annotations

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from hyperpod_recipes.contracts.models import PackageIdentity

_DISTRIBUTION_NAME = "amzn-sagemaker-hyperpod-recipes-staging"


def _source_tree_version() -> str:
    """Read the project version when running directly from an uninstalled checkout."""

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    in_project_section = False
    for raw_line in pyproject.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("["):
            in_project_section = line == "[project]"
        elif in_project_section and line.startswith("version"):
            _, separator, value = line.partition("=")
            if separator:
                parsed = value.strip().strip('"').strip("'")
                if parsed:
                    return parsed
    raise RuntimeError(f"Could not read the project version from '{pyproject}'.")


@lru_cache(maxsize=1)
def recipes_package_identity() -> PackageIdentity:
    """Return the exact installed package version, with a source checkout fallback."""

    try:
        package_version = version(_DISTRIBUTION_NAME)
    except PackageNotFoundError:
        package_version = _source_tree_version()
    return PackageIdentity(
        distribution=_DISTRIBUTION_NAME,
        package_version=package_version,
    )
