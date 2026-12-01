"""Compiler-only Hydra scaffold backed by canonical packaged recipe source."""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from hyperpod_recipes.recipe import RECIPES_DIR

_CONFIG_SOURCE = Path(__file__).resolve().parent / "compiler_config"


@contextmanager
def canonical_launcher_config_dir() -> Iterator[Path]:
    """Yield an isolated launcher config whose ``recipes`` group is recipes_src.

    The existing launcher expects a config root containing ``config.yaml``, a
    ``cluster`` group, and a ``recipes`` group. Only the first two are copied;
    ``recipes`` points at the canonical source packaged under
    ``hyperpod_recipes/recipes_src``. A copy fallback supports platforms where
    directory symlinks are unavailable, without publishing a second source tree.
    """
    if not (_CONFIG_SOURCE / "config.yaml").is_file():
        raise FileNotFoundError(f"Compiler launcher config is missing under '{_CONFIG_SOURCE}'.")

    with tempfile.TemporaryDirectory(prefix="hyperpod-recipes-compiler-config-") as temp_dir:
        root = Path(temp_dir)
        shutil.copy2(_CONFIG_SOURCE / "config.yaml", root / "config.yaml")
        shutil.copytree(_CONFIG_SOURCE / "cluster", root / "cluster")
        recipes = root / "recipes"
        try:
            os.symlink(Path(RECIPES_DIR).resolve(), recipes, target_is_directory=True)
        except OSError:
            shutil.copytree(RECIPES_DIR, recipes)
        yield root


__all__ = ["canonical_launcher_config_dir"]
