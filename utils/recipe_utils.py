import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional, Union

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

RECIPES_COLLECTION_DIR = Path(__file__).resolve().parent.parent / "recipes_collection"

_hydra_lock = threading.RLock()


@contextmanager
def hydra_compose_lock():
    """Serialize Hydra global state while allowing nested recipe composition."""

    with _hydra_lock:
        yield


def load_recipe_with_hydra(
    recipe_file_path: Union[str, Path],
    return_dict: bool = False,
    *,
    recipes_collection_dir: Optional[Path] = None,
) -> Any:
    """
    Load a recipe file using Hydra's compose API, resolving all defaults.

    Args:
        recipe_file_path: Path to the recipe file. Can be:
            - Relative path from recipes_collection/recipes/ (e.g., "fine-tuning/llama/recipe.yaml")
            - Full Path object
        return_dict: If True, returns dict instead of OmegaConf
        recipes_collection_dir: Optional config root containing ``config.yaml`` and
            the ``recipes`` group. Defaults to the package's legacy collection.

    Returns:
        Fully resolved recipe configuration as OmegaConf or dict
    """
    collection_dir = Path(recipes_collection_dir) if recipes_collection_dir is not None else RECIPES_COLLECTION_DIR
    if isinstance(recipe_file_path, Path):
        recipes_dir = collection_dir / "recipes"
        if recipe_file_path.is_absolute():
            relative_path = recipe_file_path.relative_to(recipes_dir)
        else:
            relative_path = recipe_file_path
        recipe_path_no_ext = str(relative_path).replace(".yaml", "").replace(".yml", "")
    else:
        recipe_path_no_ext = recipe_file_path.replace(".yaml", "").replace(".yml", "")

    hydra_config_searchpath = collection_dir / "recipes" / "fine-tuning"

    with _hydra_lock:
        try:
            GlobalHydra.instance().clear()

            with initialize_config_dir(version_base=None, config_dir=str(collection_dir.absolute())):
                searchpath_override = f"hydra.searchpath=[file://{hydra_config_searchpath}]"
                recipe_override = f"recipes={recipe_path_no_ext}"
                cfg = compose(config_name="config", overrides=[searchpath_override, recipe_override])

                if "recipes" in cfg and cfg.recipes is not None:
                    result = cfg.recipes
                else:
                    result = cfg

                if return_dict:
                    return OmegaConf.to_container(result, resolve=False, throw_on_missing=False)
                return result
        except Exception as e:
            raise RuntimeError(f"Failed to load recipe '{recipe_file_path}' with Hydra: {e}") from e
        finally:
            GlobalHydra.instance().clear()
