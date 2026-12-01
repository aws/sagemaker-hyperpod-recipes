"""Adapt the existing SMTJ dry run launcher for recipe compilation.

The adapter writes ``launch.json`` in an isolated temporary directory, copies
its data into memory, and removes the directory before returning. The existing
launcher remains the source of truth for recipe and image metadata.
"""

from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, open_dict

from hyperpod_recipes import get_recipe
from hyperpod_recipes.compiler.api import CompileRecipeTargetRequest
from hyperpod_recipes.compiler.launcher_config import canonical_launcher_config_dir
from hyperpod_recipes.contracts import InvalidTarget, UnsupportedSource
from launcher.nemo.recipe_stages import SMTrainingGPURecipe
from utils.recipe_utils import hydra_compose_lock

_COMPILE_OUTPUT_URI = "s3://compile-only/output"
_COMPILE_TENSORBOARD_URI = "s3://compile-only/tensorboard"
_REQUIRED_LAUNCH_MAPPINGS = ("metadata", "recipe_override_parameters", "regional_parameters")


def _repo_root() -> Path:
    """Return the package root used to locate the existing SMTJ launcher."""

    return Path(__file__).resolve().parents[2]


def _temporary_parent(options: Mapping[str, Any]) -> str | None:
    """Validate and return an optional parent for temporary compiler data."""

    scratch_dir = options.get("scratch_dir")
    if scratch_dir is None:
        return None
    scratch_path = Path(str(scratch_dir)).expanduser().resolve()
    if not scratch_path.is_dir():
        raise InvalidTarget(f"options.scratch_dir is not a directory: {scratch_path}")
    return str(scratch_path)


def _launcher_instance_type(recipe_id: str) -> str:
    """Return the first recipe instance type in the launcher's native form."""

    try:
        recipe = get_recipe(recipe_id)
    except KeyError as exc:
        raise UnsupportedSource(f"Recipe '{recipe_id}' was not found in the packaged Git source.") from exc
    if not Path(recipe.path).name.startswith("verl-"):
        raise UnsupportedSource(f"Recipe '{recipe_id}' is not a VeRL recipe.", recipe_id=recipe_id)
    source = OmegaConf.to_container(recipe.config, resolve=False, enum_to_str=True)
    if not isinstance(source, dict):
        raise UnsupportedSource(f"VeRL recipe '{recipe_id}' must compose to a mapping.")
    instance_types = source.get("instance_types") or []
    if not instance_types or not isinstance(instance_types[0], str):
        raise UnsupportedSource(f"VeRL recipe '{recipe_id}' does not declare an instance type.")
    instance_type = instance_types[0]
    return instance_type[3:] if instance_type.startswith("ml.") else instance_type


def _compose_launcher_config(
    request: CompileRecipeTargetRequest,
    output_dir: Path,
    config_dir: Path,
):
    """Compose the existing SMTJ launcher for an isolated dry run."""

    recipe_name = Path(request.recipe_id).name.lower().replace("_", "-")[:53].rstrip("-")
    search_path = config_dir / "recipes" / "fine-tuning"
    overrides = [
        f"hydra.searchpath=[file://{search_path}]",
        f"recipes={request.recipe_id}",
        f"recipes.run.name={recipe_name}",
        f"base_results_dir={output_dir}",
        f"instance_type={_launcher_instance_type(request.recipe_id)}",
        "container=compile-image",
        "cluster=sm_jobs",
        "cluster_type=sm_jobs",
        "git.use_default=false",
        "git.entry_script=/app/src/train_hp.py",
        f"+cluster.sm_jobs_config.output_path={_COMPILE_OUTPUT_URI}",
        f"+cluster.sm_jobs_config.tensorboard_config.output_path={_COMPILE_TENSORBOARD_URI}",
        "+cluster.sm_jobs_config.tensorboard_config.container_logs_path=/opt/ml/output/tensorboard",
        "+env_vars.NEMO_LAUNCHER_DEBUG=1",
    ]
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="config", overrides=overrides, return_hydra_config=True)
    HydraConfig.instance().set_config(cfg)

    OmegaConf.set_struct(cfg, False)
    with open_dict(cfg):
        cfg.launch_json = True
        cfg.dry_run = True
        cfg._compiler_recipe_config_dir = str(config_dir)
        cfg.launcher_scripts_path = str(
            _repo_root() / "launcher" / "nemo" / "nemo_framework_launcher" / "launcher_scripts"
        )
        cfg.training = cfg.recipes
        if "hydra" in cfg:
            del cfg["hydra"]
    return cfg


def generate_smtj_launch_json(request: CompileRecipeTargetRequest) -> Dict[str, Any]:
    """Run the existing SMTJ launch-json path in an isolated compile directory."""

    temporary_parent = _temporary_parent(request.options)
    with tempfile.TemporaryDirectory(prefix="hyperpod-recipes-smtj-compile-", dir=temporary_parent) as temp_dir:
        output_dir = Path(temp_dir)
        try:
            with hydra_compose_lock(), canonical_launcher_config_dir() as config_dir:
                try:
                    cfg = _compose_launcher_config(request, output_dir, config_dir)
                    SMTrainingGPURecipe(cfg).run()
                finally:
                    GlobalHydra.instance().clear()
        except (InvalidTarget, UnsupportedSource):
            raise
        except Exception as exc:  # noqa: BLE001 - normalize the existing launcher boundary
            raise UnsupportedSource(
                f"Existing SMTJ launch.json generation failed for '{request.recipe_id}': {exc}",
                recipe_id=request.recipe_id,
            ) from exc

        launch_paths = list(output_dir.rglob("launch.json"))
        if len(launch_paths) != 1:
            raise InvalidTarget(
                f"Expected one SMTJ launch.json, found {len(launch_paths)} under the compile directory."
            )
        try:
            launch_json = json.loads(launch_paths[0].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise InvalidTarget("The existing SMTJ path produced an unreadable launch.json.") from exc

    if not isinstance(launch_json, dict):
        raise InvalidTarget("The existing SMTJ path produced a launch.json that is not an object.")
    for key in _REQUIRED_LAUNCH_MAPPINGS:
        if not isinstance(launch_json.get(key), dict):
            raise InvalidTarget(f"The existing SMTJ launch.json is missing mapping '{key}'.")
    if not isinstance(launch_json.get("training_recipe.yaml"), str) or not launch_json["training_recipe.yaml"].strip():
        raise InvalidTarget("The existing SMTJ launch.json is missing non-empty training_recipe.yaml content.")
    return copy.deepcopy(launch_json)


def launch_recipe_bindings(launch_json: Mapping[str, Any], override_names: Iterable[str]) -> Dict[str, list]:
    """Find exact ``{{name}}`` slots in the generated SMTJ recipe."""

    content = launch_json.get("training_recipe.yaml")
    try:
        recipe = OmegaConf.to_container(OmegaConf.create(content), resolve=False, enum_to_str=True)
    except Exception as exc:  # noqa: BLE001 - normalize parser failures at the compile boundary
        raise InvalidTarget("The existing SMTJ launch.json contains invalid training_recipe.yaml content.") from exc
    if not isinstance(recipe, dict):
        raise InvalidTarget("The existing SMTJ training_recipe.yaml must contain a mapping.")

    names = set(override_names)
    bindings: Dict[str, list] = {name: [] for name in names}

    def visit(value: Any, path: str = "") -> None:
        """Record matching placeholders while preserving their nested recipe paths."""

        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, f"{path}.{key}" if path else str(key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
        elif isinstance(value, str) and value.startswith("{{") and value.endswith("}}"):
            name = value[2:-2]
            if name in names:
                bindings[name].append(path)

    visit(recipe)
    return {name: sorted(paths) for name, paths in sorted(bindings.items()) if paths}


def image_family_from_uri(image_uri: str) -> str:
    """Recover the existing processor's VeRL family identity from its selected image."""

    if "megatron" in image_uri:
        return "verl-0.7.0-megatron"
    if "vllm012" in image_uri:
        return "verl-0.7.0-vllm012"
    if "tf58" in image_uri:
        return "verl-0.7.0-tf58"
    if "hyperpod-recipes-verl-0-9-0" in image_uri:
        return "verl-0.9.0"
    if "hyperpod-recipes-verl-0-7-0" in image_uri:
        return "verl-0.7.0"
    if "/hyperpod-recipes:" in image_uri:
        return "verl"
    raise InvalidTarget(f"Cannot identify the VeRL image family from generated SMTJ image '{image_uri}'.")
