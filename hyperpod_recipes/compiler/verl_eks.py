"""Compile VeRL EKS targets through the existing dry run launch path.

This module uses the current Hydra composition and Helm chart rendering during
onboarding, then stores parameterized Kubernetes resources in the compiled
target. The ConfigMap is synchronized with the shared OmegaConf-resolved
parameterized configuration, so runtime binding needs neither Hydra, Helm, nor
VeRL configuration paths.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple

import yaml
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, open_dict

from hyperpod_recipes.compiler.api import CompileRecipeTargetRequest, _register_compiler
from hyperpod_recipes.compiler.launcher_config import canonical_launcher_config_dir
from hyperpod_recipes.compiler.verl import (
    _IMAGE_STAGES,
    _base_target_artifact,
    _collect_source_facts,
    _deep_merge,
    _output_contract,
    _recipe_parameter_contract,
)
from hyperpod_recipes.contracts import (
    CompiledRecipeTarget,
    InvalidTarget,
    Provenance,
    RecipeFamily,
    RecipeIdentity,
    TargetIdentity,
    TargetKind,
    UnsupportedSource,
    recipes_package_identity,
    sha256_digest,
)
from launcher.nemo.recipe_stages import SMTrainingGPURecipe
from utils.recipe_utils import hydra_compose_lock
from utils.template_utils import remove_quotes_from_scalar_params

_STORAGE_CLAIM_SENTINEL = "compile-storage-claim"
_STORAGE_MOUNT_SENTINEL = "/compile-storage-mount"
_COMPILE_NAMESPACE = "compile-namespace"
_YAML_PLACEHOLDER_PATTERN = re.compile(r"\{\{[^{}]+\}\}")
_YAML_PLACEHOLDER_SENTINEL_PREFIX = "__HYPERPOD_RECIPE_PLACEHOLDER_"


def _repo_root() -> Path:
    """Return the package root used to locate the existing EKS launcher."""

    return Path(__file__).resolve().parents[2]


def _select_eks_image(regional: Mapping[str, Any], image_stage: str, region: str) -> str:
    """Select the declared EKS image for one stage and Region."""

    if image_stage not in _IMAGE_STAGES:
        raise InvalidTarget(
            f"image_stage must be one of {sorted(_IMAGE_STAGES)}, not '{image_stage}'.",
            image_stage=image_stage,
        )
    image = ((regional.get("hp_eks_regional_ecr_uri") or {}).get(image_stage) or {}).get(region)
    if not image:
        raise InvalidTarget(
            f"No VeRL EKS image is declared for stage '{image_stage}' in region '{region}'.",
            image_stage=image_stage,
            region=region,
        )
    return image


def _resolve_helm(helm_path: Optional[str]) -> Path:
    """Resolve an executable named Helm without rejecting versioned symlink targets."""

    if helm_path:
        requested = Path(helm_path).expanduser()
    else:
        resolved = shutil.which("helm")
        requested = Path(resolved) if resolved else None
    if requested is None:
        raise InvalidTarget(
            "VeRL EKS compilation requires a Helm executable. Install the package's compile time tool "
            "dependency or pass options.helm_path; the compiled record itself does not require Helm."
        )
    if requested.name != "helm":
        raise InvalidTarget("options.helm_path must point to an executable named 'helm'.")
    candidate = Path(os.path.abspath(requested))
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise InvalidTarget(
            "VeRL EKS compilation requires a Helm executable. Install the package's compile time tool "
            "dependency or pass options.helm_path; the compiled record itself does not require Helm."
        )
    return candidate


def _helm_version(helm: Path) -> str:
    """Return the reported Helm version or normalize version-command failures."""

    try:
        version = subprocess.run(
            [str(helm), "version", "--short"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        raise InvalidTarget(f"Could not execute Helm at '{helm}': {detail}") from exc
    if not version:
        raise InvalidTarget(f"Could not determine the Helm version at '{helm}': command returned no output.")
    return version


@contextmanager
def _helm_on_path(helm: Path) -> Iterator[None]:
    """Expose Helm with an empty Kubernetes config only during compilation."""

    original_path = os.environ.get("PATH", "")
    original_kubeconfig = os.environ.get("KUBECONFIG")
    with tempfile.NamedTemporaryFile(mode="w", prefix="hyperpod-recipes-kubeconfig-", delete=True) as kubeconfig:
        kubeconfig.write(
            "apiVersion: v1\nkind: Config\nclusters: []\ncontexts: []\ncurrent-context: ''\npreferences: {}\nusers: []\n"
        )
        kubeconfig.flush()
        os.chmod(kubeconfig.name, 0o600)
        os.environ["PATH"] = f"{helm.parent}{os.pathsep}{original_path}"
        os.environ["KUBECONFIG"] = kubeconfig.name
        try:
            yield
        finally:
            os.environ["PATH"] = original_path
            if original_kubeconfig is None:
                os.environ.pop("KUBECONFIG", None)
            else:
                os.environ["KUBECONFIG"] = original_kubeconfig


def _compose_launcher_config(
    request: CompileRecipeTargetRequest,
    output_dir: Path,
    image_uri: str,
    instance_type: str,
    config_dir: Path,
):
    """Compose the existing launcher configuration for an isolated dry run."""

    search_path = config_dir / "recipes" / "fine-tuning"
    overrides = [
        f"hydra.searchpath=[file://{search_path}]",
        f"recipes={request.recipe_id}",
        f"base_results_dir={output_dir}",
        f"instance_type={instance_type}",
        "container=compile-image",
        "cluster=k8s",
        "cluster_type=k8s",
        "git.use_default=false",
    ]
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="config", overrides=overrides, return_hydra_config=True)
    HydraConfig.instance().set_config(cfg)

    OmegaConf.set_struct(cfg, False)
    with open_dict(cfg):
        cfg.container = image_uri
        cfg.launch_json = True
        cfg.dry_run = True
        cfg._compiler_recipe_config_dir = str(config_dir)
        cfg.launcher_scripts_path = str(
            _repo_root() / "launcher" / "nemo" / "nemo_framework_launcher" / "launcher_scripts"
        )
        cfg.cluster.namespace = _COMPILE_NAMESPACE
        cfg.cluster.persistent_volume_claims = [
            {
                "claimName": _STORAGE_CLAIM_SENTINEL,
                "mountPath": _STORAGE_MOUNT_SENTINEL,
            }
        ]
        cfg.cluster.use_hyperpod_pytorch_job = True
        cfg.training = cfg.recipes
        if cfg.training.get("model") is None:
            cfg.training.model = {"ub_tp_comm_overlap": False}
        if "hydra" in cfg:
            del cfg["hydra"]
    return cfg


def _parameterize_resource(content: str) -> str:
    """Replace compile sentinels with runtime storage placeholders."""

    return (
        content.replace(_STORAGE_CLAIM_SENTINEL, "{{storage_claim_name}}")
        .replace(_STORAGE_MOUNT_SENTINEL, "{{storage_mount_path}}")
        .replace(_COMPILE_NAMESPACE, "{{namespace}}")
    )


def _yaml_safe_placeholders(content: str) -> Tuple[str, Dict[str, str]]:
    """Replace template tokens with plain scalar sentinels before parsing YAML."""

    if _YAML_PLACEHOLDER_SENTINEL_PREFIX in content:
        raise InvalidTarget("A rendered EKS resource contains the compiler's reserved placeholder sentinel.")
    token_to_sentinel: Dict[str, str] = {}

    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        sentinel = token_to_sentinel.get(token)
        if sentinel is None:
            sentinel = f"{_YAML_PLACEHOLDER_SENTINEL_PREFIX}{len(token_to_sentinel)}__"
            token_to_sentinel[token] = sentinel
        return sentinel

    normalized = _YAML_PLACEHOLDER_PATTERN.sub(replace, content)
    return normalized, {sentinel: token for token, sentinel in token_to_sentinel.items()}


def _restore_placeholders(content: str, sentinels: Mapping[str, str]) -> str:
    """Restore template tokens after the parsed resource is serialized."""

    for sentinel, token in sentinels.items():
        content = content.replace(sentinel, token)
    return content


def _configuration_yaml(
    configuration: Mapping[str, Any],
    parameter_definitions: Mapping[str, Mapping[str, Any]],
) -> str:
    """Serialize one parameterized configuration with typed scalar tokens unquoted."""

    content = OmegaConf.to_yaml(
        OmegaConf.create(dict(configuration)),
        resolve=False,
        sort_keys=False,
    )
    return remove_quotes_from_scalar_params(content, dict(parameter_definitions))


def _replace_config_map_configuration(
    content: str,
    configuration: Mapping[str, Any],
    parameter_definitions: Mapping[str, Mapping[str, Any]],
) -> Optional[str]:
    """Replace a VeRL configuration ConfigMap, or return ``None`` for another resource."""

    normalized, sentinels = _yaml_safe_placeholders(content)
    try:
        resource = yaml.safe_load(normalized)
    except yaml.YAMLError as exc:
        raise InvalidTarget("A rendered EKS resource is not valid YAML.") from exc
    if not isinstance(resource, dict) or resource.get("kind") != "ConfigMap":
        return None

    data = resource.get("data")
    if not isinstance(data, dict) or "verl_config.yaml" not in data:
        return None
    full_document = data.get("config.yaml")
    if not isinstance(full_document, str) or not full_document.strip():
        raise InvalidTarget("The rendered VeRL ConfigMap has no embedded config.yaml.")

    try:
        named_configs = yaml.safe_load(full_document)
    except yaml.YAMLError as exc:
        raise InvalidTarget("The rendered VeRL ConfigMap contains invalid config.yaml data.") from exc
    if not isinstance(named_configs, dict) or not named_configs:
        raise InvalidTarget("The rendered VeRL ConfigMap config.yaml must contain exactly one named recipe.")

    recipe_file_name, recipe_file_value = next(iter(named_configs.items()))
    if len(named_configs) > 1 and recipe_file_value in ("", None):
        # The HyperPodPyTorchJob chart renders config.yaml as an empty "<recipe>_hydra.yaml" key followed by
        # the recipe's own top-level keys, which is the layout the training container reads.
        config_document = yaml.safe_dump({recipe_file_name: ""}, sort_keys=False) + _configuration_yaml(
            configuration, parameter_definitions
        )
    elif len(named_configs) == 1:
        # The RayJob chart nests the recipe under its file name.
        named_configs[recipe_file_name] = _configuration_yaml(configuration, parameter_definitions)
        config_document = yaml.safe_dump(named_configs, sort_keys=False)
    else:
        raise InvalidTarget("The rendered VeRL ConfigMap config.yaml must contain exactly one named recipe.")
    training_configuration = configuration.get("training_config")
    if not isinstance(training_configuration, Mapping):
        raise InvalidTarget("The resolved parameterized VeRL configuration has no training_config mapping.")

    data["config.yaml"] = config_document
    data["verl_config.yaml"] = _configuration_yaml(training_configuration, parameter_definitions)
    serialized = _restore_placeholders("---\n" + yaml.safe_dump(resource, sort_keys=False), sentinels)
    return remove_quotes_from_scalar_params(serialized, dict(parameter_definitions))


def _resource_kind(content: str) -> str:
    """Read the Kubernetes kind from one rendered resource document."""

    match = re.search(r"(?m)^kind:\s*([^\s#]+)", content)
    if not match:
        raise InvalidTarget("A rendered EKS resource does not declare a Kubernetes kind.")
    return match.group(1)


def _render_launch_json(
    request: CompileRecipeTargetRequest,
    image_uri: str,
    instance_type: str,
    helm: Path,
) -> Tuple[Dict[str, Any], str]:
    """Render one EKS launch projection and return its in-memory data and path."""

    scratch_dir = request.options.get("scratch_dir")
    if scratch_dir is not None:
        scratch_path = Path(str(scratch_dir)).expanduser().resolve()
        if not scratch_path.is_dir():
            raise InvalidTarget(f"options.scratch_dir is not a directory: {scratch_path}")
        temporary_parent = str(scratch_path)
    else:
        temporary_parent = None

    with tempfile.TemporaryDirectory(prefix="hyperpod-recipes-eks-compile-", dir=temporary_parent) as temp_dir:
        output_dir = Path(temp_dir)
        try:
            with canonical_launcher_config_dir() as config_dir:
                try:
                    cfg = _compose_launcher_config(
                        request,
                        output_dir,
                        image_uri,
                        instance_type,
                        config_dir,
                    )
                    SMTrainingGPURecipe(cfg).run()
                finally:
                    GlobalHydra.instance().clear()
        except (InvalidTarget, UnsupportedSource):
            raise
        except Exception as exc:  # noqa: BLE001 - normalize the existing launcher boundary
            raise UnsupportedSource(
                f"Existing EKS launch.json generation failed for '{request.recipe_id}': {exc}",
                recipe_id=request.recipe_id,
            ) from exc

        launch_paths = list(output_dir.rglob("launch.json"))
        if len(launch_paths) != 1:
            raise InvalidTarget(f"Expected one EKS launch.json, found {len(launch_paths)} under the compile directory.")
        try:
            launch_json = json.loads(launch_paths[0].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise InvalidTarget("The existing EKS path produced an unreadable launch.json.") from exc
        return launch_json, str(launch_paths[0].relative_to(output_dir))


def _compile_verl_eks(request: CompileRecipeTargetRequest) -> CompiledRecipeTarget:
    """Compile one VeRL recipe into ordered parameterized EKS resources."""

    image_stage = request.options.get("image_stage")
    if not isinstance(image_stage, str) or image_stage not in _IMAGE_STAGES:
        raise InvalidTarget(
            f"VeRL EKS compilation requires options.image_stage one of {sorted(_IMAGE_STAGES)}.",
            image_stage=image_stage,
        )
    instance_type = request.options.get("instance_type")
    if not isinstance(instance_type, str) or not instance_type:
        raise InvalidTarget("VeRL EKS compilation requires options.instance_type from the recipe's declared choices.")

    facts = _collect_source_facts(request, platform="k8s")
    image_uri = _select_eks_image(facts.regional, image_stage, request.region)

    if instance_type not in facts.metadata.get("InstanceTypes", []):
        raise InvalidTarget(
            f"Instance type '{instance_type}' is not declared by recipe '{request.recipe_id}'.",
            instance_type=instance_type,
            supported=facts.metadata.get("InstanceTypes", []),
        )

    helm = _resolve_helm(request.options.get("helm_path"))
    with hydra_compose_lock(), _helm_on_path(helm):
        helm_version = _helm_version(helm)
        launch_json, generated_path = _render_launch_json(request, image_uri, instance_type, helm)

    resource_files = []
    configuration_maps = 0
    for name, content in launch_json.items():
        if not name.endswith((".yaml", ".yml")) or not isinstance(content, str):
            continue
        kind = _resource_kind(content)
        parameterized = content
        if kind == "ConfigMap":
            replacement = _replace_config_map_configuration(
                parameterized,
                facts.static_config,
                facts.parameter_definitions,
            )
            if replacement is not None:
                parameterized = replacement
                configuration_maps += 1
        parameterized = _parameterize_resource(parameterized)
        resource_files.append(
            {
                "name": name,
                "kind": kind,
                "content": parameterized,
                "digest": sha256_digest(parameterized),
            }
        )
    resource_files.sort(key=lambda resource: (resource["name"] == "training.yaml", resource["name"]))
    if not resource_files:
        raise InvalidTarget("EKS launch generation produced no Kubernetes resource files.")
    if configuration_maps != 1:
        raise InvalidTarget(f"Expected one VeRL configuration ConfigMap, found {configuration_maps}.")

    workload_type = "RayJob" if facts.source_config.get("ray_cluster") is not None else "HyperPodPyTorchJob"
    if resource_files[-1]["kind"] != workload_type:
        raise InvalidTarget(
            f"Expected primary EKS workload kind '{workload_type}', found '{resource_files[-1]['kind']}'."
        )

    parameter_contract = _recipe_parameter_contract(
        facts.parameter_definitions,
        facts.parameter_paths,
    )
    target_artifact = _base_target_artifact(facts)
    target_artifact.update(
        {
            "workload_type": workload_type,
            "resource_files": resource_files,
            "resource_order": [resource["name"] for resource in resource_files],
            "resource_kinds": [resource["kind"] for resource in resource_files],
        }
    )

    source_digest = sha256_digest(facts.source_config)
    return CompiledRecipeTarget(
        recipe=RecipeIdentity(
            id=request.recipe_id,
            family=RecipeFamily.VERL,
            version=facts.version,
            source_path=facts.source_path,
            source_revision=request.source_revision,
            source_digest=source_digest,
        ),
        target=TargetIdentity(
            kind=TargetKind.HYPERPOD_EKS,
            region=request.region,
            image_or_service_identity={
                "image_family": facts.image_family,
                "image_stage": image_stage,
                "image_uri": image_uri,
                "instance_type": instance_type,
            },
        ),
        static_configuration=facts.static_config,
        recipe_parameter_contract=parameter_contract,
        output_contract=_output_contract(
            _deep_merge(facts.source_config, request.static_values),
            facts.peft,
        ),
        target_artifact=target_artifact,
        provenance=Provenance(
            source="git",
            source_revision=request.source_revision,
            source_digest=source_digest,
            generator="hyperpod_recipes.compiler.verl_eks",
            purpose="compile VeRL for HyperPod EKS",
            producer=recipes_package_identity(),
            content_digests={
                "raw_source": sha256_digest(facts.raw_content),
                "composed_source": source_digest,
                "static_configuration": sha256_digest(facts.static_config),
                "recipe_parameter_contract": sha256_digest(parameter_contract),
                "regional_metadata": sha256_digest(facts.regional),
                "helm_binary": sha256_digest(helm.read_bytes()),
                "target_artifact": sha256_digest(target_artifact),
            },
            details={
                "packaged_recipe_path": facts.source_path,
                "parity_source": "launcher.nemo.recipe_stages.SMTrainingGPURecipe",
                "generated_launch_path": generated_path,
                "helm_version": helm_version,
            },
        ),
    )


_register_compiler(TargetKind.HYPERPOD_EKS, _compile_verl_eks)
