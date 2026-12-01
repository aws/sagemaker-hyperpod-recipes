"""Compile VeRL recipes into target independent contracts and SMTJ targets.

Shared source processing inserts processor placeholders before resolving
OmegaConf, so every linked setting carries the same symbolic value and runtime
consumers need no VeRL configuration knowledge. Serverful SMTJ compilation
still reads the ``launch.json`` produced by the existing dry run launcher.
EKS and serverless wrappers consume the same parameterized configuration. No
compiler helper uploads or submits a workload.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from omegaconf import OmegaConf

from hyperpod_recipes import get_recipe
from hyperpod_recipes.compiler.api import CompileRecipeTargetRequest, _register_compiler
from hyperpod_recipes.compiler.launcher_config import canonical_launcher_config_dir
from hyperpod_recipes.compiler.verl_smtj_launch import (
    generate_smtj_launch_json,
    image_family_from_uri,
)
from hyperpod_recipes.contracts import (
    CompiledRecipeTarget,
    InvalidTarget,
    OutputArtifactSpec,
    OutputContract,
    Provenance,
    RecipeFamily,
    RecipeIdentity,
    RecipeParameterContract,
    RecipeParameterSpec,
    TargetIdentity,
    TargetKind,
    UnsupportedSource,
    recipes_package_identity,
    sha256_digest,
)
from launcher.recipe_templatization.verl.verl_recipe_template_processor import (
    VerlRecipeTemplateProcessor,
)

_IMAGE_STAGES = {"beta", "gamma", "prod"}
_SUPPORTED_TECHNIQUES = {"SFT", "DPO", "RLVR", "RLAIF"}
_ALLOWED_OMEGACONF_RESOLVERS = frozenset({"oc.select"})
_OMEGACONF_RESOLVER_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_.-]*):")


def _repo_root() -> Path:
    """Return the package root used to locate existing VeRL processors."""

    return Path(__file__).resolve().parents[2]


def _plain_config(config: Any, *, resolve: bool = False) -> Dict[str, Any]:
    """Convert OmegaConf data to a plain mapping with optional resolution."""

    plain = OmegaConf.to_container(config, resolve=resolve, enum_to_str=True)
    if not isinstance(plain, dict):
        raise UnsupportedSource("A VeRL recipe must compose to a mapping.")
    return plain


def _load_source(recipe_id: str) -> Tuple[Any, Dict[str, Any], str]:
    """Load one packaged VeRL recipe with composed data and source text."""

    try:
        recipe = get_recipe(recipe_id)
    except KeyError as exc:
        raise UnsupportedSource(f"Recipe '{recipe_id}' was not found in the packaged Git source.") from exc

    if not Path(recipe.path).name.startswith("verl-"):
        raise UnsupportedSource(
            f"Recipe '{recipe_id}' is not a VeRL recipe.",
            recipe_id=recipe_id,
        )
    raw_content = Path(recipe.path).read_text(encoding="utf-8")
    return recipe, _plain_config(recipe.config, resolve=False), raw_content


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Apply static onboarding values without resolving deferred expressions."""

    merged = OmegaConf.merge(
        OmegaConf.create(copy.deepcopy(dict(base))), OmegaConf.create(copy.deepcopy(dict(override)))
    )
    return _plain_config(merged, resolve=False)


def _recipe_version(source_config: Mapping[str, Any], recipe_id: str) -> str:
    """Return the declared VeRL version or reject incomplete source metadata."""

    value = source_config.get("version")
    if value is None or (isinstance(value, str) and not value.strip()):
        raise UnsupportedSource(
            f"VeRL recipe '{recipe_id}' does not declare version.",
            recipe_id=recipe_id,
        )
    return str(value)


def _recipe_parameter_contract(
    parameter_definitions: Mapping[str, Mapping[str, Any]],
    parameter_paths: Mapping[str, Iterable[str]],
) -> RecipeParameterContract:
    """Combine processor metadata with parameter paths present in this recipe."""

    parameters = {}
    for name in sorted(parameter_definitions):
        metadata = copy.deepcopy(dict(parameter_definitions[name]))
        metadata["recipe_paths"] = tuple(sorted(parameter_paths.get(name, ())))
        parameters[name] = RecipeParameterSpec.model_validate(metadata)
    return RecipeParameterContract(parameters=parameters)


def _recipe_parameter_paths(
    processor: Any,
    parameter_names: Iterable[str],
    source_config: Mapping[str, Any],
) -> Dict[str, list]:
    """Map each processor parameter to its direct template paths in this recipe."""

    names = set(parameter_names)
    paths_by_name: Dict[str, list] = {name: [] for name in names}
    flattened = processor.flatten_template(processor.matched_template, "all")
    for path, value in flattened.items():
        if not isinstance(value, str) or not value.startswith("{{") or not value.endswith("}}"):
            continue
        name = value[2:-2]
        if name in names and processor._path_in_recipe(source_config, path):
            paths_by_name[name].append(path)
    return {name: sorted(paths) for name, paths in sorted(paths_by_name.items())}


def _paths_containing_parameter_placeholders(
    configuration: Mapping[str, Any],
    parameter_names: Iterable[str],
    *,
    recipe_id: str,
) -> Dict[str, list]:
    """Return every final path containing one complete known placeholder value."""

    names = tuple(sorted(set(parameter_names)))
    paths_by_name: Dict[str, list] = {name: [] for name in names}
    embedded = []

    def visit(value: Any, path: str = "") -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                visit(item, f"{path}.{key}" if path else str(key))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
        elif isinstance(value, str):
            for name in names:
                token = f"{{{{{name}}}}}"
                if token not in value:
                    continue
                if value != token:
                    embedded.append(f"{name}:{path}")
                paths_by_name[name].append(path)

    visit(configuration)
    if embedded:
        raise UnsupportedSource(
            f"VeRL parameter propagation embedded placeholders inside string values for '{recipe_id}'.",
            recipe_id=recipe_id,
            embedded_placeholders=sorted(embedded),
        )
    return {name: sorted(set(paths)) for name, paths in paths_by_name.items()}


def _unresolved_omegaconf_paths(configuration: Mapping[str, Any]) -> list:
    """Return paths whose final value still contains an OmegaConf interpolation."""

    unresolved = []

    def visit(value: Any, path: str = "") -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                visit(item, f"{path}.{key}" if path else str(key))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
        elif isinstance(value, str) and "${" in value:
            unresolved.append(path)

    visit(configuration)
    return sorted(unresolved)


def _unsupported_omegaconf_resolvers(configuration: Mapping[str, Any]) -> list:
    """Return unsupported resolver names and paths without evaluating them."""

    unsupported = []

    def visit(value: Any, path: str = "") -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                visit(item, f"{path}.{key}" if path else str(key))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
        elif isinstance(value, str):
            for resolver in _OMEGACONF_RESOLVER_PATTERN.findall(value):
                if resolver not in _ALLOWED_OMEGACONF_RESOLVERS:
                    unsupported.append(f"{resolver}:{path}")

    visit(configuration)
    return sorted(set(unsupported))


def _resolve_omegaconf_configuration(
    configuration: Mapping[str, Any],
    *,
    recipe_id: str,
) -> Dict[str, Any]:
    """Resolve one parameterized recipe without permitting arbitrary resolvers."""

    unsupported_resolvers = _unsupported_omegaconf_resolvers(configuration)
    if unsupported_resolvers:
        raise UnsupportedSource(
            f"VeRL parameter propagation found unsupported OmegaConf resolvers for '{recipe_id}'.",
            recipe_id=recipe_id,
            unsupported_resolvers=unsupported_resolvers,
        )
    try:
        wrapped = OmegaConf.create({"recipes": configuration})
        resolved_root = _plain_config(wrapped, resolve=True)
    except Exception as exc:  # noqa: BLE001 - normalize the OmegaConf boundary
        raise UnsupportedSource(
            f"VeRL parameter propagation failed for '{recipe_id}': {exc}",
            recipe_id=recipe_id,
        ) from exc

    resolved = resolved_root.get("recipes")
    if not isinstance(resolved, dict):
        raise UnsupportedSource(
            f"VeRL parameter propagation produced a non-mapping recipe for '{recipe_id}'.",
            recipe_id=recipe_id,
        )
    unresolved = _unresolved_omegaconf_paths(resolved)
    if unresolved:
        raise UnsupportedSource(
            f"VeRL parameter propagation left unresolved OmegaConf values for '{recipe_id}'.",
            recipe_id=recipe_id,
            unresolved_paths=unresolved,
        )
    return resolved


def _resolved_parameterized_configuration(
    parameterized_source: Mapping[str, Any],
    static_values: Mapping[str, Any],
    parameter_names: Iterable[str],
    *,
    recipe_id: str,
) -> Tuple[Dict[str, Any], Dict[str, list]]:
    """Propagate parameter paths, then apply and resolve fixed onboarding values."""

    names = tuple(sorted(set(parameter_names)))
    symbolic = _resolve_omegaconf_configuration(parameterized_source, recipe_id=recipe_id)
    parameter_paths = _paths_containing_parameter_placeholders(
        symbolic,
        names,
        recipe_id=recipe_id,
    )

    if static_values:
        try:
            merged = _deep_merge(parameterized_source, static_values)
        except Exception as exc:  # noqa: BLE001 - normalize the OmegaConf merge boundary
            raise UnsupportedSource(
                f"VeRL static value merge failed for '{recipe_id}': {exc}",
                recipe_id=recipe_id,
            ) from exc
        resolved = _resolve_omegaconf_configuration(merged, recipe_id=recipe_id)
        final_paths = _paths_containing_parameter_placeholders(
            resolved,
            names,
            recipe_id=recipe_id,
        )
        parameter_paths = {
            name: sorted(set(parameter_paths.get(name, ())) | set(final_paths.get(name, ()))) for name in names
        }
    else:
        resolved = symbolic

    return resolved, parameter_paths


def _output_contract(config: Mapping[str, Any], peft: Optional[str]) -> OutputContract:
    """Describe model artifacts produced by the selected VeRL save settings."""

    training = config.get("training_config") or {}
    trainer = training.get("trainer") or {}
    actor_rollout_ref = training.get("actor_rollout_ref") or {}
    model = actor_rollout_ref.get("model") or training.get("model") or {}
    output_path = trainer.get("default_local_dir") or "/opt/ml/model"

    merge_lora = bool(trainer.get("merge_lora_on_final_save", False))
    save_lora = bool(model.get("is_saving_checkpoint_in_lora", False))
    if peft == "LoRA" and not merge_lora:
        profile = "lora_adapter"
        artifact_kind = "adapter"
    else:
        profile = "huggingface_model"
        artifact_kind = "huggingface_model"

    artifacts = [
        OutputArtifactSpec(
            name="model",
            kind=artifact_kind,
            source_path=str(output_path),
            description="Primary model artifact written to the SageMaker model directory.",
        )
    ]
    if save_lora and artifact_kind != "adapter":
        artifacts.append(
            OutputArtifactSpec(
                name="adapter_checkpoint",
                kind="adapter",
                source_path=str(output_path),
                required=False,
                description="LoRA checkpoint retained in addition to the merged model when the trainer emits it.",
            )
        )
    return OutputContract(
        profile=profile,
        artifacts=tuple(artifacts),
        consumable_model=True,
    )


@dataclass(frozen=True)
class _VerlSourceFacts:
    """Collect source facts shared by all VeRL target compilers."""

    recipe: Any
    version: str
    source_config: Dict[str, Any]
    static_config: Dict[str, Any]
    raw_content: str
    metadata: Dict[str, Any]
    parameter_definitions: Dict[str, Any]
    parameter_paths: Dict[str, list]
    regional: Dict[str, Any]
    image_family: str
    technique: str
    peft: Optional[str]
    training_form: str
    algorithm: str
    template_key: str
    source_path: str


def _build_source_facts(
    request: CompileRecipeTargetRequest,
    *,
    recipe: Any,
    source_config: Dict[str, Any],
    static_config: Mapping[str, Any],
    raw_content: str,
    metadata: Mapping[str, Any],
    parameter_definitions: Mapping[str, Any],
    parameter_paths: Mapping[str, list],
    regional: Mapping[str, Any],
    image_family: str,
    algorithm: str,
) -> _VerlSourceFacts:
    """Normalize processor output into facts shared by target compilers."""

    version = _recipe_version(source_config, request.recipe_id)
    technique = metadata.get("CustomizationTechnique")
    if technique not in _SUPPORTED_TECHNIQUES:
        raise UnsupportedSource(
            f"VeRL technique '{technique}' is outside this implementation's supported set.",
            recipe_id=request.recipe_id,
            technique=technique,
        )

    peft = metadata.get("Peft")
    training_form = "lora" if peft == "LoRA" else "full_rank"
    template_key = algorithm
    if algorithm == "grpo":
        template_key = f"grpo_{str(technique).lower()}"
    if training_form == "full_rank":
        template_key += "_fft"

    return _VerlSourceFacts(
        recipe=recipe,
        version=version,
        source_config=source_config,
        static_config=copy.deepcopy(dict(static_config)),
        raw_content=raw_content,
        metadata=copy.deepcopy(dict(metadata)),
        parameter_definitions=copy.deepcopy(dict(parameter_definitions)),
        parameter_paths=copy.deepcopy(dict(parameter_paths)),
        regional=copy.deepcopy(dict(regional)),
        image_family=image_family,
        technique=str(technique),
        peft=peft,
        training_form=training_form,
        algorithm=str(algorithm),
        template_key=template_key,
        source_path=f"{request.recipe_id}.yaml",
    )


def _collect_source_facts(request: CompileRecipeTargetRequest, platform: str) -> _VerlSourceFacts:
    """Run the existing VeRL processor and collect source facts for a platform."""

    recipe, source_config, raw_content = _load_source(request.recipe_id)
    try:
        with canonical_launcher_config_dir() as config_dir:
            processor = VerlRecipeTemplateProcessor(
                staging_cfg=copy.deepcopy(source_config),
                template_path=str(
                    _repo_root()
                    / "launcher"
                    / "recipe_templatization"
                    / "verl"
                    / "verl_recipe_template_parameters.json"
                ),
                platform=platform,
                recipes_collection_dir=config_dir,
            )
            parameterized_source = processor.process_recipe(recipe_file_path=request.recipe_id)
            additional_data = processor.get_additional_data(request.recipe_id)
    except (AssertionError, KeyError, OSError, TypeError, ValueError) as exc:
        raise UnsupportedSource(
            f"VeRL source classification failed for '{request.recipe_id}': {exc}",
            recipe_id=request.recipe_id,
        ) from exc
    if not additional_data:
        raise UnsupportedSource(
            f"VeRL recipe '{request.recipe_id}' has no {platform} target metadata.",
            recipe_id=request.recipe_id,
            platform=platform,
        )

    try:
        metadata, parameter_definitions, regional = additional_data
    except (TypeError, ValueError) as exc:
        raise UnsupportedSource(
            f"VeRL source classification failed for '{request.recipe_id}': {exc}",
            recipe_id=request.recipe_id,
        ) from exc
    if not all(isinstance(value, Mapping) for value in (metadata, parameter_definitions, regional)):
        raise UnsupportedSource(
            f"VeRL processor returned non-mapping target metadata for '{request.recipe_id}'.",
            recipe_id=request.recipe_id,
        )
    static_config, parameter_paths = _resolved_parameterized_configuration(
        _plain_config(OmegaConf.create(parameterized_source), resolve=False),
        request.static_values,
        parameter_definitions,
        recipe_id=request.recipe_id,
    )
    return _build_source_facts(
        request,
        recipe=recipe,
        source_config=source_config,
        static_config=static_config,
        raw_content=raw_content,
        metadata=metadata,
        parameter_definitions=parameter_definitions,
        parameter_paths=parameter_paths,
        regional=regional,
        image_family=str(processor._verl_regional_key),
        algorithm=str(processor.algorithm_type),
    )


def _collect_smtj_launch_facts(
    request: CompileRecipeTargetRequest,
    launch_json: Mapping[str, Any],
    image_uri: str,
) -> _VerlSourceFacts:
    """Combine existing SMTJ launch output with normalized VeRL source facts."""

    source_facts = _collect_source_facts(request, platform="sm_jobs")
    metadata = launch_json["metadata"]
    parameter_definitions = source_facts.parameter_definitions
    technique = metadata.get("CustomizationTechnique")
    algorithm_by_technique = {"SFT": "sft", "DPO": "dpo", "RLVR": "grpo", "RLAIF": "grpo"}
    algorithm = algorithm_by_technique.get(technique)
    if algorithm is None:
        raise UnsupportedSource(
            f"Existing SMTJ launch.json has unsupported VeRL technique '{technique}'.",
            recipe_id=request.recipe_id,
        )
    return _build_source_facts(
        request,
        recipe=source_facts.recipe,
        source_config=source_facts.source_config,
        static_config=source_facts.static_config,
        raw_content=source_facts.raw_content,
        metadata=metadata,
        parameter_definitions=parameter_definitions,
        parameter_paths=source_facts.parameter_paths,
        regional=launch_json["regional_parameters"],
        image_family=image_family_from_uri(image_uri),
        algorithm=algorithm,
    )


def _base_target_artifact(facts: _VerlSourceFacts) -> Dict[str, Any]:
    """Return target facts common to every compiled VeRL execution path."""

    return {
        "algorithm": facts.algorithm,
        "customization_technique": facts.technique,
        "training_form": facts.training_form,
        "template_key": facts.template_key,
        "jumpstart_model_id": facts.metadata.get("Model_ID"),
        "instance_types": facts.metadata.get("InstanceTypes", []),
        "instance_count": facts.metadata.get("InstanceCount"),
        "sequence_length": facts.metadata.get("SequenceLength"),
        "serverless_metering_type": facts.metadata.get("ServerlessMeteringType"),
        "entrypoint": (
            "verl.trainer.sft_trainer"
            if facts.algorithm == "sft"
            else "verl.trainer.dpo_trainer"
            if facts.algorithm == "dpo"
            else "verl.trainer.main_ppo"
        ),
    }


def _select_image(regional: Mapping[str, Any], image_stage: str, region: str) -> str:
    """Select the declared serverful image for one stage and Region."""

    if image_stage not in _IMAGE_STAGES:
        raise InvalidTarget(
            f"image_stage must be one of {sorted(_IMAGE_STAGES)}, not '{image_stage}'.",
            image_stage=image_stage,
        )
    image_by_stage = regional.get("smtj_regional_ecr_uri") or {}
    image = (image_by_stage.get(image_stage) or {}).get(region)
    if not image:
        raise InvalidTarget(
            f"No serverful VeRL image is declared for stage '{image_stage}' in region '{region}'.",
            image_stage=image_stage,
            region=region,
        )
    return image


def _compile_verl_serverful(request: CompileRecipeTargetRequest) -> CompiledRecipeTarget:
    """Compile one VeRL recipe from the existing SMTJ launch projection."""

    image_stage = request.options.get("image_stage")
    if not isinstance(image_stage, str) or image_stage not in _IMAGE_STAGES:
        raise InvalidTarget(
            f"VeRL compilation requires options.image_stage one of {sorted(_IMAGE_STAGES)}.",
            image_stage=image_stage,
        )

    launch_json = generate_smtj_launch_json(request)
    image_uri = _select_image(launch_json["regional_parameters"], image_stage, request.region)
    facts = _collect_smtj_launch_facts(request, launch_json, image_uri)

    target_artifact = _base_target_artifact(facts)
    parameter_contract = _recipe_parameter_contract(
        facts.parameter_definitions,
        facts.parameter_paths,
    )
    composed_source_digest = sha256_digest(facts.source_config)
    target_artifact_digest = sha256_digest(target_artifact)
    return CompiledRecipeTarget(
        recipe=RecipeIdentity(
            id=request.recipe_id,
            family=RecipeFamily.VERL,
            version=facts.version,
            source_path=facts.source_path,
            source_revision=request.source_revision,
            source_digest=composed_source_digest,
        ),
        target=TargetIdentity(
            kind=TargetKind.SMTJ_SERVERFUL,
            region=request.region,
            image_or_service_identity={
                "image_family": facts.image_family,
                "image_stage": image_stage,
                "image_uri": image_uri,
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
            source_digest=composed_source_digest,
            generator="hyperpod_recipes.compiler.verl",
            purpose="compile VeRL for serverful SageMaker Training Jobs",
            producer=recipes_package_identity(),
            content_digests={
                "raw_source": sha256_digest(facts.raw_content),
                "source_launch_json": sha256_digest(launch_json),
                "composed_source": composed_source_digest,
                "static_configuration": sha256_digest(facts.static_config),
                "recipe_parameter_contract": sha256_digest(parameter_contract),
                "regional_metadata": sha256_digest(facts.regional),
                "target_artifact": target_artifact_digest,
            },
            details={
                "packaged_recipe_path": facts.source_path,
                "parity_source": "launcher.nemo.recipe_stages.SMTrainingGPURecipe.run",
                "source_launch_json_generated": True,
            },
        ),
    )


_register_compiler(TargetKind.SMTJ_SERVERFUL, _compile_verl_serverful)
