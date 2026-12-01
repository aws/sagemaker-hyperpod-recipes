"""Compile MTRL recipes by reusing their existing template processors.

The compiler preserves source parameter metadata, actual recipe paths, service
identity, outputs, and provenance. It does not assign parameter owners, build an
AgentRFT document, create Model Package Groups, or process terminal results.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

from omegaconf import OmegaConf

from hyperpod_recipes import get_recipe
from hyperpod_recipes.compiler.api import CompileRecipeTargetRequest, _register_compiler
from hyperpod_recipes.compiler.launcher_config import canonical_launcher_config_dir
from hyperpod_recipes.compiler.verl import (
    _deep_merge,
    _recipe_parameter_contract,
    _recipe_parameter_paths,
)
from hyperpod_recipes.contracts import (
    CompiledRecipeTarget,
    InvalidTarget,
    OutputArtifactSpec,
    OutputContract,
    Provenance,
    RecipeFamily,
    RecipeIdentity,
    TargetIdentity,
    TargetKind,
    UnsupportedSource,
    UnsupportedTargetReport,
    recipes_package_identity,
    sha256_digest,
)
from launcher.recipe_templatization.mtrl.mtrl_recipe_template_processor import (
    MtrlRecipeTemplateProcessor,
)
from launcher.recipe_templatization.mtrl_eval.mtrl_eval_recipe_template_processor import (
    MtrlEvalRecipeTemplateProcessor,
)

_MTRL_SOURCE_IDENTITY_PATHS = (
    ("version",),
    ("recipe_version",),
    ("run", "model_type"),
    ("model", "lora_rank"),
)
_MISSING = object()


def _nested_value(value: Mapping[str, Any], path: Tuple[str, ...]) -> Any:
    """Return one nested value or a private missing sentinel."""

    current: Any = value
    for part in path:
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _validate_static_identity(
    source_config: Mapping[str, Any],
    static_config: Mapping[str, Any],
    recipe_id: str,
) -> None:
    """Reject static values that contradict source-owned MTRL identity facts."""

    for path in _MTRL_SOURCE_IDENTITY_PATHS:
        source_value = _nested_value(source_config, path)
        static_value = _nested_value(static_config, path)
        if static_value != source_value:
            field = ".".join(path)
            raise InvalidTarget(
                f"MTRL static_values cannot override source identity field {field!r}.",
                recipe_id=recipe_id,
                field=field,
            )


def _repo_root() -> Path:
    """Return the package root used to locate MTRL processor templates."""

    return Path(__file__).resolve().parents[2]


def _plain(config: Any) -> Dict[str, Any]:
    """Convert composed MTRL configuration to an unresolved plain mapping."""

    value = OmegaConf.to_container(config, resolve=False, enum_to_str=True)
    if not isinstance(value, dict):
        raise UnsupportedSource("MTRL source must compose to a mapping.")
    return value


def _load_source(recipe_id: str) -> Tuple[Any, Dict[str, Any], str]:
    """Load one packaged MTRL recipe with its composed data and source text."""

    try:
        recipe = get_recipe(recipe_id)
    except KeyError as exc:
        raise UnsupportedSource(f"Recipe '{recipe_id}' was not found in the packaged Git source.") from exc
    raw = Path(recipe.path).read_text(encoding="utf-8")
    return recipe, _plain(recipe.config), raw


def _require_base_model_arn(request: CompileRecipeTargetRequest, target_kind: TargetKind) -> str:
    """Return the pinned service model ARN or report unsupported onboarding input."""

    value = request.options.get("base_model_arn")
    if not isinstance(value, str) or not value.startswith("arn:"):
        report = UnsupportedTargetReport(
            recipe_id=request.recipe_id,
            target_kind=target_kind,
            reason_code="missing_agentrft_service_model_reference",
            reason=(
                "Git identifies the model but cannot prove the AgentRFT service recipe. Supply the pinned "
                "service base model ARN as options.base_model_arn during Blueprint onboarding."
            ),
            missing_fields=("options.base_model_arn",),
            details={"service_readiness_is_external": True},
        )
        raise UnsupportedSource(report.reason, report=report.model_dump(mode="json"))
    return value


def _recipe_version(source_config: Mapping[str, Any], recipe_id: str) -> str:
    """Return the declared recipe version or reject incomplete source metadata."""

    value = source_config.get("recipe_version") or source_config.get("version")
    if value is None or (isinstance(value, str) and not value.strip()):
        raise UnsupportedSource(
            f"MTRL recipe '{recipe_id}' does not declare recipe_version or version.",
            recipe_id=recipe_id,
        )
    return str(value)


def _training_type(source_config: Mapping[str, Any], recipe_id: str) -> str:
    """Classify full rank or LoRA training from a validated numeric rank."""

    model = source_config.get("model") or {}
    if not isinstance(model, Mapping):
        raise UnsupportedSource(f"MTRL recipe '{recipe_id}' has a non-mapping model configuration.")
    lora_rank = model.get("lora_rank")
    if lora_rank is None:
        return "FULL_RANK"
    try:
        rank = int(lora_rank)
    except (TypeError, ValueError) as exc:
        raise UnsupportedSource(
            f"MTRL recipe '{recipe_id}' has a non-numeric model.lora_rank: {lora_rank!r}.",
            recipe_id=recipe_id,
        ) from exc
    if rank < 0:
        raise UnsupportedSource(
            f"MTRL recipe '{recipe_id}' has a negative model.lora_rank: {rank}.",
            recipe_id=recipe_id,
        )
    return "LORA" if rank > 0 else "FULL_RANK"


def _processor_data(
    processor_type: Any,
    recipe_id: str,
    **processor_kwargs: Any,
) -> Tuple[Any, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Construct the source processor and copy metadata needed by the compiler record."""

    try:
        processor = processor_type(**processor_kwargs)
        processor.process_recipe(recipe_file_path=recipe_id)
        additional = processor.get_additional_data(recipe_id)
    except UnsupportedSource:
        raise
    except (AssertionError, KeyError, OSError, TypeError, ValueError) as exc:
        raise UnsupportedSource(
            f"MTRL source processing failed for '{recipe_id}': {exc}",
            recipe_id=recipe_id,
        ) from exc
    if additional is None:
        platform = getattr(processor, "platform", "requested platform")
        raise UnsupportedSource(
            f"MTRL recipe '{recipe_id}' has no container or regional parameters for {platform!r}.",
            recipe_id=recipe_id,
            platform=platform,
        )
    if not isinstance(additional, (list, tuple)) or len(additional) != 3:
        raise UnsupportedSource(
            f"MTRL processor returned incomplete target metadata for '{recipe_id}'.",
            recipe_id=recipe_id,
        )
    metadata, parameter_definitions, regional = additional
    if not all(isinstance(value, Mapping) for value in additional):
        raise UnsupportedSource(
            f"MTRL processor returned non-mapping target metadata for '{recipe_id}'.",
            recipe_id=recipe_id,
        )
    return (
        processor,
        copy.deepcopy(dict(metadata)),
        copy.deepcopy(dict(parameter_definitions)),
        copy.deepcopy(dict(regional)),
    )


def _training_output_contract() -> OutputContract:
    """Describe the model package outputs returned by AgentRFT training."""

    return OutputContract(
        profile="agentrft_model_package",
        artifacts=(
            OutputArtifactSpec(
                name="model_package",
                kind="model_package",
                source_path="ServiceOutput.OutputModelPackageArn",
            ),
            OutputArtifactSpec(
                name="intermediate_checkpoints",
                kind="model_package_group",
                source_path="ModelPackageConfig.IntermediateCheckpointModelPackageGroupArn",
                required=False,
            ),
        ),
        consumable_model=True,
    )


def _compile_mtrl_training(request: CompileRecipeTargetRequest) -> CompiledRecipeTarget:
    """Compile one MTRL training recipe without building a service request."""

    recipe, source_config, raw = _load_source(request.recipe_id)
    static_config = _deep_merge(source_config, request.static_values)
    _validate_static_identity(source_config, static_config, request.recipe_id)
    run = source_config.get("run") or {}
    if not isinstance(run, Mapping):
        raise UnsupportedSource(
            f"MTRL recipe '{request.recipe_id}' has a non-mapping run configuration.",
            recipe_id=request.recipe_id,
        )
    if run.get("model_type") != "mtrl" or "evaluation/mtrl" in request.recipe_id:
        raise UnsupportedSource(f"Recipe '{request.recipe_id}' is not an MTRL training recipe.")
    base_model_arn = _require_base_model_arn(request, TargetKind.AGENT_RFT_TRAINING)

    with canonical_launcher_config_dir() as config_dir:
        processor, metadata, parameter_definitions, regional = _processor_data(
            MtrlRecipeTemplateProcessor,
            request.recipe_id,
            staging_cfg=copy.deepcopy(source_config),
            template_path=str(
                _repo_root() / "launcher" / "recipe_templatization" / "mtrl" / "mtrl_recipe_template_parameters.json"
            ),
            platform="sm_jobs",
            recipes_collection_dir=config_dir,
        )
    parameter_paths = _recipe_parameter_paths(processor, parameter_definitions, source_config)
    parameter_contract = _recipe_parameter_contract(parameter_definitions, parameter_paths)

    training_type = _training_type(source_config, request.recipe_id)
    recipe_version = _recipe_version(source_config, request.recipe_id)
    requested_training_type = request.options.get("training_type")
    if requested_training_type is not None and requested_training_type != training_type:
        raise InvalidTarget(
            f"Requested training type '{requested_training_type}' conflicts with Git recipe type '{training_type}'."
        )
    schema_version = "1.0.0" if training_type == "LORA" else "1.1.0"

    target_artifact = {
        "job_category": "AgentRFT",
        "job_config_schema_version": schema_version,
        "training_type": training_type,
        "service_model_reference": base_model_arn,
        "jumpstart_model_id": metadata.get("Model_ID"),
        "external_readiness_requirements": [
            "AgentRFT service recipe publication",
            "AgentRFT entitlement",
            "trainer image availability",
            "engine capacity",
        ],
    }
    source_digest = sha256_digest(source_config)
    return CompiledRecipeTarget(
        recipe=RecipeIdentity(
            id=request.recipe_id,
            family=RecipeFamily.MTRL,
            version=recipe_version,
            source_path=f"{request.recipe_id}.yaml",
            source_revision=request.source_revision,
            source_digest=source_digest,
        ),
        target=TargetIdentity(
            kind=TargetKind.AGENT_RFT_TRAINING,
            region=request.region,
            image_or_service_identity={
                "base_model_arn": base_model_arn,
                "jumpstart_model_id": metadata.get("Model_ID"),
                "training_type": training_type,
            },
        ),
        static_configuration=static_config,
        recipe_parameter_contract=parameter_contract,
        output_contract=_training_output_contract(),
        target_artifact=target_artifact,
        provenance=Provenance(
            source="git",
            source_revision=request.source_revision,
            source_digest=source_digest,
            generator="hyperpod_recipes.compiler.mtrl",
            purpose="compile MTRL for AgentRFT training",
            producer=recipes_package_identity(),
            content_digests={
                "raw_source": sha256_digest(raw),
                "composed_source": source_digest,
                "static_configuration": sha256_digest(static_config),
                "recipe_parameter_contract": sha256_digest(parameter_contract),
                "regional_metadata": sha256_digest(regional),
                "target_artifact": sha256_digest(target_artifact),
            },
            details={
                "packaged_recipe_path": f"{request.recipe_id}.yaml",
                "service_recipe_resolution": "AgentRFT",
                "hub_lookup_performed": False,
            },
        ),
    )


def _compile_mtrl_evaluation(request: CompileRecipeTargetRequest) -> CompiledRecipeTarget:
    """Compile one MTRL evaluation recipe without building a service request."""

    recipe, source_config, raw = _load_source(request.recipe_id)
    static_config = _deep_merge(source_config, request.static_values)
    _validate_static_identity(source_config, static_config, request.recipe_id)
    if "evaluation/mtrl" not in request.recipe_id:
        raise UnsupportedSource(f"Recipe '{request.recipe_id}' is not an MTRL evaluation recipe.")
    base_model_arn = _require_base_model_arn(request, TargetKind.AGENT_RFT_EVALUATION)
    recipe_version = _recipe_version(source_config, request.recipe_id)

    with canonical_launcher_config_dir() as config_dir:
        processor, metadata, parameter_definitions, regional = _processor_data(
            MtrlEvalRecipeTemplateProcessor,
            request.recipe_id,
            staging_cfg=copy.deepcopy(source_config),
            template_path=str(
                _repo_root()
                / "launcher"
                / "recipe_templatization"
                / "mtrl_eval"
                / "mtrl_eval_recipe_template_parameters.json"
            ),
            platform="sm_jobs",
            recipes_collection_dir=config_dir,
        )
    parameter_paths = _recipe_parameter_paths(processor, parameter_definitions, source_config)
    parameter_contract = _recipe_parameter_contract(parameter_definitions, parameter_paths)

    target_artifact = {
        "job_category": "AgentRFTEvaluation",
        "job_config_schema_version": "1.0.0",
        "service_model_reference": base_model_arn,
        "jumpstart_model_id": metadata.get("Model_ID"),
        "external_readiness_requirements": [
            "AgentRFTEvaluation service recipe publication",
            "AgentRFT entitlement",
        ],
    }
    source_digest = sha256_digest(source_config)
    return CompiledRecipeTarget(
        recipe=RecipeIdentity(
            id=request.recipe_id,
            family=RecipeFamily.MTRL_EVAL,
            version=recipe_version,
            source_path=f"{request.recipe_id}.yaml",
            source_revision=request.source_revision,
            source_digest=source_digest,
        ),
        target=TargetIdentity(
            kind=TargetKind.AGENT_RFT_EVALUATION,
            region=request.region,
            image_or_service_identity={"base_model_arn": base_model_arn},
        ),
        static_configuration=static_config,
        recipe_parameter_contract=parameter_contract,
        output_contract=OutputContract(
            profile="agentrft_evaluation",
            artifacts=(
                OutputArtifactSpec(
                    name="evaluation_result",
                    kind="evaluation_result",
                    source_path="ServiceOutput",
                ),
                OutputArtifactSpec(
                    name="mlflow_run",
                    kind="mlflow_run",
                    source_path="ServiceOutput.MlflowDetails",
                    required=False,
                ),
            ),
            consumable_model=False,
        ),
        target_artifact=target_artifact,
        provenance=Provenance(
            source="git",
            source_revision=request.source_revision,
            source_digest=source_digest,
            generator="hyperpod_recipes.compiler.mtrl",
            purpose="compile MTRL for AgentRFT evaluation",
            producer=recipes_package_identity(),
            content_digests={
                "raw_source": sha256_digest(raw),
                "composed_source": source_digest,
                "static_configuration": sha256_digest(static_config),
                "recipe_parameter_contract": sha256_digest(parameter_contract),
                "regional_metadata": sha256_digest(regional),
                "target_artifact": sha256_digest(target_artifact),
            },
            details={
                "packaged_recipe_path": f"{request.recipe_id}.yaml",
                "service_recipe_resolution": "AgentRFTEvaluation",
                "hub_lookup_performed": False,
            },
        ),
    )


_register_compiler(TargetKind.AGENT_RFT_TRAINING, _compile_mtrl_training)
_register_compiler(TargetKind.AGENT_RFT_EVALUATION, _compile_mtrl_evaluation)
