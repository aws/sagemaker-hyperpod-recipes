"""Compile eligible VeRL recipes for serverless SageMaker Training Jobs.

The wrapper reuses normalized VeRL source facts and adds the service model ARN
supplied during onboarding. It returns a compiled contract and performs no Hub
lookup, upload, or service call.
"""

from __future__ import annotations

from typing import Any, Mapping

from hyperpod_recipes.compiler.api import CompileRecipeTargetRequest, _register_compiler
from hyperpod_recipes.compiler.verl import (
    _IMAGE_STAGES,
    _base_target_artifact,
    _collect_source_facts,
    _recipe_parameter_contract,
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


def _select_serverless_sku(regional: Mapping[str, Any], image_stage: str, region: str) -> str:
    """Select the declared serverless SKU for one stage and Region."""

    if image_stage not in _IMAGE_STAGES:
        raise InvalidTarget(
            f"image_stage must be one of {sorted(_IMAGE_STAGES)}, not '{image_stage}'.",
            image_stage=image_stage,
        )
    sku = ((regional.get("serverless_sku") or {}).get(image_stage) or {}).get(region)
    if not sku:
        raise InvalidTarget(
            f"No VeRL serverless SKU is declared for stage '{image_stage}' in region '{region}'.",
            image_stage=image_stage,
            region=region,
        )
    return sku


def _require_base_model_arn(request: CompileRecipeTargetRequest) -> str:
    """Return the pinned serverless model ARN or report missing onboarding data."""

    base_model_arn = request.options.get("base_model_arn")
    if not isinstance(base_model_arn, str) or not base_model_arn.startswith("arn:"):
        report = UnsupportedTargetReport(
            recipe_id=request.recipe_id,
            target_kind=TargetKind.SMTJ_SERVERLESS,
            reason_code="missing_serverless_base_model_arn",
            reason=(
                "Git identifies the model but does not contain the SageMaker base model ARN required by "
                "ServerlessJobConfig. Supply it as an explicit onboarding input at options.base_model_arn."
            ),
            missing_fields=("options.base_model_arn",),
            details={"no_hub_lookup_performed": True},
        )
        raise UnsupportedSource(report.reason, report=report.model_dump(mode="json"))
    return base_model_arn


def _compile_verl_serverless(request: CompileRecipeTargetRequest) -> CompiledRecipeTarget:
    """Compile one eligible VeRL recipe for serverless customization."""

    image_stage = request.options.get("image_stage")
    if not isinstance(image_stage, str) or image_stage not in _IMAGE_STAGES:
        raise InvalidTarget(
            f"VeRL serverless compilation requires options.image_stage one of {sorted(_IMAGE_STAGES)}.",
            image_stage=image_stage,
        )
    base_model_arn = _require_base_model_arn(request)

    facts = _collect_source_facts(request, platform="sm_jobs")
    serverless_sku = _select_serverless_sku(facts.regional, image_stage, request.region)

    parameter_contract = _recipe_parameter_contract(
        facts.parameter_definitions,
        facts.parameter_paths,
    )
    target_artifact = _base_target_artifact(facts)
    target_artifact.update(
        {
            "serverless_sku": serverless_sku,
            "serverless_job_config": {
                "BaseModelArn": base_model_arn,
                "JobType": "FineTuning",
                "CustomizationTechnique": facts.technique,
                "Peft": "LORA" if facts.training_form == "lora" else "FULLRANK",
            },
            "required_request_fields": [
                "TrainingJobName",
                "RoleArn",
                "InputDataConfig",
                "OutputDataConfig",
                "ModelPackageConfig",
                "ServerlessJobConfig",
                "HyperParameters",
                "Tags",
            ],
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
            kind=TargetKind.SMTJ_SERVERLESS,
            region=request.region,
            image_or_service_identity={
                "image_family": facts.image_family,
                "image_stage": image_stage,
                "base_model_arn": base_model_arn,
                "jumpstart_model_id": facts.metadata.get("Model_ID"),
                "serverless_sku": serverless_sku,
            },
        ),
        static_configuration=facts.static_config,
        recipe_parameter_contract=parameter_contract,
        output_contract=OutputContract(
            profile="model_package",
            artifacts=(
                OutputArtifactSpec(
                    name="model_package",
                    kind="model_package",
                    source_path="OutputModelPackageArn",
                    description="Model package produced by SageMaker serverless customization.",
                ),
            ),
            consumable_model=True,
        ),
        target_artifact=target_artifact,
        provenance=Provenance(
            source="git",
            source_revision=request.source_revision,
            source_digest=source_digest,
            generator="hyperpod_recipes.compiler.verl_serverless",
            purpose="compile VeRL for serverless SageMaker model customization",
            producer=recipes_package_identity(),
            content_digests={
                "raw_source": sha256_digest(facts.raw_content),
                "composed_source": source_digest,
                "static_configuration": sha256_digest(facts.static_config),
                "recipe_parameter_contract": sha256_digest(parameter_contract),
                "regional_metadata": sha256_digest(facts.regional),
                "target_artifact": sha256_digest(target_artifact),
            },
            details={
                "packaged_recipe_path": facts.source_path,
                "base_model_arn_source": "onboarding_input",
                "hub_lookup_performed": False,
            },
        ),
    )


_register_compiler(TargetKind.SMTJ_SERVERLESS, _compile_verl_serverless)
