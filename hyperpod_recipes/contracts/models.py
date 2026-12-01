"""Versioned immutable records produced by HyperPod recipe compilation.

``CompiledRecipeTarget`` is a complete onboarding result that preserves source
facts without requiring another source parse. An onboarding integration decides
which values become Task inputs, existing Blueprint fields, compact Hook
metadata, or publication evidence. The compiler does not assign execution-time
owners or prescribe that the complete result become runtime configuration.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Dict, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_SHA256_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")


class ContractModel(BaseModel):
    """Base class for immutable compiler records."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class RecipeFamily(str, Enum):
    """Identify the source recipe family that produced a compiled target."""

    VERL = "verl"
    MTRL = "mtrl"
    MTRL_EVAL = "mtrl_eval"


class TargetKind(str, Enum):
    """Identify the native execution target selected during compilation."""

    SMTJ_SERVERFUL = "smtj_serverful"
    SMTJ_SERVERLESS = "smtj_serverless"
    HYPERPOD_EKS = "hyperpod_eks"
    AGENT_RFT_TRAINING = "agentrft_training"
    AGENT_RFT_EVALUATION = "agentrft_evaluation"


def _validated_digest(value: str) -> str:
    """Return a canonical SHA 256 digest or reject malformed input."""

    if not _SHA256_PATTERN.fullmatch(value):
        raise ValueError("digest must use the form 'sha256:' followed by 64 lowercase hexadecimal characters")
    return value


def _validated_digest_map(values: Dict[str, str]) -> Dict[str, str]:
    """Validate every named content digest while preserving its mapping."""

    for name, value in values.items():
        try:
            _validated_digest(value)
        except ValueError as exc:
            raise ValueError(f"invalid digest for '{name}': {exc}") from exc
    return values


class RecipeIdentity(ContractModel):
    """Pin the source recipe, revision, version, and compiled content digest."""

    id: str = Field(min_length=1)
    family: RecipeFamily
    version: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    source_revision: str = Field(min_length=1)
    source_digest: str

    _validate_source_digest = field_validator("source_digest")(_validated_digest)


class TargetIdentity(ContractModel):
    """Describe the selected target and its pinned image or service identity."""

    kind: TargetKind
    region: str = Field(min_length=1)
    image_or_service_identity: Dict[str, Any]


class RecipeParameterSpec(ContractModel):
    """One processor-defined parameter plus paths present in this recipe.

    Processor metadata is intentionally open to additive display and constraint
    fields. ``category`` remains preserved there as presentation metadata; this
    record assigns no caller, Blueprint, protected-context, or derived owner.
    """

    model_config = ConfigDict(extra="allow", frozen=True)

    recipe_paths: Tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def validate_processor_metadata(cls, value: Any) -> Any:
        """Require processor type and required state while preserving extra metadata."""

        if not isinstance(value, dict):
            raise ValueError("recipe parameter metadata must be an object")
        value_type = value.get("type")
        if not isinstance(value_type, str) or not value_type:
            raise ValueError("recipe parameter metadata must preserve a non-empty 'type'")
        if not isinstance(value.get("required"), bool):
            raise ValueError("recipe parameter metadata must preserve boolean 'required'")
        paths = value.get("recipe_paths", ())
        if not isinstance(paths, (list, tuple)) or any(not isinstance(path, str) or not path for path in paths):
            raise ValueError("recipe_paths must contain non-empty strings")
        if len(set(paths)) != len(paths):
            raise ValueError("recipe_paths must not contain duplicates")
        return value


class RecipeParameterContract(ContractModel):
    """Complete source-owned parameter metadata for one compiled recipe."""

    parameters: Dict[str, RecipeParameterSpec] = Field(default_factory=dict)

    @field_validator("parameters")
    @classmethod
    def validate_parameter_names(
        cls,
        value: Dict[str, RecipeParameterSpec],
    ) -> Dict[str, RecipeParameterSpec]:
        """Reject empty parameter names before persisting the source contract."""

        invalid = sorted(name for name in value if not isinstance(name, str) or not name)
        if invalid:
            raise ValueError("recipe parameter names must be non-empty strings")
        return value


class OutputArtifactSpec(ContractModel):
    """Describe one output a runtime Hook can collect from native results."""

    name: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    source_path: Optional[str] = None
    required: bool = True
    description: Optional[str] = None


class OutputContract(ContractModel):
    """Group the outputs and model usability promised by a compiled recipe."""

    profile: str = Field(min_length=1)
    artifacts: Tuple[OutputArtifactSpec, ...] = ()
    consumable_model: bool = False
    notes: Tuple[str, ...] = ()


class PackageIdentity(ContractModel):
    """Identify the Recipes distribution that produced a compiled target."""

    distribution: str = Field(min_length=1)
    package_version: str = Field(min_length=1)


class Provenance(ContractModel):
    """Record the compiler, source revision, and digests used for audit."""

    source: str = Field(min_length=1)
    source_revision: str = Field(min_length=1)
    source_digest: str
    generator: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    producer: PackageIdentity
    content_digests: Dict[str, str] = Field(default_factory=dict)
    details: Dict[str, Any] = Field(default_factory=dict)

    _validate_source_digest = field_validator("source_digest")(_validated_digest)
    _validate_content_digests = field_validator("content_digests")(_validated_digest_map)


class CompiledRecipeTarget(ContractModel):
    """Preserve the complete source and target facts used during onboarding.

    VeRL ``static_configuration`` is an OmegaConf-resolved template. Known
    runtime parameters remain as ``{{name}}`` placeholders. Their complete
    direct and propagated path set remains in ``recipe_parameter_contract``
    even when a compile-time static value makes one of those paths concrete.
    """

    schema_version: Literal[1] = 1
    recipe: RecipeIdentity
    target: TargetIdentity
    static_configuration: Dict[str, Any]
    recipe_parameter_contract: RecipeParameterContract
    output_contract: OutputContract
    target_artifact: Dict[str, Any]
    provenance: Provenance

    @model_validator(mode="after")
    def validate_family_target_pair(self) -> "CompiledRecipeTarget":
        """Reject family and target combinations the compiler never produces."""

        allowed = {
            RecipeFamily.VERL: {
                TargetKind.SMTJ_SERVERFUL,
                TargetKind.SMTJ_SERVERLESS,
                TargetKind.HYPERPOD_EKS,
            },
            RecipeFamily.MTRL: {TargetKind.AGENT_RFT_TRAINING},
            RecipeFamily.MTRL_EVAL: {TargetKind.AGENT_RFT_EVALUATION},
        }
        if self.target.kind not in allowed[self.recipe.family]:
            raise ValueError(
                f"recipe family '{self.recipe.family.value}' cannot compile for target '{self.target.kind.value}'"
            )
        return self


class UnsupportedTargetReport(ContractModel):
    """Return a stable explanation when source cannot compile for a target."""

    schema_version: Literal[1] = 1
    recipe_id: str = Field(min_length=1)
    target_kind: TargetKind
    reason_code: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    missing_fields: Tuple[str, ...] = ()
    details: Dict[str, Any] = Field(default_factory=dict)
