"""Stable compiler contracts for HyperPod Recipes integrations."""

from hyperpod_recipes.contracts.errors import (
    InvalidTarget,
    RecipeContractError,
    UnsupportedSource,
)
from hyperpod_recipes.contracts.models import (
    CompiledRecipeTarget,
    ContractModel,
    OutputArtifactSpec,
    OutputContract,
    PackageIdentity,
    Provenance,
    RecipeFamily,
    RecipeIdentity,
    RecipeParameterContract,
    RecipeParameterSpec,
    TargetIdentity,
    TargetKind,
    UnsupportedTargetReport,
)
from hyperpod_recipes.contracts.package_identity import recipes_package_identity
from hyperpod_recipes.contracts.serialization import (
    canonical_json,
    canonical_json_bytes,
    parse_contract_json,
    sha256_digest,
)

__all__ = [
    "CompiledRecipeTarget",
    "ContractModel",
    "InvalidTarget",
    "OutputArtifactSpec",
    "OutputContract",
    "PackageIdentity",
    "Provenance",
    "RecipeContractError",
    "RecipeFamily",
    "RecipeIdentity",
    "RecipeParameterContract",
    "RecipeParameterSpec",
    "TargetIdentity",
    "TargetKind",
    "UnsupportedSource",
    "UnsupportedTargetReport",
    "canonical_json",
    "canonical_json_bytes",
    "parse_contract_json",
    "recipes_package_identity",
    "sha256_digest",
]
