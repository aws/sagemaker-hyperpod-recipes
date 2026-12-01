"""Validate compile requests and dispatch them to target specific compilers.

The public function returns a complete immutable ``CompiledRecipeTarget`` for
onboarding. Callers partition its data among ordinary Task inputs, existing
Blueprint fields, compact Hook metadata, and publication evidence; this package
does not prescribe the persisted runtime shape or prepare executions.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Union

from pydantic import Field

from hyperpod_recipes.contracts import (
    CompiledRecipeTarget,
    ContractModel,
    TargetKind,
    UnsupportedSource,
    UnsupportedTargetReport,
)


class CompileRecipeTargetRequest(ContractModel):
    """Select one released recipe and one explicit execution target to compile."""

    recipe_id: str = Field(min_length=1)
    target_kind: TargetKind
    region: str = Field(min_length=1)
    source_revision: str = Field(min_length=1)
    static_values: Dict[str, Any] = Field(default_factory=dict)
    options: Dict[str, Any] = Field(default_factory=dict)


Compiler = Callable[[CompileRecipeTargetRequest], CompiledRecipeTarget]
_COMPILERS: Dict[TargetKind, Compiler] = {}


def _register_compiler(target_kind: TargetKind, compiler: Compiler) -> None:
    """Register one source-owned target compiler.

    This is private until the built-in compiler set is complete. Tests use the
    seam to validate the common dispatch contract without adding a fake target
    kind to the public schema.
    """

    _COMPILERS[target_kind] = compiler


def _unregister_compiler(target_kind: TargetKind) -> None:
    """Remove a compiler registered through the private test seam."""

    _COMPILERS.pop(target_kind, None)


def compile_recipe_target(
    request: Union[CompileRecipeTargetRequest, Mapping[str, Any]],
) -> CompiledRecipeTarget:
    """Compile one Git recipe for one native target without submitting work."""

    validated = CompileRecipeTargetRequest.model_validate(request)
    compiler = _COMPILERS.get(validated.target_kind)
    if compiler is None:
        report = UnsupportedTargetReport(
            recipe_id=validated.recipe_id,
            target_kind=validated.target_kind,
            reason_code="target_compiler_not_registered",
            reason=f"No compiler is registered for target '{validated.target_kind.value}'.",
        )
        raise UnsupportedSource(report.reason, report=report.model_dump(mode="json"))
    return CompiledRecipeTarget.model_validate(compiler(validated))
