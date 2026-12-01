"""Stable machine-readable errors returned by recipe compilation."""

from __future__ import annotations

from typing import Any, Dict


class RecipeContractError(ValueError):
    """Base compiler error with a stable machine-readable code and context."""

    code = "recipe_contract_error"

    def __init__(self, message: str, **context: Any) -> None:
        """Store a readable message with structured diagnostic context."""

        super().__init__(message)
        self.message = message
        self.context = context

    def to_dict(self) -> Dict[str, Any]:
        """Return the stable error payload consumed by onboarding integrations."""

        return {
            "code": self.code,
            "message": self.message,
            "context": self.context,
        }


class UnsupportedSource(RecipeContractError):
    """Report recipe source that cannot produce the requested target."""

    code = "unsupported_source"


class InvalidTarget(RecipeContractError):
    """Report invalid options for an otherwise supported target compiler."""

    code = "invalid_target"
