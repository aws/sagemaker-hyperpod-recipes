"""Public recipe compiler API for onboarding integrations.

Importing this package registers the built in target compilers. Compilation may
use authoring dependencies such as Hydra and Helm, but it never uploads files or
submits a workload.
"""

# Import built-in processors for their private registry side effects. Runtime
# never imports this package, so authoring dependencies remain compiler-only.
from hyperpod_recipes.compiler import mtrl as _mtrl  # noqa: F401
from hyperpod_recipes.compiler import verl as _verl  # noqa: F401
from hyperpod_recipes.compiler import verl_eks as _verl_eks  # noqa: F401
from hyperpod_recipes.compiler import verl_serverless as _verl_serverless  # noqa: F401
from hyperpod_recipes.compiler.api import (
    CompileRecipeTargetRequest,
    compile_recipe_target,
)

__all__ = ["CompileRecipeTargetRequest", "compile_recipe_target"]
