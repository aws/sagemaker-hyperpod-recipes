import json

from hyperpod_recipes import list_recipes
from hyperpod_recipes.compiler import (
    CompileRecipeTargetRequest,
    compile_recipe_target,
    verl,
)

SOURCE_REVISION = "111b08bb910a1bde920e2f4673b262ac3b19efc1"


def _validate_parameterized_configuration(configuration, parameters):
    encoded = json.dumps(configuration, sort_keys=True)
    assert "${" not in encoded
    for name, paths in parameters.items():
        if paths:
            assert "{{" + name + "}}" in encoded


def test_every_current_verl_recipe_compiles_for_serverful_smtj():
    recipes = [recipe for recipe in list_recipes() if recipe.name.split("/")[-1].startswith("verl-")]
    failures = []

    for recipe in recipes:
        try:
            compiled = compile_recipe_target(
                {
                    "recipe_id": recipe.recipe_id,
                    "target_kind": "smtj_serverful",
                    "region": "us-west-2",
                    "source_revision": SOURCE_REVISION,
                    "options": {"image_stage": "gamma"},
                }
            )
            _validate_parameterized_configuration(
                compiled.static_configuration,
                {
                    name: parameter.recipe_paths
                    for name, parameter in compiled.recipe_parameter_contract.parameters.items()
                },
            )
        except Exception as exc:  # noqa: BLE001 - aggregate every unsupported recipe in one test failure
            failures.append(f"{recipe.recipe_id}: {type(exc).__name__}: {exc}")

    assert len(recipes) >= 450
    assert not failures, "VeRL corpus compilation failures:\n" + "\n".join(failures)


def test_every_current_verl_recipe_resolves_for_the_eks_source_path():
    recipes = [recipe for recipe in list_recipes() if recipe.name.split("/")[-1].startswith("verl-")]
    failures = []

    for recipe in recipes:
        try:
            facts = verl._collect_source_facts(
                CompileRecipeTargetRequest(
                    recipe_id=recipe.recipe_id,
                    target_kind="hyperpod_eks",
                    region="us-west-2",
                    source_revision=SOURCE_REVISION,
                ),
                platform="k8s",
            )
            _validate_parameterized_configuration(facts.static_config, facts.parameter_paths)
        except Exception as exc:  # noqa: BLE001 - aggregate every unsupported recipe in one test failure
            failures.append(f"{recipe.recipe_id}: {type(exc).__name__}: {exc}")

    assert len(recipes) >= 450
    assert not failures, "VeRL EKS source-processing failures:\n" + "\n".join(failures)
