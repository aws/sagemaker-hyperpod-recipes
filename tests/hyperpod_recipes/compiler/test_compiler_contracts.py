import pytest
from pydantic import ValidationError

from hyperpod_recipes.compiler.api import (
    CompileRecipeTargetRequest,
    _register_compiler,
    _unregister_compiler,
    compile_recipe_target,
)
from hyperpod_recipes.contracts import (
    CompiledRecipeTarget,
    OutputContract,
    PackageIdentity,
    Provenance,
    RecipeFamily,
    RecipeIdentity,
    RecipeParameterContract,
    RecipeParameterSpec,
    TargetIdentity,
    TargetKind,
    UnsupportedSource,
    canonical_json,
    parse_contract_json,
    sha256_digest,
)

_DIGEST = "sha256:" + "0" * 64


def _compiled(target_kind=TargetKind.SMTJ_SERVERFUL):
    parameter_contract = RecipeParameterContract(
        parameters={
            "learning_rate": RecipeParameterSpec.model_validate(
                {
                    "type": "float",
                    "required": True,
                    "default": 1e-5,
                    "min": 1e-7,
                    "category": "hyperparameter",
                    "display_name": "Learning rate",
                    "recipe_paths": ["training_config.actor.optim.lr"],
                }
            )
        }
    )
    return CompiledRecipeTarget(
        recipe=RecipeIdentity(
            id="fine-tuning/example",
            family=RecipeFamily.VERL,
            version="1.0.0",
            source_path="fine-tuning/example.yaml",
            source_revision="revision-1",
            source_digest=_DIGEST,
        ),
        target=TargetIdentity(
            kind=target_kind,
            region="us-west-2",
            image_or_service_identity={"image_uri": "example"},
        ),
        static_configuration={"training_config": {"actor": {"optim": {"lr": 1e-5}}}},
        recipe_parameter_contract=parameter_contract,
        output_contract=OutputContract(profile="model"),
        target_artifact={"entrypoint": "trainer.main"},
        provenance=Provenance(
            source="git",
            source_revision="revision-1",
            source_digest=_DIGEST,
            generator="test.compiler",
            purpose="test",
            producer=PackageIdentity(distribution="recipes", package_version="1.0"),
            content_digests={"recipe_parameter_contract": sha256_digest(parameter_contract)},
        ),
    )


def test_compiled_target_round_trips_canonical_json():
    compiled = _compiled()

    encoded = canonical_json(compiled)
    rebuilt = parse_contract_json(encoded, CompiledRecipeTarget)

    assert rebuilt == compiled
    assert canonical_json(rebuilt) == encoded


def test_compiled_target_rejects_unknown_fields():
    payload = _compiled().model_dump(mode="json")
    payload["future_field"] = True

    with pytest.raises(ValidationError, match="future_field"):
        CompiledRecipeTarget.model_validate(payload)


def test_parameter_metadata_preserves_display_fields_without_owner_policy():
    parameter = _compiled().recipe_parameter_contract.parameters["learning_rate"]
    payload = parameter.model_dump(mode="json")

    assert payload["type"] == "float"
    assert payload["required"] is True
    assert payload["category"] == "hyperparameter"
    assert payload["display_name"] == "Learning rate"
    assert payload["recipe_paths"] == ["training_config.actor.optim.lr"]
    assert "classification" not in payload


@pytest.mark.parametrize(
    "payload,match",
    [
        ({"required": True, "recipe_paths": []}, "non-empty 'type'"),
        ({"type": "float", "recipe_paths": []}, "boolean 'required'"),
        (
            {
                "type": "float",
                "required": True,
                "recipe_paths": ["a", "a"],
            },
            "must not contain duplicates",
        ),
    ],
)
def test_parameter_metadata_requires_processor_facts(payload, match):
    with pytest.raises(ValidationError, match=match):
        RecipeParameterSpec.model_validate(payload)


def test_family_target_pair_is_validated():
    payload = _compiled().model_dump(mode="json")
    payload["recipe"]["family"] = "mtrl"

    with pytest.raises(ValidationError, match="cannot compile for target"):
        CompiledRecipeTarget.model_validate(payload)


def test_compile_dispatch_returns_strict_compiled_target():
    target_kind = TargetKind.SMTJ_SERVERFUL
    original = None

    def compiler(request):
        assert isinstance(request, CompileRecipeTargetRequest)
        return _compiled(target_kind)

    from hyperpod_recipes.compiler import api

    original = api._COMPILERS.get(target_kind)
    _register_compiler(target_kind, compiler)
    try:
        result = compile_recipe_target(
            {
                "recipe_id": "fine-tuning/example",
                "target_kind": target_kind,
                "region": "us-west-2",
                "source_revision": "revision-1",
            }
        )
    finally:
        if original is None:
            _unregister_compiler(target_kind)
        else:
            _register_compiler(target_kind, original)

    assert result == _compiled(target_kind)


def test_unregistered_target_returns_structured_unsupported_report(monkeypatch):
    from hyperpod_recipes.compiler import api

    monkeypatch.setattr(api, "_COMPILERS", {})
    with pytest.raises(UnsupportedSource) as error:
        compile_recipe_target(
            {
                "recipe_id": "fine-tuning/example",
                "target_kind": "smtj_serverful",
                "region": "us-west-2",
                "source_revision": "revision-1",
            }
        )

    assert error.value.context["report"]["reason_code"] == "target_compiler_not_registered"


def test_recipes_package_has_no_runtime_binding_module():
    import importlib.util

    assert importlib.util.find_spec("hyperpod_recipes.runtime") is None
