import json

import pytest

from hyperpod_recipes.compiler import compile_recipe_target, verl_serverless
from hyperpod_recipes.contracts import InvalidTarget, UnsupportedSource

SOURCE_REVISION = "111b08bb910a1bde920e2f4673b262ac3b19efc1"
LORA_RECIPE = "fine-tuning/qwen/verl-grpo-rlvr-qwen-3-8b-lora"
FULL_RANK_RECIPE = "fine-tuning/qwen-0_7_0/verl-sft-qwen-3-dot-5-4b-fft"
PROPAGATION_RECIPE = "fine-tuning/gemma4-0_7_0/verl-grpo-rlvr-gemma-4-e4b-it-lora"
BASE_MODEL_ARN = "arn:aws:sagemaker:us-west-2:123456789012:model-package/example-base-model/1"


def _compile(recipe_id):
    return compile_recipe_target(
        {
            "recipe_id": recipe_id,
            "target_kind": "smtj_serverless",
            "region": "us-west-2",
            "source_revision": SOURCE_REVISION,
            "options": {
                "image_stage": "gamma",
                "base_model_arn": BASE_MODEL_ARN,
            },
        }
    )


def test_invalid_image_stage_fails_before_source_processing(monkeypatch):
    monkeypatch.setattr(
        verl_serverless,
        "_collect_source_facts",
        lambda *_args, **_kwargs: pytest.fail("source processing must not run for an invalid image stage"),
    )

    with pytest.raises(InvalidTarget, match="options.image_stage one of"):
        compile_recipe_target(
            {
                "recipe_id": LORA_RECIPE,
                "target_kind": "smtj_serverless",
                "region": "us-west-2",
                "source_revision": SOURCE_REVISION,
                "options": {
                    "image_stage": "invalid",
                    "base_model_arn": BASE_MODEL_ARN,
                },
            }
        )


def test_missing_base_model_arn_returns_structured_unsupported_report(monkeypatch):
    monkeypatch.setattr(
        verl_serverless,
        "_collect_source_facts",
        lambda *_args, **_kwargs: pytest.fail("source processing must not run without a base model ARN"),
    )
    with pytest.raises(UnsupportedSource) as error:
        compile_recipe_target(
            {
                "recipe_id": LORA_RECIPE,
                "target_kind": "smtj_serverless",
                "region": "us-west-2",
                "source_revision": SOURCE_REVISION,
                "options": {"image_stage": "gamma"},
            }
        )

    report = error.value.context["report"]
    assert report["reason_code"] == "missing_serverless_base_model_arn"
    assert report["missing_fields"] == ["options.base_model_arn"]
    assert report["details"]["no_hub_lookup_performed"] is True


@pytest.mark.parametrize(
    "recipe_id,expected_peft",
    (
        (LORA_RECIPE, "LORA"),
        (FULL_RANK_RECIPE, "FULLRANK"),
    ),
)
def test_serverless_compiler_uses_git_metadata_and_explicit_base_model(recipe_id, expected_peft):
    compiled = _compile(recipe_id)
    config = compiled.target_artifact["serverless_job_config"]

    assert config["BaseModelArn"] == BASE_MODEL_ARN
    assert config["Peft"] == expected_peft
    assert compiled.target.image_or_service_identity["serverless_sku"].startswith("USW2-ServerlessTraining:")
    assert compiled.provenance.details["hub_lookup_performed"] is False
    assert compiled.output_contract.profile == "model_package"


def test_serverless_preserves_source_parameters_without_owner_classification():
    compiled = _compile(LORA_RECIPE)
    parameters = compiled.recipe_parameter_contract.parameters

    assert {"model_name_or_path", "name", "output_path"} <= set(parameters)
    assert "override_contract" not in compiled.target_artifact
    assert "hyperparameter_defaults" not in compiled.target_artifact
    assert all("classification" not in value.model_dump(mode="json") for value in parameters.values())


def test_serverless_uses_the_shared_resolved_parameterized_configuration():
    compiled = _compile(PROPAGATION_RECIPE)
    parameters = compiled.recipe_parameter_contract.parameters

    assert "${" not in json.dumps(compiled.static_configuration, sort_keys=True)
    assert "training_config.actor_rollout_ref.actor.rollout_n" in parameters["rollout_n"].recipe_paths
    assert "training_config.critic.rollout_n" in parameters["rollout_n"].recipe_paths


def test_serverless_static_values_propagate_before_the_record_is_returned():
    compiled = compile_recipe_target(
        {
            "recipe_id": PROPAGATION_RECIPE,
            "target_kind": "smtj_serverless",
            "region": "us-west-2",
            "source_revision": SOURCE_REVISION,
            "static_values": {"training_config": {"actor_rollout_ref": {"rollout": {"n": 4}}}},
            "options": {
                "image_stage": "gamma",
                "base_model_arn": BASE_MODEL_ARN,
            },
        }
    )

    actor_rollout_ref = compiled.static_configuration["training_config"]["actor_rollout_ref"]
    assert actor_rollout_ref["rollout"]["n"] == 4
    assert actor_rollout_ref["actor"]["rollout_n"] == 4
    assert actor_rollout_ref["ref"]["rollout_n"] == 4
    assert compiled.static_configuration["training_config"]["critic"]["rollout_n"] == 4
    assert compiled.recipe_parameter_contract.parameters["rollout_n"].recipe_paths == (
        "training_config.actor_rollout_ref.actor.rollout_n",
        "training_config.actor_rollout_ref.ref.rollout_n",
        "training_config.actor_rollout_ref.rollout.n",
        "training_config.critic.rollout_n",
    )
