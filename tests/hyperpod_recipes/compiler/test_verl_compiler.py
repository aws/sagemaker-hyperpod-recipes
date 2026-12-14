import copy
import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from hyperpod_recipes import get_recipe
from hyperpod_recipes.compiler import (
    CompileRecipeTargetRequest,
    compile_recipe_target,
    verl,
    verl_smtj_launch,
)
from hyperpod_recipes.contracts import (
    InvalidTarget,
    TargetKind,
    UnsupportedSource,
    canonical_json,
)
from utils.recipe_utils import load_recipe_with_hydra

SOURCE_REVISION = "111b08bb910a1bde920e2f4673b262ac3b19efc1"
REPO_ROOT = Path(__file__).resolve().parents[3]
PROPAGATION_RECIPE = "fine-tuning/gemma4-0_7_0/verl-grpo-rlvr-gemma-4-e4b-it-lora"

REPRESENTATIVE_RECIPES = (
    (
        "fine-tuning/qwen/verl-grpo-rlvr-qwen-3-8b-lora",
        "RLVR",
        "lora",
        "verl",
        "grpo_rlvr",
    ),
    (
        "fine-tuning/qwen-0_7_0/verl-sft-qwen-3-dot-5-4b-fft",
        "SFT",
        "full_rank",
        "verl-0.7.0",
        "sft_fft",
    ),
    (
        "fine-tuning/qwen-0_7_0/verl-dpo-qwen-3-dot-5-4b-lora",
        "DPO",
        "lora",
        "verl-0.7.0",
        "dpo",
    ),
    (
        "fine-tuning/gemma4-0_7_0/verl-grpo-rlaif-gemma-4-e4b-it-fft",
        "RLAIF",
        "full_rank",
        "verl-0.7.0-tf58",
        "grpo_rlaif_fft",
    ),
    (
        "fine-tuning/nemotron-0_7_0/verl-sft-nemotron-3-nano-30b-fft",
        "SFT",
        "full_rank",
        "verl-0.7.0-vllm012",
        "sft_fft",
    ),
    (
        "fine-tuning/nemotron-0_7_0/verl-sft-nemotron-3-5-lightning-30b-lora",
        "SFT",
        "lora",
        "verl-0.7.0-megatron",
        "sft",
    ),
    (
        "fine-tuning/glm-0_9_0/verl-sft-glm-5-dot-3-flash-p5-48xl-29k-tt-lora",
        "SFT",
        "lora",
        "verl-0.9.0",
        "sft",
    ),
)


def _compile(recipe_id, static_values=None):
    return compile_recipe_target(
        {
            "recipe_id": recipe_id,
            "target_kind": TargetKind.SMTJ_SERVERFUL,
            "region": "us-west-2",
            "source_revision": SOURCE_REVISION,
            "static_values": static_values or {},
            "options": {"image_stage": "gamma"},
        }
    )


def _parameter_definitions(compiled):
    return {
        name: {key: value for key, value in spec.model_dump(mode="json").items() if key != "recipe_paths"}
        for name, spec in compiled.recipe_parameter_contract.parameters.items()
    }


def _path_exists(value, dotted):
    current = value
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return False
        current = current[part]
    return True


def _path_value(value, dotted):
    current = value
    for part in dotted.split("."):
        current = current[part]
    return current


def _set_path(value, dotted, replacement):
    parts = dotted.split(".")
    current = value
    for part in parts[:-1]:
        current = current[part]
    current[parts[-1]] = replacement


def _substitute_parameter(configuration, name, paths, value):
    token = "{{" + name + "}}"
    for path in paths:
        if _path_value(configuration, path) == token:
            _set_path(configuration, path, value)


def _assert_resolved_parameterized_configuration(compiled):
    configuration = compiled.static_configuration
    assert "${" not in json.dumps(configuration, sort_keys=True)
    for name, parameter in compiled.recipe_parameter_contract.parameters.items():
        token = "{{" + name + "}}"
        for path in parameter.recipe_paths:
            assert token == _path_value(configuration, path)


@pytest.mark.parametrize(
    "recipe_id,technique,training_form,image_family,template_key",
    REPRESENTATIVE_RECIPES,
)
def test_representative_verl_recipes_compile_with_source_parameter_metadata(
    recipe_id,
    technique,
    training_form,
    image_family,
    template_key,
):
    compiled = _compile(recipe_id)

    assert compiled.recipe.id == recipe_id
    assert compiled.recipe.source_path == f"{recipe_id}.yaml"
    assert compiled.target.kind == TargetKind.SMTJ_SERVERFUL
    assert compiled.target_artifact["customization_technique"] == technique
    assert compiled.target_artifact["training_form"] == training_form
    assert compiled.target_artifact["template_key"] == template_key
    assert compiled.target.image_or_service_identity["image_family"] == image_family
    assert compiled.target.image_or_service_identity["image_uri"].startswith(
        "839249767557.dkr.ecr.us-west-2.amazonaws.com/"
    )
    assert compiled.recipe_parameter_contract.parameters
    _assert_resolved_parameterized_configuration(compiled)
    assert "override_contract" not in compiled.target_artifact
    assert "override_bindings" not in compiled.target_artifact
    assert compiled.provenance.content_digests["target_artifact"].startswith("sha256:")


def test_serverful_compiler_consumes_existing_smtj_launch_json(monkeypatch):
    recipe_id = "fine-tuning/qwen-0_7_0/verl-sft-qwen-3-dot-5-4b-lora"
    original_run = verl_smtj_launch.SMTrainingGPURecipe.run
    launch_calls = []

    def tracked_run(stage):
        launch_calls.append(stage)
        return original_run(stage)

    monkeypatch.setattr(verl_smtj_launch.SMTrainingGPURecipe, "run", tracked_run)
    compiled = _compile(recipe_id)

    baseline_path = (
        REPO_ROOT
        / "tests"
        / "sm_jobs_workflow"
        / "sm_jobs_baseline_artifacts"
        / "with_launch_json"
        / "verl-sft-qwen-3-dot-5-4b-lora"
        / "launch.json"
    )
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    actual_definitions = _parameter_definitions(compiled)
    launch_definitions = baseline["recipe_override_parameters"]

    assert len(launch_calls) == 1
    assert "namespace" in actual_definitions
    for name, definition in launch_definitions.items():
        if name == "name":
            source_name = {key: value for key, value in actual_definitions[name].items() if key != "default"}
            launch_name = {key: value for key, value in definition.items() if key != "default"}
            assert source_name == launch_name
        else:
            assert actual_definitions[name] == definition
    assert (
        compiled.target.image_or_service_identity["image_uri"]
        == baseline["regional_parameters"]["smtj_regional_ecr_uri"]["gamma"]["us-west-2"]
    )
    assert compiled.provenance.details["source_launch_json_generated"] is True
    assert compiled.provenance.content_digests["source_launch_json"].startswith("sha256:")


@pytest.mark.parametrize("recipe_id", [entry[0] for entry in REPRESENTATIVE_RECIPES])
def test_packaged_recipe_matches_launcher_before_compiler_parameterization(recipe_id):
    packaged = OmegaConf.to_container(get_recipe(recipe_id).config, resolve=False, enum_to_str=True)
    launcher = OmegaConf.to_container(load_recipe_with_hydra(recipe_id), resolve=False, enum_to_str=True)

    assert packaged == launcher
    _assert_resolved_parameterized_configuration(_compile(recipe_id))


def test_compiler_propagates_parameter_placeholders_before_resolving_omegaconf():
    compiled = _compile(PROPAGATION_RECIPE)
    configuration = compiled.static_configuration
    parameters = compiled.recipe_parameter_contract.parameters

    assert parameters["rollout_n"].recipe_paths == (
        "training_config.actor_rollout_ref.actor.rollout_n",
        "training_config.actor_rollout_ref.ref.rollout_n",
        "training_config.actor_rollout_ref.rollout.n",
        "training_config.critic.rollout_n",
    )
    assert all(_path_value(configuration, path) == "{{rollout_n}}" for path in parameters["rollout_n"].recipe_paths)
    assert parameters["model_name_or_path"].recipe_paths == (
        "training_config.actor_rollout_ref.model.path",
        "training_config.actor_rollout_ref.rollout.prometheus.served_model_name",
        "training_config.critic.model.tokenizer_path",
    )
    assert all(
        _path_value(configuration, path) == "{{model_name_or_path}}"
        for path in parameters["model_name_or_path"].recipe_paths
    )


def test_recorded_paths_support_typed_runtime_substitution():
    compiled = _compile(PROPAGATION_RECIPE)
    bound = copy.deepcopy(compiled.static_configuration)
    paths = compiled.recipe_parameter_contract.parameters["rollout_n"].recipe_paths

    _substitute_parameter(bound, "rollout_n", paths, 4)

    assert all(_path_value(bound, path) == 4 for path in paths)
    assert all(isinstance(_path_value(bound, path), int) for path in paths)


def test_static_value_replaces_parameter_and_propagates_to_every_dependent_path():
    compiled = _compile(
        PROPAGATION_RECIPE,
        static_values={"training_config": {"actor_rollout_ref": {"rollout": {"n": 4}}}},
    )
    configuration = compiled.static_configuration

    assert configuration["training_config"]["actor_rollout_ref"]["rollout"]["n"] == 4
    assert configuration["training_config"]["actor_rollout_ref"]["actor"]["rollout_n"] == 4
    assert configuration["training_config"]["actor_rollout_ref"]["ref"]["rollout_n"] == 4
    assert configuration["training_config"]["critic"]["rollout_n"] == 4
    paths = compiled.recipe_parameter_contract.parameters["rollout_n"].recipe_paths
    assert paths == (
        "training_config.actor_rollout_ref.actor.rollout_n",
        "training_config.actor_rollout_ref.ref.rollout_n",
        "training_config.actor_rollout_ref.rollout.n",
        "training_config.critic.rollout_n",
    )
    bound = copy.deepcopy(configuration)
    _substitute_parameter(bound, "rollout_n", paths, 8)
    assert all(_path_value(bound, path) == 4 for path in paths)


def test_unapproved_omegaconf_resolver_is_rejected_before_evaluation():
    with pytest.raises(UnsupportedSource, match="unsupported OmegaConf resolvers") as error:
        verl._resolved_parameterized_configuration(
            {"value": "${oc.env:SECRET_VALUE}"},
            {},
            [],
            recipe_id="fine-tuning/example",
        )

    assert error.value.context["unsupported_resolvers"] == ["oc.env:value"]


def test_embedded_parameter_placeholder_is_rejected_to_preserve_typed_substitution():
    with pytest.raises(UnsupportedSource, match="embedded placeholders"):
        verl._resolved_parameterized_configuration(
            {"value": "prefix-{{value}}"},
            {},
            ["value"],
            recipe_id="fine-tuning/example",
        )


def test_verl_compilation_is_deterministic_and_cwd_independent(tmp_path, monkeypatch):
    recipe_id = REPRESENTATIVE_RECIPES[0][0]
    first = _compile(recipe_id)

    monkeypatch.chdir(tmp_path)
    second = _compile(recipe_id)

    assert canonical_json(first) == canonical_json(second)


def test_parameter_contract_has_actual_paths_and_no_execution_owner():
    compiled = _compile(REPRESENTATIVE_RECIPES[0][0])
    source = compiled.static_configuration

    assert {"name", "data_path", "output_path"} <= set(compiled.recipe_parameter_contract.parameters)
    for parameter in compiled.recipe_parameter_contract.parameters.values():
        serialized = parameter.model_dump(mode="json")
        assert "classification" not in serialized
        assert "target_kinds" not in serialized
        assert all(_path_exists(source, path) for path in parameter.recipe_paths)


def test_image_stage_is_required_and_never_guessed():
    with pytest.raises(InvalidTarget, match="options.image_stage"):
        compile_recipe_target(
            {
                "recipe_id": REPRESENTATIVE_RECIPES[0][0],
                "target_kind": "smtj_serverful",
                "region": "us-west-2",
                "source_revision": SOURCE_REVISION,
            }
        )


def test_invalid_image_stage_fails_before_launch_generation(monkeypatch):
    def unexpected_launch(_request):
        pytest.fail("launch generation must not run for an invalid image stage")

    monkeypatch.setattr(verl, "generate_smtj_launch_json", unexpected_launch)
    with pytest.raises(InvalidTarget, match="options.image_stage one of"):
        compile_recipe_target(
            {
                "recipe_id": REPRESENTATIVE_RECIPES[0][0],
                "target_kind": "smtj_serverful",
                "region": "us-west-2",
                "source_revision": SOURCE_REVISION,
                "options": {"image_stage": "invalid"},
            }
        )


def test_missing_recipe_version_is_structured_unsupported():
    with pytest.raises(UnsupportedSource, match="does not declare version"):
        verl._recipe_version({}, REPRESENTATIVE_RECIPES[0][0])


def test_malformed_processor_metadata_is_structured_unsupported(monkeypatch):
    class MalformedProcessor:
        def __init__(self, **_kwargs):
            pass

        def process_recipe(self, recipe_file_path):
            pass

        def get_additional_data(self, recipe_id):
            return ({}, {})

    monkeypatch.setattr(verl, "VerlRecipeTemplateProcessor", MalformedProcessor)
    request = CompileRecipeTargetRequest(
        recipe_id=REPRESENTATIVE_RECIPES[0][0],
        target_kind=TargetKind.SMTJ_SERVERFUL,
        region="us-west-2",
        source_revision=SOURCE_REVISION,
        options={"image_stage": "gamma"},
    )

    with pytest.raises(UnsupportedSource, match="source classification failed"):
        verl._collect_source_facts(request, platform="sm_jobs")


def test_processor_filesystem_failure_is_structured_unsupported(monkeypatch):
    class BrokenProcessor:
        def __init__(self, **_kwargs):
            raise OSError("template unavailable")

    monkeypatch.setattr(verl, "VerlRecipeTemplateProcessor", BrokenProcessor)
    request = CompileRecipeTargetRequest(
        recipe_id=REPRESENTATIVE_RECIPES[0][0],
        target_kind=TargetKind.SMTJ_SERVERFUL,
        region="us-west-2",
        source_revision=SOURCE_REVISION,
        options={"image_stage": "gamma"},
    )

    with pytest.raises(UnsupportedSource, match="template unavailable"):
        verl._collect_source_facts(request, platform="sm_jobs")


def test_serverful_launch_wrapper_preserves_missing_source_error():
    with pytest.raises(UnsupportedSource, match="was not found"):
        compile_recipe_target(
            {
                "recipe_id": "fine-tuning/missing/verl-does-not-exist",
                "target_kind": "smtj_serverful",
                "region": "us-west-2",
                "source_revision": SOURCE_REVISION,
                "options": {"image_stage": "gamma"},
            }
        )
