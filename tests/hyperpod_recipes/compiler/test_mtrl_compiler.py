import copy
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from hyperpod_recipes import get_recipe, list_recipes
from hyperpod_recipes.compiler import compile_recipe_target, mtrl
from hyperpod_recipes.contracts import InvalidTarget, UnsupportedSource
from launcher.recipe_templatization.mtrl.mtrl_recipe_template_processor import (
    MtrlRecipeTemplateProcessor,
)
from launcher.recipe_templatization.mtrl_eval.mtrl_eval_recipe_template_processor import (
    MtrlEvalRecipeTemplateProcessor,
)

SOURCE_REVISION = "111b08bb910a1bde920e2f4673b262ac3b19efc1"
TRAINING_RECIPE = "fine-tuning/qwen-0_7_0/mtrl-qwen-3-dot-6-27b-lora"
EVALUATION_RECIPE = "evaluation/mtrl/mtrl_eval"
BASE_MODEL_ARN = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/SageMakerPublicHub/Model/qwen/1.0.0"
REPO_ROOT = Path(__file__).resolve().parents[3]


def _compile_training(recipe_id=TRAINING_RECIPE):
    return compile_recipe_target(
        {
            "recipe_id": recipe_id,
            "target_kind": "agentrft_training",
            "region": "us-west-2",
            "source_revision": SOURCE_REVISION,
            "options": {"base_model_arn": BASE_MODEL_ARN},
        }
    )


def _compile_evaluation():
    return compile_recipe_target(
        {
            "recipe_id": EVALUATION_RECIPE,
            "target_kind": "agentrft_evaluation",
            "region": "us-west-2",
            "source_revision": SOURCE_REVISION,
            "options": {"base_model_arn": BASE_MODEL_ARN},
        }
    )


def _plain_source(recipe_id):
    source = OmegaConf.to_container(get_recipe(recipe_id).config, resolve=False, enum_to_str=True)
    assert isinstance(source, dict)
    return source


def _definitions(compiled):
    return {
        name: {key: value for key, value in spec.model_dump(mode="json").items() if key != "recipe_paths"}
        for name, spec in compiled.recipe_parameter_contract.parameters.items()
    }


def _expected_paths(processor, definitions, source):
    result = {name: [] for name in definitions}
    for path, value in processor.flatten_template(processor.matched_template, "all").items():
        if not isinstance(value, str) or not value.startswith("{{") or not value.endswith("}}"):
            continue
        name = value[2:-2]
        if name in definitions and processor._path_in_recipe(source, path):
            result[name].append(path)
    return {name: sorted(paths) for name, paths in sorted(result.items())}


def test_all_current_mtrl_git_recipes_compile_to_service_descriptors():
    recipes = [recipe for recipe in list_recipes() if recipe.name.split("/")[-1].startswith("mtrl")]
    compiled = []
    for recipe in recipes:
        target_kind = "agentrft_evaluation" if "evaluation/mtrl" in recipe.recipe_id else "agentrft_training"
        compiled.append(
            compile_recipe_target(
                {
                    "recipe_id": recipe.recipe_id,
                    "target_kind": target_kind,
                    "region": "us-west-2",
                    "source_revision": SOURCE_REVISION,
                    "options": {"base_model_arn": BASE_MODEL_ARN},
                }
            )
        )

    assert len(recipes) >= 7
    assert len(compiled) == len(recipes)
    assert sum(target.target_artifact.get("training_type") == "LORA" for target in compiled) == len(recipes) - 1
    assert sum(target.target_artifact["job_category"] == "AgentRFTEvaluation" for target in compiled) == 1
    assert all(target.provenance.details["hub_lookup_performed"] is False for target in compiled)


@pytest.mark.parametrize(
    ("recipe_id", "target_kind"),
    [
        (TRAINING_RECIPE, "agentrft_training"),
        (EVALUATION_RECIPE, "agentrft_evaluation"),
    ],
)
def test_mtrl_static_values_are_preserved(recipe_id, target_kind):
    compiled = compile_recipe_target(
        {
            "recipe_id": recipe_id,
            "target_kind": target_kind,
            "region": "us-west-2",
            "source_revision": SOURCE_REVISION,
            "static_values": {"run": {"compiler_marker": "retained"}},
            "options": {"base_model_arn": BASE_MODEL_ARN},
        }
    )

    assert compiled.static_configuration["run"]["compiler_marker"] == "retained"
    assert compiled.provenance.content_digests["static_configuration"].startswith("sha256:")


def test_missing_service_model_reference_is_structured_unsupported():
    with pytest.raises(UnsupportedSource) as error:
        compile_recipe_target(
            {
                "recipe_id": TRAINING_RECIPE,
                "target_kind": "agentrft_training",
                "region": "us-west-2",
                "source_revision": SOURCE_REVISION,
            }
        )

    assert error.value.context["report"]["reason_code"] == "missing_agentrft_service_model_reference"


def test_missing_container_metadata_reports_the_platform():
    processor_type = type(
        "UnavailableProcessor",
        (),
        {
            "platform": "sm_jobs",
            "process_recipe": lambda self, recipe_file_path: None,
            "get_additional_data": lambda self, recipe_id: None,
        },
    )

    with pytest.raises(UnsupportedSource, match="no container or regional parameters.*sm_jobs"):
        mtrl._processor_data(processor_type, TRAINING_RECIPE)


def test_processor_construction_failure_is_structured_unsupported():
    class BrokenProcessor:
        def __init__(self, **_kwargs):
            raise ValueError("invalid processor template")

    with pytest.raises(UnsupportedSource, match="invalid processor template"):
        mtrl._processor_data(BrokenProcessor, TRAINING_RECIPE)


@pytest.mark.parametrize(
    "static_values",
    [
        {"recipe_version": "overridden"},
        {"run": {"model_type": "other"}},
        {"model": {"lora_rank": 0}},
    ],
)
def test_mtrl_static_values_cannot_override_source_identity(static_values):
    with pytest.raises(InvalidTarget, match="cannot override source identity field"):
        compile_recipe_target(
            {
                "recipe_id": TRAINING_RECIPE,
                "target_kind": "agentrft_training",
                "region": "us-west-2",
                "source_revision": SOURCE_REVISION,
                "static_values": static_values,
                "options": {"base_model_arn": BASE_MODEL_ARN},
            }
        )


def test_non_mapping_run_configuration_is_structured_unsupported(monkeypatch):
    monkeypatch.setattr(
        mtrl,
        "_load_source",
        lambda recipe_id: (object(), {"run": "invalid", "version": "1.0"}, "source"),
    )

    with pytest.raises(UnsupportedSource, match="non-mapping run configuration"):
        _compile_training()


def test_missing_recipe_version_is_structured_unsupported():
    with pytest.raises(UnsupportedSource, match="does not declare recipe_version or version"):
        mtrl._recipe_version({}, TRAINING_RECIPE)


@pytest.mark.parametrize("rank", ["${unresolved.rank}", "invalid", -1])
def test_invalid_lora_rank_is_structured_unsupported(rank):
    with pytest.raises(UnsupportedSource, match="model.lora_rank"):
        mtrl._training_type({"model": {"lora_rank": rank}}, TRAINING_RECIPE)


def test_training_contract_matches_complete_selected_processor_output():
    source = _plain_source(TRAINING_RECIPE)
    processor = MtrlRecipeTemplateProcessor(
        staging_cfg=copy.deepcopy(source),
        template_path=str(
            REPO_ROOT / "launcher" / "recipe_templatization" / "mtrl" / "mtrl_recipe_template_parameters.json"
        ),
        platform="sm_jobs",
    )
    processor.process_recipe(recipe_file_path=TRAINING_RECIPE)
    _, expected_definitions, _ = processor.get_additional_data(TRAINING_RECIPE)
    expected_paths = _expected_paths(processor, expected_definitions, source)

    compiled = _compile_training()

    assert _definitions(compiled) == expected_definitions
    assert {
        name: list(spec.recipe_paths) for name, spec in compiled.recipe_parameter_contract.parameters.items()
    } == expected_paths
    assert compiled.target_artifact["job_category"] == "AgentRFT"
    assert compiled.target_artifact["job_config_schema_version"] == "1.0.0"
    assert "override_contract" not in compiled.target_artifact
    assert "hyperparameter_defaults" not in compiled.target_artifact


def test_evaluation_contract_uses_processor_metadata_without_reconstruction():
    source = _plain_source(EVALUATION_RECIPE)
    processor = MtrlEvalRecipeTemplateProcessor(
        staging_cfg=copy.deepcopy(source),
        template_path=str(
            REPO_ROOT / "launcher" / "recipe_templatization" / "mtrl_eval" / "mtrl_eval_recipe_template_parameters.json"
        ),
        platform="sm_jobs",
    )
    processor.process_recipe(recipe_file_path=EVALUATION_RECIPE)
    _, expected_definitions, _ = processor.get_additional_data(EVALUATION_RECIPE)

    compiled = _compile_evaluation()

    assert _definitions(compiled) == expected_definitions
    assert compiled.target_artifact["job_category"] == "AgentRFTEvaluation"
    assert "sampling_temperature" not in compiled.recipe_parameter_contract.parameters
    assert "override_contract" not in compiled.target_artifact
    assert "supported_modes" not in compiled.target_artifact
    assert compiled.output_contract.profile == "agentrft_evaluation"


def test_compiler_keeps_processor_category_as_display_metadata_only():
    compiled = _compile_training()

    assert any(
        "category" in parameter.model_dump(mode="json")
        for parameter in compiled.recipe_parameter_contract.parameters.values()
    )
    assert all(
        "classification" not in parameter.model_dump(mode="json")
        for parameter in compiled.recipe_parameter_contract.parameters.values()
    )


def test_requested_training_type_must_match_source_recipe():
    with pytest.raises(InvalidTarget, match="conflicts with Git recipe type"):
        compile_recipe_target(
            {
                "recipe_id": TRAINING_RECIPE,
                "target_kind": "agentrft_training",
                "region": "us-west-2",
                "source_revision": SOURCE_REVISION,
                "options": {
                    "base_model_arn": BASE_MODEL_ARN,
                    "training_type": "FULL_RANK",
                },
            }
        )
