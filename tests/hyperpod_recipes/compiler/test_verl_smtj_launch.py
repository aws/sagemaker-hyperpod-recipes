import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from hyperpod_recipes.compiler import verl_smtj_launch
from hyperpod_recipes.compiler.api import CompileRecipeTargetRequest
from hyperpod_recipes.contracts import InvalidTarget, UnsupportedSource

SOURCE_REVISION = "111b08bb910a1bde920e2f4673b262ac3b19efc1"
REPO_ROOT = Path(__file__).resolve().parents[3]
SMTJ_LAUNCH_GOLDEN = (
    REPO_ROOT
    / "tests"
    / "sm_jobs_workflow"
    / "sm_jobs_baseline_artifacts"
    / "with_launch_json"
    / "verl-sft-qwen-3-dot-5-4b-lora"
    / "launch.json"
)
VERL_RECIPE = "fine-tuning/qwen-0_7_0/verl-sft-qwen-3-dot-5-4b-fft"
MTRL_RECIPE = "fine-tuning/qwen-0_7_0/mtrl-qwen-3-dot-6-27b-lora"
REGISTRY = "123456789012.dkr.ecr.us-west-2.amazonaws.com"
COMPILE_DIRECTORY_PATTERN = "hyperpod-recipes-smtj-compile-*"
VALID_LAUNCH_JSON = {
    "metadata": {"Name": "verl-sft-qwen-3-dot-5-4b-fft"},
    "recipe_override_parameters": {"learning_rate": {"type": "float"}},
    "regional_parameters": {"smtj_regional_ecr_uri": {}},
    "training_recipe.yaml": "run:\n  name: verl-sft-qwen-3-dot-5-4b-fft\n",
}


def _request(**options):
    """Build one SMTJ compile request for the representative VeRL recipe."""

    return CompileRecipeTargetRequest(
        recipe_id=VERL_RECIPE,
        target_kind="smtj_serverful",
        region="us-west-2",
        source_revision=SOURCE_REVISION,
        options=options,
    )


def _launch_with_files(monkeypatch, tmp_path, files):
    """Run the SMTJ adapter with a launcher stand-in that writes the given output files."""

    class WritingStage:
        """Write launcher output into the adapter's isolated compile directory."""

        def __init__(self, output_dir):
            self.output_dir = output_dir

        def run(self):
            for relative_path, content in files.items():
                path = self.output_dir / relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")

    monkeypatch.setattr(
        verl_smtj_launch,
        "_compose_launcher_config",
        lambda _request, output_dir, _config_dir: output_dir,
    )
    monkeypatch.setattr(verl_smtj_launch, "SMTrainingGPURecipe", WritingStage)
    return verl_smtj_launch.generate_smtj_launch_json(_request(scratch_dir=str(tmp_path)))


def test_smtj_launch_returns_generated_launch_json_and_removes_compile_directory(monkeypatch, tmp_path):
    launch_json = _launch_with_files(monkeypatch, tmp_path, {"job/launch.json": json.dumps(VALID_LAUNCH_JSON)})

    assert launch_json == VALID_LAUNCH_JSON
    assert not list(tmp_path.glob(COMPILE_DIRECTORY_PATTERN))


@pytest.mark.parametrize(
    ("files", "message"),
    [
        pytest.param({}, "Expected one SMTJ launch.json, found 0", id="missing"),
        pytest.param(
            {
                "first/launch.json": json.dumps(VALID_LAUNCH_JSON),
                "second/launch.json": json.dumps(VALID_LAUNCH_JSON),
            },
            "Expected one SMTJ launch.json, found 2",
            id="duplicate",
        ),
        pytest.param({"job/launch.json": "{"}, "unreadable launch.json", id="invalid_json"),
        pytest.param({"job/launch.json": "[]"}, "not an object", id="non_object"),
        pytest.param(
            {
                "job/launch.json": json.dumps(
                    {key: value for key, value in VALID_LAUNCH_JSON.items() if key != "metadata"}
                )
            },
            "missing mapping 'metadata'",
            id="missing_metadata",
        ),
        pytest.param(
            {"job/launch.json": json.dumps({**VALID_LAUNCH_JSON, "training_recipe.yaml": "  "})},
            "missing non-empty training_recipe.yaml",
            id="empty_training_recipe",
        ),
    ],
)
def test_smtj_launch_rejects_incomplete_launcher_output(monkeypatch, tmp_path, files, message):
    with pytest.raises(InvalidTarget, match=message):
        _launch_with_files(monkeypatch, tmp_path, files)

    assert not list(tmp_path.glob(COMPILE_DIRECTORY_PATTERN))


def test_smtj_launch_failure_clears_hydra_and_returns_contract_error(monkeypatch, tmp_path):
    clear_calls = []

    class FailingStage:
        """Simulate an unexpected exception from the existing launcher."""

        def __init__(self, _cfg):
            pass

        def run(self):
            raise RuntimeError("render failed")

    monkeypatch.setattr(verl_smtj_launch, "_compose_launcher_config", lambda *_args: object())
    monkeypatch.setattr(verl_smtj_launch, "SMTrainingGPURecipe", FailingStage)
    monkeypatch.setattr(verl_smtj_launch.GlobalHydra.instance(), "clear", lambda: clear_calls.append(True))

    with pytest.raises(UnsupportedSource, match="Existing SMTJ launch.json generation failed.*render failed") as error:
        verl_smtj_launch.generate_smtj_launch_json(_request(scratch_dir=str(tmp_path)))

    assert error.value.context == {"recipe_id": VERL_RECIPE}
    assert clear_calls == [True]
    assert not list(tmp_path.glob(COMPILE_DIRECTORY_PATTERN))


@pytest.mark.parametrize("existing_entry", [None, "file"], ids=["missing", "file"])
def test_smtj_scratch_dir_must_be_an_existing_directory_before_launching(monkeypatch, tmp_path, existing_entry):
    scratch_dir = tmp_path / "scratch"
    if existing_entry == "file":
        scratch_dir.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(
        verl_smtj_launch,
        "_compose_launcher_config",
        lambda *_args: pytest.fail("the launcher must not run with an invalid scratch directory"),
    )

    with pytest.raises(InvalidTarget, match="options.scratch_dir is not a directory"):
        verl_smtj_launch.generate_smtj_launch_json(_request(scratch_dir=str(scratch_dir)))


def test_launcher_instance_type_uses_the_first_declared_type_in_native_form():
    assert verl_smtj_launch._launcher_instance_type(VERL_RECIPE) == "p5.48xlarge"


def test_launcher_instance_type_rejects_a_non_verl_recipe():
    with pytest.raises(UnsupportedSource, match="is not a VeRL recipe") as error:
        verl_smtj_launch._launcher_instance_type(MTRL_RECIPE)

    assert error.value.context == {"recipe_id": MTRL_RECIPE}


@pytest.mark.parametrize(
    ("config", "message"),
    [
        pytest.param(["not", "a", "mapping"], "must compose to a mapping", id="non_mapping"),
        pytest.param({"instance_types": []}, "does not declare an instance type", id="no_instance_types"),
        pytest.param({"instance_types": [48]}, "does not declare an instance type", id="non_string_instance_type"),
    ],
)
def test_launcher_instance_type_rejects_a_recipe_without_a_usable_instance_type(monkeypatch, config, message):
    recipe = SimpleNamespace(path=Path("verl-example.yaml"), config=OmegaConf.create(config))
    monkeypatch.setattr(verl_smtj_launch, "get_recipe", lambda _recipe_id: recipe)

    with pytest.raises(UnsupportedSource, match=message):
        verl_smtj_launch._launcher_instance_type("fine-tuning/example/verl-example")


@pytest.mark.parametrize(
    ("repository_tag", "family"),
    [
        ("hyperpod-recipes-verl-0-7-0:verl-v1.1.12-smtj-megatron", "verl-0.7.0-megatron"),
        ("hyperpod-recipes-verl-0-7-0:verl-v1.1.12-smtj-vllm012", "verl-0.7.0-vllm012"),
        ("hyperpod-recipes-verl-0-7-0:verl-v1.1.12-smtj-tf58", "verl-0.7.0-tf58"),
        ("hyperpod-recipes-verl-0-9-0:verl-v1.0.0-smtj", "verl-0.9.0"),
        ("hyperpod-recipes-verl-0-7-0:verl-v1.1.12-smtj", "verl-0.7.0"),
        ("hyperpod-recipes:verl-v1.0.0-smtj", "verl"),
    ],
)
def test_image_family_identifies_each_declared_verl_image(repository_tag, family):
    assert verl_smtj_launch.image_family_from_uri(f"{REGISTRY}/{repository_tag}") == family


def test_image_family_rejects_an_unrecognized_image():
    with pytest.raises(InvalidTarget, match="Cannot identify the VeRL image family"):
        verl_smtj_launch.image_family_from_uri(f"{REGISTRY}/custom-trainer:latest")


def test_launch_recipe_bindings_finds_placeholders_in_existing_smtj_output():
    launch_json = json.loads(SMTJ_LAUNCH_GOLDEN.read_text(encoding="utf-8"))

    bindings = verl_smtj_launch.launch_recipe_bindings(
        launch_json,
        ["global_batch_size", "dataset_max_len", "name", "not_a_parameter"],
    )

    assert "training_config.data.train_batch_size" in bindings["global_batch_size"]
    assert "training_config.data.max_length" in bindings["dataset_max_len"]
    assert "run.name" in bindings["name"]
    assert "not_a_parameter" not in bindings


def test_launch_recipe_bindings_records_only_exact_placeholder_slots():
    launch_json = {
        "training_recipe.yaml": """\
run:
  name: '{{name}}'
training_config:
  critic:
    optim:
      lr: '{{learning_rate}}'
  actor:
    optim:
      lr: '{{learning_rate}}'
  trainer_callbacks:
  - output_path: '{{output_path}}'
  checkpoint_dir: 's3://bucket/{{output_path}}/checkpoints'
"""
    }

    bindings = verl_smtj_launch.launch_recipe_bindings(launch_json, ["learning_rate", "output_path", "max_epochs"])

    # Paths are sorted, list items carry their index, embedded tokens are not slots,
    # and requested names without a slot are omitted.
    assert bindings == {
        "learning_rate": ["training_config.actor.optim.lr", "training_config.critic.optim.lr"],
        "output_path": ["training_config.trainer_callbacks[0].output_path"],
    }


@pytest.mark.parametrize(
    ("content", "message"),
    [
        pytest.param("training_config: [unclosed", "invalid training_recipe.yaml content", id="invalid_yaml"),
        pytest.param("- first\n- second\n", "must contain a mapping", id="non_mapping"),
    ],
)
def test_launch_recipe_bindings_rejects_an_unusable_training_recipe(content, message):
    with pytest.raises(InvalidTarget, match=message):
        verl_smtj_launch.launch_recipe_bindings({"training_recipe.yaml": content}, ["learning_rate"])
