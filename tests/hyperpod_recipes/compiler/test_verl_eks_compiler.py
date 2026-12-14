import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from hyperpod_recipes.compiler import compile_recipe_target, verl, verl_eks
from hyperpod_recipes.compiler.api import CompileRecipeTargetRequest
from hyperpod_recipes.contracts import InvalidTarget, UnsupportedSource, canonical_json

SOURCE_REVISION = "111b08bb910a1bde920e2f4673b262ac3b19efc1"
REPO_ROOT = Path(__file__).resolve().parents[3]
RAY_RECIPE = "fine-tuning/llama/verl-grpo-rlvr-llama-3-dot-1-8b-instruct-lora"
NON_RAY_RECIPE = "fine-tuning/qwen-0_7_0/verl-sft-qwen-3-dot-5-4b-fft"
PROPAGATION_RECIPE = "fine-tuning/gemma4-0_7_0/verl-grpo-rlvr-gemma-4-e4b-it-lora"


def _helm_path():
    path = os.environ.get("HYPERPOD_RECIPES_TEST_HELM") or shutil.which("helm")
    if not path:
        pytest.skip("EKS parity requires a Helm executable")
    return path


def _compile(recipe_id, instance_type):
    return compile_recipe_target(
        {
            "recipe_id": recipe_id,
            "target_kind": "hyperpod_eks",
            "region": "us-west-2",
            "source_revision": SOURCE_REVISION,
            "options": {
                "image_stage": "gamma",
                "instance_type": instance_type,
                "helm_path": _helm_path(),
                "scratch_dir": os.environ.get("KIROCREW_SCRATCH"),
            },
        }
    )


def _parse_template(value):
    """Replace recipe placeholders before parsing one embedded YAML document."""

    normalized = re.sub(r"\{\{([^{}]+)\}\}", r"PLACEHOLDER_\1", value)
    return yaml.safe_load(normalized)


def _parsed_training_config(content):
    """Parse the ConfigMap and both embedded YAML documents for semantic comparison."""

    resource = yaml.safe_load(content)
    embedded = yaml.safe_load(resource["data"]["config.yaml"])
    recipe_name = next(iter(embedded))
    embedded[recipe_name] = _parse_template(embedded[recipe_name])
    resource["data"]["config.yaml"] = embedded
    resource["data"]["verl_config.yaml"] = _parse_template(resource["data"]["verl_config.yaml"])
    return resource


def test_k8s_source_processing_propagates_placeholders_before_helm_rendering():
    request = CompileRecipeTargetRequest(
        recipe_id=PROPAGATION_RECIPE,
        target_kind="hyperpod_eks",
        region="us-west-2",
        source_revision=SOURCE_REVISION,
    )

    facts = verl._collect_source_facts(request, platform="k8s")

    assert "${" not in json.dumps(facts.static_config, sort_keys=True)
    assert "training_config.actor_rollout_ref.actor.rollout_n" in facts.parameter_paths["rollout_n"]
    assert "training_config.critic.rollout_n" in facts.parameter_paths["rollout_n"]


def test_k8s_static_values_propagate_before_helm_rendering():
    request = CompileRecipeTargetRequest(
        recipe_id=PROPAGATION_RECIPE,
        target_kind="hyperpod_eks",
        region="us-west-2",
        source_revision=SOURCE_REVISION,
        static_values={"training_config": {"actor_rollout_ref": {"rollout": {"n": 4}}}},
    )

    facts = verl._collect_source_facts(request, platform="k8s")
    actor_rollout_ref = facts.static_config["training_config"]["actor_rollout_ref"]

    assert actor_rollout_ref["rollout"]["n"] == 4
    assert actor_rollout_ref["actor"]["rollout_n"] == 4
    assert actor_rollout_ref["ref"]["rollout_n"] == 4
    assert facts.static_config["training_config"]["critic"]["rollout_n"] == 4
    assert facts.parameter_paths["rollout_n"] == [
        "training_config.actor_rollout_ref.actor.rollout_n",
        "training_config.actor_rollout_ref.ref.rollout_n",
        "training_config.actor_rollout_ref.rollout.n",
        "training_config.critic.rollout_n",
    ]


def test_config_map_reuses_configuration_and_preserves_scalar_placeholder_types():
    content = """\
apiVersion: v1
kind: ConfigMap
metadata:
  name: training-config-{{name}}
data:
  config.yaml: |-
    old.yaml: |
      training_config:
        data:
          train_batch_size: {{global_batch_size}}
          shuffle: {{shuffle}}
  verl_config.yaml: |-
    data:
      train_batch_size: {{global_batch_size}}
      shuffle: {{shuffle}}
"""
    configuration = {
        "run": {"name": "compiled"},
        "training_config": {
            "data": {
                "train_batch_size": "{{global_batch_size}}",
                "shuffle": "{{shuffle}}",
            },
            "model": {"path": "{{model_name_or_path}}"},
        },
    }
    parameter_definitions = {
        "global_batch_size": {"type": "integer"},
        "shuffle": {"type": "boolean"},
        "model_name_or_path": {"type": "string"},
    }

    replaced = verl_eks._replace_config_map_configuration(content, configuration, parameter_definitions)
    assert replaced is not None
    assert "train_batch_size: {{global_batch_size}}" in replaced
    assert "shuffle: {{shuffle}}" in replaced
    parsed = _parsed_training_config(replaced)
    expected_configuration = _parse_template(yaml.safe_dump(configuration, sort_keys=False))
    expected_training = _parse_template(yaml.safe_dump(configuration["training_config"], sort_keys=False))

    assert next(iter(parsed["data"]["config.yaml"].values())) == expected_configuration
    assert parsed["data"]["verl_config.yaml"] == expected_training

    bound = (
        replaced.replace("{{global_batch_size}}", "128")
        .replace("{{shuffle}}", "true")
        .replace("{{model_name_or_path}}", "example/model")
    )
    bound_config = _parsed_training_config(bound)
    named_config = next(iter(bound_config["data"]["config.yaml"].values()))
    assert named_config["training_config"]["data"]["train_batch_size"] == 128
    assert named_config["training_config"]["data"]["shuffle"] is True
    assert bound_config["data"]["verl_config.yaml"]["data"]["train_batch_size"] == 128
    assert bound_config["data"]["verl_config.yaml"]["data"]["shuffle"] is True


def test_config_map_keeps_the_top_level_layout_of_the_pytorch_job_chart():
    # The HyperPodPyTorchJob chart renders an empty "<recipe>_hydra.yaml" key followed by the recipe's own
    # top-level keys; the training container reads training_config from the top level.
    content = """\
apiVersion: v1
kind: ConfigMap
metadata:
  name: training-config-{{name}}
data:
  config.yaml: |-
    old_hydra.yaml: |-
    run:
      name: old
    training_config:
      data:
        train_batch_size: {{global_batch_size}}
  verl_config.yaml: |-
    data:
      train_batch_size: {{global_batch_size}}
"""
    configuration = {
        "run": {"name": "compiled"},
        "training_config": {"data": {"train_batch_size": "{{global_batch_size}}"}},
    }
    parameter_definitions = {"global_batch_size": {"type": "integer"}}

    replaced = verl_eks._replace_config_map_configuration(content, configuration, parameter_definitions)
    assert replaced is not None
    assert "train_batch_size: {{global_batch_size}}" in replaced
    bound = _parse_template(replaced.replace("{{global_batch_size}}", "128"))
    config_document = yaml.safe_load(bound["data"]["config.yaml"])
    assert list(config_document) == ["old_hydra.yaml", "run", "training_config"]
    assert config_document["old_hydra.yaml"] == ""
    assert config_document["run"]["name"] == "compiled"
    assert config_document["training_config"]["data"]["train_batch_size"] == 128
    assert yaml.safe_load(bound["data"]["verl_config.yaml"])["data"]["train_batch_size"] == 128


def test_config_map_rejects_config_yaml_with_several_named_recipes():
    content = """\
apiVersion: v1
kind: ConfigMap
metadata:
  name: training-config-{{name}}
data:
  config.yaml: |-
    first_hydra.yaml: |
      run: {}
    second_hydra.yaml: |
      run: {}
  verl_config.yaml: |-
    data: {}
"""
    with pytest.raises(InvalidTarget, match="exactly one named recipe"):
        verl_eks._replace_config_map_configuration(content, {"training_config": {}}, {})


def test_non_ray_eks_compile_handles_unquoted_scalar_placeholders_without_helm(tmp_path, monkeypatch):
    helm = tmp_path / "helm"
    helm.write_text("test helm", encoding="utf-8")
    helm.chmod(0o755)
    launch_json = {
        "training-config.yaml": """\
apiVersion: v1
kind: ConfigMap
metadata:
  name: training-config-{{name}}
data:
  config.yaml: |-
    old.yaml: |
      training_config:
        data:
          train_batch_size: {{global_batch_size}}
  verl_config.yaml: |-
    data:
      train_batch_size: {{global_batch_size}}
""",
        "training.yaml": """\
apiVersion: sagemaker.amazonaws.com/v1
kind: HyperPodPyTorchJob
metadata:
  name: {{name}}
  namespace: {{namespace}}
""",
    }
    monkeypatch.setattr(verl_eks, "_helm_version", lambda _helm: "v3.16.4")
    monkeypatch.setattr(
        verl_eks,
        "_render_launch_json",
        lambda *_args: (launch_json, "k8s_template/launch.json"),
    )

    compiled = compile_recipe_target(
        {
            "recipe_id": NON_RAY_RECIPE,
            "target_kind": "hyperpod_eks",
            "region": "us-west-2",
            "source_revision": SOURCE_REVISION,
            "options": {
                "image_stage": "gamma",
                "instance_type": "ml.p5.48xlarge",
                "helm_path": str(helm),
            },
        }
    )
    config_map_content = next(
        resource["content"]
        for resource in compiled.target_artifact["resource_files"]
        if resource["kind"] == "ConfigMap"
    )

    assert "train_batch_size: {{global_batch_size}}" in config_map_content
    bound = config_map_content.replace("{{global_batch_size}}", "128")
    parsed = _parsed_training_config(bound)
    assert parsed["data"]["verl_config.yaml"]["data"]["train_batch_size"] == 128


def test_non_recipe_config_map_is_not_rewritten():
    content = """\
apiVersion: v1
kind: ConfigMap
metadata:
  name: support-config
data:
  settings.yaml: |-
    enabled: true
"""

    assert (
        verl_eks._replace_config_map_configuration(
            content,
            {"training_config": {}},
            {},
        )
        is None
    )


def test_eks_compiler_replaces_the_launcher_config_map_with_shared_configuration(tmp_path, monkeypatch):
    helm = tmp_path / "helm"
    helm.write_text("test helm", encoding="utf-8")
    helm.chmod(0o755)
    baseline_path = (
        REPO_ROOT
        / "tests"
        / "ray_k8s_workflow"
        / "k8s_baseline_artifacts"
        / "verl-grpo-llama-3-dot-1-8b-instruct-lora"
        / "k8s_template"
        / "launch.json"
    )
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    monkeypatch.setattr(verl_eks, "_helm_version", lambda _helm: "v3.16.4")
    monkeypatch.setattr(
        verl_eks,
        "_render_launch_json",
        lambda *_args: (baseline, "k8s_template/launch.json"),
    )

    compiled = compile_recipe_target(
        {
            "recipe_id": RAY_RECIPE,
            "target_kind": "hyperpod_eks",
            "region": "us-west-2",
            "source_revision": SOURCE_REVISION,
            "options": {
                "image_stage": "gamma",
                "instance_type": "ml.p4de.24xlarge",
                "helm_path": str(helm),
            },
        }
    )
    config_map_content = next(
        resource["content"]
        for resource in compiled.target_artifact["resource_files"]
        if resource["kind"] == "ConfigMap"
    )
    parsed = _parsed_training_config(config_map_content)
    expected_configuration = _parse_template(yaml.safe_dump(compiled.static_configuration, sort_keys=False))
    expected_training = _parse_template(
        yaml.safe_dump(compiled.static_configuration["training_config"], sort_keys=False)
    )

    assert next(iter(parsed["data"]["config.yaml"].values())) == expected_configuration
    assert parsed["data"]["verl_config.yaml"] == expected_training
    assert "${" not in config_map_content
    assert "train_batch_size: {{global_batch_size}}" in config_map_content
    assert "train_batch_size: '{{global_batch_size}}'" not in config_map_content


def test_ray_eks_compiler_matches_existing_launch_json_golden():
    compiled = _compile(RAY_RECIPE, "ml.p4de.24xlarge")
    baseline_path = (
        REPO_ROOT
        / "tests"
        / "ray_k8s_workflow"
        / "k8s_baseline_artifacts"
        / "verl-grpo-llama-3-dot-1-8b-instruct-lora"
        / "k8s_template"
        / "launch.json"
    )
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    actual = {
        resource["name"]: resource["content"]
        .replace("{{storage_claim_name}}", "fsx-claim")
        .replace("{{storage_mount_path}}", "/data")
        for resource in compiled.target_artifact["resource_files"]
    }

    actual_config_map = _parsed_training_config(actual["training-config.yaml"])
    baseline_config_map = _parsed_training_config(baseline["training-config.yaml"])
    actual_named_configs = actual_config_map["data"]["config.yaml"]
    expected_configuration = _parse_template(yaml.safe_dump(compiled.static_configuration, sort_keys=False))
    expected_training = _parse_template(
        yaml.safe_dump(compiled.static_configuration["training_config"], sort_keys=False)
    )
    assert len(actual_named_configs) == 1
    assert next(iter(actual_named_configs.values())) == expected_configuration
    assert actual_config_map["data"]["verl_config.yaml"] == expected_training
    assert "${" not in actual["training-config.yaml"]

    # Configuration content intentionally differs from the old launcher golden because
    # compiler placeholders now propagate through every OmegaConf reference. The outer
    # ConfigMap identity remains unchanged.
    del actual_config_map["data"]
    del baseline_config_map["data"]
    assert actual_config_map == baseline_config_map
    assert actual["training.yaml"] == baseline["training.yaml"]
    assert compiled.target_artifact["resource_order"] == ["training-config.yaml", "training.yaml"]
    assert compiled.target_artifact["resource_kinds"] == ["ConfigMap", "RayJob"]
    assert compiled.target_artifact["workload_type"] == "RayJob"


def test_non_ray_eks_compiler_uses_hyperpod_pytorch_job():
    compiled = _compile(NON_RAY_RECIPE, "ml.p5.48xlarge")

    assert compiled.target_artifact["resource_order"] == ["training-config.yaml", "training.yaml"]
    assert compiled.target_artifact["resource_kinds"] == ["ConfigMap", "HyperPodPyTorchJob"]
    assert compiled.target_artifact["workload_type"] == "HyperPodPyTorchJob"
    config_map_content = next(
        resource["content"]
        for resource in compiled.target_artifact["resource_files"]
        if resource["kind"] == "ConfigMap"
    )
    assert "train_batch_size: {{global_batch_size}}" in config_map_content
    assert "train_batch_size: '{{global_batch_size}}'" not in config_map_content
    # The training container reads training_config from the top level of /config/config.yaml.
    config_document = _parse_template(_parse_template(config_map_content)["data"]["config.yaml"])
    assert "training_config" in config_document
    assert "helm" not in compiled.target_artifact
    parameters = compiled.recipe_parameter_contract.parameters
    assert {"name", "namespace", "output_path"} <= set(parameters)
    assert "override_contract" not in compiled.target_artifact
    assert "binding_placeholders" not in compiled.target_artifact
    assert all("classification" not in value.model_dump(mode="json") for value in parameters.values())


def test_eks_compilation_is_deterministic():
    first = _compile(RAY_RECIPE, "ml.p4de.24xlarge")
    second = _compile(RAY_RECIPE, "ml.p4de.24xlarge")

    assert canonical_json(first) == canonical_json(second)


def test_resolve_helm_accepts_symlink_to_versioned_binary(tmp_path):
    target = tmp_path / "helm-3.16.4"
    target.write_text("#!/bin/sh\n", encoding="utf-8")
    target.chmod(0o755)
    requested = tmp_path / "helm"
    requested.symlink_to(target)

    resolved = verl_eks._resolve_helm(str(requested))

    assert resolved == requested.absolute()
    assert resolved.samefile(target)
    with verl_eks._helm_on_path(resolved):
        assert shutil.which("helm") == str(resolved)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"instance_type": "ml.p4de.24xlarge"}, "options.image_stage one of"),
        ({"image_stage": "invalid", "instance_type": "ml.p4de.24xlarge"}, "options.image_stage one of"),
        ({"image_stage": "gamma"}, "options.instance_type"),
    ],
)
def test_eks_required_options_fail_before_source_processing(monkeypatch, options, message):
    monkeypatch.setattr(
        verl_eks,
        "_collect_source_facts",
        lambda *_args, **_kwargs: pytest.fail("source processing must not run with invalid required options"),
    )

    with pytest.raises(InvalidTarget, match=message):
        compile_recipe_target(
            {
                "recipe_id": RAY_RECIPE,
                "target_kind": "hyperpod_eks",
                "region": "us-west-2",
                "source_revision": SOURCE_REVISION,
                "options": options,
            }
        )


def test_helm_version_accepts_a_newer_major_version(tmp_path, monkeypatch):
    helm = tmp_path / "helm"
    helm.write_text("#!/bin/sh\n", encoding="utf-8")
    helm.chmod(0o755)
    monkeypatch.setattr(
        verl_eks.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout="v4.3.2"),
    )

    assert verl_eks._helm_version(helm) == "v4.3.2"


def test_helm_version_rejects_empty_output(tmp_path, monkeypatch):
    helm = tmp_path / "helm"
    helm.write_text("#!/bin/sh\n", encoding="utf-8")
    helm.chmod(0o755)
    monkeypatch.setattr(
        verl_eks.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout=""),
    )

    with pytest.raises(InvalidTarget, match="Could not determine the Helm version.*no output"):
        verl_eks._helm_version(helm)


def test_eks_compile_rejects_missing_helm_without_falling_back(monkeypatch):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(InvalidTarget, match="requires a Helm executable"):
        compile_recipe_target(
            {
                "recipe_id": RAY_RECIPE,
                "target_kind": "hyperpod_eks",
                "region": "us-west-2",
                "source_revision": SOURCE_REVISION,
                "options": {
                    "image_stage": "gamma",
                    "instance_type": "ml.p4de.24xlarge",
                },
            }
        )


def test_eks_compile_normalizes_helm_execution_failure(tmp_path, monkeypatch):
    helm = tmp_path / "helm"
    helm.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    helm.chmod(0o755)

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0], stderr="version failed")

    monkeypatch.setattr(verl_eks.subprocess, "run", fail)
    with pytest.raises(InvalidTarget, match="Could not execute Helm.*version failed"):
        compile_recipe_target(
            {
                "recipe_id": RAY_RECIPE,
                "target_kind": "hyperpod_eks",
                "region": "us-west-2",
                "source_revision": SOURCE_REVISION,
                "options": {
                    "image_stage": "gamma",
                    "instance_type": "ml.p4de.24xlarge",
                    "helm_path": str(helm),
                },
            }
        )


def test_eks_launch_failure_clears_hydra_and_returns_contract_error(tmp_path, monkeypatch):
    clear_calls = []

    class FailingStage:
        def __init__(self, _cfg):
            pass

        def run(self):
            raise RuntimeError("render failed")

    monkeypatch.setattr(verl_eks, "_compose_launcher_config", lambda *_args: object())
    monkeypatch.setattr(verl_eks, "SMTrainingGPURecipe", FailingStage)
    monkeypatch.setattr(verl_eks.GlobalHydra.instance(), "clear", lambda: clear_calls.append(True))
    request = CompileRecipeTargetRequest(
        recipe_id=RAY_RECIPE,
        target_kind="hyperpod_eks",
        region="us-west-2",
        source_revision=SOURCE_REVISION,
    )

    with pytest.raises(UnsupportedSource, match="Existing EKS launch.json generation failed"):
        verl_eks._render_launch_json(request, "example-image", "ml.p4de.24xlarge", Path("helm"))

    assert clear_calls == [True]
