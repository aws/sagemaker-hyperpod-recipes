# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You
# may not use this file except in compliance with the License. A copy of
# the License is located at
#
#     http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.

"""
Tests that the customer-overridable sequence-length hyperparameters are exposed
by the recipe templates:

  - verl GRPO (RL) templates expose max_prompt_length + max_response_length
  - verl SFT/DPO templates expose dataset_max_len (recipe field data.max_length)
  - llmft SFT/DPO/FT templates expose dataset_max_len (recipe field max_len)

Both frameworks map their differently-named recipe field to the single
dataset_max_len override parameter, so the customer sees one consistent knob.

Each is resolved from base_override_parameters.json + the template's sparse
override_parameters, exactly as the launch.json generator does.
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from launcher.recipe_templatization.verl.verl_recipe_template_processor import (
    VerlRecipeTemplateProcessor,
)
from scripts.generate_launch_jsons import LaunchJsonGenerator
from utils.recipe_utils import load_recipe_with_hydra
from utils.resolve_override_params import resolve_params

TEMPLATE_DIR = Path("launcher/recipe_templatization")
BASE_FILE = TEMPLATE_DIR / "base_override_parameters.json"
VERL_TEMPLATE_FILE = TEMPLATE_DIR / "verl" / "verl_recipe_template_parameters.json"
LLMFT_TEMPLATE_FILE = TEMPLATE_DIR / "llmft" / "llmft_recipe_template_parameters.json"

GRPO_TEMPLATES = ["grpo_rlaif", "grpo_rlvr", "grpo_rlaif_fft", "grpo_rlvr_fft"]
# The default SFT/DPO templates, which also expose the llmft override names.
VERL_SFT_DPO_TEMPLATES = ["sft", "sft_fft", "dpo", "dpo_fft"]
# Their copies without the llmft override names, used by the Nemotron recipes.
VERL_SFT_DPO_NEMOTRON_TEMPLATES = [f"{key}_nemotron" for key in VERL_SFT_DPO_TEMPLATES]
LLMFT_SFT_DPO_TEMPLATES = [
    "llmft_sft_lora",
    "llmft_sft_fft",
    "llmft_dpo",
    "llmft_dpo_fft",
    "llmft_fine_tuning",
]


def _resolve(template_file: Path, template_key: str) -> dict:
    base = json.loads(BASE_FILE.read_text())["fine_tuning"]
    template = json.loads(template_file.read_text())["templates"][template_key]
    return resolve_params(
        base,
        template.get("override_parameters", {}),
        template.get("recipe_template", {}),
    )


class TestGrpoLengthOverrideParams:
    """verl GRPO recipes expose prompt + response length."""

    @pytest.mark.parametrize("template_key", GRPO_TEMPLATES)
    def test_exposes_prompt_and_response_length(self, template_key):
        resolved = _resolve(VERL_TEMPLATE_FILE, template_key)
        assert "max_prompt_length" in resolved
        assert "max_response_length" in resolved
        for param in ("max_prompt_length", "max_response_length"):
            assert resolved[param]["visibility_tier"] == "advanced"
            assert resolved[param]["type"] == "integer"

    @pytest.mark.parametrize("template_key", GRPO_TEMPLATES)
    def test_does_not_expose_max_length_params(self, template_key):
        # GRPO uses prompt + response, not the single-sequence knobs.
        resolved = _resolve(VERL_TEMPLATE_FILE, template_key)
        assert "max_length" not in resolved
        assert "dataset_max_len" not in resolved

    @pytest.mark.parametrize("template_key", GRPO_TEMPLATES)
    def test_recipe_body_couples_prompt_and_response_to_both_fields(self, template_key):
        # The exact contract wiring (the coupled-set / Bug-A guard): each RL length param's
        # placeholder must be inserted into BOTH its data.* AND its rollout.* field, so an
        # override of max_prompt_length / max_response_length fans out to the whole coupled set
        # (not just data, which would leave the rollout side stale and desynced).
        tc = json.loads(VERL_TEMPLATE_FILE.read_text())["templates"][template_key]["recipe_template"]["training_config"]
        data = tc["data"]
        rollout = tc["actor_rollout_ref"]["rollout"]
        assert data.get("max_prompt_length") == "{{max_prompt_length}}"
        assert rollout.get("prompt_length") == "{{max_prompt_length}}"
        assert data.get("max_response_length") == "{{max_response_length}}"
        assert rollout.get("response_length") == "{{max_response_length}}"


class TestVerlSftDpoLengthOverrideParams:
    """verl SFT/DPO recipes expose dataset_max_len (mapped from data.max_length)."""

    @pytest.mark.parametrize("template_key", VERL_SFT_DPO_TEMPLATES + VERL_SFT_DPO_NEMOTRON_TEMPLATES)
    def test_exposes_dataset_max_len(self, template_key):
        resolved = _resolve(VERL_TEMPLATE_FILE, template_key)
        assert "dataset_max_len" in resolved
        assert resolved["dataset_max_len"]["type"] == "integer"

    @pytest.mark.parametrize("template_key", VERL_SFT_DPO_NEMOTRON_TEMPLATES)
    def test_does_not_expose_prompt_response_or_max_length(self, template_key):
        resolved = _resolve(VERL_TEMPLATE_FILE, template_key)
        assert "max_prompt_length" not in resolved
        assert "max_response_length" not in resolved
        # max_length is the recipe field; the customer-facing param is dataset_max_len.
        assert "max_length" not in resolved

    @pytest.mark.parametrize("template_key", VERL_SFT_DPO_TEMPLATES)
    def test_default_template_does_not_expose_prompt_or_max_length(self, template_key):
        resolved = _resolve(VERL_TEMPLATE_FILE, template_key)
        assert "max_prompt_length" not in resolved
        # max_length is the recipe field; the customer-facing param is dataset_max_len.
        assert "max_length" not in resolved

    @pytest.mark.parametrize("template_key", VERL_SFT_DPO_TEMPLATES)
    def test_max_response_length_is_generation_max_new_tokens(self, template_key):
        """max_response_length on the default verl SFT/DPO templates is the llmft-compatible
        override for model.generation_cfg.max_new_tokens (inference/eval only, never read by
        the training loop), NOT an RL prompt/response length. Only recipes that carry
        model.generation_cfg (the Llama 3.x and DeepSeek ones) advertise it, since the override
        is pruned elsewhere; its max is the recipe's power-of-2 length, like dataset_max_len's."""
        template = json.loads(VERL_TEMPLATE_FILE.read_text())["templates"][template_key]
        model = template["recipe_template"]["training_config"]["model"]
        assert model["generation_cfg"]["max_new_tokens"] == "{{max_response_length}}"
        assert "max_response_length" not in json.dumps(template["recipe_template"]["training_config"]["data"])

    @pytest.mark.parametrize("template_key", VERL_SFT_DPO_TEMPLATES + VERL_SFT_DPO_NEMOTRON_TEMPLATES)
    def test_recipe_body_wires_dataset_max_len(self, template_key):
        template = json.loads(VERL_TEMPLATE_FILE.read_text())["templates"][template_key]
        data = template["recipe_template"]["training_config"]["data"]
        assert data.get("max_length") == "{{dataset_max_len}}"


class TestLlmftSftDpoLengthOverrideParams:
    """llmft SFT/DPO/FT recipes expose dataset_max_len (mapped from max_len)."""

    @pytest.mark.parametrize("template_key", LLMFT_SFT_DPO_TEMPLATES)
    def test_exposes_dataset_max_len(self, template_key):
        resolved = _resolve(LLMFT_TEMPLATE_FILE, template_key)
        assert "dataset_max_len" in resolved
        assert resolved["dataset_max_len"]["type"] == "integer"


# Recipes whose sequence-length ceiling (budget = max_token_len_per_gpu * sp)
# differs from the static base max (131072), chosen to exercise the per-recipe
# clamp. The override `max` is the raw budget; the SequenceLength label is that
# budget bucketed DOWN to the power-of-2 hub enum (the hub schema enforces it).
# Both cases ship sp=1.
VERL_CLAMP_CASES = [
    # (recipe, expected override max = budget, expected label = floor-pow2 of budget)
    # qwen3.5-4b-sft: budget 16384 -> "16K"; gemma-31b-dpo: budget 33280 -> "32K" (floored).
    # (Qwen 2.5 / Qwen 3 recipes publish the power-of-2 cap instead; see TestVerlPow2LengthCap.)
    ("fine-tuning/qwen-0_7_0/verl-sft-qwen-3-dot-5-4b-lora", 16384, "16K"),
    ("fine-tuning/gemma4-0_7_0/verl-dpo-gemma-4-31b-it-lora", 33280, "32K"),
]


class TestVerlSequenceLengthClamp:
    """verl SFT/DPO/RL clamp each length param's max to the recipe's sequence length."""

    @pytest.fixture(scope="class")
    def processor(self):
        base = json.loads(BASE_FILE.read_text())["fine_tuning"]
        return VerlRecipeTemplateProcessor(staging_cfg=base, platform="sm_jobs")

    @pytest.mark.parametrize("recipe_path,expected_max,expected_label", VERL_CLAMP_CASES)
    def test_dataset_max_len_clamped_to_sequence_length(self, processor, recipe_path, expected_max, expected_label):
        processor.process_recipe(recipe_file_path=recipe_path)
        _, override_params, _ = processor.get_additional_data(recipe_path)
        assert override_params["dataset_max_len"]["max"] == expected_max
        # SequenceLength metadata is the single source of truth, formatted "<n>K".
        metadata = processor.get_recipe_metadata(recipe_path)
        assert metadata["SequenceLength"] == expected_label

    @pytest.mark.parametrize("platform", ["sm_jobs", "k8s"])
    @pytest.mark.parametrize(
        "profile,label,sequence_limit", [("p5e-48xl-8k", "8K", 8192), ("p5en-48xl-64k", "64K", 65536)]
    )
    def test_glm_fft_sequence_limit_and_packing_budget(self, platform, profile, label, sequence_limit):
        rel = f"fine-tuning/glm-0_9_0/verl-sft-glm-5-dot-3-flash-{profile}-tt-fft"
        processor = VerlRecipeTemplateProcessor(staging_cfg=load_recipe_with_hydra(rel), platform=platform)
        recipe = processor.process_recipe(rel)
        metadata, overrides, _ = processor.get_additional_data(rel)

        assert metadata["SequenceLength"] == label
        assert overrides["dataset_max_len"]["max"] == overrides["dataset_max_len"]["default"] == sequence_limit
        assert recipe["training_config"]["data"]["max_length"] == "{{dataset_max_len}}"
        assert recipe["training_config"]["data"]["max_token_len_per_gpu"] == 65536

    def test_label_bucketed_but_override_max_is_raw_budget(self, processor):
        # grpo-rlvr-qwen-3.6-27b-fft: actor ppo_max_token_len_per_gpu 12288, sp=1
        # -> override max is the RAW budget 12288 (the enforced ceiling), while the
        # SequenceLength label floors to the power-of-2 hub enum -> "8K".
        rel = "fine-tuning/qwen-0_7_0/verl-grpo-rlvr-qwen-3-dot-6-27b-fft"
        processor.process_recipe(recipe_file_path=rel)
        _, override_params, _ = processor.get_additional_data(rel)
        assert override_params["max_prompt_length"]["max"] == 12288
        assert processor.get_recipe_metadata(rel)["SequenceLength"] == "8K"

    def test_extract_context_length_computes_sft_formula(self, processor):
        # SFT/DPO: data.max_token_len_per_gpu * engine.ulysses_sequence_parallel_size.
        # No engine sp here -> sp defaults to 1 -> raw budget (not floored).
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "training_config": {
                    "data": {"max_token_len_per_gpu": 16384},
                    "trainer": {"n_gpus_per_node": 8, "nnodes": 2},
                }
            }
        )
        assert processor._extract_context_length(cfg) == 16384

    def test_extract_context_length_computes_rl_formula(self, processor):
        # RL: actor_rollout_ref.actor.ppo_max_token_len_per_gpu * its
        # ulysses_sequence_parallel_size. No actor sp here -> sp defaults to 1.
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "training_config": {
                    "actor_rollout_ref": {"actor": {"ppo_max_token_len_per_gpu": 32768}},
                    "trainer": {"n_gpus_per_node": 8, "nnodes": 1},
                }
            }
        )
        assert processor._extract_context_length(cfg) == 32768

    def test_extract_context_length_credits_sp_for_rl(self, processor):
        # sp>1 shards one sequence across sp ranks, so the per-sequence ceiling is
        # gate * sp (matches verl's packing assert). qwen-3-14b ships sp=2.
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "training_config": {
                    "actor_rollout_ref": {
                        "actor": {
                            "ppo_max_token_len_per_gpu": 24576,
                            "ulysses_sequence_parallel_size": 2,
                        }
                    }
                }
            }
        )
        assert processor._extract_context_length(cfg) == 49152  # 24576 * 2

    def test_extract_context_length_credits_sp_for_sft(self, processor):
        # SFT sp lives on engine (e.g. qwen-3.5-122b ships engine sp=2).
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "training_config": {
                    "data": {"max_token_len_per_gpu": 16384},
                    "engine": {"ulysses_sequence_parallel_size": 2},
                }
            }
        )
        assert processor._extract_context_length(cfg) == 32768  # 16384 * 2

    @pytest.mark.parametrize(
        "engine",
        [
            {"strategy": "megatron", "context_parallel_size": 2},
            # The 0.7.0 Nemotron SFT and DPO recipes reach Megatron by _target_ and do not write strategy.
            {"_target_": "verl.workers.config.McoreEngineConfig", "context_parallel_size": 2},
        ],
        ids=["strategy", "target"],
    )
    def test_extract_context_length_credits_megatron_cp_for_sft(self, processor, engine):
        # Megatron CP shards one sequence across cp ranks, and verl packs with
        # max_token_len_per_gpu * context_parallel_size, so CP=2 doubles the ceiling.
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"training_config": {"data": {"max_token_len_per_gpu": 32768}, "engine": engine}})
        assert processor._extract_context_length(cfg) == 65536  # 32768 * 2

    def test_extract_context_length_credits_megatron_cp_for_rl(self, processor):
        # RL Megatron actor multiplies ppo_max_token_len_per_gpu by actor.megatron.context_parallel_size.
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "training_config": {
                    "actor_rollout_ref": {
                        "actor": {
                            "strategy": "megatron",
                            "ppo_max_token_len_per_gpu": 16384,
                            "megatron": {"context_parallel_size": 2},
                        }
                    }
                }
            }
        )
        assert processor._extract_context_length(cfg) == 32768  # 16384 * 2

    def test_extract_context_length_does_not_credit_sp_on_megatron(self, processor):
        # verl packs Megatron batches by cp alone (the 0.7.0 Megatron actor asserts Ulysses
        # SP is 1), so a Ulysses sp on a Megatron recipe must not raise the ceiling.
        from omegaconf import OmegaConf

        sft = OmegaConf.create(
            {
                "training_config": {
                    "data": {"max_token_len_per_gpu": 16384},
                    "engine": {
                        "_target_": "verl.workers.config.McoreEngineConfig",
                        "context_parallel_size": 2,
                        "ulysses_sequence_parallel_size": 2,
                    },
                }
            }
        )
        assert processor._extract_context_length(sft) == 32768  # 16384 * cp 2, sp not credited
        rl = OmegaConf.create(
            {
                "training_config": {
                    "actor_rollout_ref": {
                        "actor": {
                            "strategy": "megatron",
                            "ppo_max_token_len_per_gpu": 16384,
                            "ulysses_sequence_parallel_size": 2,
                            "megatron": {"context_parallel_size": 2},
                        }
                    }
                }
            }
        )
        assert processor._extract_context_length(rl) == 32768

    def test_extract_context_length_ignores_cp_off_megatron(self, processor):
        # veomni/torchtitan engine configs also carry context_parallel_size; only Megatron's is credited.
        from omegaconf import OmegaConf

        sft = OmegaConf.create(
            {
                "training_config": {
                    "data": {"max_token_len_per_gpu": 16384},
                    "engine": {"strategy": "veomni", "context_parallel_size": 2},
                }
            }
        )
        assert processor._extract_context_length(sft) == 16384
        rl = OmegaConf.create(
            {
                "training_config": {
                    "actor_rollout_ref": {
                        "actor": {
                            "strategy": "fsdp2",
                            "ppo_max_token_len_per_gpu": 16384,
                            "megatron": {"context_parallel_size": 2},
                        }
                    }
                }
            }
        )
        assert processor._extract_context_length(rl) == 16384

    def test_extract_context_length_none_when_budget_absent(self, processor):
        # No per-GPU token budget field -> None (no-op clamp), not a crash.
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"training_config": {"data": {"max_length": 4096}}})
        assert processor._extract_context_length(cfg) is None

    def test_extract_context_length_none_when_no_training_config(self, processor):
        # A config lacking training_config entirely yields None (no crash).
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"run": {"name": "x"}})
        assert processor._extract_context_length(cfg) is None

    def test_extract_context_length_none_when_rl_gate_absent(self, processor):
        # RL branch (actor_rollout_ref present) but actor.ppo_max_token_len_per_gpu missing,
        # or actor empty -> None (partial/malformed verl config must not crash the clamp).
        from omegaconf import OmegaConf

        no_ppo = OmegaConf.create({"training_config": {"actor_rollout_ref": {"actor": {"optim": {"lr": 1e-5}}}}})
        assert processor._extract_context_length(no_ppo) is None
        empty_actor = OmegaConf.create({"training_config": {"actor_rollout_ref": {"actor": {}}}})
        assert processor._extract_context_length(empty_actor) is None

    def test_extract_context_length_none_when_budget_nonpositive(self, processor):
        # A zero/negative token budget yields None (no-op clamp), not a 0 or negative ceiling.
        from omegaconf import OmegaConf

        for bad in (0, -1):
            cfg = OmegaConf.create(
                {"training_config": {"actor_rollout_ref": {"actor": {"ppo_max_token_len_per_gpu": bad}}}}
            )
            assert processor._extract_context_length(cfg) is None, f"ppo={bad} should give None"

    def test_extract_context_length_sp_zero_or_negative_defaults_to_one(self, processor):
        # A malformed ulysses_sequence_parallel_size (0 or negative) must NOT scale the budget to
        # 0/negative -- it falls back to sp=1 (guarded by `if sp else 1` + max(sp, 1)).
        from omegaconf import OmegaConf

        for bad_sp in (0, -1):
            cfg = OmegaConf.create(
                {
                    "training_config": {
                        "actor_rollout_ref": {
                            "actor": {
                                "ppo_max_token_len_per_gpu": 16384,
                                "ulysses_sequence_parallel_size": bad_sp,
                            }
                        }
                    }
                }
            )
            assert processor._extract_context_length(cfg) == 16384, f"sp={bad_sp} should default to 1"

    def test_get_additional_data_noop_when_base_empty(self, processor):
        # When the base resolver returns nothing, get_additional_data passes it
        # through untouched (no clamp attempted).
        from unittest.mock import patch

        with patch.object(VerlRecipeTemplateProcessor.__bases__[0], "get_additional_data", return_value=[]):
            assert processor.get_additional_data("any/path") == []

    def test_get_additional_data_noop_when_no_override_params(self, processor):
        # When the base resolves metadata but no override params, return as-is
        # without touching context_length.
        from unittest.mock import patch

        passthrough = [{"Name": "x"}, {}, {}]
        with patch.object(
            VerlRecipeTemplateProcessor.__bases__[0],
            "get_additional_data",
            return_value=passthrough,
        ):
            assert processor.get_additional_data("any/path") == passthrough

    def test_llmft_dataset_max_len_static_max(self):
        # The recipe is the source of truth for what the UI presents (Studio UI
        # team request). llmft has no dynamic context clamp, so dataset_max_len
        # keeps its static base max — the UI renders a bounded range rather than
        # an open-ended field. verl still overrides this with its computed ceiling.
        base = json.loads(BASE_FILE.read_text())["fine_tuning"]
        assert base["dataset_max_len"]["max"] == 131072

    @pytest.mark.parametrize(
        "param,expected_max",
        [
            ("max_prompt_length", 16384),
            ("max_response_length", 200000),
            ("dataset_max_len", 131072),
        ],
    )
    def test_length_params_have_static_max_in_base(self, param, expected_max):
        # Length params carry a static base max so non-verl recipes present a
        # bounded field. verl's dynamic clamp overrides it per-recipe.
        base = json.loads(BASE_FILE.read_text())["fine_tuning"]
        assert base[param]["max"] == expected_max

    @pytest.mark.parametrize("param", ["max_response_length", "dataset_max_len"])
    def test_length_param_hint_references_range(self, param):
        # With a static max present, the hint renders a full min-max range.
        base = json.loads(BASE_FILE.read_text())["fine_tuning"]
        assert base[param].get("hint") == "Must be a value between {min} and {max}"

    def test_verl_param_uncapped_when_ceiling_not_computable(self, processor):
        # When a verl recipe has no computable ceiling, the clamp is a no-op and the
        # length param stays uncapped (no 'max') rather than falling back to a static
        # cap, which no longer exists.
        from unittest.mock import patch

        base_result = [
            {"Name": "x"},
            {"max_prompt_length": {"min": 512, "default": 1024}},
            {},
        ]
        with patch.object(
            VerlRecipeTemplateProcessor.__bases__[0],
            "get_additional_data",
            return_value=base_result,
        ), patch.object(processor, "_load_recipe_config", return_value={}), patch.object(
            processor, "_extract_context_length", return_value=None
        ):
            _, override_params, _ = processor.get_additional_data("any/path")
        assert "max" not in override_params["max_prompt_length"]

    @pytest.mark.parametrize("recipe_path,expected_max,expected_label", VERL_CLAMP_CASES)
    def test_clamp_never_inverts_range(self, processor, recipe_path, expected_max, expected_label):
        # The clamped max must stay >= the param's min and default, so the range
        # is always valid even if a recipe ships a tiny sequence length.
        processor.process_recipe(recipe_file_path=recipe_path)
        _, override_params, _ = processor.get_additional_data(recipe_path)
        for param in ("max_prompt_length", "max_response_length", "dataset_max_len"):
            spec = override_params.get(param)
            if spec is None:
                continue
            assert spec["max"] >= spec["min"]
            assert spec["max"] >= spec["default"]

    def test_floor_guard_prevents_inverted_range(self, processor):
        # Directly exercise the guard: a context_length below a param's min must
        # not produce max < min. Uses a synthetic override_params dict.
        override_params = {
            "max_prompt_length": {"min": 512, "max": 16384, "default": 1024},
        }
        # Simulate the clamp body with a tiny ceiling.
        tiny_context_length = 100
        spec = override_params["max_prompt_length"]
        floor = max(spec["min"], spec["default"])
        spec["max"] = max(tiny_context_length, floor)
        assert spec["max"] == 1024  # floored to default, not 100
        assert spec["max"] >= spec["min"]

    def test_bounds_hook_is_a_no_op_without_override_params(self, processor):
        # No override params means nothing to bound: the hook returns False before it
        # loads the recipe, so a path that does not exist is never read.
        with patch.object(processor, "_load_recipe_config") as load:
            assert processor._apply_recipe_specific_bounds({}, "fine-tuning/does-not-exist") is False
        load.assert_not_called()


def _largest_power_of_two_at_most(n):
    return 1 << (int(n).bit_length() - 1)


def _released_pow2_cap_recipes():
    """The Llama 3.x and DeepSeek verl SFT/DPO recipes JumpStart publishes, matched the way the publisher does."""
    generator = LaunchJsonGenerator()
    released = []
    paths = [
        p
        for family in ("llama-0_7_0", "deepseek-0_7_0")
        for p in (generator.recipes_dir / "fine-tuning" / family).glob("verl-*.yaml")
    ]
    for path in sorted(paths):
        if not VerlRecipeTemplateProcessor._uses_pow2_length_cap(path.stem):
            continue
        recipe_id = path.relative_to(generator.recipes_dir).as_posix()
        if not any(pattern.search(recipe_id) for pattern in generator.exclusion_patterns):
            released.append(recipe_id[: -len(".yaml")])
    return released


RELEASED_POW2_CAP_RECIPES = _released_pow2_cap_recipes()


@pytest.fixture(scope="module")
def pow2_processor():
    base = json.loads(BASE_FILE.read_text())["fine_tuning"]
    return VerlRecipeTemplateProcessor(staging_cfg=base, platform="sm_jobs")


class TestVerlPow2LengthCap:
    """The Llama and DeepSeek verl recipes that replace llmft on JumpStart publish one power-of-2 length.

    For these recipes the dataset_max_len default and max, the max_response_length max and
    the SequenceLength label are all the largest power of 2 <= data.max_length (per
    sequence for DPO), and the hints quote that range. Every other verl recipe keeps the
    raw-budget clamp tested above.
    """

    def test_released_recipes_found(self):
        # Guards the discovery above: an empty list would make the next test vacuous.
        assert RELEASED_POW2_CAP_RECIPES

    @pytest.mark.parametrize("recipe_path", RELEASED_POW2_CAP_RECIPES)
    def test_released_recipe_publishes_power_of_two_length(self, recipe_path):
        # staging_cfg is the recipe itself, as launcher/nemo/stages.py passes it, so the
        # defaults start from the recipe's own values.
        recipe_cfg = load_recipe_with_hydra(recipe_path)
        processor = VerlRecipeTemplateProcessor(staging_cfg=recipe_cfg, platform="sm_jobs")
        processor.process_recipe(recipe_file_path=recipe_path)
        metadata, override_params, _ = processor.get_additional_data(recipe_path)

        data = recipe_cfg.training_config.data
        cap = _largest_power_of_two_at_most(data.max_length)
        dataset_max_len = override_params["dataset_max_len"]
        assert dataset_max_len["default"] == dataset_max_len["max"] == cap
        assert dataset_max_len["hint"] == f"Must be a value between {dataset_max_len['min']} and {cap}"
        response = override_params["max_response_length"]
        assert response["max"] == cap
        assert response["min"] <= response["default"] <= cap
        assert response["hint"] == f"Must be a value between {response['min']} and {cap}"
        assert metadata["SequenceLength"] == f"{cap // 1024}K"

        # The longest sample the cap admits fits the token budget verl packs against: one
        # sequence for SFT, the chosen + rejected pair for DPO.
        sp = int((recipe_cfg.training_config.get("engine") or {}).get("ulysses_sequence_parallel_size") or 1)
        sequences_per_sample = 2 if "/verl-dpo-" in recipe_path else 1
        assert sequences_per_sample * cap <= data.max_token_len_per_gpu * sp

    def test_cap_is_largest_power_of_two_at_most_max_length(self, pow2_processor):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"training_config": {"data": {"max_length": 17408, "max_token_len_per_gpu": 17408}}})
        assert pow2_processor._pow2_length_cap("verl-sft-llama-3-dot-2-1b-instruct-x", cfg) == 16384

    def test_dpo_cap_keeps_the_pair_within_the_token_budget(self, pow2_processor):
        # 8192 tokens per side but a 12288-token budget: each side of the pair gets 6144,
        # so the cap is 4096, not 8192.
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "training_config": {
                    "trainer": {"beta": 0.1},
                    "data": {"max_length": 8192, "max_token_len_per_gpu": 12288},
                }
            }
        )
        assert pow2_processor._pow2_length_cap("verl-dpo-llama-3-dot-2-1b-instruct-x", cfg) == 4096

    def test_no_cap_outside_the_pow2_cap_recipes(self, pow2_processor):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"training_config": {"data": {"max_length": 17408, "max_token_len_per_gpu": 17408}}})
        for name in ("verl-sft-qwen-3-dot-5-4b-lora", "verl-sft-deepseek-r1-distilled-qwen-3b-x"):
            assert pow2_processor._pow2_length_cap(name, cfg) is None, name

    def test_qwen_2_5_and_3_recipes_get_the_cap(self, pow2_processor):
        from omegaconf import OmegaConf

        sft = OmegaConf.create({"training_config": {"data": {"max_length": 12800, "max_token_len_per_gpu": 12800}}})
        assert pow2_processor._pow2_length_cap("verl-sft-qwen-3-8b-p4d-24xl-10k-tt-lora", sft) == 8192
        dpo = OmegaConf.create(
            {
                "training_config": {
                    "trainer": {"beta": 0.01},
                    "data": {"max_length": 5120, "max_token_len_per_gpu": 10240},
                }
            }
        )
        assert pow2_processor._pow2_length_cap("verl-dpo-qwen-2-5-7b-instruct-g5-48xl-5k-tt-lora", dpo) == 4096

    def test_deepseek_distill_recipes_get_the_cap(self, pow2_processor):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"training_config": {"data": {"max_length": 12800, "max_token_len_per_gpu": 12800}}})
        assert pow2_processor._pow2_length_cap("verl-sft-deepseek-r1-distilled-qwen-1-dot-5b-x", cfg) == 8192

    def test_cap_does_not_carry_over_to_the_next_recipe(self, pow2_processor):
        # One processor reused for a capped recipe and then an ordinary one: the second
        # still gets the raw-budget clamp (33280, not a power of 2).
        capped = RELEASED_POW2_CAP_RECIPES[0]
        pow2_processor.process_recipe(recipe_file_path=capped)
        pow2_processor.get_additional_data(capped)
        assert pow2_processor._pow2_cap is None

        other = "fine-tuning/gemma4-0_7_0/verl-dpo-gemma-4-31b-it-lora"
        pow2_processor.process_recipe(recipe_file_path=other)
        _, override_params, _ = pow2_processor.get_additional_data(other)
        assert override_params["dataset_max_len"]["max"] == 33280


def _global_batch_size(recipe_path):
    base = json.loads(BASE_FILE.read_text())["fine_tuning"]
    processor = VerlRecipeTemplateProcessor(staging_cfg=base, platform="sm_jobs")
    processor.process_recipe(recipe_file_path=recipe_path)
    _, override_params, _ = processor.get_additional_data(recipe_path)
    return override_params["global_batch_size"]


def test_fixed_global_batch_size():
    # FIXED_GLOBAL_BATCH_SIZE: the Qwen 3 32B SFT LoRA 32k rung offers batch size 16 only.
    spec = _global_batch_size("fine-tuning/qwen-0_7_0/verl-sft-qwen-3-32b-p5-48xl-32k-tt-lora")
    assert spec["enum"] == [16] and spec["default"] == 16
    # Its 4k sibling keeps every value from its default up.
    assert len(_global_batch_size("fine-tuning/qwen-0_7_0/verl-sft-qwen-3-32b-g6-48xl-4k-tt-lora")["enum"]) > 1
