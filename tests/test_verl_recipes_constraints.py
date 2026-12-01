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
Tests for verl recipe constraints.
"""

import hashlib
import re

import pytest
import yaml

from launcher.nemo.constants import ROOT_DIR

RECIPES_DIR = ROOT_DIR / "recipes_collection" / "recipes" / "fine-tuning"

MAX_TOTAL_EPOCHS = 10

# Ladder rungs — one file per measured token budget for a (model, technique, tuning) slot,
# named `verl-<sft|dpo>-<model>-<instance>-<N>k-tt-<tuning>`. The length label N is
# `training_config.data.max_length // 1024`; the instance segment names the instance the
# sweep was measured on. Kept in step with scripts/enforce_recipe_instance_conventions.py,
# which is the executable statement of the instance-type conventions on the same files.
# Deliberately NOT anchored on the tuning suffix: a new tuning (say `-tt-qlora`) must fail
# these checks rather than silently fall out of the collection and go unchecked.
LADDER_STEM_RE = re.compile(r"^verl-(?:sft|dpo)-.*-(\d+)k-tt-")
LADDER_INSTANCE_SEG_RE = re.compile(r"-(?:g5|g6|g6e|p4d|p4de|p5|p5e|p5en|p6-b200)-(\d+)xl-")
# The `(Nk)` suffix every rung's display_name carries — the customer-visible length.
DISPLAY_NAME_LABEL_RE = re.compile(r"\((\d+)k\)\s*$")
TOKENS_PER_LABEL_STEP = 1024
GPUS_BY_SIZE = {"48": 8, "24": 8, "12": 4, "16": 1, "8": 1, "4": 1, "2": 1}


def _collect_verl_recipe_files():
    """Collect all verl recipe YAML files under the fine-tuning recipes directory."""
    return sorted(RECIPES_DIR.rglob("verl-*.yaml"))


def _get_recipe_id(path):
    """Return a short human-readable identifier for the recipe file."""
    return str(path.relative_to(RECIPES_DIR))


def _ladder_length_label(stem):
    """The N from a rung's `-Nk-tt-` segment."""
    return int(LADDER_STEM_RE.match(stem).group(1))


def _ladder_gpu_count(stem):
    """GPUs per node for the instance a rung's filename names, or None if unrecognised.

    `*.12xlarge` is 4 GPUs, `*.24xlarge` and `*.48xlarge` are 8, and the 2/4/8/16xlarge
    sizes are 1 for every family the segment regex accepts (g5/g6/g6e — p4d/p4de/p5* exist
    only at 24xlarge and 48xlarge). An unknown suffix is reported rather than guessed,
    matching scripts/enforce_recipe_instance_conventions.py.
    """
    match = LADDER_INSTANCE_SEG_RE.search(stem)
    return GPUS_BY_SIZE.get(match.group(1)) if match else None


def _fingerprint_without_display_name(text):
    """Digest of a resolved recipe with its `display_name:` line removed.

    display_name is the one field that carries the length label in prose, so it is the one
    field that differs between two rungs that are otherwise the very same training job.
    Stripping it turns "these two look similar" into "these two are the same recipe".
    """
    body = "\n".join(line for line in text.splitlines() if not line.startswith("display_name:"))
    return hashlib.md5(body.encode()).hexdigest()


def _group_ladder_rungs_by_slot():
    """{(run.name, gpus_per_node, family): [(path, max_length, fingerprint)]} for every ladder rung.

    The GPU count is part of the key on purpose: two rungs at the same length on a 4-GPU
    and an 8-GPU instance are two distinct measurements, not a duplicated one. So is the
    family directory: a verl 0.9 rung (`gpt_oss-0_9_0/`) keeps its 0.7 sibling's run.name and
    length but runs on a different image, so it is a separate offer, not a duplicate.
    """
    slots = {}
    for path in VERL_LADDER_RECIPE_FILES:
        text = path.read_text()
        config = yaml.safe_load(text)
        gpus = _ladder_gpu_count(path.stem)
        if gpus is None:
            # test_ladder_rung_names_a_known_gpu_class fails on these; skipping here keeps
            # the grouping honest instead of lumping unrelated rungs together.
            continue
        key = (config["run"]["name"], gpus, path.parent.name)
        slots.setdefault(key, []).append(
            (path, config["training_config"]["data"]["max_length"], _fingerprint_without_display_name(text))
        )
    return slots


VERL_RECIPE_FILES = _collect_verl_recipe_files()
VERL_GRPO_RECIPE_FILES = [f for f in VERL_RECIPE_FILES if "grpo" in str(f)]
VERL_LORA_RECIPE_FILES = [f for f in VERL_RECIPE_FILES if "-lora" in f.stem]
VERL_RLAIF_RECIPE_FILES = [f for f in VERL_RECIPE_FILES if "-rlaif-" in f.stem]
VERL_LADDER_RECIPE_FILES = [f for f in VERL_RECIPE_FILES if LADDER_STEM_RE.match(f.stem)]

LADDER_SLOTS = _group_ladder_rungs_by_slot()
# Slots with a single rung cannot collide, so only multi-rung slots are worth a test case.
LADDER_MULTI_RUNG_SLOTS = sorted(slot for slot, rungs in LADDER_SLOTS.items() if len(rungs) > 1)


@pytest.mark.parametrize(
    "recipe_path",
    VERL_GRPO_RECIPE_FILES,
    ids=[_get_recipe_id(p) for p in VERL_GRPO_RECIPE_FILES],
)
def test_max_num_batched_tokens_positive(recipe_path):
    """
    Verify that max_num_batched_tokens is a positive integer for every verl recipe.
    """
    with open(recipe_path, "r") as f:
        config = yaml.safe_load(f)

    rollout = config["training_config"]["actor_rollout_ref"]["rollout"]
    max_num_batched_tokens = rollout["max_num_batched_tokens"]

    assert isinstance(max_num_batched_tokens, int) and max_num_batched_tokens > 0, (
        f"max_num_batched_tokens ({max_num_batched_tokens}) must be a positive integer "
        f"in {recipe_path.relative_to(ROOT_DIR)}"
    )


@pytest.mark.parametrize(
    "recipe_path",
    VERL_RECIPE_FILES,
    ids=[_get_recipe_id(p) for p in VERL_RECIPE_FILES],
)
def test_total_epochs_within_bounds(recipe_path):
    """
    Verify that total_epochs is a positive integer not exceeding MAX_TOTAL_EPOCHS.

    Catches accidental large values (e.g. 100) that would waste compute.
    """
    with open(recipe_path, "r") as f:
        config = yaml.safe_load(f)

    trainer = config["training_config"]["trainer"]
    total_epochs = trainer["total_epochs"]

    assert isinstance(total_epochs, int) and 1 <= total_epochs <= MAX_TOTAL_EPOCHS, (
        f"total_epochs ({total_epochs}) must be an integer between 1 and {MAX_TOTAL_EPOCHS} "
        f"in {recipe_path.relative_to(ROOT_DIR)}"
    )


def _warmup_blocks(node, path=""):
    """Yield (dotted_path, block) for every dict in a resolved recipe that sets lr_warmup_steps."""
    if isinstance(node, dict):
        if "lr_warmup_steps" in node:
            yield path, node
        for key, value in node.items():
            yield from _warmup_blocks(value, f"{path}.{key}" if path else key)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _warmup_blocks(value, f"{path}[{i}]")


@pytest.mark.parametrize(
    "recipe_path",
    VERL_RECIPE_FILES,
    ids=[_get_recipe_id(p) for p in VERL_RECIPE_FILES],
)
def test_optim_has_no_fixed_warmup_steps(recipe_path):
    """
    Verify that verl optimizer configs do not set a positive lr_warmup_steps.

    A fixed warmup of N steps fails any run with N or fewer optimizer steps (small datasets): Megatron's
    OptimizerParamScheduler asserts lr_warmup_steps < lr_decay_steps, and the FSDP trainers
    reject lr_warmup_steps >= total_training_steps. Use lr_warmup_steps: -1 with
    lr_warmup_steps_ratio < 1 instead; int(ratio * steps) < steps always holds.
    """
    with open(recipe_path, "r") as f:
        config = yaml.safe_load(f)

    problems = _fixed_warmup_problems(config)
    assert not problems, f"in {recipe_path.relative_to(ROOT_DIR)}:\n  " + "\n  ".join(problems)


def _fixed_warmup_problems(config):
    """Return one message per optimizer block whose warmup settings can exceed the run's step count."""
    problems = []
    for path, optim in _warmup_blocks(config):
        warmup = optim.get("lr_warmup_steps")
        # bool is a subclass of int, and YAML parses 10.0 as a float, so check the type explicitly.
        if type(warmup) is not int or warmup > 0:
            problems.append(
                f"{path}.lr_warmup_steps ({warmup!r}) must be an integer <= 0; "
                "use lr_warmup_steps: -1 with lr_warmup_steps_ratio"
            )
        ratio = optim.get("lr_warmup_steps_ratio", 0.0)
        if not 0.0 <= ratio < 1.0:
            problems.append(f"{path}.lr_warmup_steps_ratio ({ratio}) must be in [0, 1)")
    return problems


@pytest.mark.parametrize("warmup", [10, 10.0, True, 0.5, "10", None])
def test_fixed_warmup_check_rejects_non_integer_or_positive_steps(warmup):
    config = {"training_config": {"optim": {"lr_warmup_steps": warmup, "lr_warmup_steps_ratio": 0.1}}}
    assert _fixed_warmup_problems(config)


@pytest.mark.parametrize("warmup", [-1, 0])
def test_fixed_warmup_check_accepts_ratio_based_warmup(warmup):
    config = {"training_config": {"optim": {"lr_warmup_steps": warmup, "lr_warmup_steps_ratio": 0.1}}}
    assert not _fixed_warmup_problems(config)


@pytest.mark.parametrize(
    "recipe_path",
    VERL_RECIPE_FILES,
    ids=[_get_recipe_id(p) for p in VERL_RECIPE_FILES],
)
def test_save_freq_present_and_valid(recipe_path):
    """
    Verify that save_freq is present and set to a valid value.

    Valid values are positive integers or the string 'after_each_epoch'.
    """
    with open(recipe_path, "r") as f:
        config = yaml.safe_load(f)

    trainer = config["training_config"]["trainer"]

    assert "save_freq" in trainer, f"save_freq is missing from trainer config in {recipe_path.relative_to(ROOT_DIR)}"

    save_freq = trainer["save_freq"]
    is_valid = save_freq == "after_each_epoch" or (isinstance(save_freq, int) and save_freq > 0)
    assert is_valid, (
        f"save_freq ({save_freq!r}) must be a positive integer or 'after_each_epoch' "
        f"in {recipe_path.relative_to(ROOT_DIR)}"
    )


@pytest.mark.parametrize(
    "recipe_path",
    VERL_LORA_RECIPE_FILES,
    ids=[_get_recipe_id(p) for p in VERL_LORA_RECIPE_FILES],
)
def test_merge_lora_on_final_save_true(recipe_path):
    """
    Verify that merge_lora_on_final_save is true for all LoRA recipes.

    This ensures both LoRA adapters and merged weights are saved for
    inference and evaluation respectively.
    """
    with open(recipe_path, "r") as f:
        config = yaml.safe_load(f)

    trainer = config["training_config"]["trainer"]
    merge_lora = trainer.get("merge_lora_on_final_save")

    assert merge_lora is True, (
        f"merge_lora_on_final_save must be true for LoRA recipes, "
        f"got {merge_lora!r} in {recipe_path.relative_to(ROOT_DIR)}"
    )


GEMMA4_0_9_0_LORA_RECIPE_FILES = [f for f in VERL_LORA_RECIPE_FILES if f.parent.name == "gemma4-0_9_0"]


@pytest.mark.parametrize("recipe_path", GEMMA4_0_9_0_LORA_RECIPE_FILES, ids=_get_recipe_id)
def test_gemma4_0_9_0_lora_type_and_recompute_method(recipe_path):
    """
    Gemma 4 LoRA on the verl 0.9 Megatron engine needs two settings that only a GPU run would miss.

    The fused `lora` type breaks the HF adapter export on Gemma 4's global attention layers, so the
    type must be `canonical_lora`. With a frozen base, Gemma 4 layer recompute needs a decoder input
    that requires grad, which Megatron-Bridge provides only when `recompute_method` is set; the test
    pins `uniform`, the value the GPU checks ran with.
    """
    with open(recipe_path, "r") as f:
        config = yaml.safe_load(f)["training_config"]

    lora_type = config["model"]["lora"].get("type")
    recompute_method = config["engine"]["override_transformer_config"].get("recompute_method")
    where = recipe_path.relative_to(ROOT_DIR)
    assert lora_type == "canonical_lora", f"model.lora.type must be canonical_lora, got {lora_type!r} in {where}"
    assert recompute_method == "uniform", f"recompute_method must be uniform, got {recompute_method!r} in {where}"


# Gemma 4 12B global (full) attention layers: every 6th of 48 (`layer_types` in the HF config).
GEMMA4_12B_GLOBAL_LAYERS = {5, 11, 17, 23, 29, 35, 41, 47}


def _canonical_lora_qkv_layers(target_modules, num_layers=48):
    """Layers whose linear_qkv gets each of q/k/v, matched the way Megatron-Bridge CanonicalLoRA does.

    CanonicalLoRA maps a `...linear_q`/`_k`/`_v` target to `...linear_qkv`, then matches it against the module
    name exactly or against the full name as `^` + target with `*` -> `(.*)` + `$` (peft/utils.py wildcard_match).
    """
    layers = {}
    for proj in ("q", "k", "v"):
        patterns = [t[: -len(f"linear_{proj}")] + "linear_qkv" for t in target_modules if t.endswith(f"linear_{proj}")]
        layers[proj] = {
            i
            for i in range(num_layers)
            for p in patterns
            if p == "linear_qkv"
            or re.match(
                "^" + p.replace("*", "(.*)") + "$", f"language_model.decoder.layers.{i}.self_attention.linear_qkv"
            )
        }
    return layers


@pytest.mark.parametrize("recipe_path", GEMMA4_0_9_0_LORA_RECIPE_FILES, ids=_get_recipe_id)
def test_gemma4_0_9_0_lora_qkv_skips_global_layers(recipe_path):
    """
    canonical_lora's q/k/v adapter wrapper (Megatron-Bridge LoRALinearSplitQKV) adds the adapter outputs in the
    wrong place on layers with fewer KV heads than TP, so on Gemma 4's global layers (one KV head) training
    applies them differently from the HF adapter export. The recipe must target q/k/v on the sliding layers
    only, and keep LoRA on the other projections of every layer.
    """
    with open(recipe_path, "r") as f:
        targets = yaml.safe_load(f)["training_config"]["model"]["lora"]["target_modules"]

    sliding = set(range(48)) - GEMMA4_12B_GLOBAL_LAYERS
    missing = {"linear_proj", "linear_fc1_up", "linear_fc1_gate", "linear_fc2"} - set(targets)
    assert not missing, f"LoRA targets {sorted(missing)} missing in {recipe_path.relative_to(ROOT_DIR)}"
    for proj, layers in _canonical_lora_qkv_layers(targets).items():
        assert layers == sliding, (
            f"linear_{proj} LoRA must cover exactly the 40 sliding layers; extra {sorted(layers - sliding)}, "
            f"missing {sorted(sliding - layers)} in {recipe_path.relative_to(ROOT_DIR)}"
        )


MINISTRAL3_GRPO_LORA_RECIPE_FILES = [
    f for f in VERL_LORA_RECIPE_FILES if "-ministral-3-" in f.stem and "-grpo-" in f.stem
]
# Linear module names in transformers 5.3.0's Mistral3ForConditionalGeneration (Ministral 3).
MINISTRAL3_VISION_MODULES = [
    "model.vision_tower.transformer.layers.0.attention.q_proj",
    "model.multi_modal_projector.linear_1",
    "model.multi_modal_projector.patch_merger.merging_layer",
]
MINISTRAL3_TEXT_MODULES = [
    "model.language_model.layers.0.self_attn.q_proj",
    "model.language_model.layers.0.mlp.down_proj",
]


def _ministral3_param(path):
    # The 8B recipes exclude only `.*vision_tower.*`, so LoRA still lands on the multimodal projector.
    marks = (
        [pytest.mark.xfail(strict=True, reason="8B recipes do not exclude multi_modal_projector yet (follow-up)")]
        if "-ministral-3-8b-" in path.stem
        else []
    )
    return pytest.param(path, marks=marks, id=_get_recipe_id(path))


def test_ministral3_grpo_lora_recipes_collected():
    """Guard against the filter matching no recipes (and the check below passing vacuously)."""
    assert MINISTRAL3_GRPO_LORA_RECIPE_FILES, f"no Ministral 3 GRPO LoRA recipes found under {RECIPES_DIR}"


@pytest.mark.parametrize("recipe_path", [_ministral3_param(p) for p in MINISTRAL3_GRPO_LORA_RECIPE_FILES])
def test_ministral3_lora_wrap_class_and_exclude_pattern(recipe_path):
    """
    Verify the FSDP wrap class and the LoRA exclude pattern of the Ministral 3 GRPO LoRA recipes.

    A wrap class that matches no module makes verl's apply_fsdp2 wrap the whole model as one unit,
    and the LoRA adapter save then writes an empty adapter. The key must be absent (verl falls back
    to the model's _no_split_modules) or name the text decoder layer; an explicit null crashes
    apply_fsdp2. The exclude pattern must match the vision tower and the projector, and no text module.
    """
    with open(recipe_path, "r") as f:
        arr = yaml.safe_load(f)["training_config"]["actor_rollout_ref"]

    for role in ("actor", "ref"):
        wrap_policy = arr[role]["fsdp_config"].get("wrap_policy") or {}
        if "transformer_layer_cls_to_wrap" in wrap_policy:
            wrap = wrap_policy["transformer_layer_cls_to_wrap"]
            assert wrap == ["Ministral3DecoderLayer"], (
                f"{role} transformer_layer_cls_to_wrap must be absent or ['Ministral3DecoderLayer'], "
                f"got {wrap!r} in {recipe_path.relative_to(ROOT_DIR)}"
            )

    pattern = arr["model"]["exclude_modules"]
    assert all(
        re.fullmatch(pattern, m) for m in MINISTRAL3_VISION_MODULES
    ), f"exclude_modules {pattern!r} must match every vision module {MINISTRAL3_VISION_MODULES}"
    assert not any(
        re.fullmatch(pattern, m) for m in MINISTRAL3_TEXT_MODULES
    ), f"exclude_modules {pattern!r} must not match the text modules {MINISTRAL3_TEXT_MODULES}"


def test_rlaif_recipes_collected():
    """Guard against the glob silently matching no RLAIF recipes (and the check below passing vacuously)."""
    assert VERL_RLAIF_RECIPE_FILES, f"no verl RLAIF recipes found under {RECIPES_DIR}"


@pytest.mark.parametrize(
    "recipe_path",
    VERL_RLAIF_RECIPE_FILES,
    ids=[_get_recipe_id(p) for p in VERL_RLAIF_RECIPE_FILES],
)
def test_rlaif_judge_region_not_hardcoded(recipe_path):
    """
    Verify that RLAIF recipes leave the LLM-judge Bedrock region unset.

    With aws_region_name null the judge calls Bedrock in the job's own region. A hardcoded
    region breaks every job launched elsewhere: the training container cannot reach another
    region's Bedrock endpoint, so each judge call times out.
    """
    with open(recipe_path, "r") as f:
        config = yaml.safe_load(f)

    reward_kwargs = config["training_config"].get("reward_model", {}).get("reward_kwargs") or {}
    judge_kwargs = reward_kwargs.get("kwargs") or {}
    region = judge_kwargs.get("aws_region_name")

    assert region is None, (
        f"reward_model.reward_kwargs.kwargs.aws_region_name must be null so the judge uses the "
        f"job's region, got {region!r} in {recipe_path.relative_to(ROOT_DIR)}"
    )


@pytest.mark.parametrize(
    "recipe_path",
    VERL_LADDER_RECIPE_FILES,
    ids=[_get_recipe_id(p) for p in VERL_LADDER_RECIPE_FILES],
)
def test_ladder_rung_names_a_known_gpu_class(recipe_path):
    """
    Verify every ladder rung's filename names an instance whose GPU count is known.

    The duplicate-rung tests below group rungs by GPU count. A rung whose size suffix is
    unmapped would be dropped from that grouping instead of failing it, so the grouping is
    only as trustworthy as this assertion.
    """
    gpus = _ladder_gpu_count(recipe_path.stem)

    assert gpus is not None, (
        f"Ladder rung filename does not name a recognised instance size "
        f"(expected one of {sorted(GPUS_BY_SIZE)}xlarge): {recipe_path.relative_to(ROOT_DIR)}"
    )


@pytest.mark.parametrize(
    "recipe_path",
    VERL_LADDER_RECIPE_FILES,
    ids=[_get_recipe_id(p) for p in VERL_LADDER_RECIPE_FILES],
)
def test_ladder_length_label_matches_max_length(recipe_path):
    """
    Verify the `-Nk-tt-` length label in a ladder rung's filename matches data.max_length.

    The label is the only place the length appears in the rung's name, and
    scripts/generate_recipes_doc.py derives docs/RECIPES.md's length column from the
    filename. What the job actually trains at is training_config.data.max_length, which is
    also what the template processor reports to the hub as SequenceLength
    (VerlRecipeTemplateProcessor._extract_sequence_length). A rung whose max_length was
    lowered to clear an OOM but kept its old label therefore misrepresents itself in both
    the docs and the hub metadata while training at something else entirely.

    The check is the floor rule, not equality: sweep-measured ceilings are not all
    multiples of 1024 (25000, 10752, 17920 are all real), so the label is
    `max_length // 1024` and the recipe is correct when max_length falls anywhere inside
    that label's 1024-token band.
    """
    with open(recipe_path, "r") as f:
        config = yaml.safe_load(f)

    label = _ladder_length_label(recipe_path.stem)
    max_length = config["training_config"]["data"]["max_length"]
    band_start = label * TOKENS_PER_LABEL_STEP
    band_end = band_start + TOKENS_PER_LABEL_STEP

    assert band_start <= max_length < band_end, (
        f"Ladder rung length label disagrees with what it trains at: label '{label}k' "
        f"claims {band_start} <= max_length < {band_end}, but max_length={max_length} "
        f"(label should be {max_length // TOKENS_PER_LABEL_STEP}k) "
        f"in {recipe_path.relative_to(ROOT_DIR)}"
    )


@pytest.mark.parametrize(
    "recipe_path",
    VERL_LADDER_RECIPE_FILES,
    ids=[_get_recipe_id(p) for p in VERL_LADDER_RECIPE_FILES],
)
def test_ladder_display_name_label_matches_filename(recipe_path):
    """
    Verify a ladder rung's display_name `(Nk)` suffix matches its filename length label.

    display_name is the customer-visible string the hub renders, so it is the one place a
    stale label is read by a human rather than by a tool. It is written by hand alongside
    the filename and drifts in lockstep with it, which is why it needs its own assertion
    rather than being trusted once the filename is checked.
    """
    with open(recipe_path, "r") as f:
        config = yaml.safe_load(f)

    label = _ladder_length_label(recipe_path.stem)
    display_name = config.get("display_name")
    match = DISPLAY_NAME_LABEL_RE.search(display_name or "")

    assert match, (
        f"Ladder rung display_name is missing the '(Nk)' length suffix every rung carries: "
        f"got {display_name!r} in {recipe_path.relative_to(ROOT_DIR)}"
    )
    assert int(match.group(1)) == label, (
        f"Ladder rung display_name length disagrees with its filename: filename says "
        f"'{label}k', display_name says '{match.group(1)}k' ({display_name!r}) "
        f"in {recipe_path.relative_to(ROOT_DIR)}"
    )


@pytest.mark.parametrize(
    "slot",
    LADDER_MULTI_RUNG_SLOTS,
    ids=[f"{name}-{gpus}gpu-{family}" for name, gpus, family in LADDER_MULTI_RUNG_SLOTS],
)
def test_no_two_ladder_rungs_in_a_slot_share_a_max_length(slot):
    """
    Verify no two ladder rungs in one (run.name, GPU-count) slot train at the same length.

    A rung exists to offer one measured token budget. Two rungs at the same length in the
    same GPU class are the same offer twice: whichever the customer picks, they get the
    same job. This is how lowering one rung's max_length onto another's value shows up.

    The GPU count is part of the slot deliberately — the same length on a 4-GPU and an
    8-GPU instance are two genuine measurements and must not fail here.
    """
    by_length = {}
    for path, max_length, _fingerprint in LADDER_SLOTS[slot]:
        by_length.setdefault(max_length, []).append(path.stem)

    collisions = {length: sorted(stems) for length, stems in by_length.items() if len(stems) > 1}

    assert not collisions, (
        f"Slot {slot[0]} ({slot[1]} GPUs, {slot[2]}) has rungs sharing a max_length — merge them, "
        f"keeping the lower, and record the retired rung's measured ceiling in "
        f"scripts/measured_ceilings.json first:\n"
        + "\n".join(f"  max_length={length}: {', '.join(stems)}" for length, stems in sorted(collisions.items()))
    )


@pytest.mark.parametrize(
    "slot",
    LADDER_MULTI_RUNG_SLOTS,
    ids=[f"{name}-{gpus}gpu-{family}" for name, gpus, family in LADDER_MULTI_RUNG_SLOTS],
)
def test_no_two_ladder_rungs_in_a_slot_are_byte_identical(slot):
    """
    Verify no two ladder rungs in one slot are byte-identical apart from display_name.

    The stronger form of the check above. Once the instance-type conventions have run,
    every rung in a slot and GPU class that reaches a given length advertises the same
    instance_types, so two rungs driven onto the same length become the same file except
    for the `(Nk)` prose in display_name. Comparing the digest of the file minus that one
    line is how the real duplicate was found.
    """
    by_fingerprint = {}
    for path, _max_length, fingerprint in LADDER_SLOTS[slot]:
        by_fingerprint.setdefault(fingerprint, []).append(path.stem)

    duplicates = [sorted(stems) for stems in by_fingerprint.values() if len(stems) > 1]

    assert not duplicates, (
        f"Slot {slot[0]} ({slot[1]} GPUs, {slot[2]}) has rungs that are the same recipe once "
        f"display_name is stripped — merge them, keeping the lower max_length, and record "
        f"the retired rung's measured ceiling in scripts/measured_ceilings.json first:\n"
        + "\n".join(f"  {', '.join(stems)}" for stems in sorted(duplicates))
    )


def test_ladder_instance_types_match_measured_ceilings():
    """Every ladder rung already advertises exactly the instances the rules allow.

    Locks the output of scripts/enforce_recipe_instance_conventions.py so a recipe cannot
    drift from it by hand, and — the reason this test exists — so that deleting a rung file
    cannot silently drop a measured instance. A byte-identical duplicate rung is safe to
    delete only if its sweep is first recorded in scripts/measured_ceilings.json; delete the
    file without the entry (or delete the entry later) and the instance stops being
    admissible on every rung it covered, which shows up here as drift.
    """
    from scripts.enforce_recipe_instance_conventions import (
        load_ladders,
        load_manifest,
        target_state,
    )

    plan, problems = target_state(load_ladders(), load_manifest())
    assert problems == [], "instance-convention problems:\n  " + "\n  ".join(problems)
    assert plan, "no ladder rungs found — the discovery glob is broken"

    drift = [
        f"{rung['stem']}: has {sorted(rung['instance_types'])}, rules allow {want}"
        for rung, want, _gpus in plan
        if sorted(rung["instance_types"]) != want
    ]
    assert drift == [], (
        f"{len(drift)} rung(s) drifted from the measured-ceiling rules. Run "
        "`python scripts/enforce_recipe_instance_conventions.py --check` for the full diff:\n  " + "\n  ".join(drift)
    )


def test_inherited_instances_by_rung_rejects_unknown_or_mismatched_rungs(monkeypatch):
    """A per-rung inheritance entry must name a real rung and an instance of its GPU class.

    inherited_for() silently skips an instance whose GPU count differs from the rung's, and
    a stem that matches no rung inherits nothing, so without these problems a renamed rung
    or a typo would drop the inherited instance with no failure anywhere.
    """
    from scripts import enforce_recipe_instance_conventions as conventions

    monkeypatch.setattr(
        conventions,
        "INHERITED_INSTANCES_BY_RUNG",
        {
            "verl-sft-no-such-model-p5-48xl-8k-tt-lora": ("ml.p5.48xlarge",),
            # A 4-GPU rung cannot take an 8-GPU instance.
            "verl-dpo-llama-3-dot-2-1b-instruct-g5-12xl-8k-tt-lora": ("ml.p5.48xlarge",),
        },
    )
    _plan, problems = conventions.target_state(conventions.load_ladders(), conventions.load_manifest())

    assert any("verl-sft-no-such-model-p5-48xl-8k-tt-lora" in p and "matches no ladder rung" in p for p in problems)
    assert any("g5-12xl-8k-tt-lora" in p and "4-GPU rung" in p for p in problems)
