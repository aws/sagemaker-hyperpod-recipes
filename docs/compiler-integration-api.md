# Recipe compiler integration API

This API is for platform onboarding integrations. It is not the normal customer training interface.

HyperPod Recipes owns one operation:

```text
explicit recipe ID + explicit target + onboarding options
    -> compile_recipe_target(...)
    -> CompiledRecipeTarget JSON
```

The compiler reads released Git recipe source, reuses the selected existing recipe processor and launch projection, and returns a self-contained immutable record. It does not upload content, create AWS resources, contact a cluster, or submit work.

An onboarding integration partitions the complete result before publication: caller-visible values become ordinary Task inputs, existing compute and image choices stay in their established fields, runtime-required source facts become compact Hook metadata, and the complete result may remain publication evidence. Runtime workers do not need this package or its recipe source.

## Selecting work

The onboarding package chooses an explicit pinned recipe and target pair. The compiler does not crawl the catalog or decide which recipes a product should advertise.

```python
from hyperpod_recipes.compiler import compile_recipe_target

target = compile_recipe_target(
    {
        "recipe_id": "fine-tuning/qwen/verl-grpo-rlvr-qwen-3-8b-lora",
        "target_kind": "smtj_serverful",
        "region": "us-west-2",
        "source_revision": "<released source revision>",
        "options": {"image_stage": "gamma"},
    }
)

payload = target.model_dump_json()
```

`recipe_id` resolves through the source-owned `Recipe` API and its canonical `hyperpod_recipes/recipes_src` tree. Target compilers may delegate target projection to an existing launcher path, but they do not replace source interpretation with a second recipe implementation.

## `CompiledRecipeTarget`

The record contains:

* `schema_version` — compatibility for the complete compiler-result JSON. It does not version a compact runtime Hook payload.
* `recipe` — recipe ID, version, source path, released source revision, and source digest.
* `target` — target kind, Region, and pinned image or service identity.
* `static_configuration` — the complete source configuration used during onboarding. For VeRL, the compiler first inserts processor placeholders, applies `request.static_values`, and resolves OmegaConf in the complete recipe context. The result contains propagated `{{parameter}}` placeholders but no `${...}` references. Values fixed by `static_values` remain concrete. Concrete caller-visible values must not be copied into Hook configuration when they are already bound as Task inputs.
* `recipe_parameter_contract` — every parameter from the selected processor, with its complete resolved metadata and every direct or propagated path associated with that parameter. Paths remain source facts when `static_values` makes a stored value concrete.
* `output_contract` — source-owned output expectations.
* `target_artifact` — target launch or service facts not duplicated elsewhere.
* `provenance` — producer package identity and content digests.

### Parameter metadata is not execution policy

The compiler preserves processor fields such as type, required state, default, limits, enum values, descriptions, presentation controls, platform applicability, and `category`. `category` is display metadata only.

The compiler does **not** classify values as caller-owned, Blueprint-owned, protected, derived, or forbidden. The onboarding integration proposes the split, and the selected Hook validates that every relevant parameter has exactly one source or an explicit unsupported reason before any side effect. Processor `category` remains presentation metadata and must not decide ownership.

### VeRL configuration is parameterized and resolved

For VeRL, the compiler applies processor placeholders before resolving OmegaConf. A direct placeholder therefore propagates through every linked setting. For example, `{{rollout_n}}` appears not only at the processor's direct rollout setting but also at actor, reference, and critic settings that refer to it. The compiler records all resulting paths in `recipe_parameter_contract`. It permits only the `oc.select` resolver used by the current VeRL corpus; another resolver is rejected before evaluation rather than executing arbitrary resolver behavior from source or `static_values`.

This lets a framework-neutral runtime Hook substitute typed values without understanding VeRL configuration structure or running OmegaConf. Each runtime placeholder must occupy the complete configuration value rather than appear inside a larger string, so integers, booleans, lists, and objects retain their declared types when substituted. A path made concrete by `static_values` remains recorded for source evidence, but the Hook replaces only paths whose stored value is still the matching `{{parameter}}` token. Serverful, serverless, and EKS targets consume the same parameterized configuration. EKS compilation also embeds that exact configuration in its generated ConfigMap.

## Supported target record kinds

The current compiler dispatch includes:

* `smtj_serverful`
* `smtj_serverless`
* `hyperpod_eks`
* `agentrft_training`
* `agentrft_evaluation`

A compiler record does not by itself claim product readiness. Onboarding must validate the exact Recipes compiler and Hook package pair before Blueprint publication. MTRL evaluation runtime support remains a later milestone and must not gate MTRL training.

## Compatibility and provenance

Retain the canonical JSON as onboarding evidence or in a publication receipt when required. Do not store it verbatim under `task_execution_hook.config`. The onboarding integration derives a compact runtime projection containing the parameterized configuration, complete parameter destinations, required target facts, and output expectations while preserving immutable source identity and digests. Runtime must not require recipe source or framework-specific Hook branches to reconstruct omitted data.

The producer distribution/version and source/content digests are audit facts. The external AgentRFT `JobConfigSchemaVersion` is retained separately because it versions a service document, not this compiler record.
