#!/usr/bin/env python3
import copy
import json
import logging
import os
import re
from abc import ABC, abstractmethod
from collections import OrderedDict
from enum import Enum
from pathlib import Path
from typing import Optional

import yaml
from omegaconf import DictConfig, ListConfig, OmegaConf

from utils.recipe_utils import load_recipe_with_hydra
from utils.resolve_override_params import (
    extract_placeholder_names,
    resolve_bound_placeholders,
    resolve_params,
)

from ..nemo.constants import ROOT_DIR
from .process_special_override_parameters import SpecialOverrideParametersProcessor

logger = logging.getLogger(__name__)


class ServerlessMeteringType(Enum):
    TOKEN_BASED = "Token-based"
    HOURLY = "Hourly"


class BaseRecipeTemplateProcessor(ABC):
    """Abstract base class for recipe template processors."""

    # Framework type for special parameter processing. Subclasses should override this.
    framework_type: str = "default"

    def __init__(self, staging_cfg: dict, recipes_collection_dir: Optional[Path] = None):
        self.staging_cfg = staging_cfg
        self.recipes_collection_dir = recipes_collection_dir
        self.template_data = None
        self.matched_template = None
        self.matched_template_group = None
        self.recipe_override_parameters = None
        self.regional_parameters = None
        self.recipe_jumpstart_model_id_mapping = None
        self.avoid_default_val_update_attributes = {"results_directory"}
        self.base_override_parameters = None
        # Params whose resolved bounds collapse to a single value (min == max) for the
        # current recipe. They stay as literals in the recipe and are omitted from
        # recipe_override_parameters, i.e. they are not user-overridable.
        self.pinned_parameters = {}
        self._load_template()
        self._load_base_override_parameters()

    @staticmethod
    def _resolve_template_path(template_path: str, module_dir: Path) -> Path:
        """Resolve an absolute path, a cwd-relative file, or a module-local fallback."""

        path = Path(template_path)
        if path.is_absolute():
            return path
        working_directory_path = Path.cwd() / path
        return working_directory_path if working_directory_path.is_file() else module_dir / path.name

    @abstractmethod
    def _load_template(self):
        """Load template files. Must be implemented by subclasses."""

    def _load_base_override_parameters(self) -> None:
        """Load the centralized base override parameter definitions.

        Loads base_override_parameters.json from the same directory as this module.
        Raises FileNotFoundError if the file is missing.
        """
        base_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "base_override_parameters.json",
        )
        if not os.path.exists(base_path):
            raise FileNotFoundError(f"Base override parameters file not found at: {base_path}")
        with open(base_path, "r", encoding="utf-8") as f:
            self.base_override_parameters = json.load(f)

    @staticmethod
    def extract_placeholder_names(recipe_template: dict) -> set:
        """Delegates to resolve_override_params.extract_placeholder_names."""
        return extract_placeholder_names(recipe_template)

    def _get_template_category(self) -> str:
        """Return the category key for base parameter lookup.

        Default implementation returns 'fine_tuning'.
        Subclasses override to return 'fine_tuning' or 'evaluation'.
        """
        return "fine_tuning"

    def resolve_override_parameters(self, template_group: dict, recipe_template: dict) -> dict:
        """Resolve override parameters using base definitions and template-level overrides."""
        category = self._get_template_category()
        base_params = self.base_override_parameters.get(category, {})
        template_overrides = template_group.get("override_parameters", {})
        return resolve_params(base_params, template_overrides, recipe_template)

    @abstractmethod
    def get_recipe_template(self, yaml_data: dict, template: dict, recipe_file_path: str = None) -> Optional[dict]:
        """Get matching template for the recipe. Must be implemented by subclasses."""

    @abstractmethod
    def get_recipe_metadata(self, recipe_file_path: str) -> OrderedDict:
        """Generate recipe metadata. Must be implemented by subclasses."""

    # Finds the matching template for a given recipe file and then apply templatization to it.
    # Returns the templatized recipe as an output
    def process_recipe(self, recipe_file_path: str = None, output_path: str = None, dont_override_list=None) -> dict:
        """Process recipe file with template matching."""
        recipe_templates = self.template_data["templates"]
        self.matched_template_group = self.get_recipe_template(self.staging_cfg, recipe_templates, recipe_file_path)

        if self.matched_template_group:
            self.matched_template = self.matched_template_group["recipe_template"]
            self.recipe_override_parameters = self.resolve_override_parameters(
                self.matched_template_group, self.matched_template
            )
            self.pinned_parameters = {}
            if recipe_file_path is not None and self._may_have_pinned_parameters(self.recipe_override_parameters):
                resolved = self._resolve_constraints_using_metadata(self.get_recipe_metadata(recipe_file_path))
                self.pinned_parameters = self._get_pinned_parameters(resolved)
            result = self.apply_template(self.staging_cfg, self.matched_template, dont_override_list)
            self._prune_unlanded_placeholder_params(recipe_file_path)

            # Save result
            if output_path:
                with open(output_path, "w") as f:
                    yaml_content = yaml.dump(result, default_flow_style=False)
                    f.write(yaml_content)
            return result

        raise ValueError("No matching template found for the YAML structure")

    # Apply template first flattens the template and then overrides the values
    # with the respective override parameters from the *_recipe_template_parameters.json
    def apply_template(self, yaml_data: dict, template: dict, dont_override_list=None) -> dict:
        """Apply template substitutions to YAML data."""
        flattened = self.flatten_template(template, "all")
        # Names of template placeholders that actually landed on a path present in
        # the recipe (i.e. `current_path in flattened` matched a real recipe key).
        # process_recipe uses this to prune placeholder-derived override params whose
        # placeholder landed on no path -- a phantom override otherwise advertised
        # with the template default but never applied.
        self._landed_placeholder_names = set()
        # getattr: some callers/tests build the processor without __init__
        pinned_parameters = getattr(self, "pinned_parameters", None) or {}

        def _substitute(data, path=""):
            if isinstance(data, (dict, DictConfig)):
                result = {}
                for key, value in data.items():
                    current_path = f"{path}.{key}" if path else key
                    if current_path in flattened:
                        template_override = flattened[current_path][
                            2:-2
                        ]  # Get the override key without the '{{' and '}}'
                        self._landed_placeholder_names.add(template_override)
                        if dont_override_list and key in dont_override_list:
                            result[key] = _substitute(value, current_path)
                            continue
                        current_value = data[key]
                        if template_override in pinned_parameters:
                            # Pinned param: keep the recipe's literal value instead of a placeholder
                            pinned_value = pinned_parameters[template_override]
                            if current_value != pinned_value:
                                raise ValueError(
                                    f"Parameter '{template_override}' is pinned to {pinned_value} for this recipe "
                                    f"(min == max), but the recipe sets it to {current_value}"
                                )
                            result[key] = _substitute(value, current_path)
                            continue
                        result[key] = flattened[current_path]
                        if template_override in self.recipe_override_parameters:
                            # Dont update the default value for override parameter if it is in deny list
                            if template_override in self.avoid_default_val_update_attributes:
                                continue
                            else:
                                # Update default value for the override attribute with the value in the recipe file
                                self.recipe_override_parameters[template_override]["default"] = (
                                    OmegaConf.to_container(current_value, resolve=True)
                                    if isinstance(current_value, (ListConfig, DictConfig))
                                    else current_value
                                )
                    else:
                        result[key] = _substitute(value, current_path)
                return result
            return data

        return _substitute(yaml_data)

    def _prune_unlanded_placeholder_params(self, recipe_file_path: str = None) -> None:
        """Drop placeholder-derived override params whose placeholder landed on no recipe path.

        `resolve_override_parameters` advertises an override for every {{placeholder}}
        in the matched template, but `apply_template` only substitutes a placeholder
        whose dotted path already exists in the recipe. A placeholder added to a
        shared template at a path only some recipes carry is therefore advertised on
        every other recipe with the base default and never applied -- a phantom
        override. This removes those entries after apply_template has recorded which
        placeholders landed (`self._landed_placeholder_names`).

        Params that come only from the template's `override_parameters` block (not
        {{placeholders}}) are untouched: only names in the template's placeholder set
        are eligible for pruning. A placeholder placed at two alternative paths where
        exactly one exists in the recipe (the `lr_scheduler`/`min_lr` FSDP-vs-Megatron
        pattern) counts as landed and is kept.

        Landing is resolved against the recipe loaded from `recipe_file_path` (the
        brief's "path exists in the recipe" definition), falling back to the paths
        apply_template recorded on `self.staging_cfg` when no path is available.
        """
        if not self.recipe_override_parameters or self.matched_template is None:
            return

        placeholder_names = extract_placeholder_names(self.matched_template)

        # Map each placeholder name to every flattened template path it appears at,
        # for landing checks and an actionable log line naming the paths tried.
        flattened = self.flatten_template(self.matched_template, "all")
        paths_by_placeholder: dict = {}
        for path, value in flattened.items():
            if isinstance(value, str) and value.startswith("{{") and value.endswith("}}"):
                paths_by_placeholder.setdefault(value[2:-2], []).append(path)

        # Prefer the actual recipe for the "path exists in the recipe" test; fall back
        # to the substitutions apply_template recorded when a recipe cannot be loaded.
        recipe_cfg = None
        if recipe_file_path:
            try:
                recipe_cfg = self._load_recipe_config(recipe_file_path)
            except Exception:  # pragma: no cover - defensive; fall back to recorded set
                recipe_cfg = None
        recorded_landed = getattr(self, "_landed_placeholder_names", set())

        def _landed(name: str) -> bool:
            if recipe_cfg is not None:
                return any(self._path_in_recipe(recipe_cfg, p) for p in paths_by_placeholder.get(name, []))
            return name in recorded_landed

        recipe_name = self.get_recipe_name_from_path(recipe_file_path) if recipe_file_path else "<unknown>"

        for name in sorted(placeholder_names):
            if name not in self.recipe_override_parameters:
                continue
            if _landed(name):
                continue
            del self.recipe_override_parameters[name]
            logger.info(
                "Pruned phantom override parameter '%s' from recipe '%s': "
                "its template placeholder landed on no recipe path (paths tried: %s)",
                name,
                recipe_name,
                sorted(paths_by_placeholder.get(name, [])),
            )

    @staticmethod
    def _path_in_recipe(recipe_cfg, dotted: str) -> bool:
        """True if the dotted path exists in the recipe config (dict or DictConfig)."""
        cur = recipe_cfg
        for part in dotted.split("."):
            if isinstance(cur, (dict, DictConfig)):
                if part not in cur:
                    return False
                cur = cur[part]
            else:
                return False
        return True

    # Flattening the template essentially converts the json nesting into dot notation
    # Our recipe files can have any level of nesting. To make it easier to traverse this nesting during
    # templatization, the nesting is converted into dot notation like in the example below.
    # Ex: {a:{b:{c:"value"}}} -> a.b.c = value
    def flatten_template(self, template_dict: dict, section_type: str = "all") -> dict:
        """Flatten template dict, optionally filtering by section type."""
        flattened = {}

        def _flatten(obj, path="", in_section=None):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if key in {"Required", "Optional"}:
                        _flatten(value, path, key)
                    else:
                        new_path = f"{path}.{key}" if path else key
                        if isinstance(value, dict):
                            _flatten(value, new_path, in_section)
                        else:
                            if section_type == "all" or in_section == section_type:
                                flattened[new_path] = value

        _flatten(template_dict)
        return flattened

    # Returns the metadata, recipe_override_parameters, regional_parameters for the launch_json
    def get_additional_data(self, recipe_file_path: str) -> list:
        """Get additional data including metadata, resolved override parameters, and regional parameters."""
        logger.info(f"Found recipe file path: {recipe_file_path}")

        # Handle case where recipe_file_path is None
        if recipe_file_path is None:
            return [{}, {}, {}]

        # Generate initial metadata using template helpers (without instance types)
        recipe_metadata = self.get_recipe_metadata(recipe_file_path)

        # Check container availability before proceeding
        if not self._check_container_availability(recipe_metadata):
            return None

        # Resolve conditional constraints using the generated metadata
        resolved_override_parameters = self._resolve_constraints_using_metadata(recipe_metadata)

        # Let subclasses set bounds from the recipe itself (e.g. the verl length clamp),
        # then make the final substitution pass. This one drops any text still holding
        # an unresolvable token, so nothing dangling reaches the published contract.
        self._apply_recipe_specific_bounds(resolved_override_parameters, recipe_file_path)
        resolve_bound_placeholders(resolved_override_parameters)

        # Pinned params (min == max) are not overridable; process_recipe left them as literals
        for param_name in self._get_pinned_parameters(resolved_override_parameters):
            del resolved_override_parameters[param_name]

        # Update the instance variable so it's used in the main processing
        self.recipe_override_parameters = resolved_override_parameters

        # Fetch regional parameters for the specific recipe only
        recipe_name = recipe_metadata.get("Name")
        regional_parameters = self._get_regional_parameters(recipe_name, recipe_metadata) if recipe_name else {}

        return [recipe_metadata, resolved_override_parameters, regional_parameters]

    @staticmethod
    def _may_have_pinned_parameters(override_params: dict) -> bool:
        """Cheap pre-check: can any numeric param resolve to min == max?

        Avoids generating recipe metadata in process_recipe unless a conditional
        min/max (or a static collapsed range) could pin a parameter.
        """
        for config in (override_params or {}).values():
            if not isinstance(config, dict) or config.get("type") not in ("integer", "number", "float"):
                continue
            conditional = config.get("conditional_constraints", {})
            if "min" in conditional or "max" in conditional:
                return True
            if config.get("min") is not None and config.get("min") == config.get("max"):
                return True
        return False

    @staticmethod
    def _get_pinned_parameters(override_params: dict) -> dict:
        """Return {name: value} for numeric params whose resolved min equals max.

        A collapsed range means the value is fixed for this recipe (e.g. lora_dropout
        pinned to 0.0 for a specific Model_ID via conditional_constraints), so the
        param is treated as non-overridable.
        """
        pinned = {}
        for name, config in (override_params or {}).items():
            if not isinstance(config, dict) or config.get("type") not in ("integer", "number", "float"):
                continue
            min_value, max_value = config.get("min"), config.get("max")
            if min_value is not None and max_value is not None and min_value == max_value:
                pinned[name] = min_value
        return pinned

    def _apply_recipe_specific_bounds(self, override_params: dict, recipe_file_path: str) -> bool:
        """Hook for subclasses to set `min`/`max` from the recipe itself.

        Return True if any bound was changed, so the caller re-substitutes the
        {min}/{max} display text against the new values. No-op by default.
        """
        return False

    # Containers are regional objects. They are only present in some regions and support only some platforms
    # Information related to that is present in the *_regional_parameters.json
    def _check_container_availability(self, recipe_metadata: dict) -> bool:
        """Check if containers are available for the given recipe name and platform."""

        # Get recipe name from metadata
        recipe_name = recipe_metadata.get("Name")
        if not recipe_name:
            logger.error("No recipe name found in metadata, skipping container availability check")
            return False

        try:
            regional_parameters = self._get_regional_parameters(recipe_name, recipe_metadata)
            if regional_parameters == {}:
                logging.error(
                    "No regional parameters found, skipping container availability check and launch json generation"
                )
                return False

            # Check for container availability based on platform
            container_available = False
            if self.platform == "k8s":
                container_available = "hp_eks_regional_ecr_uri" in regional_parameters
            elif self.platform == "sm_jobs":
                container_available = "smtj_regional_ecr_uri" in regional_parameters
            else:
                # For other platforms, check if smtj_regional_ecr_uri exists (as it's added by default)
                container_available = "smtj_regional_ecr_uri" in regional_parameters

            if not container_available:
                logging.error(f"No container image found for platform {self.platform}, skipping launch json generation")
                return False

        except KeyError as e:
            logging.error(f"Regional parameter matching failed: {e}, skipping launch json generation")
            return False

        return True

    # Fetches the regional parameters from *_regional_parameters.json for a given platform and recipe_name
    def _get_regional_parameters(self, recipe_name: str, recipe_metadata: dict) -> dict:
        """Get regional parameters for the given recipe name."""

        regional_parameters = {}
        common_regional_parameters = self.regional_parameters.get("all", {})
        regional_parameter_option = None
        for recipe_name_pattern in self.regional_parameters:
            if recipe_name_pattern in recipe_name:
                regional_parameter_option = self.regional_parameters[recipe_name_pattern]
                break
        if not regional_parameter_option:
            raise KeyError(f"Regional parameter option not found for recipe {recipe_name}")
        if self.platform == "k8s":
            if regional_parameter_option.get(self.platform, None):
                for regional_parameter in regional_parameter_option.get("k8s", {}):
                    if regional_parameter == "container_image":
                        # Get regional parameter values for different pipeline stages (beta, gamma etc)
                        regional_parameters["hp_eks_regional_ecr_uri"] = regional_parameter_option[self.platform][
                            regional_parameter
                        ]
                    else:
                        regional_parameters[regional_parameter] = regional_parameter_option[self.platform][
                            regional_parameter
                        ]

                # Add the common regional parameters for K8s
                for common_regional_parameter in common_regional_parameters.get("k8s", {}):
                    regional_parameters[common_regional_parameter] = common_regional_parameters["k8s"][
                        common_regional_parameter
                    ]
            else:
                logging.error(f"No supported regional parameters for platform: {self.platform}")
                return regional_parameters

        # By default even in the case of hyperpod as a platform
        for regional_parameter in regional_parameter_option.get("sm_jobs", {}):
            if regional_parameter == "container_image":
                regional_parameters["smtj_regional_ecr_uri"] = regional_parameter_option["sm_jobs"][regional_parameter]
            elif regional_parameter == "serverless_sku":
                serverless_sku_templates = self._build_serverless_sku_template(recipe_metadata)
                sku_prefixes = regional_parameter_option["sm_jobs"][regional_parameter]
                for sku_key, sku_template in serverless_sku_templates.items():
                    resolved_sku = {}
                    for stage, regions in sku_prefixes.items():
                        resolved_sku[stage] = {}
                        for region, prefix in regions.items():
                            resolved_sku[stage][region] = f"{prefix}-{sku_template}"
                    regional_parameters[sku_key] = resolved_sku
            else:
                regional_parameters[regional_parameter] = regional_parameter_option["sm_jobs"][regional_parameter]
        # Add the common regional parameters for sm_jobs
        for common_regional_parameter in common_regional_parameters.get("sm_jobs", {}):
            regional_parameters[common_regional_parameter] = common_regional_parameters["sm_jobs"][
                common_regional_parameter
            ]

        return regional_parameters

    def _build_serverless_sku_template(self, metadata: dict) -> dict:
        """Build the ServerlessSKU template from metadata fields."""
        recipe_type = metadata.get("Type", "")
        model_id = metadata.get("Model_ID", "")

        if recipe_type == "FineTuning":
            technique = metadata.get("CustomizationTechnique", "")
            peft = "LORA" if metadata.get("Peft") else "FULLRANK"
            return {"serverless_sku": f"ServerlessTraining:FineTuning-{technique}-{peft}-{model_id}"}

        elif recipe_type == "Evaluation":
            return {
                "serverless_sku_input": f"ServerlessTraining:Evaluation-Input-{model_id}",
                "serverless_sku_output": f"ServerlessTraining:Evaluation-Output-{model_id}",
            }

        return {}

    def extract_sequence_length(self, recipe_name: str) -> Optional[str]:
        """Extract sequence length from recipe name."""
        match = re.search(r"seq(\d+)k", recipe_name)
        if match:
            return f"{match.group(1)}K"
        return None

    def format_sequence_length(self, seq_length: int) -> str:
        """
        Format integer sequence length to string format.
        Rounds down to the nearest valid sequence length if exact match not found.

        Args:
            seq_length: Integer sequence length (e.g., 1024, 4096, 16384, 10240)

        Returns:
            Formatted sequence length string (e.g., "1K", "4K", "8K")
            One of: "1K" | "2K" | "4K" | "8K" | "16K" | "32K" | "64K" | "128K"

        Examples:
            1024 -> "1K"
            4096 -> "4K"
            10240 -> "8K" (rounded down)
            16384 -> "16K"
            100000 -> "64K" (rounded down)
        """
        # Valid sequence lengths mapping
        valid_lengths = {
            1024: "1K",
            2048: "2K",
            4096: "4K",
            8192: "8K",
            16384: "16K",
            32768: "32K",
            65536: "64K",
            131072: "128K",
        }

        # If exact match, return it
        if seq_length in valid_lengths:
            return valid_lengths[seq_length]

        # Otherwise, round down to the nearest valid length
        sorted_lengths = sorted(valid_lengths.keys())

        # Find the largest valid length that is less than seq_length
        for length in reversed(sorted_lengths):
            if seq_length > length:
                return valid_lengths[length]

        # If smaller than all valid lengths, return the minimum
        return valid_lengths[sorted_lengths[0]]

    def extract_model_size(self, recipe_name: str) -> Optional[str]:
        """Extract model size from recipe name."""
        # Look for patterns like 8b, 70b, 405b, etc.
        match = re.search(r"(\d+)b", recipe_name)
        if match:
            return f"{match.group(1)}B"
        return None

    # Constraint resolution involves resolving values for the sub-fields in overridable parameters. Examples are included
    # in the _comment in the respective *_recipe_template_parameters.json. We use info in metadata to resolve constraints.
    # Example conditional_constraint:- overridable_parameter:{conditional_constraints:{sub-field : {metadata-field-key: {metadata-field-value: "resolved value 1", ....}}}}
    # Example: instance_type:{conditional_constraints:{'enum':{'Model_ID':{nova-micro: p5, nova-pro: g6}}}}
    # The general workflow is as follows:-
    # - Get a overridable parameter that has conditional_constraints
    # - Get the sub-field that has constraints
    # - Get the metadata key upon which the sub-field is constrained upon
    # - Find the metadata value from the recipe file to resolve the constraint
    # - Resolve constraints based on the metadata value and delete the conditional_constraints section
    #
    # Why do we need conditional constraints? Helps us use a single template for multiple recipe files with overlapping recipe contents
    def _resolve_constraints_using_metadata(self, metadata: dict) -> dict:
        """Resolve conditional constraints using already generated metadata.

        For each parameter:
        - If it has conditional_constraints: resolve using metadata
        - Else if it's a special param (global_batch_size, rollout): use dynamic computation

        This ensures params with explicit constraints use those constraints,
        while params without constraints get dynamic computation based on their default values.
        """
        if not self.recipe_override_parameters:
            return {}

        # Create a copy of the parameters to modify
        resolved_parameters = copy.deepcopy(self.recipe_override_parameters)

        logger.info(f"Resolving constraints using metadata: {metadata}")

        # Initialize special params processor for params without conditional_constraints
        special_params_processor = SpecialOverrideParametersProcessor(framework=self.framework_type)
        special_param_names = set(special_params_processor.params_config.keys())

        # Process each parameter - route to appropriate handler
        for param_name, param_config in resolved_parameters.items():
            if "conditional_constraints" in param_config:
                # Route 1: Has conditional_constraints - resolve using metadata
                self._resolve_conditional_constraints(param_name, param_config, metadata)
            elif param_name in special_param_names:
                # Route 2: Special param without conditional_constraints - use dynamic computation
                special_params_processor.process_single_param(param_name, param_config)

        logging.info("Constraints resolved")

        # Substitute {min}/{max} in the display text now that conditional_constraints
        # and the special-param processors above have settled the bounds. Done here
        # rather than in resolve_params for that reason, and here rather than in
        # get_additional_data because the nova, evaluation and mtrl_eval processors
        # reimplement that method without calling super() -- this is the one place
        # every processor passes through.
        #
        # Params whose bounds a subclass still sets from the recipe (the verl length
        # clamp) are deferred: dropping their text now would delete a field that is
        # about to become resolvable. _apply_recipe_specific_bounds re-substitutes them.
        deferred = {
            name: resolved_parameters.pop(name) for name in self._deferred_bound_params() if name in resolved_parameters
        }
        resolve_bound_placeholders(resolved_parameters)
        resolved_parameters.update(deferred)

        return resolved_parameters

    def _deferred_bound_params(self) -> tuple:
        """Params whose min/max are set later by _apply_recipe_specific_bounds.

        Their display text is substituted after that hook runs, not before.
        """
        return ()

    def _resolve_conditional_constraints(self, param_name: str, param_config: dict, metadata: dict) -> None:
        """Resolve conditional constraints for a single parameter using metadata.

        Args:
            param_name: Name of the parameter
            param_config: Parameter configuration dict (modified in place)
            metadata: Recipe metadata dict
        """
        conditional_constraints = param_config["conditional_constraints"]

        for params_to_be_changed, constraint_map in conditional_constraints.items():
            if len(constraint_map) > 1:
                raise ValueError(
                    f"Multiple constraints found for {param_name} : {params_to_be_changed}. Only one constraint is allowed."
                )
            condition_key, resolver_map = next(iter(constraint_map.items()))
            if condition_key not in metadata:
                raise KeyError(f"Condition key {condition_key} not found in metadata")

            condition_value = metadata[condition_key]

            # Look for exact match first, then fall back to "default".
            # Use a sentinel rather than truthiness so a legitimately falsy
            # resolved value (0, 0.0, False, "") is not discarded in favor
            # of the default.
            _unset = object()
            resolved_values = _unset

            for constraint in resolver_map:
                if constraint in condition_value:
                    resolved_values = resolver_map[constraint]
                    break

            if resolved_values is _unset:
                resolved_values = resolver_map["default"]

            # Resolve the constraints
            param_config[params_to_be_changed] = resolved_values

        # Cleanup the conditional constraints section from the override_parameters
        del param_config["conditional_constraints"]

    def get_recipe_name_from_path(self, recipe_file_path: str) -> str:
        """
        Extract recipe name from file path with null checks.

        :param recipe_file_path: Path to the recipe file
        :return: Recipe name without .yaml extension
        :raises ValueError: If recipe_file_path is None or empty
        """
        if not recipe_file_path:
            raise ValueError("Recipe file path cannot be None or empty")

        # Handle both full paths and just filenames
        recipe_name = recipe_file_path.split("/")[-1] if "/" in recipe_file_path else recipe_file_path

        # Remove .yaml extension if present
        if recipe_name.endswith(".yaml"):
            recipe_name = recipe_name[:-5]

        if not recipe_name:
            raise ValueError("Invalid recipe file path - no filename found")

        return recipe_name

    def load_hosting_config(self, recipe_name: str):
        """
        Loads the hosting config json for the given recipe name
        at utils/inference_configs/hosting-<recipe_name>.json

        :param recipe_name: Name of the recipe
        :return: Parsed hosting configs
        """
        config_path = ROOT_DIR / "utils" / "inference_configs" / f"hosting-{recipe_name}.json"

        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as f:
                try:
                    hosting_configs = json.load(f)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON in {config_path}: {e}")
        else:
            hosting_configs = None
            logging.info(f"No hosting config found for recipe: {recipe_name}")

        return hosting_configs

    def _load_recipe_config(self, recipe_file_path: str):
        return load_recipe_with_hydra(
            recipe_file_path,
            recipes_collection_dir=self.recipes_collection_dir,
        )
