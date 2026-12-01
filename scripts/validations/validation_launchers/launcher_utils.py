import json
import logging
import os
import re
import shutil
import subprocess
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from omegaconf import OmegaConf

from utils.recipe_utils import load_recipe_with_hydra

from .path_utils import get_common_config, get_recipes_folder

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# # Constants
RECIPES_FOLDER = get_recipes_folder()
COMMON_CONFIG_PATH = get_common_config()
COMMON_CONFIG = OmegaConf.load(COMMON_CONFIG_PATH)

# Path to jumpstart model ID map
JUMPSTART_MODEL_ID_MAP_PATH = os.path.join(
    Path(__file__).resolve().parent.parent.parent.parent,
    "launcher",
    "recipe_templatization",
    "jumpstart_model-id_map.json",
)


# Load jumpstart model ID map
def _load_jumpstart_model_id_map():
    """Load the jumpstart model ID mapping from JSON file."""
    try:
        with open(JUMPSTART_MODEL_ID_MAP_PATH, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        logging.warning(f"Jumpstart model ID map not found at {JUMPSTART_MODEL_ID_MAP_PATH}")
        return {}
    except json.JSONDecodeError as e:
        logging.error(f"Error parsing jumpstart model ID map: {e}")
        return {}


JUMPSTART_MODEL_ID_MAP = _load_jumpstart_model_id_map()


def get_peft_type_from_filename(filename):
    """
    Extract PEFT type from recipe filename.

    PEFT types detected:
    - FFT: if 'fft' in filename (Full Fine-Tuning)
    - LORA: otherwise (default, LoRA fine-tuning)

    Args:
        filename: Recipe filename

    Returns:
        str: PEFT type ("FFT" or "LORA")
    """
    filename_lower = filename.lower()
    if "fft" in filename_lower:
        return "FFT"
    else:
        return "LORA"


def _get_training_type_from_filename(filename):
    """
    Extract training type from recipe filename.

    Training types detected (in order of priority):
    - RLVR: if 'rlvr' in filename
    - RLAIF: if 'rlaif' in filename
    - DPO: if 'dpo' in filename
    - SFT: if 'sft', 'lora', or 'fft' in filename (default for fine-tuning)

    Args:
        filename: Recipe filename

    Returns:
        str: Training type (SFT, DPO, RLVR, or RLAIF)
    """
    filename_lower = filename.lower()

    # Check in order of specificity
    if "rlvr" in filename_lower:
        return "RLVR"
    elif "rlaif" in filename_lower:
        return "RLAIF"
    elif "dpo" in filename_lower:
        return "DPO"
    else:
        # Default to SFT for sft, lora, fft, or other fine-tuning recipes
        return "SFT"


def _get_run_name_from_recipe(recipe_cfg):
    """
    Extract run name from recipe configuration.

    Args:
        recipe_cfg: Loaded recipe configuration (OmegaConf)

    Returns:
        str: Run name from recipe, or None if not found
    """
    if hasattr(recipe_cfg, "run") and hasattr(recipe_cfg.run, "name"):
        return recipe_cfg.run.name
    return None


def _get_jumpstart_model_id(run_name):
    """
    Get jumpstart model ID from run name using the mapping.

    Args:
        run_name: Run name from recipe (e.g., 'llama-3-2-1b-instruct')

    Returns:
        str: Jumpstart model ID, or None if not found
    """
    if not run_name:
        return None
    return JUMPSTART_MODEL_ID_MAP.get(run_name)


def get_instance_types_from_recipe(recipe_file_path):
    """
    Extract instance_types field from a recipe file.

    Args:
        recipe_file_path: Path to the recipe file (relative to RECIPES_FOLDER)

    Returns:
        list: List of instance types from the recipe, or None if not found
    """
    try:
        full_path = os.path.join(RECIPES_FOLDER, recipe_file_path)
        recipe_cfg = OmegaConf.load(full_path)
        if hasattr(recipe_cfg, "instance_types") and recipe_cfg.instance_types:
            instance_types = list(recipe_cfg.instance_types)
            logging.info(f"Found instance_types in recipe '{recipe_file_path}': {instance_types}")
            return instance_types
    except Exception as e:
        logging.warning(f"Error reading instance_types from recipe '{recipe_file_path}': {e}")
    return None


def construct_dynamic_output_path(base_output_path, recipe_cfg, input_file_path, validation_run_name, instance_type):
    """
    Construct dynamic S3 output path based on validation run name, jumpstart model ID, PEFT type, training type, and instance type.

    Output path structure:
    <base_output_path>/<validation_run_name>/<jumpstart_model_id>/<peft_type>/<training_type>/<instance_type>/

    Example:
    s3://bucket/validation_run/run_20260114/meta-textgeneration-llama-3-2-1b-instruct/FFT/SFT/ml.p4d.24xlarge/
    s3://bucket/validation_run/run_20260114/meta-textgeneration-llama-3-2-1b-instruct/FFT/DPO/ml.p5.48xlarge/

    Args:
        base_output_path: Base S3 output path from config
        recipe_cfg: Loaded recipe configuration
        input_file_path: Recipe file path (for training type and PEFT type detection)
        validation_run_name: Name for validation run folder (REQUIRED for SM Jobs)
        instance_type: Instance type to include as final subfolder (REQUIRED for SM Jobs)

    Returns:
        str: Dynamic output path

    Raises:
        ValueError: If validation_run_name or instance_type is not provided
    """
    # Validate required parameters for SM Jobs
    if not validation_run_name:
        raise ValueError(
            "validation_run_name is required for SM Jobs. " "Please set smjobs.validation_run_name in your config file."
        )
    if not instance_type:
        raise ValueError(
            "instance_type is required for SM Jobs output path construction. "
            "Please ensure instance_type is configured."
        )

    # Get run name from recipe
    run_name = _get_run_name_from_recipe(recipe_cfg)
    if not run_name:
        raise ValueError(
            f"Could not extract run name from recipe {input_file_path}. " "Ensure the recipe has a 'run.name' field."
        )

    # Get jumpstart model ID from mapping
    jumpstart_model_id = _get_jumpstart_model_id(run_name)
    if not jumpstart_model_id:
        raise ValueError(
            f"Run name '{run_name}' not found in jumpstart model ID map. "
            "Please add this model to the jumpstart_model-id_map.json file."
        )

    # Get PEFT type from filename (FFT or LORA)
    peft_type = get_peft_type_from_filename(input_file_path)

    # Get training type from filename
    training_type = _get_training_type_from_filename(input_file_path)

    # Construct dynamic output path: base/validation_run_name/model_id/peft_type/training_type/instance_type
    dynamic_path = os.path.join(
        base_output_path, validation_run_name, jumpstart_model_id, peft_type, training_type, instance_type
    )

    logging.info(f"Constructed dynamic output path: {dynamic_path}")
    logging.info(f"  - Validation run name: {validation_run_name}")
    logging.info(f"  - Run name: {run_name}")
    logging.info(f"  - Jumpstart model ID: {jumpstart_model_id}")
    logging.info(f"  - Training type: {training_type}")
    logging.info(f"  - Instance type: {instance_type}")

    return dynamic_path


def to_hydra_override(value):
    """
    Convert a Python value to Hydra override syntax for command-line arguments.
    Hydra's structured value grammar uses YAML-like syntax.
    Strings containing special characters (brackets, braces) must be quoted with double quotes
    since the entire override is wrapped in single quotes for the shell.
    """
    if isinstance(value, dict):
        # Hydra structured grammar: {key: value, key2: value2}
        items = [f"{k}: {to_hydra_override(v)}" for k, v in value.items()]
        return "{" + ", ".join(items) + "}"
    elif isinstance(value, list):
        items = [to_hydra_override(item) for item in value]
        return "[" + ", ".join(items) + "]"
    elif isinstance(value, bool):
        return str(value).lower()
    elif isinstance(value, str):
        return value
    elif value is None:
        return "null"
    else:
        return str(value)


def validate_platform_auth(cfg) -> bool:
    # This method verifies the auth credentials for the platforms (slurm, k8, smjobs, etc)
    if cfg.platform == None:
        logging.info(
            "Platform not specified. Please specify platform by setting the env var PLATFORM = SLURM, K8, or SMJOBS"
        )
        return False

    match cfg.platform:
        case "SLURM":
            try:
                if not hasattr(cfg, "slurm_client_config"):
                    subprocess.run(["squeue"], check=True, capture_output=True, text=True)
                return True
            except subprocess.CalledProcessError as e:
                logging.info(f"SLURM environment ran into an issue:- '{e.stderr}'")

        case "K8":
            try:
                subprocess.run(["kubectl", "get", "pods"], check=True, capture_output=True, text=True)
                return True
            except subprocess.CalledProcessError as e:
                logging.info(f"K8 environment ran into an issue:- '{e.stderr}'")

        case "SMJOBS":
            return True

        case "SERVERLESS":
            # For serverless, we just need to check if AWS CLI is available
            try:
                subprocess.run(["aws", "--version"], check=True, capture_output=True, text=True)
                return True
            except subprocess.CalledProcessError as e:
                logging.info(f"SERVERLESS environment ran into an issue - AWS CLI not available: '{e.stderr}'")
                return False

        case "PYSDK_FINETUNE":
            # PYSDK_FINETUNE uses SageMaker PySDK trainers (SFTTrainer, DPOTrainer, etc.) to launch training jobs
            return True

        case "EVAL":
            # EVAL uses the eval launcher to launch SageMaker Training Jobs for evaluation
            return True

        case "HPCLI":
            # HPCLI uses the HyperPod CLI (hyp) builder pattern for recipe jobs on K8s
            try:
                subprocess.run(["hyp", "--help"], check=True, capture_output=True, text=True)
                return True
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                logging.info(f"HPCLI environment ran into an issue - 'hyp' CLI not available: {e}")
                return False

        case _:
            logging.info("Valid environment (SLURM, K8, SMJOBS, SERVERLESS, PYSDK_FINETUNE, EVAL, HPCLI) not found")
            return False


def get_input_recipes(recipe_list, jobRecorder):
    fileList = recipe_list
    if fileList == None:
        return None

    # Input sanity check
    input_file_list = []
    for inputRecipe in fileList:
        complete_path = os.path.join(RECIPES_FOLDER, inputRecipe)
        li = os.listdir(complete_path) if os.path.isdir(complete_path) else [inputRecipe]
        for file in li:
            # Handles both kinds of inputs:- Folders and individual files
            filepath = os.path.join(inputRecipe, file) if os.path.isdir(complete_path) else file
            if os.path.exists(os.path.join(RECIPES_FOLDER, filepath)):
                jobRecorder.add_job(input_filename=filepath)
                input_file_list.append(filepath)
            else:
                jobRecorder.update_job(input_filename=filepath, status="Failed", output_log="File does not exist")
                return None
    return input_file_list if len(input_file_list) > 0 else None


def build_argument_parser(parser):
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Config file for the validation run. Should follow the same template as the commong_validation_config.yaml",
    )
    parser.add_argument(
        "--fileList",
        "-f",
        type=str,
        nargs="+",
        help="list of hyperpod recipes that needs to be executed. Usage: '-f filepath1 filepath2 etc'",
    )
    parser.add_argument(
        "--inputFolder",
        type=str,
        help=" Folder with hyperpod recipes that needs to be executed. Usage: '--inputFolder folder_path'",
    )
    parser.add_argument(
        "--regex",
        "-r",
        type=str,
        default=None,
        help="Regex pattern to match recipe filenames within recipes_collection/recipes/ subfolders. Usage: '--regex verl.*llama'",
    )
    parser.add_argument(
        "--instance_types",
        "-i",
        type=str,
        default=None,
        help="Comma-separated list of instance types to run validation on. Usage: '--instance_types ml.p4d.24xlarge,ml.p5.48xlarge'",
    )
    parser.add_argument(
        "--save_model_files",
        type=bool,
        default=True,
        help="Flag to decide whether to save the model files or delete it after the jobs",
    )
    parser.add_argument(
        "--recipe_batch_size",
        "-b",
        type=int,
        default=None,
        help="Number of recipes to process per batch. If set, recipes are split into batches that run sequentially, "
        "with recipes within each batch running in parallel. If not set (None), all recipes run in a single parallel batch. "
        "Example: --recipe_batch_size 5 will process 5 recipes at a time.",
    )
    parser.add_argument(
        "--convergence",
        action="store_true",
        default=False,
        help="Run training to convergence instead of smoke-test validation. "
        "Uses convergence_validation section from config for runtime overrides (platform, instance_type). "
        "Recipe comes from --fileList argument. Training limits are skipped and convergence datasets are used.",
    )
    return parser


def parse_instance_types(instance_types_str):
    """
    Parse comma-separated instance types string into a list.

    Args:
        instance_types_str: Comma-separated string of instance types

    Returns:
        list: List of instance type strings
    """
    if not instance_types_str:
        return []

    # Strip surrounding quotes (single or double) that might come from shell
    cleaned_str = instance_types_str.strip().strip("'\"")

    # Split by comma and strip whitespace
    result = [it.strip() for it in cleaned_str.split(",") if it.strip()]
    logging.info(f"Parsed instance types from '{instance_types_str}' -> {result}")
    return result


def get_recipes_by_regex(regex_pattern):
    """
    Find all recipe files matching a regex pattern within recipes_collection/recipes/ subfolders.

    Args:
        regex_pattern: A regex pattern string to match against recipe filenames

    Returns:
        list: List of matching recipe file paths relative to recipes_collection/recipes/
    """
    matching_recipes = []
    recipes_folder = Path(RECIPES_FOLDER)

    if not recipes_folder.exists():
        logging.error(f"Recipes folder not found: {recipes_folder}")
        return []

    try:
        pattern = re.compile(regex_pattern, re.IGNORECASE)
    except re.error as e:
        logging.error(f"Invalid regex pattern '{regex_pattern}': {e}")
        raise RuntimeError(f"Invalid regex pattern '{regex_pattern}': {e}")

    # Walk through all subfolders in recipes_collection/recipes/
    for root, dirs, files in os.walk(recipes_folder):
        for filename in files:
            if filename.endswith(".yaml") or filename.endswith(".yml"):
                # Get relative path from recipes folder
                full_path = Path(root) / filename
                relative_path = full_path.relative_to(recipes_folder)

                # Match against the full relative path or just the filename
                if pattern.search(str(relative_path)) or pattern.search(filename):
                    matching_recipes.append(str(relative_path))

    if matching_recipes:
        logging.info(f"Found {len(matching_recipes)} recipes matching regex '{regex_pattern}':")
        for recipe in matching_recipes:
            logging.info(f"  - {recipe}")
    else:
        logging.warning(f"No recipes found matching regex '{regex_pattern}'")

    return matching_recipes


def group_recipes_by_model(recipe_list):
    """
    Group recipes by their model name for batched processing.
    Uses config-driven model path extraction.
    """
    model_groups = {}
    for recipe in recipe_list:
        # Use Hydra composition
        recipe_cfg = load_recipe_with_hydra(recipe)

        # Get model name using config-driven approach
        model_name = _extract_model_name_from_recipe(COMMON_CONFIG, recipe, recipe_cfg)

        if model_name not in model_groups:
            model_groups[model_name] = []
        model_groups[model_name].append(recipe)
    return model_groups


def start_execution(model_groups, launcher):
    try:
        with ThreadPoolExecutor() as executor:
            futures = [
                executor.submit(launcher.launch_model_group, model_name, recipes)
                for model_name, recipes in model_groups.items()
            ]
            # Wait for all model groups to complete
            for future in futures:
                try:
                    future.result()
                except Exception as e:
                    logging.error(f"Model group execution failed with exception: {e}")
                    logging.error(f"Full traceback:\n{traceback.format_exc()}")

        # Write consolidated throughput CSV after all jobs complete
        try:
            csv_filename = launcher.job_recorder.write_throughput_csv()
            if csv_filename:
                logging.info(f"All jobs completed. Consolidated throughput results available in: {csv_filename}")
        except Exception as e:
            logging.error(f"Error writing consolidated throughput CSV: {e}")

    except Exception as e:
        logging.error(f"Script failed with exception: {e}")
        logging.error(f"Full traceback:\n{traceback.format_exc()}")


# Launcher utils
def construct_slurm_launch_command(cfg, run_info):
    launch_command = get_launch_command(cfg, run_info)
    # launch_command.extend(["cluster=slurm", "cluster_type=slurm"])
    return launch_command


_SLEEPER_YAML = Path(__file__).resolve().parent.parent / "k8s_resources" / "sleeper-deployment.yaml"


def _get_running_sleeper_pod(deployment, env=None, context_override=None):
    """Return the name of a running pod for the given deployment, or empty string.

    Raises subprocess.CalledProcessError if kubectl fails.
    """
    ctx = context_override or []
    result = subprocess.run(
        [
            "kubectl",
            *ctx,
            "get",
            "pods",
            "-l",
            f"app={deployment}",
            "--field-selector=status.phase=Running",
            "--no-headers",
            "-o",
            "custom-columns=:metadata.name",
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    pods = [p.strip() for p in result.stdout.split("\n") if p.strip()]
    return pods[0] if pods else ""


def _resolve_general_pod_name(cfg, env=None, context_override=None) -> str:
    """Resolve the running sleeper pod from its Deployment label selector.

    If no running pod is found, automatically deploys the sleeper and waits for it.
    """
    deployment = getattr(cfg.k8, "sleeper_deployment", "")
    if not deployment:
        raise ValueError("k8.sleeper_deployment is required but not set in config. ")
    ctx = context_override or []
    try:
        pod = _get_running_sleeper_pod(deployment, env=env, context_override=ctx)
        if pod:
            logging.info(f"Resolved sleeper pod: {pod}")
            return pod

        logging.info(f"No running sleeper pod found for deployment '{deployment}', deploying...")
        if not _SLEEPER_YAML.exists():
            logging.warning(f"Sleeper YAML not found at {_SLEEPER_YAML}")
            return ""
        subprocess.run(["kubectl", *ctx, "apply", "-f", str(_SLEEPER_YAML)], check=True, env=env, timeout=30)
        subprocess.run(
            ["kubectl", *ctx, "wait", "pod", "-l", f"app={deployment}", "--for=condition=Ready", "--timeout=120s"],
            check=True,
            env=env,
        )

        pod = _get_running_sleeper_pod(deployment, env=env, context_override=ctx)
        if pod:
            logging.info(f"Resolved sleeper pod after deploy: {pod}")
            return pod
    except subprocess.CalledProcessError as e:
        logging.warning(f"Failed to resolve sleeper pod deployment '{deployment}': {e.stderr}")
    return ""


def construct_k8_launch_command(cfg, run_info):
    """
    Construct K8-specific launch command.
    Adds platform-common K8 configurations. Recipe-specific commands
    are added via get_launch_command() from config.
    """
    launch_command = get_launch_command(cfg, run_info)

    # Platform-common K8 configurations
    launch_command.extend(
        [
            "cluster=k8s",
            "cluster_type=k8s",
            "++cluster.persistent_volume_claims.0.mountPath=/data",
            f"+cluster.general_pod={run_info['k8_general_pod']}",
        ]
    )

    if run_info.get("kube_context"):
        launch_command.append(f"+cluster.kube_context={run_info['kube_context']}")

    return launch_command


def construct_smjobs_launch_command(cfg, run_info):
    """
    Construct SM Jobs-specific launch command using config-driven approach.
    Adds platform-common SM Jobs configurations and applies recipe-structure-specific
    overrides from config (for /opt/ml/input/data path mappings).

    Supports two modes:
    - S3 mode (default): Uses S3 paths for inputs
    - FSx mode: Uses FSx Lustre file system for inputs (when smjobs.use_fsx is true)
    """
    # Determine if FSx mode is enabled
    use_fsx = hasattr(cfg, "smjobs") and hasattr(cfg.smjobs, "use_fsx") and cfg.smjobs.use_fsx

    # Update run_info with FSx-specific data if FSx mode is enabled
    if use_fsx:
        run_info = _add_fsx_run_info(cfg, run_info)

    launch_command = get_launch_command(cfg, run_info, use_fsx=use_fsx)

    # Platform-common SM Jobs setup
    launch_command.extend(["cluster=sm_jobs", "cluster_type=sm_jobs", f"instance_type={run_info['instance_type']}"])

    # Get recipe structure config for SM Jobs overrides
    recipe_type_info = _get_recipe_type_info(cfg, run_info["input_file_path"])
    recipe_structure = recipe_type_info["recipe_structure"]

    if not hasattr(cfg, "recipe_structure_config"):
        raise ValueError("recipe_structure_config not found in configuration")

    if recipe_structure not in cfg.recipe_structure_config:
        raise ValueError(f"Recipe structure '{recipe_structure}' not found in recipe_structure_config")

    structure_config = cfg.recipe_structure_config[recipe_structure]

    if use_fsx:
        # Apply FSx-specific overrides
        _apply_fsx_overrides(cfg, launch_command, structure_config, run_info)
    else:
        # Apply S3-specific overrides (original behavior)
        _apply_s3_overrides(launch_command, structure_config, run_info)

    # Add output KMS key for S3 encryption if configured (applies to both FSx and S3 modes)
    if hasattr(cfg, "smjobs") and hasattr(cfg.smjobs, "output_kms_key") and cfg.smjobs.output_kms_key:
        launch_command.append(
            f"+cluster.sm_jobs_config.additional_estimator_kwargs.output_kms_key={cfg.smjobs.output_kms_key}"
        )

    # Add training plan for capacity reservation if configured
    if hasattr(cfg, "smjobs") and hasattr(cfg.smjobs, "training_plan_arn") and cfg.smjobs.training_plan_arn:
        launch_command.append(
            f"+cluster.sm_jobs_config.additional_estimator_kwargs.training_plan={cfg.smjobs.training_plan_arn}"
        )

    launch_command.append("'cluster.sm_jobs_config.wait=False'")
    print("launch command", launch_command)
    return launch_command


def execute_pysdk_finetune(cfg, run_info):
    """
    Execute PYSDK_FINETUNE training

    Args:
        cfg: Configuration object
        run_info: Dictionary with runtime information from pre_launch_setup

    Returns:
        training_job: The training job object returned by launch_training

    Raises:
        ValueError: If required configuration (model, dataset, etc.) is missing
    """
    from scripts.validations.pysdk_serverless import create_trainer, launch_training

    training_type = _get_training_type_from_filename(run_info["input_file_path"]).lower()
    training_type_upper = training_type.upper()

    lora_or_full = "lora"
    input_file_lower = run_info["input_file_path"].lower()
    if "_fft" in input_file_lower or "full_fine_tuning" in input_file_lower:
        lora_or_full = "full"

    model_identifier = run_info.get("run_name")
    if not model_identifier:
        raise ValueError(
            f"run_name not found in recipe config for '{run_info['input_file_path']}'. "
            "Serverless training requires run.name in the recipe to map to JumpStart model ID."
        )

    training_dataset = run_info.get("train_data_dir", "")
    if not training_dataset and hasattr(cfg, "pysdk_finetune_dataset_mapping"):
        training_dataset = cfg.pysdk_finetune_dataset_mapping.get(training_type_upper, "")
    if not training_dataset:
        raise ValueError(
            f"No training dataset found for training type '{training_type_upper}'. "
            f"Set pysdk_finetune_dataset_mapping.{training_type_upper} in config or provide train_data_dir."
        )

    validation_dataset = run_info.get("val_data_dir", "") or None

    model_package_group = ""
    if hasattr(cfg, "serverless_config") and hasattr(cfg.serverless_config, "model_package_group_arn"):
        model_package_group = cfg.serverless_config.model_package_group_arn

    custom_reward_function = None
    if training_type in ["rlaif", "rlvr"] and hasattr(cfg, "serverless_evaluator_mapping"):
        custom_reward_function = cfg.serverless_evaluator_mapping.get(training_type_upper, "") or None

    mlflow_resource_arn = None
    if hasattr(cfg, "serverless_mlflow_mapping"):
        mlflow_resource_arn = cfg.serverless_mlflow_mapping.get(training_type_upper, "") or None

    s3_output_path = None
    if hasattr(cfg, "serverless_config") and hasattr(cfg.serverless_config, "s3_output_path"):
        s3_output_path = cfg.serverless_config.s3_output_path or None

    accept_eula = (
        hasattr(cfg, "serverless_config")
        and hasattr(cfg.serverless_config, "accept_eula")
        and cfg.serverless_config.accept_eula
    )

    logging.info(
        f"PYSDK_FINETUNE direct call: model={model_identifier}, training_type={training_type}, "
        f"lora_or_full={lora_or_full}, dataset={training_dataset}"
    )

    trainer = create_trainer(
        model=model_identifier,
        training_type=training_type,
        training_dataset=training_dataset,
        model_package_group=model_package_group,
        validation_dataset=validation_dataset,
        lora_or_full=lora_or_full,
        mlflow_resource_arn=mlflow_resource_arn,
        s3_output_path=s3_output_path,
        accept_eula=accept_eula,
        custom_reward_function=custom_reward_function,
    )

    training_job = launch_training(trainer=trainer, wait=False)
    return training_job


def _add_fsx_run_info(cfg, run_info):
    """
    Add FSx-specific information to run_info dictionary.
    When FSx mode is enabled, this function:
    - Reads model path from smjobs_fsx.model_parent_folder + hf_model_name
    - Reads dataset paths from smjobs_fsx section
    - Adds model_parent_folder for use in template substitution
    """
    run_info = run_info.copy()

    # Get recipe type info to look up correct config keys
    recipe_type_info = _get_recipe_type_info(cfg, run_info["input_file_path"])
    model_config_key = recipe_type_info["model_config_key"]
    recipe_type = recipe_type_info["recipe_type"]
    recipe_structure = recipe_type_info["recipe_structure"]

    # Get model_parent_folder from smjobs_fsx config
    if hasattr(cfg.models, model_config_key):
        model_cfg = cfg.models[model_config_key]
        if "smjobs_fsx" in model_cfg:
            smjobs_fsx_cfg = model_cfg["smjobs_fsx"]
            if hasattr(smjobs_fsx_cfg, "model_parent_folder"):
                model_parent_folder = smjobs_fsx_cfg.model_parent_folder
                run_info["model_parent_folder"] = model_parent_folder
                # Update local_model_name_or_path with FSx path
                run_info["local_model_name_or_path"] = os.path.join(model_parent_folder, run_info["hf_model_name"])

    # Use convergence dataset mapping if convergence mode is enabled. A recipe type may name its own
    # mapping (recipe_type_config.<type>.convergence_mapping); otherwise its recipe structure's is used.
    is_convergence = getattr(cfg, "is_convergence", False)
    if is_convergence:
        type_config = cfg.recipe_type_config[recipe_type]
        named_mapping = type_config.get("convergence_mapping")
        if named_mapping and named_mapping not in cfg.get("recipe_dataset_mapping", {}):
            raise ValueError(f"convergence_mapping '{named_mapping}' is not in recipe_dataset_mapping")
        convergence_recipe_type = named_mapping or f"{recipe_structure}_convergence"
        if hasattr(cfg, "recipe_dataset_mapping") and convergence_recipe_type in cfg.recipe_dataset_mapping:
            recipe_type = convergence_recipe_type
            logging.info(f"Convergence mode (FSx): using dataset mapping '{recipe_type}'")
        else:
            logging.warning(
                f"Convergence dataset mapping '{convergence_recipe_type}' not found, "
                f"falling back to base recipe type '{recipe_type}'"
            )

    # Get dataset paths from smjobs_fsx section
    if hasattr(cfg, "recipe_dataset_mapping") and recipe_type in cfg.recipe_dataset_mapping:
        recipe_mapping = cfg.recipe_dataset_mapping[recipe_type]
        if "smjobs" in recipe_mapping:
            dataset_names = recipe_mapping["smjobs"]
            if dataset_names and len(dataset_names) > 0:
                dataset_name = dataset_names[0]
                if dataset_name in cfg.datasets:
                    dataset_cfg = cfg.datasets[dataset_name]
                    if "smjobs_fsx" in dataset_cfg:
                        fsx_dataset = dataset_cfg["smjobs_fsx"]
                        run_info["train_data_dir"] = fsx_dataset.train_data_dir
                        run_info["val_data_dir"] = fsx_dataset.val_data_dir
                        if hasattr(fsx_dataset, "train_data_name"):
                            run_info["train_data_name"] = fsx_dataset.train_data_name
                        if hasattr(fsx_dataset, "val_data_name"):
                            run_info["val_data_name"] = fsx_dataset.val_data_name

    return run_info


def _apply_fsx_overrides(cfg, launch_command, structure_config, run_info):
    """
    Apply FSx-specific overrides to the launch command.
    Configures file_system input and VPC settings for FSx Lustre.
    """
    # Prepare variables for substitution
    model_name = run_info["hf_model_name"].split("/")[1]
    substitution_vars = {**run_info, "model_name": model_name}

    # Apply FSx-specific overrides from config
    if hasattr(structure_config, "smjobs_fsx_overrides"):
        for key_template, value_template in structure_config.smjobs_fsx_overrides.items():
            try:
                actual_key = key_template.format(**substitution_vars)
                actual_value = str(value_template).format(**substitution_vars)
                launch_command.append(f"+cluster.sm_jobs_config.{actual_key}={actual_value}")
            except KeyError as e:
                logging.warning(f"Missing variable {e} for FSx override template '{key_template}'. Skipping.")

    # Add file_system configuration - pass each key separately for Hydra compatibility
    if hasattr(cfg.smjobs, "file_system"):
        fs_config = cfg.smjobs.file_system
        fs_id = fs_config.id if hasattr(fs_config, "id") else None
        fs_type = fs_config.type if hasattr(fs_config, "type") else "FSxLustre"
        fs_dir_path = fs_config.directory_path if hasattr(fs_config, "directory_path") else None

        if fs_id and fs_dir_path:
            launch_command.append(f"+cluster.sm_jobs_config.inputs.file_system.id={fs_id}")
            launch_command.append(f"+cluster.sm_jobs_config.inputs.file_system.type={fs_type}")
            launch_command.append(f"+cluster.sm_jobs_config.inputs.file_system.directory_path={fs_dir_path}")

    # Add VPC configuration (subnets and security groups)
    if hasattr(cfg.smjobs, "vpc"):
        vpc_config = cfg.smjobs.vpc
        if hasattr(vpc_config, "subnets"):
            subnets = list(vpc_config.subnets)
            subnets_str = ", ".join([f'"{s}"' for s in subnets])
            launch_command.append(f"'+cluster.sm_jobs_config.additional_estimator_kwargs.subnets=[{subnets_str}]'")

        if hasattr(vpc_config, "security_group_ids"):
            sg_ids = list(vpc_config.security_group_ids)
            sg_str = ", ".join([f'"{s}"' for s in sg_ids])
            launch_command.append(
                f"'+cluster.sm_jobs_config.additional_estimator_kwargs.security_group_ids=[{sg_str}]'"
            )


def _s3_basename(uri):
    """File name of an S3 object URI: s3://bucket/a/b.parquet -> b.parquet.

    A prefix (no extension in its last segment) returns "", so the path is the channel directory.
    """
    name = (uri or "").rsplit("/", 1)[-1]
    return name if "." in name else ""


def _apply_s3_overrides(launch_command, structure_config, run_info):
    """
    Apply S3-specific overrides to the launch command (original behavior).
    """
    if hasattr(structure_config, "smjobs_overrides"):
        # Prepare variables for substitution
        model_name = run_info["hf_model_name"].split("/")[1]
        model_s3_path = run_info["local_model_name_or_path"]
        substitution_vars = {
            **run_info,
            "model_name": model_name,
            "model_s3_path": model_s3_path,
            # File names of the dataset S3 objects, for recipes that need the path of the file inside
            # its input channel (/opt/ml/input/data/<channel>/<file>) rather than the channel directory.
            "train_data_file": _s3_basename(run_info.get("train_data_dir", "")),
            "val_data_file": _s3_basename(run_info.get("val_data_dir", "")),
        }

        # Collect inputs.s3 entries to pass as a single dict (avoids Hydra key parsing issues)
        s3_inputs = {}
        for key_template, value_template in structure_config.smjobs_overrides.items():
            actual_key = key_template.format(**substitution_vars)
            actual_value = str(value_template).format(**substitution_vars)

            # Collect inputs.s3.* entries into dict
            if actual_key.startswith("inputs.s3."):
                channel_name = actual_key.replace("inputs.s3.", "")
                s3_inputs[channel_name] = actual_value
            else:
                launch_command.append(f"+cluster.sm_jobs_config.{actual_key}={actual_value}")

        # Pass inputs.s3 as a complete dict override
        if s3_inputs:
            s3_dict_str = ", ".join([f"'{k}': '{v}'" for k, v in s3_inputs.items()])
            launch_command.append(f"'+cluster.sm_jobs_config.inputs.s3={{{s3_dict_str}}}'")


def get_launch_command(cfg, run_info, use_fsx=False):
    """
    Build launch command using config-driven approach.
    Platform-common base + recipe-structure-specific commands from config.

    Args:
        cfg: Configuration object
        run_info: Dictionary with runtime information
        use_fsx: Boolean indicating if FSx mode is enabled (for smjobs platform)
    """
    # Base command (common to all)
    command = ["python3", os.path.join(run_info["training_launcher_dir"], "main.py")]
    command.append(f"recipes='{run_info['input_file_path']}'")
    command.append(f"base_results_dir='{run_info['base_results_dir']}'")

    # Add recipe-structure-specific commands from config
    platform = cfg.platform.lower()

    # For smjobs with FSx mode, use smjobs_fsx commands instead of smjobs
    if use_fsx and platform == "smjobs":
        platform_for_commands = "smjobs_fsx"
    else:
        platform_for_commands = platform

    recipe_commands = _get_recipe_launch_commands(cfg, run_info, platform_for_commands)
    command.extend(recipe_commands)

    # Add common-to-all commands (platform and recipe agnostic)
    command.append(f"git.use_default={run_info['use_default_repo']}")
    command.append(f"+local_model_name_or_path='{run_info['local_model_name_or_path']}'")
    command.append(f"instance_type={run_info['instance_type']}")

    # Handle special cases that need filename-based logic
    # TODO: Consider moving these to config as well
    # service_account_name is K8s-specific, skip for slurm
    if ("rlaif" in run_info["input_file_path"] or "rlvr" in run_info["input_file_path"]) and platform != "slurm":
        verl_sa = cfg.get("k8", {}).get("verl_service_account", "bedrock-service-account")
        command.append(f"+cluster.service_account_name={verl_sa}")

    if "rlvr" in run_info["input_file_path"]:
        command.append(
            "+recipe_overrides.training_config.custom_reward_function.lambda_arn='arn:aws:lambda:us-west-2:855988369404:function:customLambdaRewardGSM8k'"
        )

    if "ppo" in run_info["input_file_path"]:
        command.append("recipes.training_config.algorithm.adv_estimator=gae")
    elif "grpo" in run_info["input_file_path"]:
        command.append("recipes.training_config.algorithm.adv_estimator=grpo")

    # Handle additional_launch_config if present
    # Keys are regex patterns matched against the recipe filename
    # Example: 'llmft.*sft.*lora(?!.*vision)' matches llmft sft lora but not vision
    if cfg.additional_launch_config:
        # Load recipe with Hydra to resolve all defaults (e.g., FFT recipes use Hydra defaults for datasets)
        recipe_cfg = load_recipe_with_hydra(run_info["input_file_path"])
        input_file_lower = run_info["input_file_path"].lower()
        for regex_pattern, _ in cfg.additional_launch_config.items():
            try:
                pattern = re.compile(regex_pattern, re.IGNORECASE)
            except re.error as e:
                logging.warning(f"Invalid regex pattern '{regex_pattern}' in additional_launch_config: {e}. Skipping.")
                continue

            if pattern.search(input_file_lower):
                if cfg.additional_launch_config[regex_pattern]:
                    for expected_data_type, _ in cfg.additional_launch_config[regex_pattern].items():
                        if expected_data_type == "StringConfig":
                            for key, value in cfg.additional_launch_config[regex_pattern][expected_data_type].items():
                                # Simple scalar override: append key=value directly as a Hydra override
                                command.append(f"'{key}={value}'")
                        elif expected_data_type == "ListConfig":
                            for key, value in cfg.additional_launch_config[regex_pattern][expected_data_type].items():
                                current_cfg = recipe_cfg
                                path_found = True
                                for sub_cfg in key.split(".")[1:]:
                                    if hasattr(current_cfg, sub_cfg) or (
                                        isinstance(current_cfg, (dict, OmegaConf)) and sub_cfg in current_cfg
                                    ):
                                        current_cfg = current_cfg[sub_cfg]
                                    else:
                                        logging.info(
                                            f"Unable to find additional_config {sub_cfg} from {key} in {run_info['input_file_path']}. Skipping this override."
                                        )
                                        path_found = False
                                        break

                                if path_found:
                                    # Handle list concatenation - current_cfg must be a list
                                    if OmegaConf.is_list(current_cfg) or isinstance(current_cfg, list):
                                        value = list(current_cfg) + [value]
                                    else:
                                        # If not a list, just use the new value as a single-element list
                                        logging.info(
                                            f"Config at {key} is not a list (type: {type(current_cfg)}), using new value only"
                                        )
                                        value = [value]
                                else:
                                    # Path not found in recipe - config may come from Hydra defaults
                                    # Use ++ prefix to force-create and just use the new value
                                    logging.info(
                                        f"Path {key} not found in recipe (may be in Hydra defaults). "
                                        f"Using '++' prefix to force-create with new value."
                                    )
                                    value = [value]

                                override_li = [
                                    to_hydra_override(
                                        OmegaConf.to_container(override) if hasattr(override, "items") else override
                                    )
                                    for override in value
                                ]
                                # Wrap entire argument in single quotes so shell passes it as one string to Hydra
                                # Use comma without space to avoid Hydra parsing issues
                                # Use plain key=value (no prefix) to override the existing value with our complete list
                                # Using + prefix causes issues when key exists from Hydra defaults
                                command.append(f"'{key}=[{','.join(override_li)}]'")
                        else:
                            raise ValueError(
                                f"Additional configs for expected data type: '{expected_data_type}' not supported"
                            )
                break

    # Apply FSx checkpoint override for K8 recipes with large checkpoints
    command = apply_fsx_checkpoint_override(cfg, run_info["input_file_path"], command, run_info=run_info)

    return command


def apply_fsx_checkpoint_override(cfg, input_file_path, commands, run_info=None):
    """
    Apply FSx checkpoint override for K8 recipes with large checkpoints.

    When run_info contains an 'fsx_run_id' key the id is appended to the FSx
    path so that concurrent jobs write to isolated subdirectories
    (e.g. /data/.../integ_test_checkpoints/<run_id>/).
    """
    if cfg.platform.lower() != "k8":
        return commands

    if not cfg.fsx_checkpoint_override:
        return commands

    for override_group in cfg.fsx_checkpoint_override:
        recipe_list = list(override_group.recipe_list) if hasattr(override_group, "recipe_list") else []
        if input_file_path in recipe_list:
            fsx_path = override_group.fsx_path

            # Append unique run id so concurrent jobs don't collide
            if run_info and run_info.get("fsx_run_id"):
                fsx_path = os.path.join(fsx_path, run_info["fsx_run_id"])

            override_key = override_group.override_key

            for i, cmd in enumerate(commands):
                if override_key in cmd:
                    commands[i] = f"{override_key}={fsx_path}"
                    logging.info(f"FSx checkpoint override applied for '{input_file_path}': {commands[i]}")
                    break
            break

    return commands


def _extract_model_name_from_recipe(cfg, input_file_path, recipe_cfg):
    """
    Extract model name from recipe config using config-driven path.

    Supports both legacy inline recipes and hydra-based recipes where the model path
    is specified in the recipe file as an override.

    Args:
        cfg: Configuration object
        input_file_path: Recipe file path
        recipe_cfg: Loaded recipe configuration

    Returns:
        str: Model name extracted from recipe

    Raises:
        ValueError: If recipe_structure_config is missing or path invalid
    """
    if not hasattr(cfg, "recipe_structure_config"):
        raise ValueError("recipe_structure_config not found in configuration")

    recipe_type_info = _get_recipe_type_info(cfg, input_file_path)
    recipe_structure = recipe_type_info["recipe_structure"]

    if recipe_structure not in cfg.recipe_structure_config:
        raise ValueError(
            f"Recipe structure '{recipe_structure}' not found in recipe_structure_config. "
            f"Available structures: {list(cfg.recipe_structure_config.keys())}"
        )

    structure_config = cfg.recipe_structure_config[recipe_structure]
    if not hasattr(structure_config, "model_path_in_recipe"):
        raise ValueError(f"model_path_in_recipe not defined for recipe structure '{recipe_structure}'")

    # Navigate the recipe config using dot notation path
    model_path = structure_config.model_path_in_recipe
    current = recipe_cfg

    # Traverse the path to find the model name
    for key in model_path.split("."):
        if hasattr(current, key):
            current = getattr(current, key)
        elif isinstance(current, dict) and key in current:
            current = current[key]
        else:
            # Path not found - this can happen with hydra-based recipes where defaults
            # are not resolved. Fall back to filename-based detection.
            logging.debug(
                f"Key '{key}' not found in recipe config path '{model_path}' for '{input_file_path}'. "
                f"Falling back to filename-based detection."
            )
            current = None
            break

    # Handle empty or None model path - use filename-based fallback
    if current is None or current == "":
        # Filename-based fallback for known model patterns
        filename_lower = input_file_path.lower()

        if "gpt_oss_120b" in filename_lower or "gpt-oss-120b" in filename_lower:
            return "openai/gpt-oss-120b-bf16"
        elif "gpt_oss_20b" in filename_lower or "gpt-oss-20b" in filename_lower:
            return "openai/gpt-oss-20b-bf16"
        else:
            raise ValueError(
                f"Unable to extract model name from recipe config for '{input_file_path}'. "
                f"Path '{model_path}' returned empty or None. "
                f"Ensure the recipe file has model_name_or_path defined or add a filename pattern fallback."
            )

    return current


def should_skip_command(cmd, is_convergence_mode, training_limit_patterns):
    """Skip training limit commands during convergence training"""
    if not is_convergence_mode:
        return False
    return any(pattern in cmd for pattern in training_limit_patterns)


def _get_recipe_launch_commands(cfg, run_info, platform):
    """
    Get recipe-structure-specific launch commands from config.

    Uses recipe_structure_config to load command templates and applies
    variable substitution using run_info values.

    Args:
        cfg: Configuration object
        run_info: Dictionary with runtime information for variable substitution
        platform: Platform name (k8, smjobs, slurm)

    Returns:
        list: List of formatted command strings

    Raises:
        ValueError: If recipe_structure_config is missing or invalid
    """
    if not hasattr(cfg, "recipe_structure_config"):
        raise ValueError("recipe_structure_config not found in configuration")

    recipe_type_info = _get_recipe_type_info(cfg, run_info["input_file_path"])
    recipe_structure = recipe_type_info["recipe_structure"]

    if recipe_structure not in cfg.recipe_structure_config:
        raise ValueError(
            f"Recipe structure '{recipe_structure}' not found in recipe_structure_config. "
            f"Available structures: {list(cfg.recipe_structure_config.keys())}"
        )

    structure_config = cfg.recipe_structure_config[recipe_structure]
    if not hasattr(structure_config, "launch_commands"):
        logging.warning(
            f"No launch_commands defined for recipe structure '{recipe_structure}'. " f"Returning empty command list."
        )
        return []

    commands = []

    # Check if convergence mode is enabled to skip training limits
    is_convergence = getattr(cfg, "is_convergence", False)

    # Training limit patterns to skip in convergence mode
    training_limit_patterns = [
        ".limit=",  # Matches train_data.limit=200, val_data.limit=50, etc.
        ".max_epochs=",  # Matches training_args.max_epochs=1
    ]
    # Add common commands (platform-independent)
    if hasattr(structure_config.launch_commands, "common"):
        for cmd_template in structure_config.launch_commands.common:
            try:
                formatted_cmd = cmd_template.format(**run_info)
                if should_skip_command(formatted_cmd, is_convergence, training_limit_patterns):
                    logging.info(f"Convergence mode: skipping training limit command: {formatted_cmd}")
                    continue
                commands.append(formatted_cmd)
            except KeyError as e:
                raise RuntimeError(f"Missing variable {e} for command template '{cmd_template}'.")

    # Add platform-specific commands
    if hasattr(structure_config.launch_commands, platform):
        platform_commands = getattr(structure_config.launch_commands, platform)
        for cmd_template in platform_commands:
            try:
                formatted_cmd = cmd_template.format(**run_info)
                if should_skip_command(formatted_cmd, is_convergence, training_limit_patterns):
                    logging.info(f"Convergence mode: skipping training limit command: {formatted_cmd}")
                    continue
                commands.append(formatted_cmd)
            except KeyError as e:
                raise RuntimeError(
                    f"Missing variable {e} for command template '{cmd_template}' in recipe structure '{recipe_structure}'"
                )

    return commands


# This function gets the values for all the relevant experiment
# variables similar to the once used in launcher scripts
def pre_launch_setup(cfg, input_file_path, context_override=None, env=None):
    """
    Set up run parameters for a recipe using config-driven approach.

    Args:
        cfg: Configuration object
        input_file_path: Recipe file path

    Returns:
        dict: Run information including model name and all job parameters
    """
    recipe_cfg = load_recipe_with_hydra(input_file_path)
    # Extract model name using config-driven approach
    hf_model_name = _extract_model_name_from_recipe(cfg, input_file_path, recipe_cfg)

    run_info = get_job_parameters(cfg, input_file_path, hf_model_name, context_override=context_override, env=env)
    run_info["input_file_path"] = input_file_path

    run_name = _get_run_name_from_recipe(recipe_cfg)
    if run_name:
        run_info["run_name"] = run_name

    return run_info


# Fetch all parameters used in a Hyperpod recipe launcher_scripts
def get_job_parameters(cfg, input_file_path, hf_model_name, context_override=None, env=None):
    """
    Extract job parameters from config based on recipe type and platform.

    Args:
        cfg: OmegaConf configuration object
        input_file_path: Path to the recipe file
        hf_model_name: HuggingFace model name

    Returns:
        dict: Job parameters including paths, model info, and dataset info

    Raises:
        ValueError: If required configuration is missing or invalid
    """
    if not hasattr(cfg, "platform") or not cfg.platform:
        raise ValueError("Platform not specified in configuration")

    # Normalize platform name to lowercase
    platform = cfg.platform.lower()

    training_launcher_dir = Path.cwd()
    base_results_dir = os.path.join(training_launcher_dir, "results")

    if platform == "pysdk_finetune":
        return {
            "training_launcher_dir": training_launcher_dir,
            "base_results_dir": base_results_dir,
            "hf_model_name": hf_model_name,
            "train_data_dir": "",
            "val_data_dir": "",
        }

    # Check if FSx mode is enabled for smjobs
    use_fsx = platform == "smjobs" and hasattr(cfg, "smjobs") and hasattr(cfg.smjobs, "use_fsx") and cfg.smjobs.use_fsx

    # Get model path based on recipe type and platform
    local_model_path = _get_model_path(cfg, input_file_path, hf_model_name, platform)

    # Get dataset information
    dataset_info = _get_dataset_info(cfg, input_file_path, platform)

    # Get container path
    container_path = _get_container_path(cfg, input_file_path, platform)

    # Get experiment configuration
    # exp_dir = cfg.experiment_dir
    entry_module = cfg.entry_module
    use_default_repo = cfg.git.use_default

    # Get SM Jobs S3 paths if platform is smjobs
    s3_models_path = ""
    s3_output_path = ""
    if platform == "smjobs":
        # Get S3 models path from models config
        recipe_type_info = _get_recipe_type_info(cfg, input_file_path)
        model_config_key = recipe_type_info["model_config_key"]
        if hasattr(cfg.models, model_config_key) and "smjobs" in cfg.models[model_config_key]:
            s3_models_path = cfg.models[model_config_key]["smjobs"]

        # Get S3 output path - construct dynamic path based on jumpstart model ID and training type
        if hasattr(cfg, "smjobs") and hasattr(cfg.smjobs, "output_path"):
            base_output_path = cfg.smjobs.output_path
            # Load recipe config with Hydra
            recipe_cfg = load_recipe_with_hydra(input_file_path)
            # Get validation_run_name - required for SM Jobs output path
            validation_run_name = cfg.smjobs.validation_run_name if hasattr(cfg.smjobs, "validation_run_name") else None
            # Get instance_type - required for SM Jobs output path
            instance_type = cfg.instance_type if hasattr(cfg, "instance_type") else None
            s3_output_path = construct_dynamic_output_path(
                base_output_path, recipe_cfg, input_file_path, validation_run_name, instance_type
            )

    # Build job parameters dictionary
    job_params = {
        "training_launcher_dir": training_launcher_dir,
        "base_results_dir": base_results_dir,
        "hf_model_name": hf_model_name,
        "local_model_name_or_path": local_model_path,
        "hf_access_token": cfg.hf.access_token,
        "train_data_name": dataset_info["train_data_name"],
        "train_data_dir": dataset_info["train_data_dir"],
        "val_data_name": dataset_info["val_data_name"],
        "val_data_dir": dataset_info["val_data_dir"],
        "container_path": container_path,
        "training_dir": "",
        "entry_module": entry_module,
        "use_default_repo": use_default_repo,
        "k8_general_pod": _resolve_general_pod_name(cfg, context_override=context_override, env=env)
        if platform == "k8"
        else "",
        "instance_type": cfg.instance_type,
        "s3_models_path": s3_models_path,
        "s3_output_path": s3_output_path,
    }

    # Add FSx-specific paths if FSx mode is enabled
    if use_fsx:
        fsx_paths = _get_fsx_paths(cfg, input_file_path, hf_model_name)
        job_params.update(fsx_paths)

    return job_params


def _get_fsx_paths(cfg, input_file_path, hf_model_name):
    """
    Get FSx-specific paths for model and datasets.
    Note: This function is kept for backward compatibility but the main FSx path
    handling is now done in _add_fsx_run_info().

    Args:
        cfg: Configuration object
        input_file_path: Recipe file path
        hf_model_name: HuggingFace model name

    Returns:
        dict: FSx paths for model and datasets
    """
    recipe_type_info = _get_recipe_type_info(cfg, input_file_path)
    model_config_key = recipe_type_info["model_config_key"]
    recipe_type = recipe_type_info["recipe_type"]

    fsx_paths = {}

    # Get FSx model path from smjobs_fsx.model_parent_folder
    if hasattr(cfg.models, model_config_key):
        model_cfg = cfg.models[model_config_key]
        if "smjobs_fsx" in model_cfg:
            smjobs_fsx_cfg = model_cfg["smjobs_fsx"]
            if hasattr(smjobs_fsx_cfg, "model_parent_folder"):
                model_parent_folder = smjobs_fsx_cfg.model_parent_folder
                fsx_paths["model_parent_folder"] = model_parent_folder
                fsx_paths["local_model_name_or_path_fsx"] = os.path.join(model_parent_folder, hf_model_name)

    # Get FSx dataset paths
    if hasattr(cfg, "recipe_dataset_mapping") and recipe_type in cfg.recipe_dataset_mapping:
        recipe_mapping = cfg.recipe_dataset_mapping[recipe_type]
        if "smjobs" in recipe_mapping:
            dataset_names = recipe_mapping["smjobs"]
            if dataset_names and len(dataset_names) > 0:
                dataset_name = dataset_names[0]
                if dataset_name in cfg.datasets:
                    dataset_cfg = cfg.datasets[dataset_name]
                    if "smjobs_fsx" in dataset_cfg:
                        fsx_dataset = dataset_cfg["smjobs_fsx"]
                        fsx_paths["train_data_dir_fsx"] = fsx_dataset.train_data_dir
                        fsx_paths["val_data_dir_fsx"] = fsx_dataset.val_data_dir

    return fsx_paths


def _get_model_path(cfg, input_file_path, hf_model_name, platform):
    """
    Get the local model path based on recipe type and platform.
    Uses recipe_type_config to determine the appropriate model configuration.

    Args:
        cfg: Configuration object
        input_file_path: Recipe file path
        hf_model_name: HuggingFace model name
        platform: Platform (k8 or smjobs)

    Returns:
        str: Local model path

    Raises:
        ValueError: If model configuration is missing for the platform
    """
    recipe_type_info = _get_recipe_type_info(cfg, input_file_path)
    model_config_key = recipe_type_info["model_config_key"]

    if not hasattr(cfg.models, model_config_key):
        raise ValueError(
            f"Model configuration '{model_config_key}' not found in config. "
            f"Available keys: {list(cfg.models.keys())}"
        )

    model_cfg = cfg.models[model_config_key]
    if platform not in model_cfg:
        raise ValueError(
            f"Platform '{platform}' not configured for model config '{model_config_key}'. "
            f"Available platforms: {list(model_cfg.keys())}"
        )

    model_parent_folder = model_cfg[platform]
    return os.path.join(model_parent_folder, hf_model_name)


def _get_recipe_type_info(cfg, input_file_path):
    """
    Get recipe type information from config based on filename keywords.

    This is the core function that makes the system config-driven.
    It reads recipe_type_config from the config file and matches
    detection_keywords against the filename.

    Args:
        cfg: Configuration object
        input_file_path: Recipe file path

    Returns:
        dict: Recipe type info containing:
            - recipe_type: The matched recipe type name
            - model_config_key: Key to use in models section
            - container_key: Key to use in container_info section
            - recipe_structure: Recipe structure type (verl/llmft)

    Raises:
        ValueError: If recipe_type_config is missing or no match found
    """
    if not hasattr(cfg, "recipe_type_config"):
        raise ValueError(
            "recipe_type_config not found in configuration. " "Please add recipe type definitions to your config file."
        )

    filename_lower = input_file_path.lower()

    # Iterate through recipe types in order (order matters!)
    # The first match wins
    for recipe_type, config in cfg.recipe_type_config.items():
        if not hasattr(config, "detection_keywords"):
            logging.warning(f"Recipe type '{recipe_type}' missing detection_keywords. Skipping.")
            continue

        # Check if any keyword matches
        for keyword in config.detection_keywords:
            if keyword.lower() in filename_lower:
                return {
                    "recipe_type": recipe_type,
                    "model_config_key": config.model_config_key,
                    "container_key": config.container_key,
                    "recipe_structure": config.recipe_structure if hasattr(config, "recipe_structure") else "llmft",
                }

    # No match found
    available_types = list(cfg.recipe_type_config.keys())
    raise ValueError(
        f"Could not determine recipe type for '{input_file_path}'. "
        f"No detection keywords matched. Available recipe types: {available_types}. "
        f"Consider adding this recipe type to recipe_type_config in your config file."
    )


def _get_dataset_info(cfg, input_file_path, platform):
    """
    Get dataset information based on recipe type and platform.

    Uses the new two-tier structure:
    1. Determine recipe type from filename using config
    2. Look up dataset names in recipe_dataset_mapping
    3. Get dataset details from datasets section

    Args:
        cfg: Configuration object
        input_file_path: Recipe file path
        platform: Platform (k8 or smjobs)

    Returns:
        dict: Dataset info with train/val names and directories

    Raises:
        ValueError: If dataset configuration is missing or invalid
    """
    if not hasattr(cfg, "recipe_dataset_mapping"):
        raise ValueError("recipe_dataset_mapping not found in configuration")
    if not hasattr(cfg, "datasets"):
        raise ValueError("datasets section not found in configuration")

    # Determine recipe type from filename using config
    recipe_type_info = _get_recipe_type_info(cfg, input_file_path)
    recipe_type = recipe_type_info["recipe_type"]

    if recipe_type not in cfg.recipe_dataset_mapping:
        raise ValueError(
            f"Recipe type '{recipe_type}' not found in recipe_dataset_mapping. "
            f"Available types: {list(cfg.recipe_dataset_mapping.keys())}"
        )

    # Get platform-specific dataset mapping
    recipe_mapping = cfg.recipe_dataset_mapping[recipe_type]
    if platform not in recipe_mapping:
        raise ValueError(
            f"Platform '{platform}' not configured for recipe type '{recipe_type}'. "
            f"Available platforms: {list(recipe_mapping.keys())}"
        )

    # Get list of dataset names for this recipe type and platform
    dataset_names = recipe_mapping[platform]
    if not dataset_names or len(dataset_names) == 0:
        raise ValueError(f"No datasets configured for recipe type '{recipe_type}' on platform '{platform}'")

    # Use the first dataset in the list (or implement more sophisticated selection logic)
    dataset_name = dataset_names[0]

    if dataset_name not in cfg.datasets:
        raise ValueError(
            f"Dataset '{dataset_name}' not found in datasets configuration. "
            f"Available datasets: {list(cfg.datasets.keys())}"
        )

    # Get dataset configuration
    dataset_cfg = cfg.datasets[dataset_name]
    if platform not in dataset_cfg:
        raise ValueError(
            f"Platform '{platform}' not configured for dataset '{dataset_name}'. "
            f"Available platforms: {list(dataset_cfg.keys())}"
        )

    platform_dataset = dataset_cfg[platform]

    # Validate required fields
    required_fields = ["train_data_name", "train_data_dir", "val_data_name", "val_data_dir"]
    for field in required_fields:
        if field not in platform_dataset:
            raise ValueError(
                f"Required field '{field}' missing from dataset '{dataset_name}' "
                f"configuration for platform '{platform}'"
            )

    return {
        "train_data_name": platform_dataset.train_data_name,
        "train_data_dir": platform_dataset.train_data_dir,
        "val_data_name": platform_dataset.val_data_name,
        "val_data_dir": platform_dataset.val_data_dir,
    }


def _get_container_path(cfg, input_file_path, platform):
    """
    Get container path based on recipe type and platform.
    Uses recipe_type_config to determine the appropriate container.

    Args:
        cfg: Configuration object
        input_file_path: Recipe file path
        platform: Platform (k8 or smjobs)

    Returns:
        str: Container image path

    Raises:
        ValueError: If container configuration is missing
    """
    if not hasattr(cfg, "container_info"):
        raise ValueError("container_info not found in configuration")

    recipe_type_info = _get_recipe_type_info(cfg, input_file_path)
    container_key = recipe_type_info["container_key"]

    # Check if container type exists in configuration
    if not hasattr(cfg.container_info, container_key):
        raise ValueError(
            f"Container configuration for '{container_key}' not found. "
            f"Available types: {list(cfg.container_info.keys())}"
        )

    container_cfg = cfg.container_info[container_key]

    # Check if platform is configured
    if platform not in container_cfg:
        raise ValueError(
            f"Platform '{platform}' not configured for container type '{container_key}'. "
            f"Available platforms: {list(container_cfg.keys())}"
        )

    return container_cfg[platform]


# Cleanup utils
def cleanup(path):
    # cleanup model files
    delete_dir(path)


def delete_dir(path: str | Path) -> None:
    p = Path(path)
    logging.info(f"Deleting directory: '{path}'")
    if p.exists():
        shutil.rmtree(p)


def select_validation_launcher(cfg_platform):
    from scripts.validations.validation_launchers.eval_launcher import (
        EvalValidationLauncher,
    )
    from scripts.validations.validation_launchers.hpcli_launcher import (
        HpCliValidationLauncher,
    )
    from scripts.validations.validation_launchers.k8s_launcher import (
        K8sValidationLauncher,
    )
    from scripts.validations.validation_launchers.serverless_launcher import (
        ServerlessValidationLauncher,
    )
    from scripts.validations.validation_launchers.slurm_launcher import (
        SlurmValidationLauncher,
    )
    from scripts.validations.validation_launchers.smjobs_launcher import (
        SageMakerJobsValidationLauncher,
    )

    match cfg_platform.upper():
        case "K8":
            return K8sValidationLauncher
        case "SLURM":
            return SlurmValidationLauncher
        case "SMJOBS":
            return SageMakerJobsValidationLauncher
        case "SERVERLESS":
            return ServerlessValidationLauncher
        case "PYSDK_FINETUNE":
            return SageMakerJobsValidationLauncher
        case "EVAL":
            return EvalValidationLauncher
        case "HPCLI":
            return HpCliValidationLauncher
        case _:
            raise ValueError(f"Unknown platform: {cfg_platform}")
