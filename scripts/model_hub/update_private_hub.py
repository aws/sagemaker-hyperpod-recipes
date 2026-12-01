import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import boto3
import yaml

from scripts.generate_launch_jsons import LaunchJsonGenerator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Path to the single shared MTRL eval recipe YAML. The recipe is model-agnostic
# and gets expanded per MTRL-trained model at Hub-import time
# (see the ``--eval`` branch in ``main`` and ``process_mtrl_eval_recipe_metadata``).
MTRL_EVAL_RECIPE_PATH = "recipes_collection/recipes/evaluation/mtrl/mtrl_eval.yaml"


def parse_arguments():
    parser = argparse.ArgumentParser(description="Update private hub by exporting content and generating launch JSONs")
    parser.add_argument("--hub-name", required=True, help="Private hub name")
    parser.add_argument("--s3-bucket", required=True, help="S3 bucket for artifacts")
    parser.add_argument("--region", required=True, help="AWS region")
    parser.add_argument(
        "--output-dir", default="results/hub_update_output", help="Output directory for generated files"
    )
    parser.add_argument(
        "--model-id-map",
        default="launcher/recipe_templatization/jumpstart_model-id_map.json",
        help="Path to model ID mapping file",
    )
    parser.add_argument("--endpoint", default="prod", help="SageMaker endpoint, beta/prod")

    # Recipe input options (mutually exclusive)
    recipe_group = parser.add_mutually_exclusive_group(required=True)
    recipe_group.add_argument(
        "--recipe-regex",
        help="Regex pattern to match recipe files in recipes_collection/recipes/ (e.g., '.*llama.*\\.yaml$' or 'fine-tuning/deepseek/.*')",
    )
    recipe_group.add_argument(
        "--recipe-files",
        help="Comma-separated list of recipe file paths relative to recipes_collection/recipes/ (e.g., 'fine-tuning/llama/recipe1.yaml,fine-tuning/qwen/recipe2.yaml')",
    )

    # Eval recipe support
    parser.add_argument(
        "--eval", action="store_true", help="Generate eval recipes (deterministic + llmaj) for all processed models"
    )

    return parser.parse_args()


def load_recipes_from_regex(regex_pattern):
    """Load recipe files matching a regex pattern from recipes_collection/recipes/"""
    base_path = Path("recipes_collection/recipes")

    print(f"Searching for recipes matching regex: {regex_pattern}")

    # Compile the regex pattern
    try:
        pattern = re.compile(regex_pattern)
    except re.error as e:
        raise ValueError(f"Invalid regex pattern '{regex_pattern}': {e}")

    recipe_files = []

    # Walk through all files in recipes_collection/recipes/
    for file_path in base_path.rglob("*.yaml"):
        # Get the relative path from base_path for matching
        relative_path = str(file_path.relative_to(base_path))

        # Also try matching against the full path from recipes_collection/recipes/
        full_relative_path = str(file_path)

        if pattern.search(relative_path) or pattern.search(full_relative_path):
            recipe_files.append(str(file_path))

    if not recipe_files:
        print(f"Warning: No recipe files found matching regex: {regex_pattern}")
    else:
        print(f"Found {len(recipe_files)} recipes matching regex pattern:")
        for f in recipe_files:
            print(f"  - {f}")

    return recipe_files


def load_recipes_from_file_list(file_list_str):
    """Load recipe files from a comma-separated list of file paths"""
    base_path = "recipes_collection/recipes/"

    print(f"Loading recipes from file list")

    # Split by comma and strip whitespace
    file_paths = [f.strip() for f in file_list_str.split(",") if f.strip()]

    recipe_files = []

    for file_path in file_paths:
        # Handle both relative paths (from recipes_collection/recipes/) and full paths
        if file_path.startswith("recipes_collection/recipes/"):
            full_path = file_path
        else:
            full_path = os.path.join(base_path, file_path)

        if os.path.exists(full_path):
            recipe_files.append(full_path)
            print(f"  - {full_path}")
        else:
            print(f"Warning: Recipe file not found: {full_path}")

    print(f"Loaded {len(recipe_files)} valid recipes from file list")
    return recipe_files


def load_recipes(args):
    """Load recipe files based on CLI arguments (regex or file list)"""
    if args.recipe_regex:
        return load_recipes_from_regex(args.recipe_regex)
    elif args.recipe_files:
        return load_recipes_from_file_list(args.recipe_files)
    else:
        raise ValueError("Either --recipe-regex or --recipe-files must be provided")


def get_model_name_from_recipe(recipe_file):
    """Get model name for JS model id mapping"""

    with open(recipe_file, "r") as f:
        recipe_data = yaml.safe_load(f)

    # MTRL first: an MTRL recipe living under a nova directory (mtrl_nova_lite_2_0_lora)
    # would otherwise take the nova branch and read model_type == "mtrl", which is not in
    # the model-id map -- model_id becomes None and export_hub_content raises. MTRL recipes
    # are keyed by run.name like every non-nova recipe. generate_launch_jsons.py resolves
    # the same ambiguity by ordering the mtrl prefix ahead of nova.
    if is_mtrl_recipe(recipe_path=recipe_file):
        recipe_name = recipe_data.get("run", {}).get("name")
    elif is_nova_recipe(recipe_path=recipe_file):
        recipe_name = recipe_data.get("run", {}).get("model_type")
    else:
        recipe_name = recipe_data.get("run", {}).get("name")

    if not recipe_name:
        raise ValueError(f"Recipe name not found in file: {recipe_file}")

    return recipe_name


def is_nova_recipe(recipe_path):
    """Check if recipe is a Nova recipe"""
    return "nova" in str(recipe_path).lower()


def is_mtrl_recipe(recipe_path):
    """Check if recipe is an MTRL recipe. Matched on the filename, not the directory,
    because MTRL recipes live under their model family's tree (including nova's)."""
    return "mtrl" in Path(recipe_path).name.lower()


def get_recipe_name_from_path(recipe_file_path):
    """Get recipe from recipe path"""
    return Path(recipe_file_path).stem


def get_eval_recipe_path(eval_type: str) -> str:
    """Map eval type to recipe path."""
    eval_recipe_mapping = {
        "deterministic": "recipes_collection/recipes/evaluation/open-source/open_source_deterministic_eval.yaml",
        "llmaj": "recipes_collection/recipes/evaluation/open-source/open_source_llmaj_eval.yaml",
    }
    return eval_recipe_mapping.get(eval_type)


def generate_launch_json(recipe_file, recipe_name, output_dir, model_name=None, job_type="sm_jobs"):
    """Generate launch.json for a recipe using the specified job type."""
    generator = LaunchJsonGenerator(working_dir=Path.cwd())
    recipe_path = Path(recipe_file).resolve()

    print(f"Generating launch.json for {recipe_name} ({job_type})...")

    launch_json_path, status = generator.generate_launch_json(
        recipe_path=recipe_path,
        job_type=job_type,
        output_dir=output_dir,
        model_name=model_name,
    )

    if status == "success":
        print(f"  ✓ Generated ({job_type}): {launch_json_path}")
        return str(launch_json_path)
    elif status == "skipped":
        print(f"  ⊘ Skipped: Recipe not supported on {job_type}")
        return None
    else:
        print(f"  ✗ Failed ({job_type}): {status}")
        return None


@dataclass
class RecipeArtifactPaths:
    """Paths to the generated launch.json artifacts for a recipe."""

    k8s_launch_json_path: str
    sm_jobs_launch_json_path: str
    recipe_name: str


@dataclass
class S3UploadConfig:
    """Configuration for uploading artifacts to S3."""

    s3_bucket: str
    region: str
    version: str


def upload_artifacts_to_s3(artifacts: RecipeArtifactPaths, s3_config: S3UploadConfig, k8s_support=True):
    """Upload recipe artifacts to S3 and return S3 URIs."""
    if k8s_support:
        # k8s artifacts from k8s launch.json
        with open(artifacts.k8s_launch_json_path, "r") as f:
            k8s_launch_data = json.load(f)
        k8s_yaml_content = extract_yaml_content(k8s_launch_data)
        k8s_yaml_content = k8s_yaml_content.replace("test_container", "{{container_image}}")
        override_params = k8s_launch_data.get("recipe_override_parameters", {})

        s3_keys = {
            "k8s_yaml": f"recipes/{artifacts.recipe_name}_payload_template_k8s_{s3_config.version}.yaml",
            "k8s_json": f"recipes/{artifacts.recipe_name}_override_params_k8s_{s3_config.version}.json",
            "sm_jobs_yaml": f"recipes/{artifacts.recipe_name}_payload_template_sm_jobs_{s3_config.version}.yaml",
            "sm_jobs_json": f"recipes/{artifacts.recipe_name}_override_params_sm_jobs_{s3_config.version}.json",
        }
    else:
        # use sm_jobs to get overridable params
        with open(artifacts.sm_jobs_launch_json_path, "r") as f:
            sm_jobs_launch_data = json.load(f)
        override_params = sm_jobs_launch_data.get("recipe_override_parameters", {})

        s3_keys = {
            "sm_jobs_yaml": f"recipes/{artifacts.recipe_name}_payload_template_sm_jobs_{s3_config.version}.yaml",
            "sm_jobs_json": f"recipes/{artifacts.recipe_name}_override_params_sm_jobs_{s3_config.version}.json",
        }

    # sm_jobs artifacts from sm_jobs launch.json
    with open(artifacts.sm_jobs_launch_json_path, "r") as f:
        sm_jobs_launch_data = json.load(f)
    sm_jobs_override_params = sm_jobs_launch_data.get("recipe_override_parameters", {})
    sm_jobs_yaml_content = extract_sm_jobs_yaml_content(artifacts.sm_jobs_launch_json_path, artifacts.recipe_name)

    s3_client = boto3.client("s3", region_name=s3_config.region)
    s3_uris = {}

    # Upload k8s artifacts
    if k8s_support:
        upload_yaml_to_s3(s3_client, k8s_yaml_content, s3_config.s3_bucket, s3_keys["k8s_yaml"])
        upload_json_to_s3(s3_client, override_params, s3_config.s3_bucket, s3_keys["k8s_json"])

    # Upload sm_jobs artifacts
    upload_yaml_to_s3(s3_client, sm_jobs_yaml_content, s3_config.s3_bucket, s3_keys["sm_jobs_yaml"])
    upload_json_to_s3(s3_client, sm_jobs_override_params, s3_config.s3_bucket, s3_keys["sm_jobs_json"])

    # Generate S3 URIs
    for key_name, s3_key in s3_keys.items():
        s3_uris[key_name] = f"s3://{s3_config.s3_bucket}/{s3_key}"

    print(f"Uploaded artifacts for recipe={artifacts.recipe_name} to S3")
    return s3_uris


def extract_yaml_content(launch_data):
    """Extract and combine YAML content from launch.json"""
    yaml_fields = []
    for key, value in launch_data.items():
        if key.endswith(".yaml"):
            yaml_fields.append(value)
    return "".join(yaml_fields)


def extract_sm_jobs_yaml_content(launch_json_path, recipe_name):
    """Extract SM Jobs YAML content from launch.json directory"""
    recipe_dir = os.path.dirname(launch_json_path)

    print(f"Searching *_hydra.yaml under {recipe_dir}")
    yaml_path = list(Path(recipe_dir).rglob("*_hydra.yaml"))

    if yaml_path:
        with open(yaml_path[0], "r") as f:
            yaml_content = f.read()
    else:
        print(f"SM Jobs YAML file not found: {yaml_path}")
        return None

    return yaml_content


def upload_yaml_to_s3(s3_client, content, bucket, key):
    s3_client.put_object(Bucket=bucket, Key=key, Body=content.encode("utf-8"), Tagging="SageMaker=True")


def upload_json_to_s3(s3_client, data, bucket, key):
    content = json.dumps(data, indent=2)
    s3_client.put_object(Bucket=bucket, Key=key, Body=content.encode("utf-8"), Tagging="SageMaker=True")


def process_recipe_metadata(launch_json_path, s3_uris, region, endpoint, k8s_support=True):
    """Use launch.json to create recipe collection metadata"""
    with open(launch_json_path, "r") as f:
        launch_data = json.load(f)

    metadata = launch_data["metadata"]

    # Build RecipeCollection entry
    recipe_entry = {
        "DisplayName": metadata.get("DisplayName"),
        "Name": metadata.get("Name"),
        "InstanceCount": metadata.get("InstanceCount", 1),
        "ServerlessMeteringType": metadata.get("ServerlessMeteringType", "Token-based"),
        "Type": metadata.get("Type"),
        "Versions": metadata.get("Versions", ["1.0.0"]),
        "Hardware": metadata.get("Hardware", "").upper(),
        "SupportedInstanceTypes": metadata.get("InstanceTypes", []),
        "RecipeFilePath": metadata.get("RecipeFilePath"),
        "HostingConfigs": metadata.get("HostingConfigs", []),
        # Add S3 URIs
        "SmtjRecipeTemplateS3Uri": s3_uris["sm_jobs_yaml"],
        "SmtjOverrideParamsS3Uri": s3_uris["sm_jobs_json"],
        # Add regional ECR URI
        "SmtjImageUri": get_regional_ecr_uri(launch_data, region, endpoint),
    }

    # Evaluation recipes have neither a training technique nor a sequence length, so these
    # keys are omitted rather than emitted empty. The hub schema requires neither, but
    # constrains both when present -- CustomizationTechnique to an enum and SequenceLength
    # to a string -- so "" or null fails ImportHubContent for the whole model. Mirrors
    # process_eval_recipe_metadata, which omits them for the same reason.
    if metadata.get("SequenceLength") is not None:
        recipe_entry["SequenceLength"] = metadata["SequenceLength"]

    if metadata.get("CustomizationTechnique"):
        recipe_entry["CustomizationTechnique"] = metadata["CustomizationTechnique"].upper()

    if metadata.get("EvaluationType"):
        recipe_entry["EvaluationType"] = metadata["EvaluationType"]

    if k8s_support:
        recipe_entry["HpEksPayloadTemplateS3Uri"] = s3_uris["k8s_yaml"]
        recipe_entry["HpEksOverrideParamsS3Uri"] = s3_uris["k8s_json"]

    if metadata.get("Peft"):
        recipe_entry["Peft"] = metadata.get("Peft", "").upper()

    return recipe_entry


def process_mtrl_recipe_metadata(launch_json_path, s3_uris, region, endpoint):
    """Use launch.json to create recipe collection metadata"""
    with open(launch_json_path, "r") as f:
        launch_data = json.load(f)

    metadata = launch_data["metadata"]

    # Build RecipeCollection entry
    recipe_entry = {
        "DisplayName": metadata.get("DisplayName"),
        "Name": metadata.get("Name"),
        "CustomizationTechnique": metadata.get("CustomizationTechnique", "").upper(),
        "Type": metadata.get("Type"),
        "Versions": metadata.get("Versions", ["1.0.0"]),
        "RecipeFilePath": metadata.get("RecipeFilePath"),
        "SequenceLength": metadata.get("SequenceLength"),
        "HostingConfigs": metadata.get("HostingConfigs", []),
        # Add S3 URIs
        "SmtjRecipeTemplateS3Uri": s3_uris["sm_jobs_yaml"],
        "SmtjOverrideParamsS3Uri": s3_uris["sm_jobs_json"],
        # Add regional ECR URI
        "SmtjImageUri": get_regional_ecr_uri(launch_data, region, endpoint),
    }

    # No HpEks* keys: MTRL is sm_jobs-only, so the caller passes k8s_support=False and
    # upload_artifacts_to_s3 returns only the sm_jobs_* URIs.

    if metadata.get("Peft"):
        recipe_entry["Peft"] = metadata.get("Peft", "").upper()

    return recipe_entry


def process_mtrl_eval_recipe_metadata(
    launch_json_path: str,
    s3_uris: dict,
    model_id: str,
    region: str,
    endpoint: str,
) -> dict:
    """Build a per-model RecipeCollection entry for the shared MTRL eval recipe.

    - SM Jobs only (no HpEks* fields).
    - CustomizationTechnique is omitted — the eval operator filters on
      ``Type == "Evaluation"``.
    - No Hardware / SupportedInstanceTypes.

    The shared recipe is expanded per MTRL-trained model at Hub-import time:
    each model's Hub content gets its own ``mtrl-eval-{model_id}`` entry with
    its own S3 URIs pointing at the same underlying YAML template.
    """
    with open(launch_json_path, "r") as f:
        launch_data = json.load(f)
    metadata = launch_data.get("metadata", {})

    recipe_name = f"mtrl-eval-{model_id}"
    display_name = metadata.get("DisplayName") or "MTRL Evaluation"

    return {
        "DisplayName": display_name,
        "Name": recipe_name,
        "Type": "Evaluation",
        "Versions": metadata.get("Versions", ["1.0.0"]),
        "EvaluationType": "MTRLEvaluation",
        "SmtjRecipeTemplateS3Uri": s3_uris["sm_jobs_yaml"],
        "SmtjOverrideParamsS3Uri": s3_uris["sm_jobs_json"],
        "SmtjImageUri": get_regional_ecr_uri(launch_data, region, endpoint),
    }


def get_mtrl_eval_recipe_path() -> str:
    """Return the path to the single shared MTRL eval recipe YAML."""
    return MTRL_EVAL_RECIPE_PATH


def process_eval_recipe_metadata(
    launch_json_path: str, s3_uris: dict, model_id: str, eval_type: str, region: str, endpoint: str
):
    """Create RecipeCollection entry for eval recipe."""
    with open(launch_json_path, "r") as f:
        launch_data = json.load(f)

    metadata = launch_data.get("metadata", {})

    # Determine eval type specific values
    if eval_type == "deterministic":
        eval_type_name = "DeterministicEvaluation"
        hardware = "GPU"
        # Get instance types from evaluation_regional_parameters.json
        instance_types = metadata.get("InstanceTypes", ["ml.g5.16xlarge", "ml.p4d.24xlarge", "ml.p5.48xlarge"])
    else:  # llmaj
        eval_type_name = "LLMAJEvaluation"
        hardware = "CPU"
        instance_types = ["ml.t3.large"]

    # Format model_id for recipe name (replace hyphens with underscores)
    model_id_formatted = model_id.replace("-", "_")
    recipe_name = f"open-source-eval-{model_id}-{eval_type}"
    display_name = f"Open Source Evaluation Evaluation on {hardware} - {metadata.get('DisplayName', model_id.replace('-', ' ').title())}"

    recipe_entry = {
        "DisplayName": display_name,
        "Name": recipe_name,
        "Type": "Evaluation",
        "Versions": ["2.0.2"],
        "Hardware": hardware,
        "SupportedInstanceTypes": instance_types,
        "EvaluationType": eval_type_name,
        "HpEksPayloadTemplateS3Uri": s3_uris["k8s_yaml"],
        "HpEksOverrideParamsS3Uri": s3_uris["k8s_json"],
        "SmtjRecipeTemplateS3Uri": s3_uris["sm_jobs_yaml"],
        "SmtjOverrideParamsS3Uri": s3_uris["sm_jobs_json"],
        "SmtjImageUri": get_eval_regional_ecr_uri(eval_type, region, endpoint),
    }

    return recipe_entry


def get_regional_ecr_uri(launch_data, region, endpoint):
    """Extract regional ECR URI from launch data"""
    regional_params = launch_data.get("regional_parameters", {})
    ecr_uris = regional_params.get("smtj_regional_ecr_uri", {})
    prod_uris = ecr_uris.get(endpoint, {})
    return prod_uris.get(region)


def get_eval_regional_ecr_uri(eval_type: str, region: str, endpoint: str):
    """Get ECR URI for eval container from evaluation_regional_parameters.json."""
    eval_params_path = Path("launcher/recipe_templatization/evaluation/evaluation_regional_parameters.json")
    with open(eval_params_path) as f:
        eval_data = json.load(f)

    recipe_name = f"open_source_{eval_type}_eval"
    container_mapping = eval_data.get("recipe_container_mapping", {}).get(recipe_name, {})
    smtj_images = container_mapping.get("smtj_container_image", {})

    return smtj_images.get("prod", {}).get(region)


def create_new_recipecollection(exported_json_path):
    with open(exported_json_path, "r") as f:
        hub_content = json.load(f)

    # Preserve existing recipes - do NOT wipe to empty list
    existing = hub_content.get("HubContentDocument", {}).get("RecipeCollection", [])
    if "HubContentDocument" not in hub_content:
        hub_content["HubContentDocument"] = {}
    if "RecipeCollection" not in hub_content["HubContentDocument"]:
        hub_content["HubContentDocument"]["RecipeCollection"] = []

    with open(exported_json_path, "w") as f:
        json.dump(hub_content, f, indent=2)

    print(
        f"✓ Successfully initialized RecipeCollection in {exported_json_path} (preserved {len(existing)} existing recipes)"
    )
    return True


def update_exported_json(exported_json_path, new_recipe_entries, model_id, version):
    """Add new recipe entries to exported hub content JSON, deduplicating by Name."""
    with open(exported_json_path, "r") as f:
        hub_content = json.load(f)

    existing_recipes = hub_content["HubContentDocument"]["RecipeCollection"]
    existing_names = {r.get("Name") for r in existing_recipes if r.get("Name")}

    added = 0
    for entry in new_recipe_entries:
        name = entry.get("Name")
        if name and name in existing_names:
            # Replace existing recipe with updated version
            existing_recipes = [r for r in existing_recipes if r.get("Name") != name]
            existing_recipes.append(entry)
        else:
            existing_recipes.append(entry)
            added += 1

    hub_content["HubContentDocument"]["RecipeCollection"] = existing_recipes
    hub_content["HubContentVersion"] = version

    # Save updated JSON
    with open(exported_json_path, "w") as f:
        json.dump(hub_content, f, indent=2)

    print(
        f"Updated {exported_json_path} with {added} new recipes ({len(new_recipe_entries) - added} updated, {len(existing_recipes)} total)"
    )


def export_hub_content(hub_name, model_id, region, output, output_dir, endpoint):
    cmd = [
        # sys.executable, not "python3": this script is itself launched from a venv (the
        # e2e poller uses sys.executable), but a bare "python3" resolves against PATH and
        # picks up the system interpreter, which has no boto3. That surfaces as
        # `update_private_hub exited 1` with the traceback coming from the CHILD script.
        sys.executable,
        "-m",
        "scripts.model_hub.export_hub_content",
        "--hub-name",
        hub_name,
        "--content-name",
        model_id,
        "--region",
        region,
        "--output",
        output,
        "--endpoint",
        endpoint,
    ]

    print(f"Exporting hub content for model: {model_id}")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=output_dir)

        export_filename = output
        export_path = os.path.join(output_dir, export_filename)

        if os.path.exists(export_path):
            print(f"Exported hub content to: {export_path}")
            return export_path
        else:
            print(f"\n{'='*60}")
            print(f"WARNING: Export file not found")
            print(f"{'='*60}")
            print(f"Expected file: {export_filename}")
            print(f"Expected path: {export_path}")
            print(f"Working directory: {output_dir}")
            if result.stdout:
                print(f"\n--- STDOUT ---")
                print(result.stdout)
            print(f"{'='*60}\n")
            return None

    except subprocess.CalledProcessError as e:
        print(f"\n{'='*60}")
        print(f"ERROR: Failed to export hub content for {model_id}")
        print(f"{'='*60}")
        print(f"Exit code: {e.returncode}")
        if e.stdout:
            print(f"\n--- STDOUT ---")
            print(e.stdout)
        if e.stderr:
            print(f"\n--- STDERR ---")
            print(e.stderr)
        print(f"{'='*60}\n")
        return None


def _bump_export_version(exported_json_path):
    """Raise the export's HubContentVersion by one and rewrite it. Returns the new value."""
    with open(exported_json_path) as f:
        doc = json.load(f)
    doc["HubContentVersion"] = bump_version(str(doc.get("HubContentVersion", "1.0.0")))
    with open(exported_json_path, "w") as f:
        json.dump(doc, f, indent=2)
    return doc["HubContentVersion"]


def import_hub_content(exported_json_path, private_hub_name, region, endpoint, max_conflict_retries=6):
    """Import the export, bumping the version and retrying on a version conflict.

    The version is derived from a fresh export of the private hub, but that export can
    still report a version the hub has already moved past -- observed as
    `ResourceInUse: Hub content with version 100000042 already exists` immediately after a
    successful import of 100000041. Whether that is eventual consistency on the describe or
    a version the export cannot see, the fix is the same and does not depend on knowing:
    treat a conflict as "someone got there first", bump, and try again. Bounded so a
    genuinely stuck hub fails loudly instead of looping.
    """
    cmd = [
        # sys.executable, not "python3": this script is itself launched from a venv (the
        # e2e poller uses sys.executable), but a bare "python3" resolves against PATH and
        # picks up the system interpreter, which has no boto3. That surfaces as
        # `update_private_hub exited 1` with the traceback coming from the CHILD script.
        sys.executable,
        "-m",
        "scripts.model_hub.import_hub_content",
        "--hub-name",
        private_hub_name,
        "--input",
        exported_json_path,
        "--region",
        region,
        "--endpoint",
        endpoint,
    ]

    print(f"Importing hub content from: {exported_json_path}")
    print(f"Target hub: {private_hub_name}")
    print(f"Command: {' '.join(cmd)}")

    for attempt in range(max_conflict_retries + 1):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"Successfully imported hub content to {private_hub_name}")
            print(f"Output: {result.stdout}")
            return True
        except subprocess.CalledProcessError as e:
            blob = f"{e.stdout or ''}{e.stderr or ''}"
            conflict = "already exists" in blob or "ResourceInUse" in blob
            if conflict and attempt < max_conflict_retries:
                nv = _bump_export_version(exported_json_path)
                print(f"Version conflict on import (attempt {attempt + 1}); " f"retrying as HubContentVersion={nv}")
                continue
            # Bind the failure outside the except block: Python unbinds `e` when the block
            # ends, so re-raising it after the loop would be a NameError.
            failure = e
            break
    else:
        failure = None

    if failure is not None:
        e = failure
        print(f"\n{'='*60}")
        print(f"ERROR: Failed to import hub content for {exported_json_path}")
        print(f"{'='*60}")
        print(f"Exit code: {e.returncode}")
        if e.stdout:
            print(f"\n--- STDOUT ---")
            print(e.stdout)
        if e.stderr:
            print(f"\n--- STDERR ---")
            print(e.stderr)
        print(f"{'='*60}\n")
        raise e  # explicit: a bare `raise` here has no active exception to re-raise


def get_version_from_export(exported_json_path):
    """Extract HubContentVersion from exported JSON file"""
    with open(exported_json_path, "r") as f:
        hub_content = json.load(f)
    return hub_content.get("HubContentVersion", "1.0.0")


def bump_version(version_string):
    """Bump the patch version (e.g., '2.36.0' -> '2.36.2')"""
    parts = version_string.split(".")
    parts[-1] = str(int(parts[-1]) + 1)
    return ".".join(parts)


def main():
    args = parse_arguments()
    os.makedirs(args.output_dir, exist_ok=True)

    os.environ["AWS_REGION"] = args.region

    # Load jumpstart recipe name -> model id map
    model_id_mapping = json.load(open(args.model_id_map))

    recipe_files = load_recipes(args)

    if not recipe_files:
        print("No recipe files found. Exiting.")
        return

    processed_models = set()

    recipe_metadata_by_model = {}

    version_by_model = {}

    results = {
        "exported_models": {},
        "generated_launch_jsons": {},
        "uploaded_artifacts": {},
        "recipe_metadata": {},
    }

    for recipe_file in recipe_files:
        print(f"\nProcessing recipe file: {recipe_file}")

        recipe_name = get_recipe_name_from_path(recipe_file)
        model_name = get_model_name_from_recipe(recipe_file)

        model_id = model_id_mapping.get(model_name)

        k8s_support = True
        if "mtrl" in recipe_name:
            k8s_support = False

        # Get hub content from JumpStart's hub
        if model_id not in processed_models:
            js_output_file_name = f"{model_id}_export.json"
            exported_json_path = export_hub_content(
                "SageMakerPublicHub", model_id, args.region, js_output_file_name, args.output_dir, args.endpoint
            )
            if exported_json_path:
                results["exported_models"][model_id] = exported_json_path

                # Get current version and bump it
                private_output_file_name = f"{model_id}_private_export.json"
                private_hub_json_path = export_hub_content(
                    args.hub_name, model_id, args.region, private_output_file_name, args.output_dir, args.endpoint
                )

                if private_hub_json_path is None:  # new model into the private hub
                    bumped_version = "1.0.0"
                else:
                    current_version = get_version_from_export(private_hub_json_path)
                    bumped_version = bump_version(current_version)

                version_by_model[model_id] = bumped_version
                print(f"Version for {model_id}: {bumped_version}")

                if create_new_recipecollection(exported_json_path):
                    print(f"Prepared {model_id} for new recipe collection")
                else:
                    print(f"Failed to create {model_id} new recipe collection")

                processed_models.add(model_id)

        # Generate launch.jsons for both k8s and sm_jobs using LaunchJsonGenerator
        k8s_launch_json_path = generate_launch_json(recipe_file, recipe_name, args.output_dir, job_type="k8s")
        sm_jobs_launch_json_path = generate_launch_json(recipe_file, recipe_name, args.output_dir, job_type="sm_jobs")

        if k8s_support:
            if k8s_launch_json_path is None or sm_jobs_launch_json_path is None:
                print(f"Skipping {recipe_name} - launch.json generation failed or not supported")
                continue

            results["generated_launch_jsons"][recipe_name] = {
                "k8s": k8s_launch_json_path,
                "sm_jobs": sm_jobs_launch_json_path,
            }
        else:
            results["generated_launch_jsons"][recipe_name] = {
                "sm_jobs": sm_jobs_launch_json_path,
            }

        artifacts = RecipeArtifactPaths(k8s_launch_json_path, sm_jobs_launch_json_path, recipe_name)
        s3_config = S3UploadConfig(args.s3_bucket, args.region, version_by_model[model_id])
        s3_uris = upload_artifacts_to_s3(artifacts, s3_config, k8s_support)
        results["uploaded_artifacts"][recipe_name] = s3_uris

        if "mtrl" in recipe_name:
            recipe_metadata = process_mtrl_recipe_metadata(
                sm_jobs_launch_json_path, s3_uris, args.region, args.endpoint
            )
        else:
            recipe_metadata = process_recipe_metadata(
                sm_jobs_launch_json_path,
                s3_uris,
                args.region,
                args.endpoint,
                k8s_support,
            )
        results["recipe_metadata"][recipe_name] = recipe_metadata

        if model_id not in recipe_metadata_by_model:
            recipe_metadata_by_model[model_id] = []
        recipe_metadata_by_model[model_id].append(recipe_metadata)

    # process eval recipes
    if args.eval:
        eval_types = ["deterministic", "llmaj"]

        for model_id in processed_models:
            print(f"\n===== Processing eval recipes for model: {model_id} =====")

            for eval_type in eval_types:
                eval_recipe_path = get_eval_recipe_path(eval_type)
                if not eval_recipe_path:
                    print(f"Unknown eval type: {eval_type}, skipping")
                    continue

                recipe_name = f"open-source-eval-{model_id}-{eval_type}"

                # Generate both k8s and sm_jobs launch.jsons for eval recipes
                k8s_launch_json_path = generate_launch_json(
                    eval_recipe_path, recipe_name, args.output_dir, model_name=model_id, job_type="k8s"
                )
                sm_jobs_launch_json_path = generate_launch_json(
                    eval_recipe_path, recipe_name, args.output_dir, model_name=model_id, job_type="sm_jobs"
                )

                if k8s_launch_json_path is None or sm_jobs_launch_json_path is None:
                    print(f"Skipping {recipe_name} - launch.json generation failed")
                    continue

                results["generated_launch_jsons"][recipe_name] = {
                    "k8s": k8s_launch_json_path,
                    "sm_jobs": sm_jobs_launch_json_path,
                }

                artifacts = RecipeArtifactPaths(k8s_launch_json_path, sm_jobs_launch_json_path, recipe_name)
                s3_config = S3UploadConfig(args.s3_bucket, args.region, version_by_model[model_id])
                eval_image = get_eval_regional_ecr_uri(eval_type, args.region, args.endpoint) or ""
                s3_uris = upload_artifacts_to_s3(artifacts, s3_config)
                results["uploaded_artifacts"][recipe_name] = s3_uris

                eval_recipe_metadata = process_eval_recipe_metadata(
                    sm_jobs_launch_json_path, s3_uris, model_id, eval_type, args.region, args.endpoint
                )
                results["recipe_metadata"][recipe_name] = eval_recipe_metadata

                recipe_metadata_by_model[model_id].append(eval_recipe_metadata)

        # MTRL eval expansion — one Hub entry per MTRL-trained model from the
        # single shared mtrl_eval.yaml recipe. Scoped to the models the user
        # specified this run (mirrors the open-source eval loop above).
        mtrl_eval_recipe_path = get_mtrl_eval_recipe_path()
        for model_id in processed_models:
            has_mtrl_training = any(
                entry.get("CustomizationTechnique", "").upper() == "MTRL"
                for entry in recipe_metadata_by_model.get(model_id, [])
            )
            if not has_mtrl_training:
                continue

            print(f"\n===== Processing MTRL eval recipe for model: {model_id} =====")

            recipe_name = f"mtrl-eval-{model_id}"

            # SM Jobs only for MTRL eval.
            sm_jobs_launch_json_path = generate_launch_json(
                mtrl_eval_recipe_path,
                recipe_name,
                args.output_dir,
                model_name=model_id,
                job_type="sm_jobs",
            )
            if sm_jobs_launch_json_path is None:
                print(f"Skipping {recipe_name} - launch.json generation failed")
                continue

            results["generated_launch_jsons"][recipe_name] = {
                "sm_jobs": sm_jobs_launch_json_path,
            }

            artifacts = RecipeArtifactPaths(
                k8s_launch_json_path=None,
                sm_jobs_launch_json_path=sm_jobs_launch_json_path,
                recipe_name=recipe_name,
            )
            s3_config = S3UploadConfig(args.s3_bucket, args.region, version_by_model[model_id])
            s3_uris = upload_artifacts_to_s3(artifacts, s3_config, k8s_support=False)
            results["uploaded_artifacts"][recipe_name] = s3_uris

            mtrl_eval_metadata = process_mtrl_eval_recipe_metadata(
                sm_jobs_launch_json_path,
                s3_uris,
                model_id,
                args.region,
                args.endpoint,
            )
            results["recipe_metadata"][recipe_name] = mtrl_eval_metadata
            recipe_metadata_by_model[model_id].append(mtrl_eval_metadata)

    # Update exported hub content with recipe metadata from launch.jsons
    for model_id, recipe_entries in recipe_metadata_by_model.items():
        if model_id in results["exported_models"]:
            exported_json_path = results["exported_models"][model_id]
            update_exported_json(exported_json_path, recipe_entries, model_id, version_by_model[model_id])

    # Import exported hub content to private hub
    for model_id in recipe_metadata_by_model:
        exported_json_path = results["exported_models"][model_id]
        import_hub_content(
            exported_json_path, private_hub_name=args.hub_name, region=args.region, endpoint=args.endpoint
        )


if __name__ == "__main__":
    main()
