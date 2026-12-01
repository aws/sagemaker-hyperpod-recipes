"""HyperPod CLI (hyp) recipe job launcher for integration testing.

Uses a Builder pattern (HpCliRecipeJobBuilder) to construct and execute recipe jobs
through the full CLI lifecycle: hyp init → configure → validate → create → monitor → delete.

Overrides the private hub's SmtjImageUri before launching to ensure the correct
container image is always used (same pattern as ServerlessValidationLauncher).
"""

import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Optional

from .base_launcher import BaseLauncher
from .hub_override_utils import override_hub_recipe_images

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI execution helper
# ---------------------------------------------------------------------------


@dataclass
class CLIResult:
    """Result of a HyperPod CLI command execution."""

    command: list[str]
    returncode: int
    stdout: str
    stderr: str

    @property
    def success(self) -> bool:
        return self.returncode == 0


EXPECTED_INIT_FILES = ["config.yaml", "k8s.jinja", ".override_spec.json"]

KUEUE_QUEUE_NAME_LABEL = "kueue.x-k8s.io/queue-name"
KUEUE_PRIORITY_CLASS_LABEL = "kueue.x-k8s.io/priority-class"


def add_kueue_labels(content: str, queue_name: Optional[str], priority_class: Optional[str]) -> str:
    """Add Kueue labels to the HyperPodPyTorchJob in a hub recipe ``k8s.jinja``.

    ``hyp-recipe-job`` has no queue/priority parameters (``hyp-pytorch-job`` does), so patch the
    template where ``hyp-pytorch-job``'s own template puts them: the job's ``metadata.labels`` and
    each replica's pod template ``metadata.labels``. A Kueue-managed job gets ``JOB_NAME`` from the
    HyperPod Training Operator, which rejects a user-set value, so a queue also drops that env var
    (as the K8s launcher's Helm chart does).
    """
    labels = [
        (k, v) for k, v in ((KUEUE_QUEUE_NAME_LABEL, queue_name), (KUEUE_PRIORITY_CLASS_LABEL, priority_class)) if v
    ]
    head, sep, job = content.partition("kind: HyperPodPyTorchJob\n")
    if not labels or not sep or any(k in job for k, _ in labels):
        return content

    def lines(indent: str) -> str:
        return "".join(f'{indent}{k}: "{v}"\n' for k, v in labels)

    # Job: hub templates have `  labels:` (with `app: {{name}}`) under the job's metadata.
    job = re.sub(r"\A(metadata:\n(?:  .*\n)*?  labels:\n)", lambda m: m.group(1) + lines("    "), job)
    # Pods: `template:` directly followed by `spec:` gets a metadata.labels block.
    job = re.sub(
        r"(?m)^( +template:\n)( +)spec:",
        lambda m: f"{m.group(1)}{m.group(2)}metadata:\n{m.group(2)}  labels:\n{lines(m.group(2) + '    ')}{m.group(2)}spec:",
        job,
    )
    if queue_name:
        job = re.sub(r"(?m)^ +- name: JOB_NAME\n +value: .*\n", "", job)
    return head + sep + job


def add_configmap_namespace(content: str) -> str:
    """Put each ConfigMap in a hub recipe ``k8s.jinja`` in the job's namespace.

    Hub templates set ``namespace: {{namespace}}`` on the HyperPodPyTorchJob but not on its
    ``training-config-{{name}}`` ConfigMap, and ``hyp create`` creates a document without a namespace
    in ``default``. In any other namespace the job's pods then wait forever on the volume mount
    (``configmap "training-config-..." not found``).
    """
    docs = content.split("\n---")
    for i, doc in enumerate(docs):
        if not re.search(r"(?m)^kind: ConfigMap$", doc) or re.search(r"(?m)^metadata:\n(?:  .*\n)*?  namespace:", doc):
            continue
        docs[i] = re.sub(r"(?m)^metadata:\n", "metadata:\n  namespace: {{namespace}}\n", doc, count=1)
    return "\n---".join(docs)


def run_hyp_command(
    args: list[str],
    cwd: Optional[str] = None,
    env: Optional[dict] = None,
    timeout: int = 120,
    endpoint_url: str = "",
) -> CLIResult:
    """Execute a 'hyp' CLI command via subprocess.

    Injects AWS_ENDPOINT_URL_SAGEMAKER so the CLI talks to the correct
    SageMaker endpoint where the private hub lives.
    """
    full_cmd = ["hyp"] + args
    run_env = {**os.environ.copy()}
    if endpoint_url:
        run_env["AWS_ENDPOINT_URL_SAGEMAKER"] = endpoint_url
    if env:
        run_env.update(env)

    logger.info(f"Running: {' '.join(full_cmd)}")

    try:
        result = subprocess.run(
            full_cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            env=run_env,
        )
        cli_result = CLIResult(
            command=full_cmd,
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )
        if not cli_result.success:
            logger.warning(f"  {cli_result.command} failed (rc={cli_result.returncode})")
            if result.stderr:
                logger.warning(f"  stderr: {result.stderr[:500]}")
        return cli_result

    except subprocess.TimeoutExpired:
        return CLIResult(
            command=full_cmd,
            returncode=-1,
            stdout="",
            stderr=f"Command timed out after {timeout} seconds",
        )


# ---------------------------------------------------------------------------
# Builder — constructs and executes HP CLI recipe jobs step-by-step
# ---------------------------------------------------------------------------


class HpCliRecipeJobBuilder:
    """Builder for constructing and executing HP CLI recipe jobs.

    Separates job *construction* (fluent `with_*` setters) from *execution*
    (individual ``init`` / ``configure`` / ``validate`` / ``create`` methods).

    Usage::

        builder = (HpCliRecipeJobBuilder(endpoint_url=url, aws_env=env)
                   .with_model(model_arn)
                   .with_technique("SFT")
                   .with_instance_type("ml.p4d.24xlarge")
                   .with_namespace("default")
                   .with_job_name("integ-test-12345")
                   .with_data_config(
                       data_path="/fsx/data",
                       output_path="/fsx/output",
                       results_dir="/fsx/results",
                       training_data_name="train.jsonl",
                       validation_data_name="val.jsonl",
                       validation_data_path="/fsx/val",
                   ))

        # Execute steps individually (for granular testing)
        builder.init()
        builder.configure()
        builder.validate()
        builder.create()

        # Or iterate (see HpCliValidationLauncher.launch_job)
        builder.cleanup()
    """

    def __init__(self, endpoint_url: str = "", aws_env: Optional[dict] = None):
        self._endpoint_url = endpoint_url
        self._aws_env = aws_env or {}

        # Configurable fields — set via fluent setters
        self._model_arn: Optional[str] = None
        self._technique: Optional[str] = None
        self._instance_type: Optional[str] = None
        self._namespace: str = "default"
        self._job_name: Optional[str] = None
        # Kueue LocalQueue / WorkloadPriorityClass; set for task-governance namespaces
        self._queue_name: Optional[str] = None
        self._priority_class: Optional[str] = None
        # Image the job must run (the build under test); init() writes it into k8s.jinja
        self._expected_image: Optional[str] = None

        # Data configuration
        self._data_path: Optional[str] = None
        self._output_path: Optional[str] = None
        self._results_directory: Optional[str] = None
        self._training_data_name: Optional[str] = None
        self._validation_data_name: Optional[str] = None
        self._validation_data_path: Optional[str] = None
        self._max_epochs: Optional[str] = None

        # Internal state
        self._parent_dir: Optional[str] = None
        self._job_dir: Optional[str] = None
        self._submitted: bool = False

    # ---- Fluent setters (each returns self for chaining) -----------------

    def with_model(self, model_arn: str) -> "HpCliRecipeJobBuilder":
        """Set the model ARN (private hub content ARN or JumpStart / HuggingFace ID)."""
        self._model_arn = model_arn
        return self

    def with_technique(self, technique: str) -> "HpCliRecipeJobBuilder":
        """Set the training technique (SFT, DPO, RLAIF, RLVR, etc.)."""
        self._technique = technique
        return self

    def with_instance_type(self, instance_type: str) -> "HpCliRecipeJobBuilder":
        """Set the instance type (e.g. ml.p4d.24xlarge)."""
        self._instance_type = instance_type
        return self

    def with_namespace(self, namespace: str) -> "HpCliRecipeJobBuilder":
        """Set the Kubernetes namespace for the job."""
        self._namespace = namespace
        return self

    def with_job_name(self, name: str) -> "HpCliRecipeJobBuilder":
        """Set a custom job name."""
        self._job_name = name
        return self

    def with_expected_image(self, image: Optional[str]) -> "HpCliRecipeJobBuilder":
        """Run the job with ``image`` instead of the one in the hub recipe's K8s template.

        The template comes from the hub (prod JumpStart bucket, which the test cannot write), so
        ``init()`` patches the local ``k8s.jinja`` copy with ``patch_template_image``.
        """
        self._expected_image = image or None
        return self

    def with_kueue(
        self, queue_name: Optional[str] = None, priority_class: Optional[str] = None
    ) -> "HpCliRecipeJobBuilder":
        """Set the Kueue queue and priority class labels for the job and its pods.

        A HyperPod task-governance namespace (``hyperpod-ns-*``) rejects a job without a
        ``kueue.x-k8s.io/queue-name`` label (``hyp create`` reports a bare 422).
        """
        self._queue_name = queue_name
        self._priority_class = priority_class
        return self

    def with_data_config(
        self,
        data_path: str,
        output_path: str,
        results_dir: str,
        training_data_name: str,
        validation_data_name: str,
        validation_data_path: str,
        model_name_or_path: Optional[str] = None,
        max_epochs: Optional[str] = None,
    ) -> "HpCliRecipeJobBuilder":
        """Set all data-related paths in one call.

        ``model_name_or_path`` overrides the recipe default so the training
        container loads weights from a local/FSx path instead of attempting
        a HuggingFace download (which fails for gated models without a token).
        """
        self._data_path = data_path
        self._output_path = output_path
        self._results_directory = results_dir
        self._training_data_name = training_data_name
        self._validation_data_name = validation_data_name
        self._validation_data_path = validation_data_path
        self._model_name_or_path = model_name_or_path
        self._max_epochs = max_epochs
        return self

    # ---- CLI step methods ------------------------------------------------

    def init(self) -> CLIResult:
        """Run ``hyp init hyp-recipe-job`` — creates job directory with
        config.yaml, k8s.jinja, .override_spec.json.
        """
        self._require_fields("init", ["_model_arn", "_technique", "_instance_type"])
        self._parent_dir = tempfile.mkdtemp(prefix="hp-cli-")
        self._job_dir = os.path.join(self._parent_dir, "job")
        result = run_hyp_command(
            [
                "init",
                "hyp-recipe-job",
                self._job_dir,
                "--model-id",
                self._model_arn,
                "--technique",
                self._technique,
                "--instance-type",
                self._instance_type,
            ],
            endpoint_url=self._endpoint_url,
            env=self._aws_env,
        )
        if result.success:
            self._patch_k8s_jinja()
            self.patch_kueue_labels()
            self.patch_configmap_namespace()
            if self._expected_image:
                self.patch_template_image(self._expected_image)
        return result

    def _patch_k8s_jinja(self):
        """Fix SCRIPT_PATH in k8s.jinja to use the correct container entrypoint."""
        jinja_path = os.path.join(self._job_dir, "k8s.jinja")
        if not os.path.exists(jinja_path):
            return
        with open(jinja_path, "r") as f:
            content = f.read()
        content = re.sub(
            r'(- name: SCRIPT_PATH\s*\n\s*value: )"[^"]*"',
            r'\1"/app/src/train_hp.py"',
            content,
        )
        with open(jinja_path, "w") as f:
            f.write(content)

    def configure(self) -> CLIResult:
        """Run ``hyp configure`` — fills in config.yaml fields.

        Only passes options that exist in the recipe's ``.override_spec.json``.
        This ensures compatibility with any recipe regardless of which
        parameters it exposes.
        """
        self._require_fields("configure", ["_job_dir", "_job_name", "_data_path"])

        # Verify init artifacts exist
        config_path = os.path.join(self._job_dir, "config.yaml")
        logger.info(f"Job dir: {self._job_dir}, config.yaml exists: {os.path.exists(config_path)}")

        # Read available options from the override spec
        available_options = self._read_override_spec_options()

        params = {
            "name": self._job_name,
            "namespace": self._namespace,
            "data-path": self._data_path,
            "output-path": self._output_path,
            "results-directory": self._results_directory,
            "training-data-name": self._training_data_name,
            "validation-data-name": self._validation_data_name,
            "validation-data-path": self._validation_data_path,
            "model-name-or-path": getattr(self, "_model_name_or_path", None),
            "max-epochs": getattr(self, "_max_epochs", None),
        }
        args = ["configure"]
        for key, value in params.items():
            if value is None:
                continue
            # If we have a spec, skip options not supported by this recipe
            if available_options and key not in available_options:
                logger.info(f"Skipping --{key}: not in recipe override spec")
                continue
            args.extend([f"--{key}", str(value)])
        return run_hyp_command(
            args,
            cwd=self._job_dir,
            endpoint_url=self._endpoint_url,
            env=self._aws_env,
        )

    def _read_override_spec_options(self) -> set:
        """Read parameter names from .override_spec.json and return as CLI option names.

        Returns an empty set if the spec file doesn't exist (in which case
        configure() will pass all non-None params through without filtering).
        """
        import json

        assert self._job_dir is not None  # guaranteed by _require_fields in configure()
        spec_path = os.path.join(self._job_dir, ".override_spec.json")
        if not os.path.exists(spec_path):
            logger.warning(f".override_spec.json not found at {spec_path}, skipping option filtering")
            return set()

        try:
            with open(spec_path) as f:
                spec = json.load(f)
            # Spec is a flat dict: {"param_name": {"type": ..., "required": ...}, ...}
            # Convert parameter names (snake_case) to CLI option names (kebab-case)
            options = {name.replace("_", "-") for name in spec.keys()}
            logger.info(f"Override spec has {len(options)} configurable options: {sorted(options)}")
            return options
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Failed to read override spec: {e}, skipping option filtering")
            return set()

    def validate(self) -> CLIResult:
        """Run ``hyp validate`` — checks config.yaml against the recipe's parameter schema."""
        self._require_fields("validate", ["_job_dir"])
        return run_hyp_command(
            ["validate"],
            cwd=self._job_dir,
            endpoint_url=self._endpoint_url,
            env=self._aws_env,
        )

    def create(self) -> CLIResult:
        """Run ``hyp create`` — renders K8s manifest and submits to the cluster."""
        self._require_fields("create", ["_job_dir"])
        result = run_hyp_command(
            ["create"],
            cwd=self._job_dir,
            timeout=180,
            endpoint_url=self._endpoint_url,
            env=self._aws_env,
        )
        if result.success:
            self._submitted = True
        return result

    def describe(self) -> CLIResult:
        """Run ``hyp describe hyp-recipe-job`` — inspect job status and conditions."""
        self._require_fields("describe", ["_job_name"])
        assert self._job_name is not None  # guaranteed by _require_fields
        return run_hyp_command(
            ["describe", "hyp-recipe-job", "--job-name", self._job_name, "-n", self._namespace],
            endpoint_url=self._endpoint_url,
            env=self._aws_env,
        )

    def list_jobs(self) -> CLIResult:
        """Run ``hyp list hyp-recipe-job`` — list all recipe jobs in the namespace."""
        return run_hyp_command(
            ["list", "hyp-recipe-job", "-n", self._namespace],
            endpoint_url=self._endpoint_url,
            env=self._aws_env,
        )

    def delete(self) -> CLIResult:
        """Run ``hyp delete hyp-recipe-job`` — delete the submitted job."""
        self._require_fields("delete", ["_job_name"])
        assert self._job_name is not None  # guaranteed by _require_fields
        return run_hyp_command(
            ["delete", "hyp-recipe-job", "--job-name", self._job_name, "-n", self._namespace],
            endpoint_url=self._endpoint_url,
            env=self._aws_env,
        )

    def patch_template_image(self, expected_image: str) -> bool:
        """Replace ``{{container_image}}`` (or stale ECR URIs) in the local ``k8s.jinja``.

        Call this **after** ``init()`` and **before** ``create()`` so the
        rendered K8s manifest always uses the correct container image — even
        when the S3 template still contains an unresolved Jinja placeholder
        or an outdated ECR URI.

        Returns True if the file was patched, False if no patching was needed
        or the file was not found.
        """
        import re

        if not self._job_dir:
            logger.warning("patch_template_image called before init(), skipping")
            return False

        k8s_path = os.path.join(self._job_dir, "k8s.jinja")
        if not os.path.exists(k8s_path):
            logger.warning(f"k8s.jinja not found at {k8s_path}, skipping image patch")
            return False

        with open(k8s_path) as f:
            content = f.read()

        original = content

        # 1. Replace Jinja placeholder
        if "{{container_image}}" in content:
            content = content.replace("{{container_image}}", expected_image)
            logger.info(f"Patched {{{{container_image}}}} → {expected_image} in k8s.jinja")

        # 2. Replace any stale ECR image URIs that don't match expected
        ecr_pattern = re.compile(
            r"\d+\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com/[^\s\"']+:[^\s\"':]+",
        )
        for match in set(ecr_pattern.findall(content)):
            if match != expected_image:
                content = content.replace(match, expected_image)
                logger.info(f"Patched stale ECR image {match} → {expected_image} in k8s.jinja")

        if content != original:
            with open(k8s_path, "w") as f:
                f.write(content)
            return True

        logger.info("k8s.jinja already has the correct image, no patch needed")
        return False

    def patch_entry_script(self, entry_script: str = "/app/src/train_hp.py") -> bool:
        """Replace the ``SCRIPT_PATH`` env var value in the local ``k8s.jinja``.

        The K8s template from the hub has ``SCRIPT_PATH`` set to the NeMo
        adapter path (e.g. ``examples/llama/llama_pretrain.py``), but the
        LLMFT container uses ``/app/src/train_hp.py``.  This mirrors what
        ``generate_launch_jsons.py`` does with ``git.entry_script``.

        Call this **after** ``init()`` and **before** ``create()``.

        Returns True if the file was patched, False otherwise.
        """
        import re

        if not self._job_dir:
            logger.warning("patch_entry_script called before init(), skipping")
            return False

        k8s_path = os.path.join(self._job_dir, "k8s.jinja")
        if not os.path.exists(k8s_path):
            logger.warning(f"k8s.jinja not found at {k8s_path}, skipping entry script patch")
            return False

        with open(k8s_path) as f:
            content = f.read()

        original = content

        # Match the SCRIPT_PATH env var value in the K8s manifest.
        # Pattern: `value: "examples/llama/llama_pretrain.py"` or without quotes.
        # The template embeds it as:
        #   - name: SCRIPT_PATH
        #     value: "examples/llama/llama_pretrain.py"
        content = re.sub(
            r'(name:\s*SCRIPT_PATH\s*\n\s*value:\s*)"?([^"\n]+)"?',
            rf'\1"{entry_script}"',
            content,
        )

        if content != original:
            with open(k8s_path, "w") as f:
                f.write(content)
            logger.info(f"Patched SCRIPT_PATH → {entry_script} in k8s.jinja")
            return True

        logger.info("k8s.jinja SCRIPT_PATH already correct, no patch needed")
        return False

    def patch_kueue_labels(self) -> bool:
        """Apply ``add_kueue_labels`` to the local ``k8s.jinja``. Called by ``init()``.

        No-op without a ``with_kueue`` value. Returns True if the file was patched.
        """
        if not (self._queue_name or self._priority_class) or not self._job_dir:
            return False
        k8s_path = os.path.join(self._job_dir, "k8s.jinja")
        if not os.path.exists(k8s_path):
            return False
        with open(k8s_path) as f:
            content = f.read()
        patched = add_kueue_labels(content, self._queue_name, self._priority_class)
        label = KUEUE_QUEUE_NAME_LABEL if self._queue_name else KUEUE_PRIORITY_CLASS_LABEL
        if patched.count(label) < 2:  # expected on the job and on at least one pod template
            logger.warning(
                "k8s.jinja does not have the expected HyperPodPyTorchJob shape; Kueue labels were not added "
                "to both the job and its pods, so a task-governance namespace may reject it (HTTP 422)"
            )
        if patched == content:
            return False
        with open(k8s_path, "w") as f:
            f.write(patched)
        logger.info(f"Added Kueue labels (queue={self._queue_name}, priority={self._priority_class}) to k8s.jinja")
        return True

    def patch_configmap_namespace(self) -> bool:
        """Apply ``add_configmap_namespace`` to the local ``k8s.jinja``. Called by ``init()``.

        Returns True if the file was patched.
        """
        if not self._job_dir:
            return False
        k8s_path = os.path.join(self._job_dir, "k8s.jinja")
        if not os.path.exists(k8s_path):
            return False
        with open(k8s_path) as f:
            content = f.read()
        patched = add_configmap_namespace(content)
        if patched == content:
            return False
        with open(k8s_path, "w") as f:
            f.write(patched)
        logger.info("Set the ConfigMap namespace to the job namespace in k8s.jinja")
        return True

    def cleanup(self):
        """Delete the K8s job (if submitted) and remove the temp directory."""
        if self._submitted:
            self.delete()
        if self._parent_dir:
            shutil.rmtree(self._parent_dir, ignore_errors=True)

    # ---- Properties ------------------------------------------------------

    @property
    def job_dir(self) -> Optional[str]:
        """Path to the job directory created by ``init``."""
        return self._job_dir

    @property
    def job_name(self) -> Optional[str]:
        return self._job_name

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def is_submitted(self) -> bool:
        return self._submitted

    # ---- Internal helpers ------------------------------------------------

    def _require_fields(self, step_name: str, fields: list[str]):
        """Raise ValueError if any required field is None for the given step.

        After this call returns, all listed fields are guaranteed to be non-None.
        """
        missing = [f.lstrip("_") for f in fields if getattr(self, f) is None]
        if missing:
            raise ValueError(
                f"Cannot run '{step_name}': missing required fields: {', '.join(missing)}. "
                f"Use the corresponding .with_*() setter first."
            )


# ---------------------------------------------------------------------------
# Launcher — thin adapter that wires the builder into the validation framework
# ---------------------------------------------------------------------------


class HpCliValidationLauncher(BaseLauncher):
    """HyperPod CLI launcher — uses HpCliRecipeJobBuilder for recipe jobs on K8s.

    Plugs into the validation framework via ``select_validation_launcher("HPCLI")``.
    """

    # Steps to execute in order — makes it easy to add/skip steps
    _PIPELINE_STEPS = ["init", "configure", "validate", "create"]

    def __init__(self, job_recorder, config):
        super().__init__(job_recorder, config)

        self.hpcli_config = config.hpcli_config
        self.endpoint_url = getattr(self.hpcli_config, "endpoint", "")
        self.model_arn = self.hpcli_config.model_arn
        self._namespace = getattr(self.hpcli_config, "namespace", "default")

        self._hub_overridden = False
        self._hub_overridden_techniques: set = set()
        self._hub_override_lock = threading.Lock()

    # ---- Hub override (same as before) -----------------------------------

    def _ensure_hub_overridden(self, technique: Optional[str] = None):
        """Override the private hub container image once per technique (thread-safe).

        ``_hub_overridden`` set to True skips the override altogether.
        """
        with self._hub_override_lock:
            if self._hub_overridden or technique in self._hub_overridden_techniques:
                return
            self._override_hub_container_image(technique)
            self._hub_overridden_techniques.add(technique)

    def _override_hub_container_image(self, technique: Optional[str] = None):
        """Override SmtjImageUri and K8s template image in the private hub.

        Delegates to the shared ``override_hub_recipe_images`` utility with
        ``update_k8s_templates=True`` (HPCLI launches K8s jobs).
        """
        expected_image = getattr(self.hpcli_config, "expected_container_image", "")
        if not expected_image:
            logger.info("No expected_container_image configured, skipping hub override")
            return

        arn_parts = self.model_arn.split("/")
        hub_name, model_name = arn_parts[1], arn_parts[3]

        client_kwargs = {"region_name": self.hpcli_config.region}
        if self.endpoint_url:
            client_kwargs["endpoint_url"] = self.endpoint_url
        sm = self.boto_session.client("sagemaker", **client_kwargs)
        s3 = self.boto_session.client("s3", region_name=self.hpcli_config.region)

        override_hub_recipe_images(
            sagemaker_client=sm,
            hub_name=hub_name,
            model_name=model_name,
            expected_image=expected_image,
            s3_client=s3,
            update_k8s_templates=True,
            # Only the recipes this technique selects, so other tests on the same hub model keep theirs
            customization_technique=technique,
        )

    # ---- Job lifecycle (builder pattern) ---------------------------------

    def _build_job(self, recipe: str) -> HpCliRecipeJobBuilder:
        """Construct a fully-configured job builder from config + recipe.

        Passes assumed-role credentials so the kubeconfig exec plugin
        (aws eks get-token --role-arn) can re-assume the role for K8s auth.
        """
        technique = self._extract_technique(recipe)
        instance_type = getattr(self.hpcli_config, "instance_type", "ml.g5.48xlarge")
        job_name = f"integ-cli-{os.environ.get('USER', 'test')[:8]}-{int(time.time()) % 100000}"

        return (
            HpCliRecipeJobBuilder(endpoint_url=self.endpoint_url, aws_env=self.aws_env)
            .with_model(self.model_arn)
            .with_technique(technique)
            .with_instance_type(instance_type)
            .with_namespace(self._namespace)
            .with_job_name(job_name)
            .with_expected_image(getattr(self.hpcli_config, "expected_container_image", ""))
            .with_kueue(
                queue_name=getattr(self.hpcli_config, "queue_name", None),
                priority_class=getattr(self.hpcli_config, "priority_class", None),
            )
            .with_data_config(
                data_path=self.hpcli_config.data_path,
                output_path=self.hpcli_config.output_path,
                results_dir=self.hpcli_config.results_directory,
                training_data_name=self.hpcli_config.training_data_name,
                validation_data_name=self.hpcli_config.validation_data_name,
                validation_data_path=self.hpcli_config.validation_data_path,
                model_name_or_path=getattr(self.hpcli_config, "model_name_or_path", None),
                max_epochs=getattr(self.hpcli_config, "max_epochs", None),
            )
        )

    def launch_job(self, recipe: str) -> bool:
        """Full CLI flow using the builder: override hub → init → configure → validate → create → monitor → delete."""
        self._ensure_hub_overridden(self._extract_technique(recipe))

        builder = self._build_job(recipe)

        try:
            # Run each pipeline step in order
            for step_name in self._PIPELINE_STEPS:
                step_fn = getattr(builder, step_name)
                result = step_fn()
                if not result.success:
                    self._record_failure(
                        recipe,
                        f"hyp {step_name} failed:\nstderr: {result.stderr}\nstdout: {result.stdout}",
                    )
                    return False
                logger.info(f"hyp {step_name} succeeded for job '{builder.job_name}'")

            # Monitor until completion
            return self._monitor_job(recipe, builder)

        except Exception as e:
            self._record_failure(recipe, str(e))
            return False
        finally:
            try:
                self._refresh_credentials_if_needed()
            except Exception as e:
                logger.error(f"Could not refresh credentials before deleting {builder.job_name}: {e}")
            builder.cleanup()

    def _monitor_job(
        self, recipe: str, builder: HpCliRecipeJobBuilder, timeout: int = 3600, poll_interval: int = 30
    ) -> bool:
        """Poll ``builder.describe()`` until job reaches a terminal status."""
        start = time.time()
        terminal_statuses = ["succeeded", "completed", "failed"]

        while time.time() - start < timeout:
            # The builder shares self.aws_env, which a refresh updates in place. Without this the
            # assumed-role session expires after ~1 h and describe/delete fail with ExpiredToken.
            # A failed refresh (e.g. STS throttling) must not fail a running job: keep polling with the
            # current credentials, which are still valid for up to REFRESH_THRESHOLD_MINUTES, and retry
            # the refresh on the next poll.
            try:
                self._refresh_credentials_if_needed()
            except Exception as e:
                logger.warning(
                    f"Could not refresh credentials while monitoring {builder.job_name}; retrying next poll: {e}"
                )
            result = builder.describe()
            if result.success:
                stdout_lower = result.stdout.lower()
                for status in terminal_statuses:
                    if status in stdout_lower:
                        if "failed" in stdout_lower:
                            self._record_failure(recipe, f"Job {builder.job_name} failed:\n{result.stdout}")
                            return False
                        self.job_recorder.update_job(
                            input_filename=recipe,
                            status="Complete",
                            output_log=f"Job {builder.job_name} completed successfully",
                        )
                        return True

            elapsed = int(time.time() - start)
            logger.info(f"Job {builder.job_name}: waiting... ({elapsed}s / {timeout}s)")
            time.sleep(poll_interval)

        self._record_failure(recipe, f"Job {builder.job_name} timed out after {timeout}s")
        return False

    # ---- Helpers ---------------------------------------------------------

    def _record_failure(self, recipe: str, message: str):
        logger.error(message)
        self.job_recorder.update_job(input_filename=recipe, status="Failed", output_log=message)

    def _extract_technique(self, recipe: str) -> str:
        """Extract training technique from recipe filename or config."""
        recipe_lower = recipe.lower()
        if "dpo" in recipe_lower:
            return "DPO"
        if "rlaif" in recipe_lower:
            return "RLAIF"
        if "rlvr" in recipe_lower:
            return "RLVR"
        if "ppo" in recipe_lower:
            return "PPO"
        if "cpt" in recipe_lower:
            return "CPT"
        return getattr(self.hpcli_config, "default_technique", "SFT")
