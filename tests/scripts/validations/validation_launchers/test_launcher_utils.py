"""Unit tests for launcher_utils.select_validation_launcher."""

import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from omegaconf import OmegaConf

# Add the project root to the path
project_root = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.validations.validation_launchers.launcher_utils import (
    get_job_parameters,
    select_validation_launcher,
)


class TestSelectValidationLauncher(unittest.TestCase):
    """Test suite for select_validation_launcher function."""

    def test_k8_platform(self):
        """Test K8 platform returns K8sValidationLauncher."""
        from scripts.validations.validation_launchers.k8s_launcher import (
            K8sValidationLauncher,
        )

        result = select_validation_launcher("K8")
        self.assertEqual(result, K8sValidationLauncher)

    def test_slurm_platform(self):
        """Test SLURM platform returns SlurmValidationLauncher."""
        from scripts.validations.validation_launchers.slurm_launcher import (
            SlurmValidationLauncher,
        )

        result = select_validation_launcher("SLURM")
        self.assertEqual(result, SlurmValidationLauncher)

    def test_smjobs_platform(self):
        """Test SMJOBS platform returns SageMakerJobsValidationLauncher."""
        from scripts.validations.validation_launchers.smjobs_launcher import (
            SageMakerJobsValidationLauncher,
        )

        result = select_validation_launcher("SMJOBS")
        self.assertEqual(result, SageMakerJobsValidationLauncher)

    def test_serverless_platform(self):
        """Test SERVERLESS platform returns ServerlessValidationLauncher."""
        from scripts.validations.validation_launchers.serverless_launcher import (
            ServerlessValidationLauncher,
        )

        result = select_validation_launcher("SERVERLESS")
        self.assertEqual(result, ServerlessValidationLauncher)

    def test_case_insensitive(self):
        """Test that platform names are case-insensitive."""
        from scripts.validations.validation_launchers.k8s_launcher import (
            K8sValidationLauncher,
        )

        result = select_validation_launcher("k8")
        self.assertEqual(result, K8sValidationLauncher)

    def test_unknown_platform_raises_error(self):
        """Test that unknown platform raises ValueError."""
        with self.assertRaises(ValueError) as context:
            select_validation_launcher("UNKNOWN")
        self.assertIn("Unknown platform: UNKNOWN", str(context.exception))


MOCK_DATASET_INFO = {
    "train_data_name": "tatqa_train",
    "train_data_dir": "/fake/train.jsonl",
    "val_data_name": "tatqa_val",
    "val_data_dir": "/fake/val.jsonl",
}


@patch("scripts.validations.validation_launchers.launcher_utils._get_container_path", return_value="fake-container")
@patch(
    "scripts.validations.validation_launchers.launcher_utils._get_dataset_info",
    return_value=MOCK_DATASET_INFO,
)
@patch("scripts.validations.validation_launchers.launcher_utils._get_model_path", return_value="/fake/model/path")
class TestGetJobParametersSleeperPod(unittest.TestCase):
    """Test suite for sleeper pod resolution in get_job_parameters."""

    def _make_cfg(self, platform):
        return OmegaConf.create(
            {
                "platform": platform,
                "instance_type": "ml.p5.48xlarge",
                "hf": {"access_token": ""},
                "git": {"use_default": False},
                "entry_module": "amzn_awsllm_fine_tuning.train_hp",
                "k8": {"sleeper_deployment": "hp-recipe-validator-sleeper"},
                "models": {
                    "default": {
                        "slurm": "/fsx/hf_pretrained_models/",
                        "k8": "/data/hp-recipe-validator/models/",
                        "smjobs": "s3://fake-bucket/models",
                    }
                },
                "recipe_type_config": {
                    "sft": {
                        "detection_keywords": ["lora", "sft", "fft"],
                        "model_config_key": "default",
                        "container_key": "llmft",
                        "recipe_structure": "llmft",
                    }
                },
            }
        )

    @patch("scripts.validations.validation_launchers.launcher_utils._resolve_general_pod_name")
    def test_slurm_does_not_resolve_sleeper_pod(
        self, mock_resolve_pod, mock_model_path, mock_dataset_info, mock_container_path
    ):
        cfg = self._make_cfg("SLURM")
        result = get_job_parameters(
            cfg,
            "fine-tuning/llama/llmft_llama3_3_70b_instruct_seq4k_gpu_sft_fft.yaml",
            "meta-llama/Llama-3.3-70B-Instruct",
        )
        mock_resolve_pod.assert_not_called()
        self.assertEqual(result["k8_general_pod"], "")

    @patch("scripts.validations.validation_launchers.launcher_utils._resolve_general_pod_name")
    def test_smjobs_does_not_resolve_sleeper_pod(
        self, mock_resolve_pod, mock_model_path, mock_dataset_info, mock_container_path
    ):
        cfg = self._make_cfg("SMJOBS")
        result = get_job_parameters(
            cfg,
            "fine-tuning/llama/llmft_llama3_3_70b_instruct_seq4k_gpu_sft_fft.yaml",
            "meta-llama/Llama-3.3-70B-Instruct",
        )
        mock_resolve_pod.assert_not_called()
        self.assertEqual(result["k8_general_pod"], "")

    @patch(
        "scripts.validations.validation_launchers.launcher_utils._resolve_general_pod_name",
        return_value="sleeper-pod-abc123",
    )
    def test_k8_resolves_sleeper_pod(self, mock_resolve_pod, mock_model_path, mock_dataset_info, mock_container_path):
        cfg = self._make_cfg("K8")
        result = get_job_parameters(
            cfg,
            "fine-tuning/llama/llmft_llama3_3_70b_instruct_seq4k_gpu_sft_fft.yaml",
            "meta-llama/Llama-3.3-70B-Instruct",
        )
        mock_resolve_pod.assert_called_once_with(cfg, context_override=None, env=None)
        self.assertEqual(result["k8_general_pod"], "sleeper-pod-abc123")

    @patch(
        "scripts.validations.validation_launchers.launcher_utils._resolve_general_pod_name",
        return_value="sleeper-pod-ctx456",
    )
    def test_k8_passes_context_override_to_resolve_pod(
        self, mock_resolve_pod, mock_model_path, mock_dataset_info, mock_container_path
    ):
        cfg = self._make_cfg("K8")
        ctx = ["--context", "arn:aws:eks:us-west-2:123:cluster/test"]
        result = get_job_parameters(
            cfg,
            "fine-tuning/llama/llmft_llama3_3_70b_instruct_seq4k_gpu_sft_fft.yaml",
            "meta-llama/Llama-3.3-70B-Instruct",
            context_override=ctx,
        )
        mock_resolve_pod.assert_called_once_with(cfg, context_override=ctx, env=None)
        self.assertEqual(result["k8_general_pod"], "sleeper-pod-ctx456")


class TestGetRunningSleeperPod(unittest.TestCase):
    """Tests for _get_running_sleeper_pod."""

    @patch("scripts.validations.validation_launchers.launcher_utils.subprocess.run")
    def test_returns_pod_name(self, mock_run):
        mock_run.return_value = unittest.mock.Mock(stdout="sleeper-pod-abc\n")
        from scripts.validations.validation_launchers.launcher_utils import (
            _get_running_sleeper_pod,
        )

        result = _get_running_sleeper_pod("my-deployment")
        self.assertEqual(result, "sleeper-pod-abc")

    @patch("scripts.validations.validation_launchers.launcher_utils.subprocess.run")
    def test_returns_empty_when_no_pods(self, mock_run):
        mock_run.return_value = unittest.mock.Mock(stdout="\n")
        from scripts.validations.validation_launchers.launcher_utils import (
            _get_running_sleeper_pod,
        )

        result = _get_running_sleeper_pod("my-deployment")
        self.assertEqual(result, "")

    @patch("scripts.validations.validation_launchers.launcher_utils.subprocess.run")
    def test_context_override_in_command(self, mock_run):
        mock_run.return_value = unittest.mock.Mock(stdout="pod-1\n")
        from scripts.validations.validation_launchers.launcher_utils import (
            _get_running_sleeper_pod,
        )

        _get_running_sleeper_pod("my-dep", context_override=["--context", "my-ctx"])
        cmd = mock_run.call_args[0][0]
        self.assertEqual(cmd[1:3], ["--context", "my-ctx"])

    @patch("scripts.validations.validation_launchers.launcher_utils.subprocess.run")
    def test_no_context_override(self, mock_run):
        mock_run.return_value = unittest.mock.Mock(stdout="pod-1\n")
        from scripts.validations.validation_launchers.launcher_utils import (
            _get_running_sleeper_pod,
        )

        _get_running_sleeper_pod("my-dep")
        cmd = mock_run.call_args[0][0]
        self.assertEqual(cmd[0], "kubectl")
        self.assertEqual(cmd[1], "get")


class TestResolveGeneralPodName(unittest.TestCase):
    """Tests for _resolve_general_pod_name with auto-deploy."""

    def _make_cfg(self, sleeper_deployment="hp-recipe-validator-sleeper"):
        return OmegaConf.create({"k8": {"sleeper_deployment": sleeper_deployment}})

    @patch("scripts.validations.validation_launchers.launcher_utils._get_running_sleeper_pod", return_value="pod-abc")
    def test_returns_existing_pod(self, mock_get_pod):
        from scripts.validations.validation_launchers.launcher_utils import (
            _resolve_general_pod_name,
        )

        result = _resolve_general_pod_name(self._make_cfg())
        self.assertEqual(result, "pod-abc")
        mock_get_pod.assert_called_once()

    @patch("scripts.validations.validation_launchers.launcher_utils._get_running_sleeper_pod", return_value="pod-abc")
    def test_passes_context_override(self, mock_get_pod):
        from scripts.validations.validation_launchers.launcher_utils import (
            _resolve_general_pod_name,
        )

        ctx = ["--context", "my-cluster"]
        _resolve_general_pod_name(self._make_cfg(), context_override=ctx)
        mock_get_pod.assert_called_once_with("hp-recipe-validator-sleeper", env=None, context_override=ctx)

    def test_raises_when_no_deployment_configured(self):
        from scripts.validations.validation_launchers.launcher_utils import (
            _resolve_general_pod_name,
        )

        cfg = OmegaConf.create({"k8": {"sleeper_deployment": ""}})
        with self.assertRaises(ValueError):
            _resolve_general_pod_name(cfg)

    @patch("scripts.validations.validation_launchers.launcher_utils.subprocess.run")
    @patch("scripts.validations.validation_launchers.launcher_utils._SLEEPER_YAML")
    @patch(
        "scripts.validations.validation_launchers.launcher_utils._get_running_sleeper_pod",
        side_effect=["", "pod-new"],
    )
    def test_auto_deploys_when_no_pod_found(self, mock_get_pod, mock_yaml_path, mock_run):
        from scripts.validations.validation_launchers.launcher_utils import (
            _resolve_general_pod_name,
        )

        mock_yaml_path.exists.return_value = True
        mock_yaml_path.__str__ = lambda self: "/fake/sleeper.yaml"
        mock_run.return_value = unittest.mock.Mock()

        result = _resolve_general_pod_name(self._make_cfg())
        self.assertEqual(result, "pod-new")
        # Should have called kubectl apply and kubectl wait
        self.assertEqual(mock_run.call_count, 2)
        apply_cmd = mock_run.call_args_list[0][0][0]
        self.assertIn("apply", apply_cmd)
        wait_cmd = mock_run.call_args_list[1][0][0]
        self.assertIn("wait", wait_cmd)

    @patch("scripts.validations.validation_launchers.launcher_utils.subprocess.run")
    @patch("scripts.validations.validation_launchers.launcher_utils._SLEEPER_YAML")
    @patch(
        "scripts.validations.validation_launchers.launcher_utils._get_running_sleeper_pod",
        side_effect=["", ""],
    )
    def test_returns_empty_when_deploy_fails(self, mock_get_pod, mock_yaml_path, mock_run):
        from scripts.validations.validation_launchers.launcher_utils import (
            _resolve_general_pod_name,
        )

        mock_yaml_path.exists.return_value = True
        mock_yaml_path.__str__ = lambda self: "/fake/sleeper.yaml"
        mock_run.return_value = unittest.mock.Mock()

        result = _resolve_general_pod_name(self._make_cfg())
        self.assertEqual(result, "")

    @patch(
        "scripts.validations.validation_launchers.launcher_utils._get_running_sleeper_pod",
        return_value="",
    )
    @patch("scripts.validations.validation_launchers.launcher_utils._SLEEPER_YAML")
    def test_returns_empty_when_yaml_missing(self, mock_yaml_path, mock_get_pod):
        from scripts.validations.validation_launchers.launcher_utils import (
            _resolve_general_pod_name,
        )

        mock_yaml_path.exists.return_value = False

        result = _resolve_general_pod_name(self._make_cfg())
        self.assertEqual(result, "")

    @patch("scripts.validations.validation_launchers.launcher_utils.subprocess.run")
    @patch("scripts.validations.validation_launchers.launcher_utils._SLEEPER_YAML")
    @patch(
        "scripts.validations.validation_launchers.launcher_utils._get_running_sleeper_pod",
        side_effect=["", "pod-ctx"],
    )
    def test_auto_deploy_uses_context_override(self, mock_get_pod, mock_yaml_path, mock_run):
        from scripts.validations.validation_launchers.launcher_utils import (
            _resolve_general_pod_name,
        )

        mock_yaml_path.exists.return_value = True
        mock_yaml_path.__str__ = lambda self: "/fake/sleeper.yaml"
        mock_run.return_value = unittest.mock.Mock()

        ctx = ["--context", "my-cluster"]
        result = _resolve_general_pod_name(self._make_cfg(), context_override=ctx)
        self.assertEqual(result, "pod-ctx")
        # Both apply and wait should include context
        for call in mock_run.call_args_list:
            cmd = call[0][0]
            self.assertIn("--context", cmd)

    @patch(
        "scripts.validations.validation_launchers.launcher_utils._get_running_sleeper_pod",
        side_effect=subprocess.CalledProcessError(1, "kubectl", stderr="connection refused"),
    )
    def test_returns_empty_on_kubectl_error(self, mock_get_pod):
        from scripts.validations.validation_launchers.launcher_utils import (
            _resolve_general_pod_name,
        )

        result = _resolve_general_pod_name(self._make_cfg())
        self.assertEqual(result, "")

    @patch("scripts.validations.validation_launchers.launcher_utils.subprocess.run")
    @patch("scripts.validations.validation_launchers.launcher_utils._SLEEPER_YAML")
    @patch(
        "scripts.validations.validation_launchers.launcher_utils._get_running_sleeper_pod",
        return_value="",
    )
    def test_returns_empty_on_apply_error(self, mock_get_pod, mock_yaml_path, mock_run):
        from scripts.validations.validation_launchers.launcher_utils import (
            _resolve_general_pod_name,
        )

        mock_yaml_path.exists.return_value = True
        mock_yaml_path.__str__ = lambda self: "/fake/sleeper.yaml"
        mock_run.side_effect = subprocess.CalledProcessError(1, "kubectl apply", stderr="forbidden")

        result = _resolve_general_pod_name(self._make_cfg())
        self.assertEqual(result, "")


class TestConstructK8LaunchCommandKubeContext(unittest.TestCase):
    """Tests for kube_context in construct_k8_launch_command."""

    @patch("scripts.validations.validation_launchers.launcher_utils.get_launch_command", return_value=["base_cmd"])
    def test_appends_kube_context(self, mock_get_cmd):
        from scripts.validations.validation_launchers.launcher_utils import (
            construct_k8_launch_command,
        )

        cfg = unittest.mock.Mock()
        run_info = {"k8_general_pod": "pod-1", "kube_context": "my-cluster-ctx"}
        result = construct_k8_launch_command(cfg, run_info)
        self.assertIn("+cluster.kube_context=my-cluster-ctx", result)

    @patch("scripts.validations.validation_launchers.launcher_utils.get_launch_command", return_value=["base_cmd"])
    def test_no_kube_context_when_absent(self, mock_get_cmd):
        from scripts.validations.validation_launchers.launcher_utils import (
            construct_k8_launch_command,
        )

        cfg = unittest.mock.Mock()
        run_info = {"k8_general_pod": "pod-1"}
        result = construct_k8_launch_command(cfg, run_info)
        self.assertFalse(any("kube_context" in item for item in result))

    @patch("scripts.validations.validation_launchers.launcher_utils.get_launch_command", return_value=["base_cmd"])
    def test_no_kube_context_when_none(self, mock_get_cmd):
        from scripts.validations.validation_launchers.launcher_utils import (
            construct_k8_launch_command,
        )

        cfg = unittest.mock.Mock()
        run_info = {"k8_general_pod": "pod-1", "kube_context": None}
        result = construct_k8_launch_command(cfg, run_info)
        self.assertFalse(any("kube_context" in item for item in result))


class TestExampleConfigGemma4VerlZeroNine(unittest.TestCase):
    """The shipped example config routes Gemma 4 verl 0.9 recipes to their own type and datasets."""

    CONFIG = Path(__file__).resolve().parents[4] / "scripts" / "validations" / "common_validation_config.example.yaml"

    @classmethod
    def setUpClass(cls):
        cls.cfg = OmegaConf.load(cls.CONFIG)

    def _type(self, recipe):
        from scripts.validations.validation_launchers.launcher_utils import (
            _get_recipe_type_info,
        )

        return _get_recipe_type_info(self.cfg, recipe)["recipe_type"]

    def test_gemma4_and_glm_recipe_types(self):
        self.assertEqual(
            self._type("fine-tuning/gemma4-0_9_0/verl-sft-image-gemma-4-12b-it-p5-48xl-40k-tt-fft.yaml"),
            "verl_sft_0_9_0_gemma4_image",
        )
        self.assertEqual(
            self._type("fine-tuning/gemma4-0_9_0/verl-sft-image-gemma-4-12b-it-p5-48xl-64k-tt-lora.yaml"),
            "verl_sft_0_9_0_gemma4_image",
        )
        self.assertEqual(
            self._type("fine-tuning/glm-0_9_0/verl-sft-glm-5-dot-3-flash-p5-48xl-32k-tt-fft.yaml"),
            "verl_sft_0_9_0",
        )
        self.assertEqual(
            self._type("fine-tuning/gemma4-0_7_0/verl-sft-gemma-4-31b-it-lora.yaml"), "verl_sft_0_7_0_gemma4"
        )
        # A text-only Gemma 4 0.9 SFT recipe keeps the text dataset.
        self.assertEqual(self._type("fine-tuning/gemma4-0_9_0/verl-sft-gemma-4-31b-it-lora.yaml"), "verl_sft_0_9_0")

    def test_gemma4_mappings_exist(self):
        mapping = self.cfg.recipe_dataset_mapping
        self.assertIn("verl_sft_0_9_0_gemma4_image", mapping)
        image_mapping = mapping["verl_sft_0_9_0_gemma4_image"]
        for platform in ("slurm", "k8", "smjobs"):
            self.assertIn(platform, image_mapping)
            for dataset in image_mapping[platform]:
                self.assertIn(dataset, self.cfg.datasets)
                # Every platform reads its own section of the dataset, and FSx mode reads smjobs_fsx.
                for section in ("slurm", "k8", "smjobs", "smjobs_fsx"):
                    self.assertIn(section, self.cfg.datasets[dataset])

    def _convergence_train_dir(self, recipe, convergence_mapping=None):
        from scripts.validations.validation_launchers.launcher_utils import (
            _add_fsx_run_info,
        )

        cfg = self.cfg.copy()
        OmegaConf.update(cfg, "is_convergence", True, force_add=True)
        if convergence_mapping:
            OmegaConf.update(
                cfg, "recipe_type_config.verl_sft_0_9_0_gemma4_image.convergence_mapping", convergence_mapping
            )
        run_info = {"input_file_path": recipe, "hf_model_name": "model"}
        return _add_fsx_run_info(cfg, run_info)["train_data_dir"]

    def test_gemma4_image_convergence_uses_the_image_dataset(self):
        # The type's convergence_mapping wins over its recipe structure's text mapping (verl_sft_convergence).
        train_dir = self._convergence_train_dir(
            "fine-tuning/gemma4-0_9_0/verl-sft-image-gemma-4-12b-it-p5-48xl-40k-tt-fft.yaml"
        )
        self.assertTrue(train_dir.endswith("/pokemon-verl-sft-parquet/full/train.parquet"), train_dir)

    def test_unknown_convergence_mapping_raises(self):
        with self.assertRaisesRegex(ValueError, "no_such_mapping"):
            self._convergence_train_dir(
                "fine-tuning/gemma4-0_9_0/verl-sft-image-gemma-4-12b-it-p5-48xl-40k-tt-fft.yaml",
                convergence_mapping="no_such_mapping",
            )

    def test_other_verl_sft_convergence_keeps_the_structure_mapping(self):
        train_dir = self._convergence_train_dir(
            "fine-tuning/glm-0_9_0/verl-sft-glm-5-dot-3-flash-p5-48xl-32k-tt-fft.yaml"
        )
        expected = self.cfg.datasets["tat_qa-sft-openai-parquet_convergence"].smjobs_fsx.train_data_dir
        self.assertEqual(train_dir, expected)


class TestApplyS3Overrides(unittest.TestCase):
    """verl recipes read datasets from SM Jobs input channels, not from raw S3 URIs."""

    RUN_INFO = {
        "hf_model_name": "meta-llama/Llama-3.2-1B-Instruct",
        "local_model_name_or_path": "s3://bucket/model_files/meta-llama/Llama-3.2-1B-Instruct",
        "train_data_dir": "s3://bucket/datasets/tat_qa/zc_dev.parquet",
        "val_data_dir": "s3://bucket/datasets/tat_qa/zc_test.parquet",
    }

    def _apply(self, structure_config_name):
        from scripts.validations.validation_launchers.launcher_utils import (
            _apply_s3_overrides,
        )

        cfg = OmegaConf.load(project_root / "scripts/validations/common_validation_config.example.yaml")
        launch_command = []
        _apply_s3_overrides(launch_command, cfg.recipe_structure_config[structure_config_name], dict(self.RUN_INFO))
        return launch_command

    def test_s3_basename(self):
        from scripts.validations.validation_launchers.launcher_utils import _s3_basename

        self.assertEqual(_s3_basename("s3://bucket/a/b.parquet"), "b.parquet")
        self.assertEqual(_s3_basename("s3://bucket/a/dir/"), "")
        self.assertEqual(_s3_basename("s3://bucket/datasets/pokemon/train"), "")
        self.assertEqual(_s3_basename(""), "")

    def test_verl_datasets_become_input_channels(self):
        for name in ("verl_sft", "verl_dpo", "verl_rlvr", "verl_rlaif"):
            with self.subTest(name=name):
                command = self._apply(name)
                inputs = next(c for c in command if c.startswith("'+cluster.sm_jobs_config.inputs.s3="))
                self.assertIn("'train': 's3://bucket/datasets/tat_qa/zc_dev.parquet'", inputs)
                self.assertIn("'val': 's3://bucket/datasets/tat_qa/zc_test.parquet'", inputs)
                self.assertIn(
                    "+cluster.sm_jobs_config.recipe_overrides.training_config.data.train_files="
                    "/opt/ml/input/data/train/zc_dev.parquet",
                    command,
                )
                self.assertIn(
                    "+cluster.sm_jobs_config.recipe_overrides.training_config.data.val_files="
                    "/opt/ml/input/data/val/zc_test.parquet",
                    command,
                )
                self.assertFalse(any("data_files=s3://" in c or "_files=s3://" in c for c in command))
