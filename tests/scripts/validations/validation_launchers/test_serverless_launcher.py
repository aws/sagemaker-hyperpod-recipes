"""
Unit tests for Hub content override in ServerlessValidationLauncher
"""
import json
import unittest
from unittest.mock import Mock, patch

from omegaconf import OmegaConf

from scripts.validations.validation_launchers.serverless_launcher import (
    ServerlessValidationLauncher,
)


class TestHubContentOverride(unittest.TestCase):
    """Test Hub content override functionality"""

    def setUp(self):
        """Set up test fixtures"""
        self.config = OmegaConf.create(
            {
                "serverless_config": {
                    "region": "us-west-2",
                    "endpoint": "beta",
                    "hub_account_id": "123456789012",
                    "hub_name": "TestPrivateHub",
                    "model_version": "2.7.14",
                },
                "container_info": {
                    "llmft": {"smjobs": "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:llmft-v1.1.0"},
                    "verl": {
                        "smjobs": "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:verl-v1.1.0-smtj"
                    },
                },
            }
        )

        self.job_recorder = Mock()

    @patch("boto3.Session")
    @patch("scripts.validations.validation_launchers.serverless_launcher.get_recipes_folder")
    @patch("scripts.validations.validation_launchers.serverless_launcher.JUMPSTART_MODEL_ID_MAP_PATH")
    @patch("builtins.open")
    def test_override_hub_content_always_updates(
        self, mock_open, mock_map_path, mock_recipes_folder, mock_boto_session
    ):
        """Test that override always pushes local config to hub, even when images already match"""
        mock_recipes_folder.return_value = "/fake/path"
        mock_map_path.__str__ = Mock(return_value="/fake/map.json")

        # Mock model mapping
        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps(
            {"llama-3-1-8b-instruct": "meta-textgeneration-llama-3-1-8b-instruct"}
        )

        # Mock SageMaker client via boto_session (used by self.boto_session.client)
        mock_sagemaker = Mock()
        mock_boto_session.return_value.client.return_value = mock_sagemaker

        # Hub already has the SAME image (matching config)
        hub_doc = {
            "RecipeCollection": [
                {
                    "CustomizationTechnique": "SFT",
                    "SmtjImageUri": "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:llmft-v1.1.0",
                }
            ]
        }
        mock_sagemaker.describe_hub_content.return_value = {
            "HubContentDocument": json.dumps(hub_doc),
            "HubContentDisplayName": "Test Model",
        }

        launcher = ServerlessValidationLauncher(self.job_recorder, self.config)

        with patch.object(launcher, "_extract_run_name_from_recipe", return_value="llama-3-1-8b-instruct"):
            launcher._override_hub_content(recipe="fine-tuning/llama/llmft_llama3_1_8b_instruct_seq4k_gpu_sft_fft.yaml")

        # Verify import_hub_content was called (always override)
        mock_sagemaker.import_hub_content.assert_called_once()

    @patch("boto3.Session")
    @patch("scripts.validations.validation_launchers.serverless_launcher.get_recipes_folder")
    @patch("scripts.validations.validation_launchers.serverless_launcher.JUMPSTART_MODEL_ID_MAP_PATH")
    @patch("builtins.open")
    def test_override_hub_content_updates_mismatched_image(
        self, mock_open, mock_map_path, mock_recipes_folder, mock_boto_session
    ):
        """Test that override updates hub content when images differ"""
        mock_recipes_folder.return_value = "/fake/path"
        mock_map_path.__str__ = Mock(return_value="/fake/map.json")

        # Mock model mapping
        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps(
            {"llama-3-1-8b-instruct": "meta-textgeneration-llama-3-1-8b-instruct"}
        )

        # Mock SageMaker client via boto_session (used by self.boto_session.client)
        mock_sagemaker = Mock()
        mock_boto_session.return_value.client.return_value = mock_sagemaker

        # Hub has an OLD image (mismatched)
        hub_doc = {"RecipeCollection": [{"CustomizationTechnique": "SFT", "SmtjImageUri": "old-image:v1.0.0"}]}
        mock_sagemaker.describe_hub_content.return_value = {
            "HubContentDocument": json.dumps(hub_doc),
            "HubContentDisplayName": "Test Model",
        }

        launcher = ServerlessValidationLauncher(self.job_recorder, self.config)

        with patch.object(launcher, "_extract_run_name_from_recipe", return_value="llama-3-1-8b-instruct"):
            launcher._override_hub_content(recipe="fine-tuning/llama/llmft_llama3_1_8b_instruct_seq4k_gpu_sft_fft.yaml")

        # Verify import_hub_content was called
        mock_sagemaker.import_hub_content.assert_called_once()

        # Verify the updated document contains the new image
        call_args = mock_sagemaker.import_hub_content.call_args
        updated_doc = json.loads(call_args[1]["HubContentDocument"])
        self.assertEqual(
            updated_doc["RecipeCollection"][0]["SmtjImageUri"],
            "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:llmft-v1.1.0",
        )

    @patch("boto3.Session")
    @patch("scripts.validations.validation_launchers.serverless_launcher.get_recipes_folder")
    @patch("scripts.validations.validation_launchers.serverless_launcher.JUMPSTART_MODEL_ID_MAP_PATH")
    @patch("builtins.open")
    def test_override_hub_content_all_models(self, mock_open, mock_map_path, mock_recipes_folder, mock_boto):
        """Test that override targets all models when no target_run_name specified"""
        mock_recipes_folder.return_value = "/fake/path"
        mock_map_path.__str__ = Mock(return_value="/fake/map.json")

        # Mock model mapping with multiple models
        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps(
            {
                "llama-3-1-8b-instruct": "meta-textgeneration-llama-3-1-8b-instruct",
                "verl-grpo-gpt-oss-20b-lora": "openai-reasoning-gpt-oss-20b",
            }
        )

        launcher = ServerlessValidationLauncher(self.job_recorder, self.config)

        with patch.object(launcher, "_auto_update_hub_content", return_value=True) as mock_auto_update:
            launcher._override_hub_content()

            # Verify auto-update was called with ALL models
            mock_auto_update.assert_called_once()
            called_models = mock_auto_update.call_args[0][0]
            called_model_names = [name for name, _ in called_models]
            self.assertIn("llama-3-1-8b-instruct", called_model_names)
            self.assertIn("verl-grpo-gpt-oss-20b-lora", called_model_names)

    @patch("boto3.Session")
    @patch("scripts.validations.validation_launchers.serverless_launcher.get_recipes_folder")
    @patch("scripts.validations.validation_launchers.serverless_launcher.JUMPSTART_MODEL_ID_MAP_PATH")
    @patch("builtins.open")
    def test_override_hub_content_target_model_not_found(
        self, mock_open, mock_map_path, mock_recipes_folder, mock_boto
    ):
        """Test that override logs warning when target model not in mapping"""
        mock_recipes_folder.return_value = "/fake/path"
        mock_map_path.__str__ = Mock(return_value="/fake/map.json")

        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps(
            {"llama-3-1-8b-instruct": "meta-textgeneration-llama-3-1-8b-instruct"}
        )

        launcher = ServerlessValidationLauncher(self.job_recorder, self.config)

        with patch.object(launcher, "_auto_update_hub_content") as mock_auto_update, patch.object(
            launcher, "_extract_run_name_from_recipe", return_value="nonexistent-model"
        ):
            launcher._override_hub_content(recipe="fine-tuning/llama/fake_nonexistent_recipe.yaml")

            # Should NOT call auto_update since model not in mapping
            mock_auto_update.assert_not_called()

    @patch("boto3.Session")
    @patch("scripts.validations.validation_launchers.serverless_launcher.get_recipes_folder")
    @patch("scripts.validations.validation_launchers.serverless_launcher.JUMPSTART_MODEL_ID_MAP_PATH")
    @patch("builtins.open")
    def test_no_container_info(self, mock_open, mock_map_path, mock_recipes_folder, mock_boto):
        """Test when config has no container_info"""
        mock_recipes_folder.return_value = "/fake/path"
        mock_map_path.__str__ = Mock(return_value="/fake/map.json")

        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({})

        # Config without container_info
        config_no_container = OmegaConf.create({"serverless_config": {"region": "us-west-2", "endpoint": "beta"}})

        # Should create launcher without errors
        launcher = ServerlessValidationLauncher(self.job_recorder, config_no_container)
        self.assertIsNotNone(launcher)

        # Override should return early without error
        with patch.object(launcher, "_auto_update_hub_content") as mock_auto_update:
            launcher._override_hub_content()
            mock_auto_update.assert_not_called()


class TestGetExpectedImage(unittest.TestCase):
    """Test expected image resolution"""

    def setUp(self):
        """Set up test fixtures"""
        self.config = OmegaConf.create(
            {
                "serverless_config": {
                    "region": "us-west-2",
                    "endpoint": "beta",
                    "hub_account_id": "123456789012",
                    "hub_name": "TestPrivateHub",
                    "model_version": "2.7.14",
                },
                "container_info": {
                    "llmft": {"smjobs": "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:llmft-v1.1.0"},
                    "verl": {
                        "smjobs": "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:verl-v1.1.0-smtj"
                    },
                },
            }
        )
        self.job_recorder = Mock()

    @patch("boto3.Session")
    @patch("scripts.validations.validation_launchers.serverless_launcher.get_recipes_folder")
    @patch("scripts.validations.validation_launchers.serverless_launcher.JUMPSTART_MODEL_ID_MAP_PATH")
    @patch("builtins.open")
    def test_get_expected_image_llmft(self, mock_open, mock_map_path, mock_recipes_folder, mock_boto):
        """Test getting expected image for LLMFT recipe type"""
        mock_recipes_folder.return_value = "/fake/path"
        mock_map_path.__str__ = Mock(return_value="/fake/map.json")
        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({})

        launcher = ServerlessValidationLauncher(self.job_recorder, self.config)

        image = launcher._get_expected_image("llmft")
        self.assertEqual(image, "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:llmft-v1.1.0")

    @patch("boto3.Session")
    @patch("scripts.validations.validation_launchers.serverless_launcher.get_recipes_folder")
    @patch("scripts.validations.validation_launchers.serverless_launcher.JUMPSTART_MODEL_ID_MAP_PATH")
    @patch("builtins.open")
    def test_get_expected_image_verl(self, mock_open, mock_map_path, mock_recipes_folder, mock_boto):
        """Test getting expected image for VERL recipe type"""
        mock_recipes_folder.return_value = "/fake/path"
        mock_map_path.__str__ = Mock(return_value="/fake/map.json")
        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({})

        launcher = ServerlessValidationLauncher(self.job_recorder, self.config)

        image = launcher._get_expected_image("verl")
        self.assertEqual(image, "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:verl-v1.1.0-smtj")

    @patch("boto3.Session")
    @patch("scripts.validations.validation_launchers.serverless_launcher.get_recipes_folder")
    @patch("scripts.validations.validation_launchers.serverless_launcher.JUMPSTART_MODEL_ID_MAP_PATH")
    @patch("builtins.open")
    def test_get_expected_image_unknown(self, mock_open, mock_map_path, mock_recipes_folder, mock_boto):
        """Test getting expected image for unknown recipe type"""
        mock_recipes_folder.return_value = "/fake/path"
        mock_map_path.__str__ = Mock(return_value="/fake/map.json")
        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({})

        launcher = ServerlessValidationLauncher(self.job_recorder, self.config)

        image = launcher._get_expected_image("unknown")
        self.assertIsNone(image)


class TestUpdateSingleHubContent(unittest.TestCase):
    """Test single model hub content override"""

    def setUp(self):
        """Set up test fixtures"""
        self.config = OmegaConf.create(
            {
                "serverless_config": {
                    "region": "us-west-2",
                    "endpoint": "beta",
                    "hub_account_id": "123456789012",
                    "hub_name": "TestPrivateHub",
                    "model_version": "2.7.14",
                },
                "container_info": {
                    "llmft": {"smjobs": "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:llmft-v1.1.0"},
                    "verl": {
                        "smjobs": "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:verl-v1.1.0-smtj"
                    },
                },
            }
        )
        self.job_recorder = Mock()

    @patch("boto3.Session")
    @patch("scripts.validations.validation_launchers.serverless_launcher.get_recipes_folder")
    @patch("scripts.validations.validation_launchers.serverless_launcher.JUMPSTART_MODEL_ID_MAP_PATH")
    @patch("builtins.open")
    def test_update_single_always_imports(self, mock_open, mock_map_path, mock_recipes_folder, mock_boto):
        """Test that _update_single_hub_content always calls import even when images match"""
        mock_recipes_folder.return_value = "/fake/path"
        mock_map_path.__str__ = Mock(return_value="/fake/map.json")
        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps(
            {"llama-3-1-8b-instruct": "meta-textgeneration-llama-3-1-8b-instruct"}
        )

        launcher = ServerlessValidationLauncher(self.job_recorder, self.config)

        mock_sagemaker = Mock()
        # Hub already has the correct image
        hub_doc = {
            "RecipeCollection": [
                {
                    "CustomizationTechnique": "SFT",
                    "SmtjImageUri": "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:llmft-v1.1.0",
                }
            ]
        }
        mock_sagemaker.describe_hub_content.return_value = {
            "HubContentDocument": json.dumps(hub_doc),
            "HubContentDisplayName": "Test Model",
        }

        result = launcher._update_single_hub_content(mock_sagemaker, "llama-3-1-8b-instruct")

        # Should still import even though images match
        self.assertTrue(result)
        mock_sagemaker.import_hub_content.assert_called_once()

    @patch("boto3.Session")
    @patch("scripts.validations.validation_launchers.serverless_launcher.get_recipes_folder")
    @patch("scripts.validations.validation_launchers.serverless_launcher.JUMPSTART_MODEL_ID_MAP_PATH")
    @patch("builtins.open")
    def test_update_single_sets_correct_image(self, mock_open, mock_map_path, mock_recipes_folder, mock_boto):
        """Test that _update_single_hub_content sets the correct expected image"""
        mock_recipes_folder.return_value = "/fake/path"
        mock_map_path.__str__ = Mock(return_value="/fake/map.json")
        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps(
            {"llama-3-1-8b-instruct": "meta-textgeneration-llama-3-1-8b-instruct"}
        )

        launcher = ServerlessValidationLauncher(self.job_recorder, self.config)

        mock_sagemaker = Mock()
        hub_doc = {
            "RecipeCollection": [
                {"CustomizationTechnique": "SFT", "SmtjImageUri": "old-image:v1.0.0"},
                {"CustomizationTechnique": "DPO", "SmtjImageUri": "old-image:v1.0.0"},
            ]
        }
        mock_sagemaker.describe_hub_content.return_value = {
            "HubContentDocument": json.dumps(hub_doc),
        }

        launcher._update_single_hub_content(mock_sagemaker, "llama-3-1-8b-instruct")

        # Verify all recipes got the expected image
        call_args = mock_sagemaker.import_hub_content.call_args
        updated_doc = json.loads(call_args[1]["HubContentDocument"])
        for recipe in updated_doc["RecipeCollection"]:
            self.assertEqual(
                recipe["SmtjImageUri"],
                "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:llmft-v1.1.0",
            )

    @patch("boto3.Session")
    @patch("scripts.validations.validation_launchers.serverless_launcher.get_recipes_folder")
    @patch("scripts.validations.validation_launchers.serverless_launcher.JUMPSTART_MODEL_ID_MAP_PATH")
    @patch("builtins.open")
    def test_update_single_model_not_in_mapping(self, mock_open, mock_map_path, mock_recipes_folder, mock_boto):
        """Test that update returns False when model not in mapping"""
        mock_recipes_folder.return_value = "/fake/path"
        mock_map_path.__str__ = Mock(return_value="/fake/map.json")
        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({})

        launcher = ServerlessValidationLauncher(self.job_recorder, self.config)

        mock_sagemaker = Mock()
        result = launcher._update_single_hub_content(mock_sagemaker, "nonexistent-model")

        self.assertFalse(result)
        mock_sagemaker.import_hub_content.assert_not_called()


class _FakeHub:
    """Stateful describe/import pair so sequential overrides see each other's writes."""

    def __init__(self, recipes):
        self.doc = {"RecipeCollection": recipes}
        self.version = "1.0.0"

    def describe_hub_content(self, **_):
        return {"HubContentDocument": json.dumps(self.doc), "HubContentVersion": self.version}

    def import_hub_content(self, **kwargs):
        self.doc = json.loads(kwargs["HubContentDocument"])
        self.version = kwargs["HubContentVersion"]

    def image(self, name):
        return next(r["SmtjImageUri"] for r in self.doc["RecipeCollection"] if r["Name"] == name)


class TestHubOverrideTargetsSelectedRecipes(unittest.TestCase):
    """Overrides for one recipe must not change the image of recipes another test launches."""

    LLMFT = "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:llmft-v1.1.0"
    VERL = "123456789012.dkr.ecr.us-west-2.amazonaws.com/hyperpod-recipes:verl-v1.1.0-smtj"
    SFT_LORA = "fine-tuning/gpt_oss/llmft_gpt_oss_20b_seq4k_gpu_sft_lora.yaml"
    SFT_FFT = "fine-tuning/gpt_oss/llmft_gpt_oss_20b_seq4k_gpu_sft_fft.yaml"
    RLAIF_LORA = "fine-tuning/gpt_oss/verl-grpo-rlaif-gpt-oss-20b-lora.yaml"

    def setUp(self):
        self.config = OmegaConf.create(
            {
                "serverless_config": {
                    "region": "us-west-2",
                    "endpoint": "beta",
                    "hub_account_id": "123456789012",
                    "hub_name": "TestPrivateHub",
                    "model_version": "2.7.14",
                },
                "container_info": {"llmft": {"smjobs": self.LLMFT}, "verl": {"smjobs": self.VERL}},
                "recipe_type_config": {
                    "verl_rlaif": {
                        "detection_keywords": ["rlaif"],
                        "model_config_key": "verl",
                        "container_key": "verl",
                    },
                    "sft": {"detection_keywords": ["sft"], "model_config_key": "llmft", "container_key": "llmft"},
                },
            }
        )
        self.hub = _FakeHub(
            [
                {"Name": "sft_lora", "CustomizationTechnique": "SFT", "Peft": "LORA", "SmtjImageUri": "old"},
                {"Name": "sft_fft", "CustomizationTechnique": "SFT", "SmtjImageUri": "old"},
                {"Name": "rlaif_lora", "CustomizationTechnique": "RLAIF", "Peft": "LORA", "SmtjImageUri": "old"},
                {"Name": "eval", "Type": "Evaluation", "SmtjImageUri": "old"},
            ]
        )

    def _launcher(self):
        with patch("boto3.Session"), patch(
            "scripts.validations.validation_launchers.serverless_launcher.get_recipes_folder", return_value="/fake"
        ), patch.object(
            ServerlessValidationLauncher, "_load_model_mapping", return_value={"gpt-oss-20b": "gpt-oss-20b"}
        ):
            return ServerlessValidationLauncher(Mock(), self.config)

    def test_only_matching_technique_and_peft_is_rewritten(self):
        launcher = self._launcher()

        self.assertTrue(launcher._update_single_hub_content(self.hub, "gpt-oss-20b", self.SFT_LORA))

        self.assertEqual(self.hub.image("sft_lora"), self.LLMFT)
        self.assertEqual(self.hub.image("sft_fft"), "old")
        self.assertEqual(self.hub.image("rlaif_lora"), "old")
        self.assertEqual(self.hub.image("eval"), "old")

    def test_recipe_without_peft_matches_fft(self):
        launcher = self._launcher()

        launcher._update_single_hub_content(self.hub, "gpt-oss-20b", self.SFT_FFT)

        self.assertEqual(self.hub.image("sft_fft"), self.LLMFT)
        self.assertEqual(self.hub.image("sft_lora"), "old")

    def test_parallel_llmft_and_verl_tests_keep_their_own_images(self):
        """Regression: a verl RLAIF override used to switch the llmft SFT recipe to the verl image."""
        sft_worker, rlaif_worker = self._launcher(), self._launcher()

        sft_worker._update_single_hub_content(self.hub, "gpt-oss-20b", self.SFT_LORA)
        rlaif_worker._update_single_hub_content(self.hub, "gpt-oss-20b", self.RLAIF_LORA)

        self.assertEqual(self.hub.image("sft_lora"), self.LLMFT)
        self.assertEqual(self.hub.image("rlaif_lora"), self.VERL)

    def test_launch_job_overrides_each_recipe_of_a_run_name(self):
        """Two recipes with the same run.name select different hub recipes, so both must override."""
        launcher = self._launcher()
        launcher.model_mapping = {}  # stop launch_job right after the override

        with patch.object(launcher, "_extract_run_name_from_recipe", return_value="gpt-oss-20b"), patch.object(
            launcher, "_override_hub_content"
        ) as mock_override:
            launcher.launch_job(self.SFT_LORA)
            launcher.launch_job(self.SFT_FFT)
            launcher.launch_job(self.SFT_LORA)

        self.assertEqual([c.kwargs["recipe"] for c in mock_override.call_args_list], [self.SFT_LORA, self.SFT_FFT])


if __name__ == "__main__":
    unittest.main()
