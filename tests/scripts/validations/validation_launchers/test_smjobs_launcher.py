"""Unit tests for SageMakerJobsValidationLauncher AWS client setup."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import boto3
import pytest
from omegaconf import OmegaConf

project_root = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.validations.validation_launchers.smjobs_launcher import (
    SageMakerJobsValidationLauncher,
)


def _launcher(platform):
    session = boto3.Session(aws_access_key_id="AKIA", aws_secret_access_key="secret", region_name="us-west-2")
    with patch("scripts.validations.validation_launchers.base_launcher.boto3.Session", return_value=session):
        return SageMakerJobsValidationLauncher(MagicMock(), OmegaConf.create({"platform": platform}))


def _retries(client):
    return client.meta.config.retries


class TestAwsClientRetries:
    """2026-11-17: a p4d SFT case failed with "ThrottlingException ... ListTrainingJobs (reached max retries: 4)"."""

    @pytest.mark.parametrize("platform", ["SMJOBS", "PYSDK_FINETUNE"])
    def test_clients_use_adaptive_retries(self, platform):
        launcher = _launcher(platform)
        clients = [launcher.logs_client]
        if platform == "SMJOBS":
            clients += [launcher.sagemaker_client, launcher.sagemaker_session.sagemaker_client]
        for client in clients:
            assert _retries(client) == {"mode": "adaptive", "total_max_attempts": 11}  # 10 retries

    def test_session_polls_with_the_same_client(self):
        launcher = _launcher("SMJOBS")
        assert launcher.sagemaker_session.sagemaker_client is launcher.sagemaker_client
