"""
Slurm client to support remote slurm execution.
Executes commands remotely via SSM start-session.
"""

import datetime
import json
import logging
import os
import shlex
import shutil
import subprocess
import tarfile
import uuid
from dataclasses import dataclass
from typing import List

import boto3
import pathspec
from omegaconf import MISSING

from scripts.validations.validation_launchers.base_launcher import BaseLauncher
from scripts.validations.validation_launchers.path_utils import get_project_root


@dataclass
class SlurmClientConfig:
    target_id: str = MISSING
    cluster_region: str = MISSING


def __init__(self, config: SlurmClientConfig):
    self.target_id = config.target_id
    self.region = config.cluster_region


class SlurmClient:
    """Ssm wrapper for remote execution of Slurm commands."""

    def __init__(
        self,
        config: SlurmClientConfig,
        logger: logging.Logger = logging.getLogger(__name__),
        boto_session: boto3.Session = boto3.Session(),
    ):
        """
        Initialize Slurm client wrapper.

        Args:
            config: SlurmClientConfig,
            logger:
            boto_session:
        """
        id = f"hyperpod_recipes_{uuid.uuid4()}"

        self.controller_work_dir = f"/fsx/validation_run/{id}"

        self.local_work_dir = f"/tmp/validation_run/{id}"

        self.s3_artifact_bucket = "hyperpod-recipes-validation-artifacts"
        self.s3_artifact_key_prefix = f"slurm_remote_validation_run/{id}"

        os.makedirs(self.local_work_dir, exist_ok=True)

        self.logger = logger
        self.target_id = config.target_id
        self.region = config.cluster_region
        self.boto_session = boto_session
        self._assume_role_arn = None
        self._credentials_expiry = None

        # Store AWS credentials from assumed session for CLI usage
        credentials = self.boto_session.get_credentials()
        self.process_env = {
            **os.environ.copy(),
            "AWS_ACCESS_KEY_ID": credentials.access_key,
            "AWS_SECRET_ACCESS_KEY": credentials.secret_key,
            "AWS_SESSION_TOKEN": credentials.token,
            "AWS_DEFAULT_REGION": config.cluster_region,
        }
        self.s3_client = self.boto_session.client("s3")
        self.logger.info(f"Successfully initialized SSM client for {config.target_id} in {config.cluster_region}")

        self._validate_platform_auth()
        self._setup_workdir()

    def download_remote_file(self, remote_path: str) -> str:
        """Download a file from the remote controller via S3 and return its contents.

        This avoids streaming large file contents through SSM, which can cause
        the session to drop when the output volume overwhelms the WebSocket
        data channel.

        Args:
            remote_path: Absolute path to the file on the remote controller.

        Returns:
            The file contents as a string.
        """
        unique_suffix = uuid.uuid4().hex[:8]
        filename = f"{unique_suffix}_{os.path.basename(remote_path)}"
        s3_key = f"{self.s3_artifact_key_prefix}/transfer/{filename}"
        local_path = os.path.join(self.local_work_dir, filename)

        self.run([f"aws s3 cp {remote_path} s3://{self.s3_artifact_bucket}/{s3_key} --quiet"])

        # Download from S3 to local
        self.s3_client.download_file(self.s3_artifact_bucket, s3_key, local_path)

        with open(local_path, "r", errors="replace") as f:
            return f.read()

    def launch_job(self, command: List[str], timeout_in_min: int = 60):
        venv_python = f"{self.controller_work_dir}/venv/bin/python3"
        cmd_str = " ".join(command).replace("python3 ", f"{venv_python} ")
        job_uid = uuid.uuid4().hex[:8]
        log_file = f"{self.controller_work_dir}/launch_job_{job_uid}.log"

        # Redirect all output to a log file to prevent SSM session flooding.
        command = [
            f"cd {self.controller_work_dir}",
            f"{cmd_str} > {log_file} 2>&1",
        ]
        try:
            self.run(command, timeout_in_min)
        except subprocess.CalledProcessError as e:
            try:
                stdout_content = self.download_remote_file(log_file)
                self.logger.error(f"launch_job failed. Remote log output:\n{stdout_content}")
            except Exception as log_err:
                self.logger.error(f"launch_job failed and could not retrieve remote log: {log_err}")
            raise

        # Transfer the log file back via S3 and return as CompletedProcess
        stdout_content = self.download_remote_file(log_file)
        self.logger.info(f"launch_job output (first 3000 chars): {stdout_content[:3000]}")

        return subprocess.CompletedProcess(args=cmd_str, returncode=0, stdout=stdout_content, stderr="")

    def run(self, command: List[str], timeout_in_min: int = 5):
        command = [cmd.replace(str(get_project_root()), self.controller_work_dir) for cmd in command]

        self.logger.info(f"Executing command: {command}")

        # AWS-StartInteractiveCommand hangs indefinitely when the inner command
        # exits non-zero. Work around this by always exiting 0 from bash and
        # embedding the real exit code in stdout for the caller to check.
        inner_cmd = " && ".join(command)
        cmd_str = f'{inner_cmd}; CMD_EXIT=$?; echo "SSM_CMD_EXIT=$CMD_EXIT"; exit 0'

        bash_wrapped = f"/bin/bash -c {shlex.quote(cmd_str)}"

        result = self.__ssm_execute([bash_wrapped], timeout_in_min)

        # Parse the real exit code from stdout
        found_exit_code = False
        if result and result.stdout:
            for line in reversed(result.stdout.strip().split("\n")):
                line = line.strip()
                if line.startswith("SSM_CMD_EXIT="):
                    found_exit_code = True
                    try:
                        exit_code = int(line.split("=", 1)[1])
                    except (ValueError, IndexError):
                        break
                    if exit_code != 0:
                        self.logger.error(f"Remote command failed with exit code {exit_code}")
                        self.logger.error(f"STDOUT: {result.stdout[:2000]}")
                        raise subprocess.CalledProcessError(
                            exit_code, inner_cmd, output=result.stdout, stderr=result.stderr
                        )
                    break

        if not found_exit_code:
            self.logger.error(
                "SSM session terminated before command completed (no exit code marker found). "
                "This typically happens when the session drops due to output flooding or timeout."
            )
            self.logger.error(f"STDOUT: {result.stdout[:2000] if result and result.stdout else 'None'}")
            raise subprocess.CalledProcessError(
                1,
                inner_cmd,
                output=result.stdout if result else "",
                stderr=result.stderr if result else "",
            )

        return result

    def _refresh_credentials_if_needed(self):
        """Re-assume role if credentials are near expiry."""
        if not self._assume_role_arn or not self._credentials_expiry:
            return
        now = datetime.datetime.now(datetime.timezone.utc)
        if self._credentials_expiry - now > datetime.timedelta(minutes=BaseLauncher.REFRESH_THRESHOLD_MINUTES):
            return

        creds, self._credentials_expiry, self.boto_session = BaseLauncher.assume_role_credentials(
            role_arn=self._assume_role_arn,
            session_name="slurm-validation-refresh",
            logger=self.logger,
        )
        self.process_env.update(
            {
                "AWS_ACCESS_KEY_ID": creds["AccessKeyId"],
                "AWS_SECRET_ACCESS_KEY": creds["SecretAccessKey"],
                "AWS_SESSION_TOKEN": creds["SessionToken"],
            }
        )
        self.s3_client = self.boto_session.client("s3")

    def __ssm_execute(self, command: List[str], timeout_in_min: int = 5):
        self._refresh_credentials_if_needed()
        parameters = json.dumps({"command": [" ".join(command)]})

        ssm_command = [
            "aws",
            "ssm",
            "start-session",
            "--region",
            self.region,
            "--target",
            self.target_id,
            "--document-name",
            "AWS-StartInteractiveCommand",
            "--parameters",
            parameters,
        ]
        self.logger.debug(f"Executing ssm command: {ssm_command}")
        try:
            process = subprocess.run(
                ssm_command,
                capture_output=True,
                text=True,
                check=True,
                timeout=timeout_in_min * 60,
                env=self.process_env,
            )
            self.logger.info(f"Process output: {process.stdout[:3000]}")
            return process
        except subprocess.TimeoutExpired as e:
            self.logger.error(f"SSM session timed out after {timeout_in_min} minutes")
            self.logger.error(f"Partial STDOUT: {e.stdout[:2000] if e.stdout else 'None'}")
            raise
        except subprocess.CalledProcessError as e:
            self.logger.error(f"Command failed with error: {e.stderr}")
            raise

    def cleanup(self):
        self.logger.info("Cleaning up artifacts")
        self._clean_remote_dir()
        self._clean_s3_artifacts()
        self._clean_local_dir()

    def _clean_remote_dir(self):
        try:
            self.run([f"rm -rf {self.controller_work_dir}"])
        except Exception as e:
            self.logger.warning(f"Failed to clean remote working directory: {self.controller_work_dir}: {e}")

    def __del__(self):
        self.cleanup()

    def _setup_workdir(self):
        try:
            self.logger.info(f"Setting up work directory in target: {self.controller_work_dir}")
            self.run([f"mkdir -p {self.controller_work_dir}"])
            self.__sync_repository()

            py_ver_cmd = "python3 -c \"import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')\""
            venv_pkg_cmd = (
                f"PY_VER=$({py_ver_cmd}) && "
                f"dpkg -l | grep -q python${{PY_VER}}-venv || apt install -y python${{PY_VER}}-venv"
            )

            # Create venv and install dependencies using the venv's pip directly
            self.run(
                [
                    venv_pkg_cmd,
                    f"python3 -m venv {self.controller_work_dir}/venv --copies",
                    f"{self.controller_work_dir}/venv/bin/pip3 install -r {self.controller_work_dir}/requirements.txt > {self.controller_work_dir}/pip_install.log 2>&1",
                ]
            )

            # Verify critical packages are installed in the venv
            self.run(
                [
                    f"{self.controller_work_dir}/venv/bin/python3 -c 'import omegaconf; import hydra; print(f\"omegaconf={{omegaconf.__version__}}, hydra={{hydra.__version__}}\")'",
                ]
            )
            self.logger.info("Remote environment setup completed successfully")

        except Exception as e:
            self.logger.error(f"Setup failed: {e}")
            # Dump full pip install log on failure for debugging
            try:
                self.run([f"tail -5 {self.controller_work_dir}/pip_install.log 2>/dev/null || echo 'No pip log'"])
            except Exception:
                pass
            self.cleanup()
            raise e

    def __sync_repository(self):
        self.logger.info("Syncing hyperpod recipes repository to slurm target")

        tarball = self.__create_repo_tarball()

        s3_key = f"{self.s3_artifact_key_prefix}/hyperpod-recipes.tar.gz"

        self.s3_client.upload_file(tarball, self.s3_artifact_bucket, s3_key)

        self.logger.info(f"Successfully uploaded to at s3://{self.s3_artifact_bucket}/{s3_key}")

        setup_commands = [
            f"aws s3 cp s3://{self.s3_artifact_bucket}/{s3_key} {self.controller_work_dir}/repo.tar.gz --quiet",
            f"tar -xzf {self.controller_work_dir}/repo.tar.gz -C {self.controller_work_dir}",
            f"rm {self.controller_work_dir}/repo.tar.gz",
        ]
        self.run(setup_commands)

        self.logger.info(f"Successfully copied repository to controller path: {self.controller_work_dir}")

    def __create_repo_tarball(self):
        repo_root = get_project_root()
        tarball = f"{self.local_work_dir}/hyperpod-recipes.tar.gz"

        self.logger.info(f"Creating repo tarball at {tarball}")

        # Create tarball
        with open(os.path.join(repo_root, ".gitignore"), "r") as f:
            spec = pathspec.PathSpec.from_lines("gitignore", f)

        def exclude_filter(tarinfo):
            rel_path = tarinfo.name
            if spec.match_file(rel_path):
                return None
            return tarinfo

        with tarfile.open(tarball, "w:gz") as tar:
            tar.add(repo_root, arcname=".", filter=exclude_filter)

        return tarball

    def _validate_platform_auth(self):
        # Round-trips to slurmctld but prints nothing: the SSM interactive session drops
        # partway through larger outputs, and a full `squeue` of a backlogged queue
        # (2026-11-12: ~24 pending jobs) is enough to lose the exit-code marker.
        self.logger.info("Validating connection to slurm cluster controller")
        self.run(["squeue --noheader --format=%i > /dev/null"])

    def _clean_local_dir(self):
        """Clean up local artifacts"""
        if not os.path.exists(self.local_work_dir):
            return
        for item in os.listdir(self.local_work_dir):
            path = os.path.join(self.local_work_dir, item)
            if os.path.isfile(path):
                os.remove(path)
            elif os.path.isdir(path):
                shutil.rmtree(path)

    def _clean_s3_artifacts(self):
        try:
            self.logger.info(f"Cleaning up s3 artifacts: s3://{self.s3_artifact_bucket}/{self.s3_artifact_key_prefix}")

            # List all objects with this prefix
            paginator = self.s3_client.get_paginator("list_objects_v2")
            pages = paginator.paginate(Bucket=self.s3_artifact_bucket, Prefix=self.s3_artifact_key_prefix)

            objects_to_delete = []
            for page in pages:
                if "Contents" in page:
                    objects_to_delete.extend([{"Key": obj["Key"]} for obj in page["Contents"]])

            # Delete all objects
            if objects_to_delete:
                self.s3_client.delete_objects(Bucket=self.s3_artifact_bucket, Delete={"Objects": objects_to_delete})
                self.logger.info(f"Deleted {len(objects_to_delete)} objects from S3")
        except Exception as e:
            self.logger.warning(f"S3 cleanup failed: {e}")
