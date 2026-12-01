import logging
import os
import re
import subprocess
import time
from datetime import datetime, timedelta, timezone

from botocore.config import Config

from scripts.validations.validation_launchers.launcher_utils import (
    execute_pysdk_finetune,
)

from .base_launcher import BaseLauncher

try:
    import sagemaker
except ImportError:
    logging.warning(
        "Sagemaker module not found. Sagemaker-specific features will not be available. Please install sagemaker"
    )


# The validation account is shared with other pipelines and people, and the launcher's
# ListTrainingJobs / DescribeTrainingJob / log calls get throttled (2026-11-17: a p4d SFT case failed
# with "ThrottlingException ... ListTrainingJobs (reached max retries: 4)"). Back off and retry longer
# (max_attempts counts retries: 10 retries, 11 attempts).
_AWS_CLIENT_CONFIG = Config(retries={"mode": "adaptive", "max_attempts": 10})


class SageMakerJobsValidationLauncher(BaseLauncher):
    """SageMaker Training Jobs launcher"""

    def __init__(self, job_recorder, config):
        """
        Initialize smtj launcher.

        Args:
            job_recorder: Job recorder instance
            config: Configuration object
        """
        super().__init__(job_recorder, config)

        if config.platform == "PYSDK_FINETUNE":
            # PYSDK_FINETUNE calls PySDK trainers directly (no subprocess needed)
            self.sagemaker_session = None
            self.sagemaker_client = None
            self.logs_client = self.boto_session.client("logs", config=_AWS_CLIENT_CONFIG)
        else:
            self.sagemaker_client = self.boto_session.client("sagemaker", config=_AWS_CLIENT_CONFIG)
            # Share the client so the session's DescribeTrainingJob polling gets the same retries
            self.sagemaker_session = sagemaker.Session(
                boto_session=self.boto_session, sagemaker_client=self.sagemaker_client
            )
            self.logs_client = self.boto_session.client("logs", config=_AWS_CLIENT_CONFIG)

    def _refresh_session_if_needed(self):
        """Refresh credentials and rebuild sagemaker session/client if expiring soon."""
        if not self._assume_role_arn or not self._credentials_expiry:
            return

        now = datetime.now(timezone.utc)
        if (self._credentials_expiry - now) < timedelta(minutes=self.REFRESH_THRESHOLD_MINUTES):
            self._refresh_credentials_if_needed()
            if self.config.platform != "PYSDK_FINETUNE":
                self.sagemaker_client = self.boto_session.client("sagemaker", config=_AWS_CLIENT_CONFIG)
                self.sagemaker_session = sagemaker.Session(
                    boto_session=self.boto_session, sagemaker_client=self.sagemaker_client
                )
                self.logs_client = self.boto_session.client("logs", config=_AWS_CLIENT_CONFIG)

    def launch_job(self, recipe) -> bool:
        """Launch a single job and return True if successful, False otherwise"""
        if self.config.platform == "PYSDK_FINETUNE":
            return self._launch_pysdk_finetune_job(recipe)

        run_info = self._prepare_job(recipe)

        launch_command = self._build_command(run_info)
        try:
            # Capture bash output after submitting the job
            # Join command and use shell=True to handle special chars (hyphens) in Hydra overrides
            cmd_str = " ".join(launch_command)
            launch_output = subprocess.run(
                cmd_str, capture_output=True, text=True, check=True, shell=True, env=self.aws_env
            )
        except subprocess.CalledProcessError as e:
            logging.error(f"Launcher script '{recipe}' failed because of :- {e.stderr}")
            self.job_recorder.update_job(
                input_filename=recipe, status="Failed", output_log="Job failed. Error msg printed to cli"
            )
            return False
        except Exception as e:
            logging.error(f"Error launching job for recipe '{recipe}': {e}")
            self.job_recorder.update_job(
                input_filename=recipe, status="Failed", output_log="Job failed. Error msg printed to cli"
            )
            return False

        logging.info(f"Launch output for recipe '{recipe}' :- {launch_output.stdout}")
        launch_stdout = launch_output.stdout.split("\n")

        training_job_name, output_folder_path, status = self._parse_output(launch_stdout)

        if training_job_name == "" or status in ["Failed", "Stopped"]:
            self.job_recorder.update_job(input_filename=recipe, status=status, output_log=launch_output.stdout)
            return False
        return self._monitor_job(recipe, training_job_name, output_folder_path)

    def _launch_pysdk_finetune_job(self, recipe) -> bool:
        """Launch a PYSDK_FINETUNE job"""
        try:
            run_info = self._prepare_job(recipe)
            training_job = execute_pysdk_finetune(self.config, run_info)

            job_name = training_job.training_job_name
            logging.info(f"PYSDK_FINETUNE job submitted for '{recipe}': {job_name}")

            self.job_recorder.update_job(
                input_filename=recipe,
                status="Submitted",
                output_log=f"PYSDK_FINETUNE job submitted. training_job_name: {job_name}",
            )
            return True

        except Exception as e:
            logging.error(f"Error launching PYSDK_FINETUNE job for recipe '{recipe}': {e}")
            self.job_recorder.update_job(input_filename=recipe, status="Failed", output_log=str(e))
            return False

    def _parse_output(self, launch_stdout):
        job_name = ""
        training_job_name = ""

        for line in launch_stdout:
            match = re.search(r"Job (.*?) submission file created at '(.*?)'", line)
            if match:
                job_name = match.group(1)
                output_folder_path = os.path.dirname(match.group(2))
                break

        # truncate to fit sagemakers limits
        if len(job_name) > 39:
            job_name = job_name[:39]

        time.sleep(30)  # Wait for a while to ensure the training job is created
        results_dict = self.sagemaker_client.list_training_jobs(NameContains=f"{job_name}")
        if results_dict["TrainingJobSummaries"] == []:
            logging.error(f"No training jobs found with name containing '{job_name}'")
            return "", output_folder_path, "Failed"
        print("results_dict", results_dict)
        training_job_name = results_dict["TrainingJobSummaries"][0]["TrainingJobName"]
        status = results_dict["TrainingJobSummaries"][0]["TrainingJobStatus"]

        return training_job_name, output_folder_path, status

    def _monitor_job(self, recipe, training_job_name, output_folder_path):
        """Wait for the job to complete 5 epochs"""

        job_successful = False
        output_log_cloudwatch = f"Check cloudwatch logs at /aws/sagemaker/TrainingJobs/{training_job_name}"
        tokens_per_sec = None
        try:
            while True:
                time.sleep(300)  # Wait before next check
                self._refresh_session_if_needed()
                status = self.sagemaker_session.describe_training_job(training_job_name)
                current_status = status["TrainingJobStatus"]
                secondary_status = status["SecondaryStatus"]

                logging.info(
                    f"Job {training_job_name}: Primary job status is: {current_status}, secondary job status is {secondary_status}"
                )

                if current_status in ["Failed", "Stopped"]:
                    break
                elif current_status in ["InProgress", "Completed"]:
                    if secondary_status in ["Training"]:
                        continue
                    elif current_status == "Completed":
                        job_successful = True
                        break
                time.sleep(120)  # Wait before next check
        except Exception as e:
            if hasattr(e, "stderr"):
                logging.error(f"Error waiting for job to complete: {e.stderr}")
            else:
                logging.error(f"Error waiting for job to complete: {e}")

        if job_successful:
            # Check if we should compute throughput for this recipe
            if self._should_compute_throughput(recipe):
                # Extract throughput data from CloudWatch logs
                # Returns: float (throughput), "invalid" (if status field is invalid), or None
                tokens_per_sec = self.get_job_throughput_from_cloudwatch(training_job_name, recipe)

                # If calculate_throughput_from_logs returns "invalid" (from status field), mark as failed
                if tokens_per_sec == "invalid":
                    logging.warning(f"Job {training_job_name} has invalid throughput status")
                    self.job_recorder.update_job(
                        input_filename=recipe,
                        output_path=output_folder_path,
                        status="Failed",
                        output_log=f"{output_log_cloudwatch} - Throughput status is invalid",
                        tokens_throughput=tokens_per_sec,
                    )
                    return True

                # Record the job as complete with throughput data
                self.job_recorder.update_job(
                    input_filename=recipe,
                    output_path=output_folder_path,
                    status="Complete",
                    output_log=output_log_cloudwatch,
                    tokens_throughput=tokens_per_sec,
                )
            else:
                # Skip throughput computation - mark as success based on job completion
                logging.info(
                    f"Skipping throughput computation for recipe {recipe} - not in keywords_to_compute_throughput_for"
                )
                self.job_recorder.update_job(
                    input_filename=recipe,
                    output_path=output_folder_path,
                    status="Complete",
                    output_log=output_log_cloudwatch,
                    tokens_throughput="N/A (throughput not computed for this recipe type)",
                )
        else:
            self.job_recorder.update_job(
                input_filename=recipe, output_path=output_folder_path, status="Failed", output_log=output_log_cloudwatch
            )
        return True

    def _validate_logs(self, training_job_name, threshold=5):
        log_group = f"/aws/sagemaker/TrainingJobs"
        epoch_count = 0
        response = self.logs_client.filter_log_events(
            logGroupName=log_group,
            logStreamNamePrefix=training_job_name,
            startTime=int((time.time() - 900) * 1000),
            endTime=int(time.time() * 1000),
            filterPattern="step=",
        )
        for event in response["events"]:
            message = event["message"].lower()
            if "step=" in message:
                epoch_count += 1
        return epoch_count >= threshold

    def get_job_throughput_from_cloudwatch(self, training_job_name, recipe=None):
        """Extract throughput data from SageMaker CloudWatch logs"""
        log_group = f"/aws/sagemaker/TrainingJobs"

        try:
            # Get logs from the last 15 minutes (900 seconds)
            response = self.logs_client.filter_log_events(
                logGroupName=log_group,
                logStreamNamePrefix=training_job_name,
                startTime=int((time.time() - 900) * 1000),
                endTime=int(time.time() * 1000),
                filterPattern="",
            )

            # Collect all log messages
            all_logs = []
            for event in response["events"]:
                all_logs.append(event["message"])

            # Join all logs into a single string
            combined_logs = "\n".join(all_logs)

            # Use the new calculate_throughput_from_logs method
            tokens_per_sec = self.calculate_throughput_from_logs(combined_logs, training_job_name, True, recipe)

            if tokens_per_sec:
                self.logger.info(
                    f"Found throughput {tokens_per_sec} tokens/sec in CloudWatch logs for job {training_job_name}"
                )
                return tokens_per_sec
            else:
                self.logger.warning(f"No throughput data found in CloudWatch logs for job {training_job_name}")
                return None

        except Exception as e:
            self.logger.error(f"Error retrieving throughput from CloudWatch logs for job {training_job_name}: {e}")
            return None
