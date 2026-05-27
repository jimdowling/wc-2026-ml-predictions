"""Register the WC2026 batch-inference pipeline as a Hopsworks PYTHON job.

The job runs batch_inference_wc2026.py inside the built-in
pandas-training-pipeline environment, which is job-compatible and already ships
the exact stack the pipeline needs (xgboost 3.2.0, scikit-learn 1.8.0, joblib,
pandas, hopsworks).  The app environment (wc2026-app-env) cannot be used here:
its base image is an APP image, which Hopsworks rejects for PYTHON jobs.

Run this once to create/update the job.  Then operate it with:
    hops job run wc2026-batch-inference --wait
    hops job schedule wc2026-batch-inference "0 0 6 * * ?"   # daily 06:00 UTC
"""
import hopsworks

JOB_NAME = "wc2026-batch-inference"
APP_PATH = "Users/meb10000/batch_inference_wc2026.py"
ENV_NAME = "pandas-training-pipeline"


def main():
    project = hopsworks.login()
    job_api = project.get_job_api()

    config = job_api.get_configuration("PYTHON")
    config["appPath"] = APP_PATH
    config["environmentName"] = ENV_NAME
    config["resourceConfig"]["cores"] = 1
    config["resourceConfig"]["memory"] = 2048      # MB — modest, avoids QUEUED
    config["resourceConfig"]["gpus"] = 0

    job = job_api.create_job(JOB_NAME, config)
    print(f"✓ Job '{JOB_NAME}' registered (env={ENV_NAME}, 1 core / 2048 MB).")
    print(f"  appPath: {APP_PATH}")
    print("  Run it:      hops job run wc2026-batch-inference --wait")
    print("  Schedule it: hops job schedule wc2026-batch-inference \"0 0 6 * * ?\"")


if __name__ == "__main__":
    main()
