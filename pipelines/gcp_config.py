"""Google Cloud settings shared by the pipeline definitions and the helper scripts in this folder.

The defaults are the project in which the runs documented in the report were executed. To run the
pipelines in another project, set the environment variables below before calling pipelines.py
(see "Run on Google Cloud" in the README).
"""
import os

PROJECT = os.environ.get("GL_PROJECT", "famous-smithy-516610-j1")
PROJECT_NUMBER = os.environ.get("GL_PROJECT_NUMBER", "370725994330")
REGION = os.environ.get("GL_REGION", "us-central1")
BUCKET = os.environ.get("GL_BUCKET", f"gs://ise543-groundlink-{PROJECT_NUMBER}").rstrip("/")
IMAGE = os.environ.get("GL_IMAGE", f"{REGION}-docker.pkg.dev/{PROJECT}/groundlink/late-delivery:1.0.0")
SERVICE_ACCOUNT = os.environ.get("GL_SERVICE_ACCOUNT", f"{PROJECT_NUMBER}-compute@developer.gserviceaccount.com")

MODEL_NAME = "groundlink-late-delivery"
ENDPOINT_NAME = "groundlink-late-delivery-endpoint"
EXPERIMENT_NAME = "groundlink-late-delivery"
