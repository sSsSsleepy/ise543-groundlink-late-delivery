"""Assemble the image build context in docker/context: Dockerfile, requirements.txt and the groundlink package.

    python docker/make_context.py
    gcloud builds submit docker/context --tag REGION-docker.pkg.dev/PROJECT/groundlink/late-delivery:1.0.0
"""
import os
import shutil

here = os.path.dirname(os.path.abspath(__file__))
context = os.path.join(here, "context")
shutil.rmtree(context, ignore_errors=True)
os.makedirs(context)
for name in ("Dockerfile", "requirements.txt"):
    shutil.copy(os.path.join(here, name), context)
shutil.copytree(os.path.join(here, "..", "src", "groundlink"), os.path.join(context, "groundlink"), ignore=shutil.ignore_patterns("__pycache__"))
print("build context ready:", context)
