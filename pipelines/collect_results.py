"""Collect run evidence from Vertex AI for the report: pipeline runs, artifacts, metrics, model, endpoint, predictions."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))).replace("\\", "/").rstrip("/") + "/"
import json, sys
import pandas as pd
from google.cloud import aiplatform, storage

import gcp_config

PROJECT, REGION, BUCKET = gcp_config.PROJECT, gcp_config.REGION, gcp_config.BUCKET[5:]   # bucket name without gs://
aiplatform.init(project=PROJECT, location=REGION)
train_id, infer_id = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
out = {"project": PROJECT, "region": REGION, "bucket": "gs://" + BUCKET}


def run_info(job_id):
    job = aiplatform.PipelineJob.get(job_id)
    r = job.gca_resource
    info = {"name": job_id, "resource_name": job.resource_name, "state": r.state.name, "create_time": str(r.create_time), "start_time": str(r.start_time), "end_time": str(r.end_time),
            "minutes": round((r.end_time - r.start_time).total_seconds() / 60, 1) if r.end_time and r.start_time else None,
            "console": "https://console.cloud.google.com/vertex-ai/locations/%s/pipelines/runs/%s?project=%s" % (REGION, job_id, PROJECT), "tasks": [], "artifacts": {}}
    for t in sorted(r.job_detail.task_details, key=lambda t: t.create_time):
        dur = (t.end_time - t.start_time).total_seconds() if t.end_time and t.start_time else None
        if t.task_name != job_id:
            info["tasks"].append({"task": t.task_name, "state": t.state.name, "seconds": dur})
        for oname, olist in t.outputs.items():
            for a in olist.artifacts:
                md = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in dict(a.metadata).items()} if a.metadata else {}
                info["artifacts"]["%s.%s" % (t.task_name, oname)] = {"uri": a.uri, "type": a.schema_title, "metadata": md}
    return info


out["training_run"] = run_info(train_id)
if infer_id:
    out["inference_run"] = run_info(infer_id)
# model + endpoint
models = aiplatform.Model.list(filter='display_name="groundlink-late-delivery"')
if models:
    m = models[0]
    out["model"] = {"resource_name": m.resource_name, "versioned": m.versioned_resource_name, "version_id": m.version_id, "display_name": m.display_name, "artifact_uri": m.uri,
                    "container": m.container_spec.image_uri if m.container_spec else None, "create_time": str(m.create_time), "versions": [v.version_id for v in m.versioning_registry.list_versions()]}
    client = storage.Client()
    pre = m.uri[5:].split("/", 1)[1].rstrip("/") + "/"
    out["model"]["files"] = [{"name": b.name.split("/")[-1], "bytes": b.size} for b in client.list_blobs(BUCKET, prefix=pre)]
    meta = json.loads(client.bucket(BUCKET).blob(pre + "metadata.json").download_as_text())
    out["bundle_metadata"] = meta
    out["stack"], out["noise"], out["fixed_threshold"] = meta["stack"], meta["delay_hours_model"]["noise"], meta["fixed_threshold"]
eps = aiplatform.Endpoint.list(filter='display_name="groundlink-late-delivery-endpoint"')
if eps:
    e = eps[0]
    out["endpoint"] = {"resource_name": e.resource_name, "id": e.name, "display_name": e.display_name,
                       "predict_uri": "https://%s-aiplatform.googleapis.com/v1/%s:predict" % (REGION, e.resource_name),
                       "deployed_models": [{"id": d.id, "model": d.model, "model_version_id": d.model_version_id, "machine_type": d.dedicated_resources.machine_spec.machine_type, "display_name": d.display_name, "create_time": str(d.create_time)} for d in e.list_models()]}
if infer_id:
    df = pd.read_csv("gs://%s/predictions/late_delivery_predictions.csv" % BUCKET)
    out["batch"] = {"uri": "gs://%s/predictions/late_delivery_predictions.csv" % BUCKET, "rows": int(len(df)), "columns": list(df.columns), "unique_ids": int(df.ShipmentID.nunique()),
                    "predicted_late": int(df.LateDeliveryPrediction.sum()), "predicted_late_share": float(df.LateDeliveryPrediction.mean()), "head": df.head(8).to_dict("records")}
json.dump(out, open(ROOT + "out/pipeline_results.json", "w"), indent=1, default=str)
print(json.dumps({k: (v if k in ("project", "region", "bucket") else "...") for k, v in out.items()}))
print("training:", out["training_run"]["state"], out["training_run"]["minutes"], "min;", [(t["task"], t["state"], t["seconds"]) for t in out["training_run"]["tasks"]])
