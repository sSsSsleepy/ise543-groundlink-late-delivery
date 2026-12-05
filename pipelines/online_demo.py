"""Send real prediction-batch records to the deployed endpoint and store the evidence for the report."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))).replace("\\", "/").rstrip("/") + "/"
import json
import pandas as pd
from google.cloud import aiplatform

from gcp_config import BUCKET, PROJECT, REGION

aiplatform.init(project=PROJECT, location=REGION)
ep = aiplatform.Endpoint.list(filter='display_name="groundlink-late-delivery-endpoint"')[0]
raw = BUCKET + "/data/raw/"
df = pd.read_csv(raw + "shipment_summary_predict.csv").merge(pd.read_csv(raw + "dispatch_conditions_predict.csv"), on="ShipmentID")
sc = pd.read_csv(ROOT + "out/submission/scored_with_probabilities.csv").sort_values("late_probability")
ids = ["SHP0002892", "SHP0085403", "SHP0025911"] + sc.ShipmentID.tail(1).tolist() + sc[sc.late_probability.between(0.45, 0.55)].ShipmentID.head(1).tolist()
inst = json.loads(df.set_index("ShipmentID").loc[ids].reset_index().to_json(orient="records"))
resp = ep.predict(instances=inst)
batch = pd.read_csv(BUCKET + "/predictions/late_delivery_predictions.csv").set_index("ShipmentID")
rows = []
for p in resp.predictions:
    rows.append({"ShipmentID": p["ShipmentID"], "late_probability": p["late_probability"], "LateDeliveryPrediction": int(p["LateDeliveryPrediction"]), "expected_transit_hours": p["expected_transit_hours"],
                 "threshold": p["threshold"], "batch_file_prediction": int(batch.loc[p["ShipmentID"], "LateDeliveryPrediction"]) if p["ShipmentID"] in batch.index else None})
out = {"endpoint": ep.resource_name, "deployed_model_id": resp.deployed_model_id, "model_version_id": resp.model_version_id, "n_instances": len(inst),
       "request": json.dumps({"instances": [inst[0], "... 4 more shipments ..."]}, indent=1), "response": json.dumps({"predictions": resp.predictions, "deployedModelId": resp.deployed_model_id}, indent=1), "rows": rows}
res_path = ROOT + "out/pipeline_results.json"
R = json.load(open(res_path)); R["online_demo"] = out; json.dump(R, open(res_path, "w"), indent=1, default=str)
print(json.dumps(rows, indent=1))
print("endpoint:", ep.resource_name)
