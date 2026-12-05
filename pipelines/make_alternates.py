"""Alternative submission files from the scored batch (same model, different cut-offs / header spelling)."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))).replace("\\", "/").rstrip("/") + "/"
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, ROOT + "src")
from groundlink.evaluate import expected_f1_threshold
scored_uri = sys.argv[1]
out = ROOT + "out/submission/"; os.makedirs(out, exist_ok=True)
s = pd.read_parquet(scored_uri)
p = s.late_probability.to_numpy()
thr, ef1, share = expected_f1_threshold(p)
from gcp_config import BUCKET
main = pd.read_csv(BUCKET + "/predictions/late_delivery_predictions.csv")
assert (main.set_index("ShipmentID").LateDeliveryPrediction.reindex(s.ShipmentID).to_numpy() == (p >= thr).astype(int)).all()
main.to_csv(out + "late_delivery_predictions.csv", index=False)
main.rename(columns={"LateDeliveryPrediction": "LateDeliveryPredictions"}).to_csv(out + "late_delivery_predictions_header_with_s.csv", index=False)
rows = [{"file": "late_delivery_predictions.csv", "cut_off": thr, "flagged_share": share, "flagged": int((p >= thr).sum()), "expected_f1": ef1}]
o = np.argsort(-p, kind="stable")
cs = np.cumsum(p[o])
for sh in (0.26, 0.28, 0.30, 0.34, 0.36, 0.38):
    k = int(round(sh * len(p)))
    y = np.zeros(len(p), dtype=int); y[o[:k]] = 1
    name = "alt_flag_%02dpct.csv" % int(sh * 100)
    pd.DataFrame({"ShipmentID": s.ShipmentID, "LateDeliveryPrediction": y}).to_csv(out + name, index=False)
    rows.append({"file": name, "cut_off": float(p[o][k - 1]), "flagged_share": k / len(p), "flagged": k, "expected_f1": float(2 * cs[k - 1] / (k + p.sum()))})
s[["ShipmentID", "late_probability", "expected_transit_hours", "planned_transit_hours", "LateDeliveryPrediction"]].to_csv(out + "scored_with_probabilities.csv", index=False)
t = pd.DataFrame(rows).sort_values("flagged_share"); t.to_csv(out + "alternates_index.csv", index=False)
print(t.round(4).to_string(index=False))
