"""Shared loader for probe scripts: join, clean categories, group-impute dispatch conditions."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))).replace("\\", "/").rstrip("/") + "/"
import numpy as np
import pandas as pd

D = ROOT + "data/raw/"
CATS = ["OriginDCID", "DestinationRegion", "DestinationType", "RouteID", "CarrierID", "CarrierType", "ServiceLevel", "ProductCategory", "ForecastWeatherSeverity"]
GROUP_IMPUTE = {
    "DCUtilizationPct": ["date", "OriginDCID"],
    "CarrierCapacityUtilizationPct": ["date", "CarrierID"],
    "RouteTrafficIndex": ["date", "RouteID"],
    "ForecastPrecipitationMm": ["date", "RouteID"],
    "ForecastTemperatureC": ["date", "DestinationRegion"],
}


def load(impute=True):
    st = pd.read_csv(D + "shipment_summary_train.csv")
    dt = pd.read_csv(D + "dispatch_conditions_train.csv")
    sp = pd.read_csv(D + "shipment_summary_predict.csv")
    dp = pd.read_csv(D + "dispatch_conditions_predict.csv")
    tr = st.merge(dt, on="ShipmentID", validate="one_to_one")
    te = sp.merge(dp, on="ShipmentID", validate="one_to_one")
    tr["is_train"] = 1
    te["is_train"] = 0
    df = pd.concat([tr, te], ignore_index=True)
    for c in ["ScheduledDispatchDateTime", "PromisedDeliveryDateTime", "ActualDeliveryDateTime"]:
        df[c] = pd.to_datetime(df[c], utc=True, format="mixed").dt.tz_localize(None)
    for c in CATS:
        df[c] = df[c].str.strip()
    for c in ["DestinationType", "ProductCategory"]:
        df[c] = df[c].str.title()
    df["date"] = df.ScheduledDispatchDateTime.dt.floor("D")
    df["hour"] = df.ScheduledDispatchDateTime.dt.hour + df.ScheduledDispatchDateTime.dt.minute / 60
    df["dow"] = df.ScheduledDispatchDateTime.dt.day_of_week
    df["actual_h"] = (df.ActualDeliveryDateTime - df.ScheduledDispatchDateTime).dt.total_seconds() / 3600
    df["delay_h"] = df.actual_h - df.PlannedTransitHours
    df["ratio"] = df.actual_h / df.PlannedTransitHours
    if impute:
        for c, g in GROUP_IMPUTE.items():
            df[c + "_was_na"] = df[c].isna().astype(int)
            df[c] = df[c].fillna(df.groupby(g)[c].transform("first"))
    return df


def best_f1(y, p):
    """Best F1 over all thresholds; returns (f1, threshold, share predicted positive)."""
    o = np.argsort(-p)
    ys = np.asarray(y)[o]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    f1 = 2 * tp / (k + ys.sum())
    i = int(np.argmax(f1))
    return float(f1[i]), float(np.asarray(p)[o][i]), float((i + 1) / len(ys))
