"""GroundLink late-delivery project: data integration, cleaning and feature engineering.

One code path serves the experiments, the Vertex AI training pipeline, the batch-inference
pipeline and the online endpoint:

    raw = integrate(shipments, conditions)          # join + validation
    clean = clean_records(raw)                      # types, category labels, timestamps
    art = fit_artifacts(clean)                      # fitted ONCE on training data
    X = build_features(clean, art)                  # pure transform, never refits
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ID = "ShipmentID"
TARGET = "LateDelivery"
CAT_COLS = ["OriginDCID", "DestinationRegion", "DestinationType", "RouteID", "CarrierID", "CarrierType",
            "ServiceLevel", "ProductCategory", "ForecastWeatherSeverity"]
TITLE_CASE = ["DestinationRegion", "DestinationType", "CarrierType", "ServiceLevel", "ProductCategory", "ForecastWeatherSeverity"]
UPPER_CASE = ["OriginDCID", "RouteID", "CarrierID"]
NUM_SHIP = ["PackageCount", "ShipmentWeightKg", "ShipmentVolumeM3", "DistanceKm", "PlannedTransferCount", "PlannedTransitHours"]
NUM_COND = ["DCUtilizationPct", "DCBacklogShipments", "CarrierCapacityUtilizationPct", "RouteTrafficIndex",
            "ForecastPrecipitationMm", "ForecastTemperatureC", "HolidayDemandPeriod"]
LEAKAGE = ["ActualDeliveryDateTime", TARGET]
SEV_RANK = {"Low": 0, "Moderate": 1, "Severe": 2}

# grain of every dispatch-condition snapshot (verified in EDA: constant within these groups)
SNAPSHOT_GRAIN = {
    "DCUtilizationPct": "OriginDCID",
    "DCBacklogShipments": "OriginDCID",
    "CarrierCapacityUtilizationPct": "CarrierID",
    "RouteTrafficIndex": "RouteID",
    "ForecastPrecipitationMm": "RouteID",
    "ForecastTemperatureC": "DestinationRegion",
}
# planned-transit formula recovered in EDA: plan_raw = (10 + 7*transfers + dest_add + km/68.02) * service_mult,
# PlannedTransitHours = plan_raw rounded up to the next 6-hour block
SERVICE_MULT = {"Economy": 1.23, "Standard": 1.0, "Expedited": 0.72}
DEST_ADD = {"Urban": 0.0, "Suburban": 2.0, "Rural": 6.0}
KM_PER_HOUR = 68.0


# ----------------------------------------------------------------------------------------------
# 1. integration
# ----------------------------------------------------------------------------------------------
def integrate(shipments: pd.DataFrame, conditions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One-to-one join on ShipmentID with validation counts."""
    rep = {
        "shipment_rows": int(len(shipments)),
        "condition_rows": int(len(conditions)),
        "shipment_duplicate_ids": int(shipments[ID].duplicated().sum()),
        "condition_duplicate_ids": int(conditions[ID].duplicated().sum()),
        "ids_only_in_shipments": int((~shipments[ID].isin(conditions[ID])).sum()),
        "ids_only_in_conditions": int((~conditions[ID].isin(shipments[ID])).sum()),
    }
    df = shipments.merge(conditions, on=ID, how="inner", validate="one_to_one")
    rep["joined_rows"] = int(len(df))
    return df, rep


# ----------------------------------------------------------------------------------------------
# 2. cleaning (stateless)
# ----------------------------------------------------------------------------------------------
def clean_records(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in CAT_COLS:
        s = df[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        df[c] = (s.str.title() if c in TITLE_CASE else s.str.upper()).astype(object)
    for c in ["ScheduledDispatchDateTime", "PromisedDeliveryDateTime", "ActualDeliveryDateTime"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], utc=True, format="mixed").dt.tz_localize(None)
    for c in NUM_SHIP + NUM_COND:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = df["ScheduledDispatchDateTime"].dt.floor("D").astype("datetime64[ns]")
    if "ActualDeliveryDateTime" in df.columns:
        df["actual_h"] = (df["ActualDeliveryDateTime"] - df["ScheduledDispatchDateTime"]).dt.total_seconds() / 3600.0
        df["ratio"] = df["actual_h"] / df["PlannedTransitHours"]
    return df


# ----------------------------------------------------------------------------------------------
# 3. daily snapshot tables (the dispatch-condition columns are start-of-day snapshots per entity)
# ----------------------------------------------------------------------------------------------
def daily_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Collapse shipment rows to one row per (date, entity) for each snapshot family."""
    dc = df.groupby(["date", "OriginDCID"], as_index=False).agg(
        DCUtilizationPct=("DCUtilizationPct", "first"), DCBacklogShipments=("DCBacklogShipments", "first"), dc_n=(ID, "size"))
    car = df.groupby(["date", "CarrierID"], as_index=False).agg(
        CarrierCapacityUtilizationPct=("CarrierCapacityUtilizationPct", "first"), car_n=(ID, "size"))
    route = df.groupby(["date", "RouteID"], as_index=False).agg(
        RouteTrafficIndex=("RouteTrafficIndex", "first"), ForecastPrecipitationMm=("ForecastPrecipitationMm", "first"),
        ForecastWeatherSeverity=("ForecastWeatherSeverity", "first"), OriginDCID=("OriginDCID", "first"),
        DestinationRegion=("DestinationRegion", "first"), route_n=(ID, "size"))
    region = df.groupby(["date", "DestinationRegion"], as_index=False).agg(ForecastTemperatureC=("ForecastTemperatureC", "first"))
    day = df.groupby("date", as_index=False).agg(HolidayDemandPeriod=("HolidayDemandPeriod", "first"), day_n=(ID, "size"))
    return {"dc": dc, "car": car, "route": route, "region": region, "day": day}


def _merge_tables(old: dict[str, pd.DataFrame] | None, new: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Stack stored history tables with the tables of the batch being transformed (batch rows win)."""
    if not old:
        return new
    keys = {"dc": ["date", "OriginDCID"], "car": ["date", "CarrierID"], "route": ["date", "RouteID"], "region": ["date", "DestinationRegion"], "day": ["date"]}
    out = {}
    for k, kk in keys.items():
        out[k] = pd.concat([old[k], new[k]], ignore_index=True).drop_duplicates(kk, keep="last").sort_values(kk).reset_index(drop=True)
    return out


def _calendar(wide: pd.DataFrame) -> pd.DataFrame:
    idx = pd.date_range(wide.index.min(), wide.index.max(), freq="D").astype("datetime64[ns]")
    wide.index = wide.index.astype("datetime64[ns]")
    return wide.reindex(idx)


def _long(wide: pd.DataFrame, key: str, name: str) -> pd.Series:
    s = wide.stack(future_stack=True).rename(name)
    s.index.names = ["date", key]
    return s


def _interp_entity(tab: pd.DataFrame, key: str, col: str) -> pd.Series:
    """Linear interpolation over calendar days within one entity's daily series (edges: nearest value)."""
    wide = _calendar(tab.pivot(index="date", columns=key, values=col).astype("float64"))
    wide = wide.interpolate(method="time", limit_direction="both")
    return _long(wide, key, col)


def complete_tables(tables: dict[str, pd.DataFrame], home_region: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Fill missing start-of-day snapshots.

    Snapshots are missing for whole (date, entity) groups, so same-day rows cannot help.
    * regional precipitation / severity: the route value is max(origin-region, destination-region);
      intra-region routes expose the regional value itself, which rebuilds every missing route value exactly;
    * everything else: time interpolation along the entity's own daily series.
    """
    t = {k: v.copy() for k, v in tables.items()}
    route = t["route"]
    route["home"] = route["OriginDCID"].map(home_region)
    route["sev_rank"] = route["ForecastWeatherSeverity"].map(SEV_RANK)
    # regional values = minimum over every observed route touching the region (each observation is an upper bound)
    a = route[["date", "home", "ForecastPrecipitationMm", "sev_rank"]].rename(columns={"home": "region"})
    b = route[["date", "DestinationRegion", "ForecastPrecipitationMm", "sev_rank"]].rename(columns={"DestinationRegion": "region"})
    reg = pd.concat([a, b]).groupby(["date", "region"], as_index=False).agg(precip_reg=("ForecastPrecipitationMm", "min"), sev_reg=("sev_rank", "min"))
    region = t["region"].merge(reg.rename(columns={"region": "DestinationRegion"}), on=["date", "DestinationRegion"], how="outer")
    for c in ["ForecastTemperatureC", "precip_reg"]:
        filled = _interp_entity(region, "DestinationRegion", c).reset_index()
        region = region.drop(columns=c).merge(filled, on=["date", "DestinationRegion"], how="left")
    region["sev_reg"] = region.groupby("DestinationRegion")["sev_reg"].transform(lambda s: s.ffill().bfill())
    t["region"] = region
    ro = region.rename(columns={"DestinationRegion": "home", "precip_reg": "precip_o", "sev_reg": "sev_o", "ForecastTemperatureC": "temp_o"})
    rd = region.rename(columns={"precip_reg": "precip_d", "sev_reg": "sev_d"})[["date", "DestinationRegion", "precip_d", "sev_d"]]
    route = route.merge(ro[["date", "home", "precip_o", "sev_o", "temp_o"]], on=["date", "home"], how="left").merge(rd, on=["date", "DestinationRegion"], how="left")
    route["ForecastPrecipitationMm"] = route["ForecastPrecipitationMm"].fillna(route[["precip_o", "precip_d"]].max(axis=1))
    tr = _interp_entity(route, "RouteID", "RouteTrafficIndex").reset_index()
    route = route.drop(columns="RouteTrafficIndex").merge(tr, on=["date", "RouteID"], how="left")
    t["route"] = route
    dc = t["dc"]
    for c in ["DCUtilizationPct", "DCBacklogShipments"]:
        f = _interp_entity(dc, "OriginDCID", c).reset_index()
        dc = dc.drop(columns=c).merge(f, on=["date", "OriginDCID"], how="outer")
    t["dc"] = dc
    car = t["car"]
    f = _interp_entity(car, "CarrierID", "CarrierCapacityUtilizationPct").reset_index()
    t["car"] = car.drop(columns="CarrierCapacityUtilizationPct").merge(f, on=["date", "CarrierID"], how="outer")
    return t


def _lagged(tab: pd.DataFrame, key: str, col: str, prefix: str) -> pd.DataFrame:
    """Yesterday's value, day-over-day change and trailing 3/7-day means (all known at start of dispatch day)."""
    wide = _calendar(tab.pivot(index="date", columns=key, values=col).astype("float64"))
    parts = {
        f"{prefix}_lag1": wide.shift(1),
        f"{prefix}_d1": wide - wide.shift(1),
        f"{prefix}_ma3": wide.shift(1).rolling(3, min_periods=1).mean(),
        f"{prefix}_ma7": wide.shift(1).rolling(7, min_periods=1).mean(),
        f"{prefix}_vs7": wide - wide.shift(1).rolling(7, min_periods=1).mean(),
    }
    out = None
    for name, w in parts.items():
        s = _long(w, key, name)
        out = s.to_frame() if out is None else out.join(s, how="outer")
    return out.dropna(how="all").reset_index()


# ----------------------------------------------------------------------------------------------
# 4. artifacts (fitted on training data only)
# ----------------------------------------------------------------------------------------------
def fit_artifacts(train: pd.DataFrame) -> dict:
    """Everything the transform needs that is learned from data. `train` is the cleaned training frame."""
    art: dict = {}
    art["categories"] = {c: sorted(train[c].dropna().unique().tolist()) for c in CAT_COLS}
    # home region of each DC = destination region of its shortest lane
    med = train.groupby(["OriginDCID", "DestinationRegion"])["DistanceKm"].median().reset_index().sort_values("DistanceKm")
    art["home_region"] = med.groupby("OriginDCID")["DestinationRegion"].first().to_dict()
    art["carrier_type"] = train.groupby("CarrierID")["CarrierType"].agg(lambda s: s.mode().iat[0]).to_dict()
    # physical-measure imputation values
    dens = (train["ShipmentWeightKg"] / train["ShipmentVolumeM3"]).groupby(train["ProductCategory"]).median()
    art["density_by_product"] = dens.to_dict()
    art["weight_per_pkg_by_product"] = (train["ShipmentWeightKg"] / train["PackageCount"]).groupby(train["ProductCategory"]).median().to_dict()
    art["volume_per_pkg_by_product"] = (train["ShipmentVolumeM3"] / train["PackageCount"]).groupby(train["ProductCategory"]).median().to_dict()
    # fallbacks for snapshots when no neighbouring day exists (e.g. single-record online requests)
    art["fallback"] = {col: train.groupby(key)[col].median().to_dict() for col, key in SNAPSHOT_GRAIN.items()}
    art["global_median"] = {c: float(train[c].median()) for c in NUM_SHIP + NUM_COND}
    # history of daily snapshots: lets inference interpolate / lag across the train -> predict boundary
    art["tables"] = daily_tables(train)
    art["train_end"] = str(train["ScheduledDispatchDateTime"].max())
    return art


# ----------------------------------------------------------------------------------------------
# 5. feature construction (pure transform)
# ----------------------------------------------------------------------------------------------
def build_features(df: pd.DataFrame, art: dict, groups: tuple[str, ...] = ("core",), impute: bool = True) -> pd.DataFrame:
    """Return the model matrix (indexed like `df`). `groups` switches optional feature families on."""
    orig_index = df.index
    d = df.reset_index(drop=True)
    n0 = len(d)
    home = art["home_region"]
    tables = complete_tables(_merge_tables(art.get("tables"), daily_tables(d)), home)

    # --- snapshot imputation --------------------------------------------------------------------
    for col, key in SNAPSHOT_GRAIN.items():
        d[col + "_missing"] = d[col].isna().astype("int8")
    if impute:
        src = {"OriginDCID": tables["dc"], "CarrierID": tables["car"], "RouteID": tables["route"], "DestinationRegion": tables["region"]}
        for col, key in SNAPSHOT_GRAIN.items():
            look = src[key][["date", key, col]].rename(columns={col: "_fill"})
            d = d.merge(look, on=["date", key], how="left")
            d[col] = d[col].fillna(d["_fill"]).fillna(d[key].map(art["fallback"][col])).fillna(art["global_median"][col])
            d = d.drop(columns="_fill")
    # --- physical measures ------------------------------------------------------------------------
    d["weight_missing"] = d["ShipmentWeightKg"].isna().astype("int8")
    d["volume_missing"] = d["ShipmentVolumeM3"].isna().astype("int8")
    if impute:
        dens = d["ProductCategory"].map(art["density_by_product"])
        w_est = (d["ShipmentVolumeM3"] * dens).fillna(d["PackageCount"] * d["ProductCategory"].map(art["weight_per_pkg_by_product"]))
        v_est = (d["ShipmentWeightKg"] / dens).fillna(d["PackageCount"] * d["ProductCategory"].map(art["volume_per_pkg_by_product"]))
        d["ShipmentWeightKg"] = d["ShipmentWeightKg"].fillna(w_est)
        d["ShipmentVolumeM3"] = d["ShipmentVolumeM3"].fillna(v_est)

    X = pd.DataFrame(index=d.index)
    for c in CAT_COLS:
        X[c] = pd.Categorical(d[c], categories=art["categories"][c])
    for c in NUM_SHIP + NUM_COND:
        X[c] = d[c].astype("float64")
    t = d["ScheduledDispatchDateTime"]
    X["dispatch_hour"] = t.dt.hour + t.dt.minute / 60.0
    X["dispatch_dow"] = t.dt.day_of_week.astype("float64")

    if "formula" in groups or "core" in groups:
        plan_raw = (10 + 7 * d["PlannedTransferCount"] + d["DestinationType"].map(DEST_ADD).astype(float) + d["DistanceKm"] / KM_PER_HOUR) * d["ServiceLevel"].map(SERVICE_MULT).astype(float)
        X["plan_raw_hours"] = plan_raw
        X["round_slack_hours"] = d["PlannedTransitHours"] - plan_raw
        X["plan_kmh"] = d["DistanceKm"] / d["PlannedTransitHours"]
        X["log_weight"] = np.log1p(d["ShipmentWeightKg"])
        X["log_volume"] = np.log1p(d["ShipmentVolumeM3"] * 1000)
        X["weight_per_pkg"] = d["ShipmentWeightKg"] / d["PackageCount"]
        X["density"] = d["ShipmentWeightKg"] / d["ShipmentVolumeM3"]
        X["dist_x_traffic"] = d["DistanceKm"] * d["RouteTrafficIndex"]
        X["dc_pressure"] = d["DCUtilizationPct"] / 100.0 * np.log1p(d["DCBacklogShipments"])
        X["sev_rank"] = d["ForecastWeatherSeverity"].map(SEV_RANK).astype(float)
        X["freezing_precip"] = d["ForecastPrecipitationMm"] * (d["ForecastTemperatureC"] < 0)
        pr = d["PromisedDeliveryDateTime"]
        X["promised_dow"] = pr.dt.day_of_week.astype("float64")
        X["promised_hour"] = pr.dt.hour + pr.dt.minute / 60.0
        X["flags_missing"] = d[[c + "_missing" for c in SNAPSHOT_GRAIN]].sum(axis=1).astype(float)

    if "weather" in groups:
        r = tables["route"][["date", "RouteID", "precip_o", "precip_d", "sev_o", "sev_d", "temp_o"]]
        m = d[["date", "RouteID"]].merge(r, on=["date", "RouteID"], how="left")
        for c in ["precip_o", "precip_d", "sev_o", "sev_d", "temp_o"]:
            X[c] = m[c].to_numpy(dtype="float64")
        X["both_ends_wet"] = ((X["precip_o"] > 5) & (X["precip_d"] > 5)).astype(float)

    if "lags" in groups:
        lag_specs = [("dc", "OriginDCID", "DCUtilizationPct", "util"), ("dc", "OriginDCID", "DCBacklogShipments", "backlog"),
                     ("car", "CarrierID", "CarrierCapacityUtilizationPct", "cap"), ("route", "RouteID", "RouteTrafficIndex", "traffic"),
                     ("route", "RouteID", "ForecastPrecipitationMm", "precip"), ("route", "RouteID", "sev_rank", "sev")]
        for tab, key, col, pfx in lag_specs:
            src_tab = tables[tab]
            if col == "sev_rank":
                src_tab = src_tab.assign(sev_rank=src_tab["sev_rank"].astype(float))
            lg = _lagged(src_tab[["date", key, col]].dropna(subset=[col]), key, col, pfx)
            m = d[["date", key]].merge(lg, on=["date", key], how="left")
            for c in lg.columns:
                if c not in ("date", key):
                    X[c] = m[c].to_numpy(dtype="float64")

    if "network" in groups:
        dc, car, route = tables["dc"], tables["car"], tables["route"]
        net = dc.groupby("date").agg(net_util_mean=("DCUtilizationPct", "mean"), net_backlog_mean=("DCBacklogShipments", "mean"), net_backlog_max=("DCBacklogShipments", "max")).join(
            car.groupby("date").agg(net_cap_mean=("CarrierCapacityUtilizationPct", "mean"), net_cap_max=("CarrierCapacityUtilizationPct", "max"))).join(
            route.groupby("date").agg(net_traffic_mean=("RouteTrafficIndex", "mean"), net_precip_mean=("ForecastPrecipitationMm", "mean"), net_sev_mean=("sev_rank", "mean")))
        m = d[["date"]].merge(net.reset_index(), on="date", how="left")
        for c in net.columns:
            X[c] = m[c].to_numpy(dtype="float64")
        X["backlog_vs_net"] = X["DCBacklogShipments"] - X["net_backlog_mean"]
        X["cap_vs_net"] = X["CarrierCapacityUtilizationPct"] - X["net_cap_mean"]
        X["traffic_vs_net"] = X["RouteTrafficIndex"] - X["net_traffic_mean"]

    if "counts" in groups:
        for key, name in [(["date"], "n_day"), (["date", "OriginDCID"], "n_dc_day"), (["date", "CarrierID"], "n_car_day"), (["date", "RouteID"], "n_route_day"), (["date", "OriginDCID", "CarrierID"], "n_dc_car_day")]:
            X[name] = d.groupby(key)[ID].transform("size").astype(float)
        X["rank_in_dc_day"] = d.groupby(["date", "OriginDCID"])["ScheduledDispatchDateTime"].rank(method="average", pct=True)

    if "calendar" in groups:
        X["month"] = t.dt.month.astype(float)
        X["day_of_year"] = t.dt.day_of_year.astype(float)
        X["days_to_dec25"] = (pd.to_datetime(t.dt.year.astype(str) + "-12-25") - t.dt.floor("D")).dt.days.astype(float)
        X["day_of_month"] = t.dt.day.astype(float)

    assert len(X) == n0
    X.index = orig_index
    return X


def feature_report(X: pd.DataFrame) -> dict:
    return {"n_rows": int(len(X)), "n_features": int(X.shape[1]), "features": list(X.columns),
            "categorical": [c for c in X.columns if str(X[c].dtype) == "category"], "nan_cells": int(X.isna().sum().sum())}
