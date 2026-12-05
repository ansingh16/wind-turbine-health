"""Normal-behaviour models: one LightGBM regressor per turbine and target, fitted on healthy data."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

TRAIN_START, TRAIN_END = pd.Timestamp("2018-01-01"), pd.Timestamp("2020-01-01")

# event codes that point at a drivetrain component
COMPONENT_CODES = {
    1510: "gearbox", 1620: "gearbox", 1700: "gearbox", 1815: "gearbox", 1860: "gearbox",
    1922: "gearbox", 1924: "gearbox", 1050: "drivetrain", 1055: "drivetrain",
    2500: "generator", 2510: "generator", 2810: "generator",
}
NOT_RUNNING = ("stop event", "missing", "downtime")

THERMAL = ["power", "power_mean_1h", "power_mean_6h", "gen_rpm", "gen_rpm_mean_1h", "ambient_temp"]
POWER = ["ws_norm", "ti", "dir_sin", "dir_cos", "doy_sin", "doy_cos", "hour_sin", "hour_cos", "ambient_temp"]
TARGETS = {
    "gear_oil_temp": THERMAL, "main_bearing_front_temp": THERMAL, "rotor_bearing_temp": THERMAL,
    "gen_bearing_front_temp": THERMAL, "gen_bearing_rear_temp": THERMAL, "stator_temp": THERMAL,
    "power": POWER,
}
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, verbose=-1)


def component_events(events, codes=COMPONENT_CODES, statuses=("Stop", "Warning"), start=TRAIN_START):
    """Stops and warnings with a component code, from start onwards, with a family column."""
    comp = events[events["code"].isin(codes) & events["status"].isin(statuses)].copy()
    comp["family"] = comp["code"].map(codes)
    return comp[comp["start"] >= start]


def window_mask(frame, ev, before_days=30, after_days=7):
    """Rows of frame within [start - before_days, end + after_days] of any event on the same turbine.

    Each turbine's rows must be in time order (searchsorted needs it; a ValueError is raised
    otherwise). A point event uses its start as its end. Both ends of the window are inclusive.
    """
    mask = np.zeros(len(frame), dtype=bool)
    for t, e in ev.groupby("turbine"):
        idx = np.flatnonzero(frame["turbine"].values == t)
        times = frame["time"].values[idx]
        if (times[1:] < times[:-1]).any():
            raise ValueError(f"rows of turbine {t} are not in time order")
        for s, en in zip(e["start"], e["end"].fillna(e["start"]), strict=True):
            lo = np.searchsorted(times, np.datetime64(s - pd.Timedelta(days=before_days)))
            hi = np.searchsorted(times, np.datetime64(en + pd.Timedelta(days=after_days)), side="right")
            mask[idx[lo:hi]] = True
    return mask


def running(reason):
    """Rows where the turbine was running: not missing, not in a stop event, no downtime loss."""
    return ~reason.isin(NOT_RUNNING)


def add_features(df):
    """Return a copy with rolling power and speed means, turbulence intensity and cyclic encodings
    of wind direction, day of year and hour.

    The rolling windows count rows (6 rows = 1 hour), so each turbine's rows must be in time order
    on a complete ten-minute grid. Time order is checked; a ValueError is raised otherwise.
    """
    if not df.groupby("turbine")["time"].is_monotonic_increasing.all():
        raise ValueError("each turbine's rows must be in time order")
    df = df.copy()
    g = df.groupby("turbine")
    df["power_mean_1h"] = g["power"].transform(lambda s: s.rolling(6, min_periods=1).mean())
    df["power_mean_6h"] = g["power"].transform(lambda s: s.rolling(36, min_periods=1).mean())
    df["gen_rpm_mean_1h"] = g["gen_rpm"].transform(lambda s: s.rolling(6, min_periods=1).mean())
    df["ti"] = df["wind_speed_std"] / df["wind_speed"].where(df["wind_speed"] > 1)
    rad = np.deg2rad(df["wind_dir"])
    df["dir_sin"], df["dir_cos"] = np.sin(rad), np.cos(rad)
    doy = df["time"].dt.dayofyear
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    hour = df["time"].dt.hour + df["time"].dt.minute / 60
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    return df


def train_mask(df, target, train_end=TRAIN_END):
    """Training rows: before train_end, away from component events, and for power only the rows the
    power-curve filter calls normal (for temperatures, every running row)."""
    in_train = (df["time"] < train_end) & ~df["near_component_event"]
    use = df["reason"] == "normal" if target == "power" else running(df["reason"])
    return in_train & use


def month_folds(times, k=5):
    """Fold number per row. Whole calendar months go to the same fold and consecutive months to
    different folds, so neighbouring ten-minute rows only sit on both sides of a split at a month
    boundary."""
    months = times.dt.to_period("M").astype(str)
    order = {m: i % k for i, m in enumerate(sorted(months.unique()))}
    return months.map(order).values


def fit_one(d, target, feats, ok, params=PARAMS, k=5):
    """Fit one turbine and target. Returns (predictions on d.index, scores, final model).

    Rows where ok is true (and inputs and target are present) are training rows; they get
    out-of-fold predictions from month-block cross-validation, never in-sample ones. Other rows are
    predicted by a model fitted on all training rows. Scores include a linear-regression baseline.
    """
    tr = d[ok.loc[d.index]].dropna(subset=[*feats, target])
    fold = month_folds(tr["time"], k)
    oof, oof_lin = np.empty(len(tr)), np.empty(len(tr))
    for i in range(k):
        a, b = fold != i, fold == i
        m = lgb.LGBMRegressor(**params).fit(tr.loc[a, feats], tr.loc[a, target])
        oof[b] = m.predict(tr.loc[b, feats])
        lin = LinearRegression().fit(tr.loc[a, feats].fillna(0), tr.loc[a, target])
        oof_lin[b] = lin.predict(tr.loc[b, feats].fillna(0))
    model = lgb.LGBMRegressor(**params).fit(tr[feats], tr[target])
    pred = pd.Series(model.predict(d[feats]), index=d.index)
    pred.loc[tr.index] = oof
    stats = dict(train_rows=len(tr), mae=np.abs(oof - tr[target]).mean(),
                 linear_mae=np.abs(oof_lin - tr[target]).mean(),
                 in_sample_mae=np.abs(model.predict(tr[feats]) - tr[target]).mean())
    return pred, stats, model


def fit_all(df, targets=TARGETS, train_end=TRAIN_END, params=PARAMS, k=5):
    """Fit every target on every turbine. Returns (predictions per target, scores table, models)."""
    preds, stats, models = {}, [], {}
    for target, feats in targets.items():
        ok = train_mask(df, target, train_end)
        parts = []
        for t, d in df.groupby("turbine"):
            p, s, m = fit_one(d, target, feats, ok, params, k)
            parts.append(p)
            stats.append(dict(target=target, turbine=t, **s))
            models[(target, t)] = m
        preds[target] = pd.concat(parts)
    return preds, pd.DataFrame(stats), models
