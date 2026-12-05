import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from turbine_health import nbm

SMALL = dict(n_estimators=20, learning_rate=0.1, num_leaves=7, min_child_samples=5, n_jobs=1, verbose=-1)


def test_component_events():
    events = pd.DataFrame({
        "code": [1510, 2500, 9999, 1700, 1055],
        "status": ["Stop", "Warning", "Stop", "Informational", "Stop"],
        "start": pd.to_datetime(["2019-01-01", "2019-02-01", "2019-03-01", "2019-04-01", "2017-01-01"]),
    })
    comp = nbm.component_events(events)
    assert comp["code"].tolist() == [1510, 2500]
    assert comp["family"].tolist() == ["gearbox", "generator"]


def test_window_mask():
    days = pd.date_range("2019-01-01", periods=100, freq="D")
    frame = pd.DataFrame({"turbine": np.repeat([1, 2], 100), "time": np.tile(days, 2)})
    ev = pd.DataFrame({"turbine": [1, 1], "start": [days[40], days[90]], "end": [days[42], pd.NaT]})
    mask = nbm.window_mask(frame, ev, before_days=30, after_days=7)
    expected = np.zeros(200, dtype=bool)
    expected[10:50] = True  # day 40 - 30 to day 42 + 7
    expected[60:98] = True  # point event: day 90 - 30 to day 90 + 7
    assert (mask == expected).all()


def test_running_and_train_mask():
    df = pd.DataFrame({
        "time": pd.to_datetime(["2019-01-01", "2019-01-02", "2019-01-03", "2019-01-04", "2020-02-01"]),
        "reason": ["normal", "curtailed", "stop event", "normal", "normal"],
        "near_component_event": [False, False, False, True, False],
    })
    assert nbm.running(df["reason"]).tolist() == [True, True, False, True, True]
    assert nbm.train_mask(df, "gear_oil_temp").tolist() == [True, True, False, False, False]
    assert nbm.train_mask(df, "power").tolist() == [True, False, False, False, False]


def test_add_features_rolls_within_each_turbine():
    times = pd.date_range("2019-03-01 06:00", periods=4, freq="10min")
    df = pd.DataFrame({
        "turbine": [1] * 4 + [2] * 4, "time": list(times) * 2,
        "power": [100.0, 200.0, 300.0, 400.0, 1000.0, 1000.0, 1000.0, 1000.0],
        "gen_rpm": 1000.0, "wind_speed": [8.0, 0.5, 8.0, 8.0] * 2, "wind_speed_std": 0.8,
        "wind_dir": [90.0, 0.0, 180.0, 270.0] * 2,
    })
    out = nbm.add_features(df)
    assert out["power_mean_1h"].tolist()[:5] == [100.0, 150.0, 200.0, 250.0, 1000.0]
    assert out["ti"].iloc[0] == pytest.approx(0.1) and np.isnan(out["ti"].iloc[1])
    assert out["dir_sin"].iloc[0] == pytest.approx(1.0) and out["dir_cos"].iloc[1] == pytest.approx(1.0)
    assert out["hour_sin"].iloc[0] == pytest.approx(1.0)  # 06:00 is a quarter of the day
    assert set(nbm.THERMAL + nbm.POWER) <= set(out.columns) | {"ws_norm", "ambient_temp"}
    assert "power_mean_1h" not in df  # input left unchanged


def test_month_folds_keep_months_together():
    times = pd.Series(pd.date_range("2019-01-01", "2019-07-31", freq="6h"))
    fold = nbm.month_folds(times, k=5)
    per_month = pd.Series(fold).groupby(times.dt.to_period("M").values).nunique()
    assert (per_month == 1).all()
    assert sorted(set(fold)) == [0, 1, 2, 3, 4]
    assert pd.Series(fold).groupby(times.dt.month.values).first().tolist() == [0, 1, 2, 3, 4, 0, 1]


def synthetic_turbine(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    return pd.DataFrame({
        "time": pd.date_range("2019-01-01", periods=n, freq="12h"),
        "x": x, "z": rng.normal(size=n),
        "y": 2 * x + rng.normal(scale=1.0, size=n),
    })


def test_fit_one_gives_out_of_fold_predictions_on_training_rows():
    d = synthetic_turbine()
    ok = pd.Series(np.arange(len(d)) < 300, index=d.index)
    d.loc[5, "y"] = np.nan  # a training-period row without a target is not trained on
    pred, stats, model = nbm.fit_one(d, "y", ["x", "z"], ok, params=SMALL)

    tr = d[ok].dropna(subset=["y"])
    assert stats["train_rows"] == 299
    assert pred.index.equals(d.index)
    # rows outside training get the full model; row 5 has no target so it does too
    rest = d.index.difference(tr.index)
    assert np.allclose(pred.loc[rest], model.predict(d.loc[rest, ["x", "z"]]))
    # training rows do not get in-sample predictions
    assert not np.allclose(pred.loc[tr.index], model.predict(tr[["x", "z"]]))
    # and fold 0 is predicted by a model that never saw fold 0
    fold = nbm.month_folds(tr["time"])
    m0 = lgb.LGBMRegressor(**SMALL).fit(tr.loc[fold != 0, ["x", "z"]], tr.loc[fold != 0, "y"])
    assert np.allclose(pred.loc[tr.index[fold == 0]], m0.predict(tr.loc[fold == 0, ["x", "z"]]))
    assert stats["in_sample_mae"] < stats["mae"]
    assert set(stats) == {"train_rows", "mae", "linear_mae", "in_sample_mae"}


def test_fit_all_loops_over_turbines_and_targets():
    parts = []
    for t in (1, 2):
        d = synthetic_turbine(seed=t).assign(turbine=t, reason="normal", near_component_event=False)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    preds, stats, models = nbm.fit_all(df, targets={"y": ["x", "z"]}, params=SMALL)
    assert preds["y"].index.equals(df.index)
    assert stats[["target", "turbine"]].values.tolist() == [["y", 1], ["y", 2]]
    assert set(models) == {("y", 1), ("y", 2)}
    # 400 half-day rows from 2019-01-01 all fall before the 2020 training cut-off
    assert (stats["train_rows"] == 400).all()
