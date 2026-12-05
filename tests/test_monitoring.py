import numpy as np
import pandas as pd
import pytest

from turbine_health import monitoring as mon


def residual_rows(turbine, day, n, value, running=True, normal=True):
    return pd.DataFrame({
        "time": pd.Timestamp(day) + pd.to_timedelta(np.arange(n) * 10, unit="min"),
        "turbine": turbine, "gear_oil_temp": value, "power": value * 10,
        "running": running, "normal": normal, "near_component_event": False,
    })


def test_daily_needs_min_rows_and_uses_the_right_mask():
    res = pd.concat([
        residual_rows(1, "2021-01-01", 40, 1.0),
        residual_rows(1, "2021-01-02", 10, 2.0),  # too few rows
        residual_rows(2, "2021-01-01", 36, 3.0, normal=False),  # running, but not normal
        residual_rows(2, "2021-01-02", 50, 4.0, running=False),  # normal, but not running
    ], ignore_index=True)
    temp = mon.daily(res, "gear_oil_temp")
    assert list(temp.columns) == [1, 2]
    assert temp.loc["2021-01-01", 1] == 1.0 and np.isnan(temp.loc["2021-01-02", 1])
    assert temp.loc["2021-01-01", 2] == 3.0 and np.isnan(temp.loc["2021-01-02", 2])
    power = mon.daily(res, "power")
    assert np.isnan(power.loc["2021-01-01", 2]) and power.loc["2021-01-02", 2] == 40.0
    assert mon.daily(res, "gear_oil_temp", min_rows=5).loc["2021-01-02", 1] == 2.0


def test_fleet_relative_removes_common_shift_and_keeps_single_turbine_shift():
    days = pd.date_range("2021-01-01", periods=3, freq="D")
    table = pd.DataFrame(0.0, index=days, columns=[1, 2, 3, 4, 5])
    table.iloc[1] += 3.0  # every turbine shifts together
    table.iloc[2, 0] = 2.0  # turbine 1 alone
    rel = mon.fleet_relative(table)
    assert (rel.iloc[1] == 0).all()
    assert rel.iloc[2].tolist() == [2.0, 0, 0, 0, 0]


def test_fleet_relative_needs_min_turbines():
    table = pd.DataFrame({1: [1.0, 1.0], 2: [2.0, np.nan], 3: [3.0, np.nan], 4: [4.0, 4.0]})
    rel = mon.fleet_relative(table, min_turbines=3)
    assert rel.iloc[0].tolist() == [-1.5, -0.5, 0.5, 1.5]
    assert rel.iloc[1].isna().all()


def test_ewma_skips_missing_days_and_masks_them():
    table = pd.DataFrame({1: [1.0, np.nan, 3.0], 2: [1.0, 2.0, 3.0]})
    chart = mon.ewma(table, alpha=0.1)
    assert np.isnan(chart.loc[1, 1])
    # the missing day does not age the first value
    assert chart.loc[2, 1] == pytest.approx((3.0 + 0.9 * 1.0) / 1.9)
    assert chart.loc[2, 2] == pytest.approx((3.0 + 0.9 * 2.0 + 0.81 * 1.0) / 2.71)


def test_near_event_days_and_limit_sd():
    res = pd.concat([residual_rows(1, "2019-12-30", 3, 0.0), residual_rows(2, "2019-12-30", 3, 0.0)],
                    ignore_index=True)
    res.loc[1, "near_component_event"] = True
    near = mon.near_event_days(res)
    assert near.loc["2019-12-30"].tolist() == [True, False]

    days = pd.date_range("2019-12-28", periods=6, freq="D")
    chart = pd.DataFrame({1: [1.0, -1.0, 50.0, 1.0, 99.0, 99.0], 2: [1.0, -1.0, 1.0, -1.0, 99.0, 99.0]},
                         index=days)
    sd_all = mon.limit_sd(chart)  # 2020 days excluded
    assert sd_all[2] == pytest.approx(pd.Series([1.0, -1.0, 1.0, -1.0]).std())
    assert sd_all[1] > 10
    sd = mon.limit_sd(chart, near=near)  # turbine 1 loses the 2019-12-30 day
    assert sd[1] == pytest.approx(pd.Series([1.0, -1.0, 1.0]).std())
    assert sd[2] == pytest.approx(sd_all[2])


def test_episodes_min_days_merge_and_direction():
    days = pd.date_range("2021-01-01", periods=130, freq="D")
    s = pd.Series(0.0, index=days)
    s.iloc[5:7] = 2.0  # two days only: ignored
    s.iloc[10:13] = 2.0  # run A
    s.iloc[20:23] = 3.0  # run B, 8 days after A: merged into A
    s.iloc[50:53] = 2.5  # 28 days later: its own episode
    s.iloc[70:74] = -2.0  # below
    s.iloc[80:84] = 2.0
    s.iloc[82] = np.nan  # a missing day inside a run does not break it
    s.iloc[110:112] = 2.0
    s.iloc[112] = np.nan
    s.iloc[113] = 2.0  # three charted days around a gap still count
    chart = pd.DataFrame({4: s})
    ep = mon.episodes(chart, pd.Series({4: 1.0}))
    got = [(r.direction, r.start, r.end, r.days, r.peak) for r in ep.itertuples()]
    d = days
    assert got == [
        ("above", d[10], d[22], 13, 3.0),
        ("above", d[50], d[52], 3, 2.5),
        ("above", d[80], d[83], 4, 2.0),
        ("above", d[110], d[113], 4, 2.0),
        ("below", d[70], d[73], 4, -2.0),
    ]
    assert (ep["turbine"] == 4).all()
    assert len(mon.episodes(chart, pd.Series({4: 1.0}), merge_days=7)) == 6
    assert len(mon.episodes(chart, pd.Series({4: 1.0}), min_days=4)) == 1  # only the below run


def test_episodes_empty():
    chart = pd.DataFrame({1: [0.0] * 10}, index=pd.date_range("2021-01-01", periods=10, freq="D"))
    assert mon.episodes(chart, pd.Series({1: 1.0})).empty


def test_daily_counts_only_rows_with_a_residual():
    day = residual_rows(1, "2021-01-01", 40, 1.0)
    day.loc[:9, "gear_oil_temp"] = np.nan  # 30 rows left with a value, below the 36-row minimum
    day.loc[10, "gear_oil_temp"] = 41.0
    assert np.isnan(mon.daily(day, "gear_oil_temp").loc["2021-01-01", 1])
    assert mon.daily(day, "gear_oil_temp", min_rows=30).loc["2021-01-01", 1] == pytest.approx(70 / 30)


def test_limit_sd_turbine_missing_from_near_counts_as_healthy():
    days = pd.date_range("2019-12-28", periods=4, freq="D")
    chart = pd.DataFrame({1: [1.0, -1.0, 1.0, -1.0], 2: [2.0, -2.0, 2.0, -2.0]}, index=days)
    near = pd.DataFrame({1: [False, True, False, False]}, index=days)  # turbine 2 never seen
    sd = mon.limit_sd(chart, near=near)
    assert sd[1] == pytest.approx(pd.Series([1.0, 1.0, -1.0]).std())
    assert sd[2] == pytest.approx(chart[2].std())


def test_episodes_merge_boundary_per_turbine_limits_and_signed_peak():
    days = pd.date_range("2021-01-01", periods=60, freq="D")
    s = pd.Series(0.0, index=days)
    s.iloc[0:3] = 2.0
    s.iloc[17:20] = 2.0  # starts 15 days after the first run ends: separate
    s.iloc[33:36] = 2.0  # starts 14 days after the second ends: merged
    s.iloc[25] = -9.0  # a deep dip between the merged runs is not their peak
    chart = pd.DataFrame({1: s, 2: s / 4})
    ep = mon.episodes(chart, pd.Series({1: 1.0, 2: 1.0}))
    above = ep[ep["direction"] == "above"]
    assert above["turbine"].tolist() == [1, 1]  # turbine 2 peaks at 0.5, inside its limit
    assert above["start"].tolist() == [days[0], days[17]]
    assert above["end"].tolist() == [days[2], days[35]]
    assert above["peak"].tolist() == [2.0, 2.0]
    assert ep[ep["direction"] == "below"].empty  # the dip lasts one day
    # turbine 2 alerts once its own limit is low enough
    assert (mon.episodes(chart, pd.Series({1: 5.0, 2: 0.4}))["turbine"] == 2).all()
