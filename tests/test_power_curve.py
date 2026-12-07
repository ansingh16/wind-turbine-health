import numpy as np
import pandas as pd
import pytest

from turbine_health import power_curve as pc


def test_air_density_is_ideal_gas_at_zero_height_difference():
    rho = pc.air_density(p_hpa=1000.0, ambient_temp_c=15.0, hub_alt=150.0, grid_elevation=150.0)
    assert rho == pytest.approx(100_000 / (287.05 * 288.15))


def test_air_density_falls_with_height():
    low = pc.air_density(1000.0, 10.0, hub_alt=100.0, grid_elevation=100.0)
    high = pc.air_density(1000.0, 10.0, hub_alt=200.0, grid_elevation=100.0)
    assert high < low
    # roughly 1.2% per 100 m near the surface
    assert high / low == pytest.approx(0.988, abs=0.002)


def test_ws_norm():
    ws = pd.Series([3.0, 8.0, 12.0])
    assert pc.normalise_wind_speed(ws, 1.225).tolist() == pytest.approx(ws.tolist())
    assert pc.normalise_wind_speed(ws, 8 * 1.225).tolist() == pytest.approx((2 * ws).tolist())


def test_event_slots_cover_overlapping_slots_and_point_events():
    times = pd.date_range("2020-01-01 00:00", "2020-01-01 01:00", freq="10min").values  # 7 slots
    events = pd.DataFrame({
        "turbine": [1, 2, 1],
        "status": ["Stop", "Stop", "Curtailment"],
        "start": pd.to_datetime(["2020-01-01 00:05", "2020-01-01 00:43", "2020-01-01 00:00"]),
        "end": pd.to_datetime(["2020-01-01 00:25", None, "2020-01-01 01:00"]),
    })
    # dict order does not matter: output follows sorted turbine order
    flags = pc.event_slots(events, "Stop", {2: times, 1: times})
    t1 = [True, True, True, False, False, False, False]  # 00:00, 00:10, 00:20
    t2 = [False, False, False, False, True, False, False]  # point event at 00:43 -> slot 00:40
    assert flags.tolist() == t1 + t2


def test_event_slots_turbine_without_events():
    times = pd.date_range("2020-01-01", periods=3, freq="10min").values
    events = pd.DataFrame({"turbine": [1], "status": ["Stop"],
                           "start": pd.to_datetime(["2020-01-01 00:00"]),
                           "end": pd.to_datetime(["2020-01-01 00:10"])})
    assert pc.event_slots(events, "Stop", {1: times, 3: times}).tolist() == [True, True, False] + [False] * 3


def flag_frame(rows):
    base = dict(power=1000.0, wind_speed=9.0, in_stop_event=False, lost_downtime_kwh=0.0, setpoint=2050.0,
                pitch=0.0, in_curtailment_event=False, lost_curtailment_kwh=0.0)
    return pd.DataFrame([{**base, **r} for r in rows])


def test_flag_reasons_first_rule_wins():
    df = flag_frame([
        dict(power=np.nan, in_stop_event=True),  # missing beats stop event
        dict(in_stop_event=True, lost_downtime_kwh=5.0),  # stop event beats downtime
        dict(lost_downtime_kwh=5.0, setpoint=1000.0, power=950.0),  # downtime beats curtailed
        dict(in_curtailment_event=True, power=5.0),  # curtailed beats not producing
        dict(power=5.0, wind_speed=6.0),
        dict(),
    ])
    assert pc.flag_reasons(df).tolist() == ["missing", "stop event", "downtime", "curtailed",
                                            "not producing", "normal"]


def test_flag_reasons_each_curtailment_rule():
    df = flag_frame([
        dict(setpoint=1000.0, power=950.0),
        dict(pitch=10.0, wind_speed=7.0, power=300.0),
        dict(in_curtailment_event=True),
        dict(lost_curtailment_kwh=1.0),
        dict(lost_downtime_kwh=np.nan, lost_curtailment_kwh=np.nan),
    ])
    assert pc.flag_reasons(df).tolist() == ["curtailed"] * 4 + ["normal"]


def test_setpoint_rule_needs_power_at_the_reduced_setpoint():
    df = flag_frame([
        dict(setpoint=1000.0, power=500.0),  # setpoint lowered but power well below it
        dict(setpoint=1000.0, power=900.0),  # exactly 90% of the setpoint
        dict(setpoint=2040.0, power=2040.0),  # within 2% of rated: not a reduced setpoint
        dict(setpoint=np.nan, power=1000.0),
    ])
    assert pc.flag_reasons(df).tolist() == ["normal", "curtailed", "normal", "normal"]


def test_pitch_rule_only_below_rated_wind_and_cut_in_rule():
    df = flag_frame([
        dict(pitch=10.0, wind_speed=14.0),  # pitched above rated wind is normal
        dict(power=5.0, wind_speed=3.0),  # below cut-in, no output is fine
        dict(power=10.0, wind_speed=4.5),
    ])
    assert pc.flag_reasons(df).tolist() == ["normal", "normal", "not producing"]


def test_ws_bins():
    out = pc.ws_bins(pd.Series([0.3, 0.7, 10.6, 30.0]))
    assert out.tolist()[:3] == [0.25, 0.75, 10.75]
    assert np.isnan(out.iloc[3])


def test_underperforming_uses_50_kw_floor_on_flat_bins():
    power = [2050.0] * 30 + [2000.0, 1800.0, 100.0, 1800.0]
    df = pd.DataFrame({"turbine": 1, "ws_bin": [13.25] * 33 + [np.nan], "power": power})
    ok = pd.Series([True] * 32 + [False, True])
    under = pc.underperforming(df, ok)
    # MAD is zero, so the sd is the 50 kW floor: -50 kW is z=-1, -250 kW is z=-5
    assert under.tolist() == [False] * 30 + [False, True, False, False]
    assert under.index.equals(df.index)


def test_underperforming_uses_mad_when_above_floor():
    power = [600.0, 800.0, 1000.0, 1200.0, 1400.0] * 6 + [500.0]
    df = pd.DataFrame({"turbine": 1, "ws_bin": 8.25, "power": power})
    under = pc.underperforming(df, pd.Series(True, index=df.index))
    # median 1000, MAD 200, robust sd 296.5: 500 kW is only z=-1.7
    assert not under.any()
    assert pc.underperforming(df, pd.Series(True, index=df.index), mad_floor=1000.0, z_limit=-0.4).iloc[-1]


def test_underperforming_groups_by_turbine():
    df = pd.DataFrame({"turbine": [1] * 10 + [2] * 10, "ws_bin": 8.25,
                       "power": [1000.0] * 10 + [700.0] * 9 + [400.0]})
    under = pc.underperforming(df, pd.Series(True, index=df.index))
    assert under.tolist() == [False] * 19 + [True]


def test_binned_curve_means_and_interpolation():
    ws = np.array([4.1, 4.2, 4.4, 5.1, 5.3, 9.0])
    power = np.array([100.0, 110.0, 120.0, 300.0, 310.0, 999.0])
    curve = pc.binned_curve(ws, power, width=0.5, min_rows=2)
    # the 9 m/s bin has one row and is dropped
    assert curve["n"].tolist() == [3, 2]
    assert curve["ws"].tolist() == pytest.approx([4.2333, 5.2], abs=1e-3)
    assert curve["power"].tolist() == pytest.approx([110.0, 305.0])
    assert {"q05", "q95"} <= set(curve.columns)
    mid = (4.2333 + 5.2) / 2
    got = pc.apply_binned_curve(curve, [3.0, mid, 12.0])
    assert got == pytest.approx([110.0, 207.5, 305.0], abs=0.1)


def test_binned_curve_ignores_missing():
    curve = pc.binned_curve([4.1, np.nan, 4.2], [100.0, 50.0, np.nan], min_rows=1)
    assert curve["n"].tolist() == [1] and curve["power"].tolist() == [100.0]
