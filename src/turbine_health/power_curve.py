"""Air density, density-normalised wind speed and the filters that leave normal operation."""

import numpy as np
import pandas as pd

RATED_KW = 2050
R_D = 287.05  # specific gas constant of dry air, J/(kg K)
G = 9.80665  # m/s^2
RHO0 = 1.225  # IEC 61400-12-1 reference density, kg/m^3


def air_density(p_hpa, ambient_temp_c, hub_alt, grid_elevation, r_d=R_D, g=G):
    """Air density at hub height: a hydrostatic step from the reanalysis grid height up to the hub,
    then the ideal gas law. Pressure in hPa, temperature in degrees C, heights in metres."""
    t = ambient_temp_c + 273.15
    p_hub = p_hpa * 100 * np.exp(-g * (hub_alt - grid_elevation) / (r_d * t))
    return p_hub / (r_d * t)


def normalise_wind_speed(wind_speed, rho, rho0=RHO0):
    """IEC 61400-12-1 density correction for a pitch-regulated turbine."""
    return wind_speed * (rho / rho0) ** (1 / 3)


def event_slots(events, status, times_by_turbine, freq="10min"):
    """Flag every ten-minute slot that overlaps an event with this status.

    times_by_turbine maps turbine to its slot times in time order (a ValueError is raised
    otherwise). A slot is flagged when it lies between the event start (floored to the slot) and
    the event end inclusive; a point event (no end) flags the slot it falls in. Slot and event times
    may have different datetime64 units. Returns one boolean array, turbines in sorted order, so it
    lines up with a frame sorted by turbine then time.
    """
    flags = {}
    ev_all = events[events["status"] == status]
    for t, times in times_by_turbine.items():
        slot_ns = pd.DatetimeIndex(times).as_unit("ns").asi8
        if (np.diff(slot_ns) < 0).any():
            raise ValueError(f"slot times of turbine {t} are not in time order")
        ev = ev_all[ev_all["turbine"] == t]
        starts = ev["start"].dt.floor(freq).astype("datetime64[ns]")
        ends = ev["end"].fillna(ev["start"]).astype("datetime64[ns]")
        s = np.searchsorted(slot_ns, starts.values.astype("int64"), side="left")
        e = np.searchsorted(slot_ns, ends.values.astype("int64"), side="right")
        diff = np.zeros(len(slot_ns) + 1, dtype=int)
        np.add.at(diff, s, 1)
        np.add.at(diff, e, -1)
        flags[t] = np.cumsum(diff[:-1]) > 0
    return np.concatenate([flags[t] for t in sorted(flags)])


def flag_reasons(df, rated_kw=RATED_KW, setpoint_frac=0.98, setpoint_reach=0.9, pitch_deg=5.0,
                 pitch_ws=(4, 10), cut_in=4.0, min_power=10.0):
    """Label each row with the first rule it breaks, or 'normal'. Rules are checked in order and an
    earlier reason is never overwritten.

    df needs power, wind_speed, setpoint, pitch, lost_downtime_kwh, lost_curtailment_kwh and the
    boolean in_stop_event and in_curtailment_event columns.
    """
    reason = pd.Series("normal", index=df.index)
    rules = [
        (df["power"].isna() | df["wind_speed"].isna(), "missing"),
        (df["in_stop_event"], "stop event"),
        (df["lost_downtime_kwh"].fillna(0) > 0, "downtime"),
        # held at a reduced setpoint, and actually producing up to it
        ((df["setpoint"] < setpoint_frac * rated_kw) & (df["power"] >= setpoint_reach * df["setpoint"]),
         "curtailed"),
        # pitched out below rated wind
        ((df["pitch"] > pitch_deg) & df["wind_speed"].between(*pitch_ws), "curtailed"),
        (df["in_curtailment_event"], "curtailed"),
        (df["lost_curtailment_kwh"].fillna(0) > 0, "curtailed"),
        ((df["power"] <= min_power) & (df["wind_speed"] > cut_in), "not producing"),
    ]
    for mask, label in rules:
        reason[mask & (reason == "normal")] = label
    return reason


def ws_bins(ws_norm, width=0.5, upper=26.0):
    """Bin centres for the IEC method of bins. Bins are closed on the right, (0, 0.5], (0.5, 1], ...,
    and the last edge is the largest multiple of width below upper (25.5 by default), so 0 and
    anything above that last edge get NaN."""
    edges = np.arange(0, upper, width)
    return pd.cut(ws_norm, edges, labels=edges[:-1] + width / 2).astype(float)


def underperforming(df, ok, mad_floor=50.0, z_limit=-3.0):
    """Rows (among ok) more than |z_limit| robust standard deviations below their turbine and
    wind-speed-bin median power.

    The robust sd is 1.4826 x MAD, floored at mad_floor kW: on the rated plateau almost every row
    sits at rated power, the MAD collapses, and ordinary dips would otherwise count as outliers.
    df needs turbine, ws_bin and power. Returns a boolean Series on df.index.
    """
    g = df[ok].groupby(["turbine", "ws_bin"])["power"]
    med = g.transform("median")
    mad = g.transform(lambda p: (p - p.median()).abs().median())
    z = (df.loc[ok, "power"] - med) / np.maximum(1.4826 * mad, mad_floor)
    return (z < z_limit).reindex(df.index, fill_value=False)


def binned_curve(ws_norm, power, width=0.5, min_rows=10, quantiles=(0.05, 0.95)):
    """Method-of-bins power curve (IEC 61400-12-1): mean wind speed and mean power in each wind
    speed bin, plus power quantiles for an empirical interval. Bins with fewer than min_rows rows
    are dropped. Returns a frame sorted by wind speed with ws, power, n and one column per quantile."""
    d = pd.DataFrame({"ws": np.asarray(ws_norm, float), "power": np.asarray(power, float)}).dropna()
    g = d.groupby(np.floor(d["ws"] / width).rename("bin"))
    out = g.agg(ws=("ws", "mean"), power=("power", "mean"), n=("power", "size"))
    for q in quantiles:
        out[f"q{round(q * 100):02d}"] = g["power"].quantile(q)
    return out[out["n"] >= min_rows].sort_values("ws").reset_index(drop=True)


def apply_binned_curve(curve, ws_norm, column="power"):
    """Linear interpolation of a binned curve column at the given wind speeds; flat beyond the
    first and last bins."""
    return np.interp(np.asarray(ws_norm, float), curve["ws"].to_numpy(), curve[column].to_numpy())
