"""Read the Kelmarsh SCADA and status (event log) CSV files."""

import re

import numpy as np
import pandas as pd

HEADER_ROWS = 9  # metadata lines before the column header in every Greenbyte export
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

# SCADA columns kept from the ~300 in each file, with their short names
KEEP = {
    "Wind speed (m/s)": "wind_speed",
    "Wind speed, Standard deviation (m/s)": "wind_speed_std",
    "Wind speed Sensor 1 (m/s)": "wind_speed_1",
    "Wind speed Sensor 2 (m/s)": "wind_speed_2",
    "Density adjusted wind speed (m/s)": "wind_speed_density_adj",
    "Wind direction (°)": "wind_dir",
    "Nacelle position (°)": "nacelle_pos",
    "Power (kW)": "power",
    "Power, Minimum (kW)": "power_min",
    "Power, Maximum (kW)": "power_max",
    "Power, Standard deviation (kW)": "power_std",
    "Turbine Power setpoint (kW)": "setpoint",
    "Turbine Power setpoint, Min (kW)": "setpoint_min",
    "Blade angle (pitch position) A (°)": "pitch",
    "Rotor speed (RPM)": "rotor_rpm",
    "Generator RPM (RPM)": "gen_rpm",
    "Nacelle ambient temperature (°C)": "ambient_temp",
    "Nacelle temperature (°C)": "nacelle_temp",
    "Gear oil temperature (°C)": "gear_oil_temp",
    "Gear oil inlet temperature (°C)": "gear_inlet_temp",
    "Generator bearing front temperature (°C)": "gen_bearing_front_temp",
    "Generator bearing rear temperature (°C)": "gen_bearing_rear_temp",
    "Front bearing temperature (°C)": "main_bearing_front_temp",
    "Rear bearing temperature (°C)": "main_bearing_rear_temp",
    "Rotor bearing temp (°C)": "rotor_bearing_temp",
    "Stator temperature 1 (°C)": "stator_temp",
    "Transformer temperature (°C)": "transformer_temp",
    "Data Availability": "data_availability",
    "Time-based IEC B.2.2 (Users View)": "iec_availability",
    "Lost Production to Downtime (kWh)": "lost_downtime_kwh",
    "Lost Production to Curtailment (Total) (kWh)": "lost_curtailment_kwh",
    "Energy Export (kWh)": "energy_export_kwh",
}

EVENT_COLUMNS = {
    "Timestamp start": "start", "Timestamp end": "end", "Status": "status", "Code": "code",
    "Message": "message", "Comment": "comment", "Service contract category": "contract_category",
    "IEC category": "iec_category",
}


def turbine_of(name):
    """Turbine number from a file name such as 'Turbine_Data_Kelmarsh_3_2019-01-01_...csv'."""
    return int(re.search(r"Kelmarsh_(\d)_", name).group(1))


def read_scada(source, turbine, keep=KEEP, chunksize=250_000):
    """Parse one SCADA file (path or seekable stream) into time, turbine and the kept columns.

    The 2023 and 2024 files repeat each timestamp many times with empty rows, so the file is read
    in chunks and rows where every kept signal is empty are dropped. Kept columns absent from the
    file header are left out here and added by `stack_scada`.
    """
    header = pd.read_csv(source, skiprows=HEADER_ROWS, nrows=0).columns
    if hasattr(source, "seek"):
        source.seek(0)
    present = [c for c in keep if c in header]
    parts = [chunk.dropna(how="all", subset=present)
             for chunk in pd.read_csv(source, skiprows=HEADER_ROWS, usecols=["# Date and time", *present],
                                      dtype={c: "float32" for c in present}, chunksize=chunksize)]
    df = pd.concat(parts).rename(columns={"# Date and time": "time", **keep})
    df["time"] = pd.to_datetime(df["time"], format=TIME_FORMAT)
    df["turbine"] = turbine
    return df


def stack_scada(frames, keep=KEEP):
    """Concatenate per-file SCADA frames, add any kept column no file had, and fix column order."""
    scada = pd.concat(frames, ignore_index=True)
    for c in keep.values():
        if c not in scada:
            scada[c] = np.nan
    scada = scada[["time", "turbine", *keep.values()]]
    scada["turbine"] = scada["turbine"].astype("int8")
    return scada


def read_events(source, turbine):
    """Parse one status file. An end time of '-' marks a point event and becomes NaT."""
    ev = pd.read_csv(source, skiprows=HEADER_ROWS, na_values=["-"])
    ev["turbine"] = turbine
    return ev


def stack_events(frames):
    """Concatenate per-file status frames, rename, parse times, drop duplicates and add hours."""
    events = pd.concat(frames, ignore_index=True).rename(columns=EVENT_COLUMNS)
    for c in ("start", "end"):
        events[c] = pd.to_datetime(events[c], format=TIME_FORMAT)
    events = events.drop(columns=["Duration"], errors="ignore").drop_duplicates()
    events["hours"] = (events["end"] - events["start"]).dt.total_seconds() / 3600
    return events
