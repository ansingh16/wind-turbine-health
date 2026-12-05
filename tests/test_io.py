import io

import numpy as np
import pandas as pd

from turbine_health import io as tio

META = "".join(f"# metadata line {i}\n" for i in range(9))


def scada_csv():
    return io.StringIO(
        META
        + "# Date and time,Wind speed (m/s),Power (kW),Gear oil temperature (°C),Not kept\n"
        + "2020-01-01 00:00:00,5.0,100.0,40.0,1\n"
        + "2020-01-01 00:00:00,,,,7\n"  # padded row: every kept signal empty
        + "2020-01-01 00:00:00,,,,\n"
        + "2020-01-01 00:10:00,6.0,,41.5,\n"
        + "2020-01-01 00:10:00,,,,\n"
    )


def test_turbine_of():
    assert tio.turbine_of("Turbine_Data_Kelmarsh_3_2019-01-01_-_2020-01-01_230.csv") == 3


def test_read_scada_drops_empty_rows_across_chunks():
    df = tio.read_scada(scada_csv(), turbine=2, chunksize=2)
    assert len(df) == 2
    assert list(df["time"]) == [pd.Timestamp("2020-01-01 00:00"), pd.Timestamp("2020-01-01 00:10")]
    assert set(df.columns) == {"time", "wind_speed", "power", "gear_oil_temp", "turbine"}
    assert df["power"].dtype == np.float32
    assert np.isnan(df["power"].iloc[1])
    assert (df["turbine"] == 2).all()


def test_stack_scada_adds_missing_columns_in_order():
    a = tio.read_scada(scada_csv(), turbine=1)
    b = tio.read_scada(scada_csv(), turbine=2)
    scada = tio.stack_scada([a, b])
    assert list(scada.columns) == ["time", "turbine", *tio.KEEP.values()]
    assert scada["turbine"].dtype == np.int8
    assert len(scada) == 4
    assert scada["pitch"].isna().all()
    assert scada["wind_speed"].tolist() == [5.0, 6.0, 5.0, 6.0]


def events_csv(rows):
    head = ("Timestamp start,Timestamp end,Duration,Status,Code,Message,Comment,"
            "Service contract category,IEC category\n")
    return io.StringIO(META + head + "".join(r + "\n" for r in rows))


def test_events_point_events_hours_and_duplicates():
    rows = [
        "2020-01-01 10:00:00,2020-01-01 13:30:00,03:30:00,Stop,1510,Gear oil,,Fault,Forced outage",
        "2020-01-02 08:00:00,-,-,Warning,1700,High temp. gear bearing 1,,Warning,Full Performance",
    ]
    # the same event appears in two yearly files
    a = tio.read_events(events_csv(rows), turbine=1)
    b = tio.read_events(events_csv(rows[:1]), turbine=1)
    ev = tio.stack_events([a, b])
    assert len(ev) == 2
    assert "Duration" not in ev
    assert {"start", "end", "status", "code", "message", "turbine", "hours"} <= set(ev.columns)
    assert ev["hours"].iloc[0] == 3.5
    assert pd.isna(ev["end"].iloc[1]) and pd.isna(ev["hours"].iloc[1])
    assert ev["start"].iloc[1] == pd.Timestamp("2020-01-02 08:00")
