import zipfile

import numpy as np
import pandas as pd
import pytest

from turbine_health import io as tio
from turbine_health import lake
from turbine_health.cleaning import clean_sensors

META = "".join(f"# metadata line {i}\n" for i in range(9))

SCADA = {
    2019: (META
           + '# Date and time,Wind speed (m/s),Power (kW),"Power, Minimum (kW)",'
           + "Blade angle (pitch position) A (°),Not kept\n"
           + "2019-06-01 00:00:00,5.0,100.0,90.5,357.5,1\n"  # pitch wrapped past 360
           + "2019-06-01 00:00:00,NaN,NaN,NaN,NaN,7\n"  # padded row: every kept signal empty
           + "2019-06-01 00:00:00,,,,,\n"
           + "2019-06-01 00:10:00,6.25,NaN,0.1,2.0,\n"),
    2020: (META
           + "# Date and time,Wind speed (m/s),Power (kW),Gear oil temperature (°C)\n"
           + "2020-01-01 00:00:00,7.0,300.0,41.5\n"
           + "2020-01-01 00:10:00,NaN,NaN,NaN\n"
           + "2020-01-01 00:20:00,8.0,400.0,323.7\n"),  # logger fault value
}

EVENT_HEAD = ("Timestamp start,Timestamp end,Duration,Status,Code,Message,Comment,"
              "Service contract category,IEC category\n")
STOP = "2019-12-31 22:00:00,2020-01-01 01:30:00,03:30:00,Stop,1510,Gear oil,,Fault,Forced outage"
EVENTS = {
    2019: META + EVENT_HEAD + STOP + "\n"
    + '2019-05-02 08:00:00,-,-,Warning,1700,"High temp, gear bearing 1",-,Warning,Full Performance\n',
    2020: META + EVENT_HEAD + STOP + "\n",  # the same stop appears in both yearly files
}


def name(kind, year, turbine=2):
    prefix = "Turbine_Data" if kind == "scada" else "Status"
    return f"{prefix}_Kelmarsh_{turbine}_{year}-01-01_-_{year + 1}-01-01_229.csv"


@pytest.fixture
def raw(tmp_path):
    """Two yearly zips holding one SCADA and one status file each, for turbine 2."""
    zips = []
    for year in (2019, 2020):
        path = tmp_path / f"Kelmarsh_SCADA_{year}.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr(name("scada", year), SCADA[year])
            z.writestr(name("events", year), EVENTS[year])
        zips.append(path)
    return zips


@pytest.fixture
def built(raw, tmp_path):
    lake_dir = tmp_path / "lake"
    con = lake.new_connection()
    log = [rec for z in raw for rec in lake.write_bronze_zip(con, z, lake_dir)]
    counts = lake.write_silver(con, lake_dir)
    return lake_dir, log, counts


def pandas_reference(raw):
    """The same files through the existing pandas reader and cleaning, as notebook 02 saves them."""
    scada, events = [], []
    for z in raw:
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():
                with zf.open(member) as f:
                    if lake.kind_of(member) == "scada":
                        scada.append(tio.read_scada(f, turbine=tio.turbine_of(member)))
                    else:
                        events.append(tio.read_events(f, turbine=tio.turbine_of(member)))
    scada = clean_sensors(tio.stack_scada(scada)).drop(columns="setpoint_min")
    return scada, tio.stack_events(events)


def test_names():
    assert lake.year_of("Status_Kelmarsh_1_2016-01-03_-_2017-01-01_228.csv") == 2016
    assert lake.kind_of("x/Turbine_Data_Kelmarsh_1_2016-01-03_-_2017-01-01_228.csv") == "scada"
    assert lake.kind_of("Status_Kelmarsh_1_2016-01-03_-_2017-01-01_228.csv") == "events"
    assert lake.kind_of("Kelmarsh_WT_static.csv") is None
    assert lake.ident('a "b"') == '"a ""b"""'
    assert lake.literal("it's") == "'it''s'"


def test_bronze_keeps_every_row_and_signal(built):
    lake_dir, log, _ = built
    assert {(r["kind"], r["year"], r["rows"]) for r in log} == {
        ("scada", 2019, 4), ("scada", 2020, 3), ("events", 2019, 2), ("events", 2020, 1)}
    con = lake.connect(lake_dir)
    cols = lake.columns_of(con, "bronze_scada")
    assert {"Not kept", "Power, Minimum (kW)", "Gear oil temperature (°C)", "turbine", "year"} <= set(cols)
    # a signal one year lacks is null for that year
    assert con.execute('SELECT count("Not kept") FROM bronze_scada WHERE year = 2020').fetchone()[0] == 0


def test_silver_scada_matches_pandas(raw, built):
    lake_dir, _, counts = built
    ref, _ = pandas_reference(raw)
    got = lake.connect(lake_dir).execute("SELECT * FROM silver_scada ORDER BY time").df()
    assert counts["scada"] == len(ref) == 4
    assert got["pitch"].tolist()[0] == -2.5 and np.isnan(got["gear_oil_temp"].iloc[3])
    assert list(got.columns) == list(ref.columns)
    assert got["turbine"].dtype == np.int8 and got["power"].dtype == np.float32
    pd.testing.assert_frame_equal(got, ref.sort_values("time").reset_index(drop=True), check_dtype=False)


def test_silver_events_match_pandas(raw, built):
    lake_dir, _, counts = built
    _, ref = pandas_reference(raw)
    got = lake.connect(lake_dir).execute("SELECT * FROM silver_events").df()
    assert counts["events"] == len(ref) == 2
    cols = ["start", "end", "status", "code", "message", "comment", "turbine", "hours"]
    key = ["start", "status"]
    a = got[cols].sort_values(key).reset_index(drop=True)
    b = ref[cols].sort_values(key).reset_index(drop=True)
    for c in ("start", "end"):  # DuckDB returns microseconds, pandas nanoseconds
        a[c], b[c] = a[c].astype("datetime64[ns]"), b[c].astype("datetime64[ns]")
    for c in ("status", "message", "comment"):  # missing text: None from DuckDB, NaN from pandas
        for df in (a, b):
            df[c] = df[c].astype(object).where(df[c].notna(), None)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    assert a["hours"].iloc[1] == 3.5 and pd.isna(a["end"].iloc[0]) and pd.isna(a["comment"].iloc[0])
