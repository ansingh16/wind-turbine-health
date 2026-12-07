"""A local Parquet lake over the raw Kelmarsh exports, built with DuckDB.

bronze  every signal of every raw file as exported, one Parquet file per turbine and year:
        lake/bronze/scada/turbine=3/year=2019/part.parquet (and the same for events).
silver  the cleaned tables the analysis uses, built by SQL over bronze. They reproduce
        notebook 02's scada.parquet (`io.read_scada`, `io.stack_scada`, then
        `cleaning.clean_sensors`) and events.parquet (`io.read_events`, `io.stack_events`).
"""

import csv
import re
import tempfile
import time
import zipfile
from pathlib import Path

import duckdb

from turbine_health.io import EVENT_COLUMNS, HEADER_ROWS, KEEP, TIME_FORMAT, turbine_of

TIME_COLUMN = "# Date and time"
KINDS = {"Turbine_Data": "scada", "Status": "events"}


def new_connection():
    """An in-memory DuckDB connection without the progress bar (it fills notebooks with widgets)."""
    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")
    return con


def ident(name):
    """Quote a column name for DuckDB SQL (the exports use spaces, commas, brackets and °)."""
    return '"' + name.replace('"', '""') + '"'


def literal(text):
    """Quote a string literal for DuckDB SQL."""
    return "'" + str(text).replace("'", "''") + "'"


def year_of(name):
    """Start year from a file name such as 'Status_Kelmarsh_1_2016-01-03_-_2017-01-01_228.csv'."""
    return int(re.search(r"_(\d{4})-\d\d-\d\d_-_", name).group(1))


def kind_of(name):
    """'scada' or 'events' from a raw file name, None for anything else."""
    return next((kind for prefix, kind in KINDS.items() if Path(name).name.startswith(prefix)), None)


def read_header(path):
    """Column names from the header line that follows the metadata lines."""
    with open(path, newline="", encoding="utf-8") as f:
        for _ in range(HEADER_ROWS):
            next(f)
        return next(csv.reader(f))


def scada_csv_sql(path):
    """read_csv call for one SCADA file: time as TIMESTAMP, every other signal as DOUBLE."""
    types = ", ".join(f"{literal(c)}: {literal('TIMESTAMP' if c == TIME_COLUMN else 'DOUBLE')}"
                      for c in read_header(path))
    return (f"read_csv({literal(path)}, skip={HEADER_ROWS + 1}, header=false, columns={{{types}}}, "
            "nullstr=['NaN', ''], delim=',', quote='\"')")


def events_csv_sql(path):
    """read_csv call for one status file, every column kept as text as exported."""
    return (f"read_csv({literal(path)}, skip={HEADER_ROWS}, header=true, all_varchar=true, "
            "delim=',', quote='\"')")


def bronze_path(lake, kind, turbine, year):
    return Path(lake) / "bronze" / kind / f"turbine={turbine}" / f"year={year}" / "part.parquet"


def write_bronze_file(con, csv_path, out):
    """Copy one raw CSV into one zstd Parquet file and return its row count."""
    sql = scada_csv_sql(csv_path) if kind_of(csv_path) == "scada" else events_csv_sql(csv_path)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY (SELECT * FROM {sql}) TO {literal(out)} (FORMAT parquet, COMPRESSION zstd)")
    return con.execute(f"SELECT count(*) FROM read_parquet({literal(out)})").fetchone()[0]


def write_bronze_zip(con, zip_path, lake, tmp_dir=None):
    """Extract each raw CSV of one yearly zip in turn, write it to bronze, delete the extract.

    Returns one record per file: kind, turbine, year, csv and Parquet bytes, rows and seconds.
    """
    log = []
    with zipfile.ZipFile(zip_path) as z, tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:
        for info in z.infolist():
            kind = kind_of(info.filename)
            if kind is None:
                continue
            t0 = time.perf_counter()
            csv_path = Path(z.extract(info, tmp))
            turbine, year = turbine_of(info.filename), year_of(info.filename)
            out = bronze_path(lake, kind, turbine, year)
            rows = write_bronze_file(con, csv_path, out)
            csv_path.unlink()
            log.append({"kind": kind, "turbine": turbine, "year": year, "csv_bytes": info.file_size,
                        "parquet_bytes": out.stat().st_size, "rows": rows,
                        "seconds": time.perf_counter() - t0})
    return log


def bronze_sql(lake, kind):
    """All bronze files of one kind as one relation, with turbine and year from the paths."""
    files = literal(Path(lake) / "bronze" / kind / "*" / "*" / "*.parquet")
    return f"read_parquet({files}, hive_partitioning=true, union_by_name=true)"


def columns_of(con, sql):
    return [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {sql}").fetchall()]


def silver_scada_sql(con, lake, keep=KEEP, drop=("setpoint_min",), max_temp=150.0, max_rotor_rpm=20.0,
                     pitch_wrap=180.0):
    """The table notebook 02 saves, in SQL: the kept signals renamed and as float32, rows where
    every kept signal is empty dropped, then `cleaning.clean_sensors` (temperatures above
    max_temp and rotor speeds above max_rotor_rpm set to null, pitch above pitch_wrap
    unwrapped). Signals in `drop` are left out; a kept signal no file has is an all-null column.
    """
    present = set(columns_of(con, bronze_sql(lake, "scada")))

    def signal(column, short):
        v = f"CAST({ident(column) if column in present else 'NULL'} AS FLOAT)"
        if short.endswith("_temp"):
            v = f"CASE WHEN {v} > {max_temp} THEN NULL ELSE {v} END"
        elif short == "rotor_rpm":
            v = f"CASE WHEN {v} > {max_rotor_rpm} THEN NULL ELSE {v} END"
        elif short == "pitch":
            v = f"CASE WHEN {v} > {pitch_wrap} THEN CAST({v} - 360 AS FLOAT) ELSE {v} END"
        return f"{v} AS {short}"

    signals = [signal(c, short) for c, short in keep.items() if short not in drop]
    some_signal = " OR ".join(f"{ident(c)} IS NOT NULL" for c in keep if c in present)
    return (f"SELECT {ident(TIME_COLUMN)} AS time, CAST(turbine AS TINYINT) AS turbine, "
            f"{', '.join(signals)} FROM {bronze_sql(lake, 'scada')} WHERE {some_signal}")


def silver_events_sql(con, lake, renames=EVENT_COLUMNS):
    """Status events with times parsed, '-' as missing, Duration dropped, duplicates removed and
    the event length in hours, as in `io.stack_events`."""
    src = bronze_sql(lake, "events")
    cols = [c for c in columns_of(con, src) if c not in ("Duration", "year", "turbine")]

    def value(c):
        v = f"NULLIF({ident(c)}, '-')"
        if renames.get(c) in ("start", "end"):
            return f"strptime({v}, {literal(TIME_FORMAT)})"
        if renames.get(c) == "code":
            return f"CAST({v} AS BIGINT)"
        return v

    fields = ", ".join(f"{value(c)} AS {ident(renames.get(c, c))}" for c in cols)
    return (f"SELECT *, (epoch(\"end\") - epoch(start)) / 3600 AS hours FROM "
            f"(SELECT DISTINCT {fields}, CAST(turbine AS BIGINT) AS turbine FROM {src})")


def write_silver(con, lake):
    """Write silver/scada.parquet and silver/events.parquet and return their row counts."""
    out = Path(lake) / "silver"
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, sql in (("scada", silver_scada_sql(con, lake)), ("events", silver_events_sql(con, lake))):
        path = out / f"{name}.parquet"
        con.execute(f"COPY ({sql}) TO {literal(path)} (FORMAT parquet, COMPRESSION zstd)")
        counts[name] = con.execute(f"SELECT count(*) FROM read_parquet({literal(path)})").fetchone()[0]
    return counts


def connect(lake):
    """A DuckDB connection with views bronze_scada, bronze_events, silver_scada and silver_events."""
    con = new_connection()
    for kind in ("scada", "events"):
        con.execute(f"CREATE VIEW bronze_{kind} AS SELECT * FROM {bronze_sql(lake, kind)}")
        silver = Path(lake) / "silver" / f"{kind}.parquet"
        if silver.exists():
            con.execute(f"CREATE VIEW silver_{kind} AS SELECT * FROM read_parquet({literal(silver)})")
    return con
