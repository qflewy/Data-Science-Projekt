"""
Counts the numbers for Table 1 (dataset overview) of the paper.
Run from the repo root on branch claude/project-thread-7q09mj:
    python scripts/dataset_stats.py
Adjust DATA_ROOT if needed.
"""
import sys
from pathlib import Path
import polars as pl

DATA_ROOT = Path("/home/marvin/tankerkoenig-data")
prices_dir = DATA_ROOT / "prices_parquet"          # YYYY/YYYY-MM.parquet
stations_csv = DATA_ROOT / "stations" / "stations.csv"
autobahn_csv = DATA_ROOT / "stations" / "autobahn_stations.csv"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand_classification import classify_stations

# --- price records ---
files = sorted(prices_dir.glob("*/*.parquet"))
print("years with price files:", sorted({f.parent.name for f in files}))
stats = (
    pl.concat([
        pl.scan_parquet(f).select(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("day"))
        .select(pl.len().alias("n"), pl.col("day").min().alias("first"), pl.col("day").max().alias("last"))
        for f in files
    ])
    .collect()
)
print("price records:", f'{stats["n"].sum():,}')
print("first day:", stats["first"].min(), "| last day:", stats["last"].max())

# --- stations ---
stations = pl.read_csv(stations_csv, infer_schema=False).unique("uuid")
autobahn = pl.read_csv(autobahn_csv, columns=["uuid"])["uuid"]
stations = classify_stations(stations, "brand").with_columns(pl.col("uuid").is_in(autobahn).alias("autobahn"))
print("stations total:", stations.height)
print("Autobahn stations:", stations["autobahn"].sum())
non_ab = stations.filter(~pl.col("autobahn"))
print("without Autobahn, by type:")
print(non_ab.group_by("station_type").len())
empty = non_ab.filter(pl.col("brand").is_null() | (pl.col("brand").str.strip_chars() == "")).height
print("independent stations with empty brand field:", empty)
