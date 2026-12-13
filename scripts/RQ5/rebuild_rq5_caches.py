import polars as pl
from pathlib import Path
import rq5_function_lib as fl

# Rebuilds every cache the RQ5 notebook reads, for 2021 to the last complete day of 2026.
# Old years: anomaly files + legacy update counts; 2026: price parquet files.

DATA_ROOT = Path("/home/marvin/tankerkoenig-data")
anomalies_path = DATA_ROOT / "anomalies"
parquet_base = DATA_ROOT / "prices_parquet"
derived = DATA_ROOT / "derived"
LAST_DATE = "2026-10-31"

if __name__ == "__main__":
    rate = fl.build_monthly_anomaly_rate(
        anomalies_path, parquet_base, derived / "legacy_monthly_updates_2021_2025.parquet",
        2021, 2027, LAST_DATE, parquet_base / "monthly_anomaly_rate_2021_2026.parquet",
    )
    print(rate.group_by("year").agg(pl.col("anomalies").sum() / pl.col("updates").sum(),
                                    pl.col("anomalies_all").sum() / pl.col("updates_all").sum()).sort("year"))

    fl.build_hourly_anomaly_rate(anomalies_path, parquet_base, list(range(2021, 2027)), LAST_DATE)

    stations = fl.station_time_share(parquet_base, 2026, LAST_DATE)
    stations.write_parquet(anomalies_path / "station_time_share_2026.parquet")
    print(f"station time share: {stations.height} stations")

    episodes = fl.anomaly_episodes(parquet_base, 2026, LAST_DATE)
    (anomalies_path / "anomaly_durations").mkdir(exist_ok=True)
    episodes.write_parquet(anomalies_path / "anomaly_durations" / "real_anomaly_durations_2026.parquet")
    print(f"episodes 2026: {episodes.height}")
