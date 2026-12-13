from pathlib import Path
import polars as pl
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import gc
from collections import defaultdict


def load_stations(stations_csv: Path, stations_parquet: Path) -> pl.DataFrame:
    """
    Load stations data and cache it as parquet for faster reload.
    """

    if stations_parquet.exists():
        return pl.read_parquet(stations_parquet)

    stations = (
        pl.scan_csv(stations_csv)
        .select(["uuid", "brand", "city", "latitude", "longitude"])
        .collect()
    )

    stations.write_parquet(stations_parquet)
    return stations

def anomalies_per_station(combined: pl.DataFrame) -> pl.DataFrame:
    """
    Count anomaly events per station.
    """

    return (
        combined
        .group_by("station_uuid")
        .agg(pl.len().alias("anomalies"))
    )

def total_updates(prices_path: Path, start_year: int, end_year: int) -> pl.DataFrame:
    """
    Count total updates and anomalies (diesel >= e10) per station.
    Only rows where both diesel > 0 and e10 > 0 are considered (excludes diesel-only stations).
    Uses pandas with file-by-file iteration instead of Polars scan_parquet to avoid
    loading all years into memory at once (Multiple Crashes then asked Claude Code how to fix that and he suggested this and it worked)
    """

    all_files = []
    for year in range(start_year, end_year):
        year_path = prices_path / str(year)
        if year_path.exists():
            all_files.extend(sorted(year_path.glob("*.parquet")))

    if not all_files:
        return pl.DataFrame({"station_uuid": [], "updates": [], "anomalies": []})

    update_counts: dict = defaultdict(int)  # auto-initializes missing keys to 0, no KeyError on first increment
    anomaly_counts: dict = defaultdict(int)  # same — stations with no anomalies simply never get written

    for f in all_files:
        df = pd.read_parquet(str(f), columns=["station_uuid", "diesel", "e10"])

        valid = df[(df["diesel"].notna()) & (df["e10"].notna()) & (df["diesel"] > 0) & (df["e10"] > 0)]

        for uuid, cnt in valid.groupby("station_uuid").size().items():  # .size() returns a Series {uuid: count}, .items() unpacks to (uuid, count) pairs
            update_counts[uuid] += int(cnt)

        for uuid, cnt in valid[valid["diesel"] >= valid["e10"]].groupby("station_uuid").size().items():  # filter to anomaly rows first, then count per station
            anomaly_counts[uuid] += int(cnt)

        del df, valid  # immediately release RAM — files can be hundreds of MB each
        gc.collect()  # force Python garbage collector to actually free the memory now, not lazily later

    return pl.DataFrame({
        "station_uuid": list(update_counts.keys()),
        "updates": [update_counts[k] for k in update_counts],
        "anomalies": [anomaly_counts.get(k, 0) for k in update_counts],  # stations with zero anomalies are missing from anomaly_counts → default to 0
    })

def save_png(fig, img_name:Path, legend:bool=False):
    """
    This method saves plotly figures with high resolution (for the poster) to the given output path. Before saving the plot,
    the method adjusts the text to an appropriate size. If the plot has legend, set legend to True so it also adjusts the legends font size before saving. The chosen figure name should contain the suffix ".png". Returns nothing.
    """

    px_w = 3700
    px_h = 2250

    fig = fig.full_figure_for_development(warn = False)
    fig.update_layout(
        autosize = False,
        width = px_w/2,
        height = px_h,
        font = dict(size=94),
        title = dict(font = dict(size =100),
                     y = .98,
                     x = .5,
                     xanchor = "center",
                     yanchor = "top")
    )
    if legend:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="top",
                font = dict(size = 85),
                y= .92,
                xanchor="left",
                itemsizing="constant",
                x=0
            ),
            #legend_title = None
        )

    fig.update_xaxes(tickfont = dict(size = 80), title_font = dict(size = 90))
    fig.update_yaxes(tickfont = dict(size = 80), title_font = dict(size = 90))

    img_path = Path(r'D:\Bilder') #change path to own pc
    fig.write_image(img_path/img_name,
                    width=px_w,
                    height=px_h,
                    scale=1)

    
def anomaly_rate(updates: pl.DataFrame) -> pl.DataFrame:
    """
    Compute anomaly rate per station.
    """

    return updates.with_columns(
        (pl.col("anomalies") / pl.col("updates")).alias("anomaly_rate")
    )


def plot_anomaly_rate(combined: pl.DataFrame, parquet_base: Path, start_year: int, end_year: int) -> go.Figure:
    """
    Compute monthly anomaly rate (anomalies / total price updates).
    Result is a cached, compressed parquet file for the WebApp and a Plot for the anomaly rates per month.
    """
    cache_path = parquet_base / f"monthly_anomaly_rate_{start_year}_{end_year - 1}.parquet"

    if cache_path.exists():
        rate_df = pl.read_parquet(cache_path).to_pandas()
    else:
        anomalies_per_month = (
            combined.group_by(["year", "month"]).agg(pl.len().alias("count")).sort(["year", "month"])
        )

        monthly_updates_list = []
        for year in range(start_year, end_year):
            year_dir = parquet_base / str(year)
            if not year_dir.exists():
                continue

            counts = (
                pl.scan_parquet(str(year_dir / "*.parquet"))
                .select(pl.col("date").str.slice(0, 7).alias("ym"))  # date strings are "YYYY-MM-DD HH:...", slice(0,7) extracts "YYYY-MM"
                .group_by("ym")
                .agg(pl.len().alias("total_updates"))
                .collect()
            )
            monthly_updates_list.append(counts)

        monthly_updates = (
            pl.concat(monthly_updates_list)
            .with_columns([
                pl.col("ym").str.slice(0, 4).cast(pl.Int32).alias("year"),  # "YYYY-MM" → first 4 chars = year
                pl.col("ym").str.slice(5, 2).cast(pl.Int32).alias("month"),  # "YYYY-MM" → chars at index 5-6 = month
            ])
            .drop("ym")
        )

        joined = (
            anomalies_per_month
            .rename({"count": "anomalies"})
            .join(monthly_updates.rename({"total_updates": "updates"}), on=["year", "month"], how="inner")
            .sort(["year", "month"])
        )

        rate_pl = anomaly_rate(joined).select(["year", "month", "anomalies", "updates", "anomaly_rate"])
        rate_pl.write_parquet(cache_path, compression="zstd", compression_level=19)  # level 19 = max zstd compression, small file size for webapp cache
        print(f"Cache saved: {cache_path.name}")
        rate_df = rate_pl.to_pandas()

    rate_df["date"] = pd.to_datetime(rate_df[["year", "month"]].assign(day=1))  # pd.to_datetime needs year+month+day, so add day=1 as placeholder

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rate_df["date"],
        y=rate_df["anomaly_rate"] * 100, 
        mode="lines+markers",
        marker=dict(size=5),
        line=dict(width=2, color="steelblue"),
        hovertemplate="%{x|%Y-%m}<br>Rate: %{y:.2f}%<extra></extra>"  # <extra></extra> suppresses the trace name shown by default in the hover box
    ))
    fig.update_layout(
        title=f"E10/Diesel Anomaly Rate per Month ({start_year}-{end_year - 1})",
        xaxis_title="Date",
        yaxis_title="Anomaly Rate (%)",
        hovermode="x unified",
        xaxis=dict(tickformat="%Y-%m", tickangle=45),
        template="plotly_white"
    )
    return fig

def plot_anomalies_per_year(combined: pl.DataFrame, start_year: int, end_year: int) -> go.Figure:
    """
    Plot total anomalies per year as an bar chart.
    """
    year_data = (
        combined.group_by("year").agg(pl.len().alias("count")).sort("year").to_pandas()
    )
    year_data["count_m"] = year_data["count"] / 1_000_000  # 1_000_000 = 1000000, underscores are just visual separators

    fig = go.Figure(go.Bar(
        x=year_data["year"],
        y=year_data["count_m"],
        marker_color="steelblue",
        opacity=0.7,
        text=year_data["count_m"].map("{:.1f}M".format),  # formats each float as e.g. "3.5M" for bar labels
        textposition="outside",
        hovertemplate="Year: %{x}<br>Anomalies: %{text}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Total Anomalies per Year ({start_year}-{end_year - 1})",
        xaxis_title="Year",
        yaxis_title="Anomalies (Millions)",
        xaxis=dict(tickmode="linear"),  # forces a tick for every year, prevents plotly from auto-skipping years
        bargap=0.3,
    )
    return fig


def precompute_anomaly_rate_by_hour(parquet_base: Path, anomalies_path: Path, years: list[int]) -> None:
    """
    Precompute hourly anomaly rate for each year and save as small parquet files for WebApp.
    """
    for year in years:
        cache_path = anomalies_path / f"hourly_anomaly_rate_{year}.parquet"
        if cache_path.exists():
            continue
        lf = pl.scan_parquet(str(parquet_base / str(year) / "*.parquet"))
        hourly = (
            lf.with_columns([
                pl.col("date").str.slice(11, 2).cast(pl.Int32).alias("hour"),  # date string "YYYY-MM-DD HH:...", chars at index 11-12 = hour
                (pl.col("diesel").is_not_null() & pl.col("e10").is_not_null() & (pl.col("diesel") >= pl.col("e10"))).alias("anomaly")
            ])
            .group_by("hour")
            .agg([pl.len().alias("updates"), pl.col("anomaly").sum().alias("anomalies")])  # summing a boolean column, counts the True values
            .with_columns((pl.col("anomalies") / pl.col("updates")).alias("anomaly_rate"))
            .sort("hour")
            .collect()
        )
        hourly.write_parquet(cache_path, compression="zstd", compression_level=19)
        
        del lf, hourly
        gc.collect()  # force Python garbage collector to actually free the memory
        
    print("Hourly anomaly rates precomputed.")


def plot_anomaly_rate_by_hour(parquet_base: Path, year: int, anomalies_path: Path | None = None) -> go.Figure:
    """
    Plot anomaly rate by hour of day for a given year
    Loads from precomputed cache if available.
    """
    cache_path = anomalies_path / f"hourly_anomaly_rate_{year}.parquet" if anomalies_path else None
    if cache_path and cache_path.exists():
        hourly = pl.read_parquet(cache_path)
    else:
        lf = pl.scan_parquet(str(parquet_base / str(year) / "*.parquet"))
        hourly = (
            lf.with_columns([
                pl.col("date").str.slice(11, 2).cast(pl.Int32).alias("hour"),  # date string "YYYY-MM-DD HH:...", chars at index 11-12 = hour
                (
                    pl.col("diesel").is_not_null() &
                    pl.col("e10").is_not_null() &
                    (pl.col("diesel") >= pl.col("e10"))
                ).alias("anomaly")
            ])
            .group_by("hour")
            .agg([
                pl.len().alias("updates"),
                pl.col("anomaly").sum().alias("anomalies")  # summing a boolean column, counts the True values
            ])
            .with_columns(
                (pl.col("anomalies") / pl.col("updates")).alias("anomaly_rate")
            )
            .sort("hour")
            .collect()
        )

    fig = go.Figure(go.Bar(
        x=hourly["hour"].to_list(),
        y=hourly["anomaly_rate"].to_list(),
        marker_color="steelblue",
        hovertemplate="Hour: %{x}<br>Anomaly Rate: %{y:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Anomaly Rate by Hour of Day ({year})",
        xaxis_title="Hour of Day",
        yaxis_title="Anomaly Rate",
        xaxis=dict(tickmode="linear"),  # forces a tick for every year, prevents plotly from auto-skipping years
    )
    return fig


def prepare_station_map(station_stats: pl.DataFrame, stations: pl.DataFrame, top_n: int = 15) -> pl.DataFrame:
    """
    Prepare dataframe for map.
    """

    top = (
        station_stats
        .sort("anomaly_rate", descending=True)
        .head(top_n)
    )

    joined = top.join(
        stations,
        left_on="station_uuid",
        right_on="uuid",
        how="left"
    )

    return joined.with_columns(
        (pl.col("brand").fill_null("Unknown") + " " + pl.col("city").fill_null(""))  # handle nulls before string concat — null + anything = null in polars
        .alias("name")
    )


def precompute_top_stations_map(stations_csv: Path, stations_parquet: Path, stats_cache: Path, anomalies_path: Path, min_updates: int = 50000) -> None:
    """
    Precompute joined station map data (filtered, sorted by anomaly_rate) and save as parquet files.
    The webapp can then slice Top N dynamically without reloading the large source files.
    Asked Claude Code for inspiration how to cache files for webapp
    """

    cache_path = anomalies_path / "top_stations_map.parquet"
    stations = load_stations(stations_csv, stations_parquet)
    station_stats = pl.read_parquet(stats_cache).filter(pl.col("updates") >= min_updates)  # exclude stations with too few data points to avoid statistically meaningless 100% rates
    joined = (
        station_stats
        .sort("anomaly_rate", descending=True)
        .join(stations, left_on="station_uuid", right_on="uuid", how="left")
        .with_columns(
            (pl.col("brand").fill_null("Unknown") + " " + pl.col("city").fill_null(""))  # handle nulls before string concat — null + anything = null in polars.alias("name")
        )
        .select(["station_uuid", "name", "latitude", "longitude", "anomalies", "updates", "anomaly_rate"])
    )
    joined.write_parquet(cache_path, compression="zstd", compression_level=19) # compression and compression level from claude


def plot_top_stations_map(stations_csv: Path, stations_parquet: Path, stats_cache: Path, start_year: int, end_year: int, top_n: int = 100, min_updates: int = 50000, anomalies_path: Path | None = None) -> go.Figure:
    """
    Load station data and stats, then plot the top N stations by anomaly rate.
    Loads from precomputed cache in anomalies_path if available.
    """
    cache_path = anomalies_path / "top_stations_map.parquet" if anomalies_path else None

    if cache_path and cache_path.exists():
        map_df = pl.read_parquet(cache_path).head(top_n)
    else:
        stations = load_stations(stations_csv, stations_parquet)
        station_stats = pl.read_parquet(stats_cache).filter(pl.col("updates") >= min_updates)  # exclude stations with too few data points to avoid statistically meaningless 100% rates
        map_df = prepare_station_map(station_stats, stations, top_n=top_n)

    station_data = map_df.to_pandas()

    fig = px.scatter_mapbox(
        station_data,
        lat="latitude",
        lon="longitude",
        size="anomaly_rate",
        color="anomaly_rate",
        hover_name="name",
        hover_data={"anomalies": True, "updates": True, "anomaly_rate": ":.3f"},
        size_max=18,
        zoom=5,
        center=dict(lat=51.5, lon=10.0),
        height=600,
        title=f"Top {top_n} Gas Stations by Anomaly Rate ({start_year}-{end_year - 1})",
        color_continuous_scale="Turbo",
        mapbox_style="open-street-map",
    )
    fig.update_layout(margin=dict(l=0, r=0, t=50, b=0))

    return fig, map_df


def plot_anomaly_duration_distribution(df_durations: pl.DataFrame) -> go.Figure:
    """
    Plot anomaly duration distribution as box plots per year (with log scale).
    """
    duration_stats = (
        df_durations
        .with_columns((pl.col("duration_min") / 60).alias("duration_h"))
        .group_by("year")
        .agg([
            pl.col("duration_h").quantile(0.25).alias("q025"),
            pl.col("duration_h").median().alias("median"),
            pl.col("duration_h").quantile(0.75).alias("q075"),
            pl.col("duration_h").min().alias("min"),
            pl.col("duration_h").max().alias("max"),
        ])
        .sort("year")
    )

    fig = go.Figure()

    for row in duration_stats.iter_rows(named=True):  # named=True yields dicts {col: value} instead of plain tuples
        fig.add_trace(go.Box(
            x=[row["year"]],
            q1=[round(row["q025"], 1)],
            median=[round(row["median"], 1)],
            q3=[round(row["q075"], 1)],
            lowerfence=[round(row["min"], 1)],
            upperfence=[round(row["max"], 1)],
            name=str(row["year"]),
            boxpoints=False,  # do not overlay individual data points on the box — there are millions of them
        ))

    fig.update_layout(
        title="Anomaly Duration Distribution by Year",
        yaxis_type="log",  # log scale needed: 2022 outliers (~days) would visually crush normal years (~minutes) on a linear axis
        yaxis_title="Duration (hours)"
    )

    return fig


def plot_median_anomaly_duration(df_durations: pl.DataFrame) -> go.Figure:
    """
    Plot median anomaly duration per year as a line chart.
    """
    year_stats = (
        df_durations.group_by("year")
        .agg((pl.col("duration_min").median() / 60).alias("median_duration_h"))
        .sort("year")
    )

    fig = px.line(
        year_stats.to_pandas(),
        x="year",
        y="median_duration_h",
        markers=True,
        title="Median Anomaly Duration by Year"
    )
    fig.update_layout(
        xaxis_title="Year",
        yaxis_title="Median Duration (hours)"
    )
    return fig


# ---------------------------------------------------------------------------
# 2026 update
# The old anomaly files count every row with diesel >= e10, including rows with e10 = 0
# (station does not sell E10). Those rows are excluded below. Since the 12 PM rule
# (2026-04-01) the number of price updates dropped, so the per-update rate is shown next
# to a time-weighted rate (share of stations with diesel >= e10 at a given moment).
# ---------------------------------------------------------------------------

VALID = (pl.col("diesel") > 0) & (pl.col("e10") > 0)  # both fuels offered
ZERO = (pl.col("diesel") == 0) | (pl.col("e10") == 0)  # 0 = fuel not offered


def _with_ym_hour(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.with_columns([
        pl.col("date").str.slice(0, 4).cast(pl.Int32).alias("year"),
        pl.col("date").str.slice(5, 2).cast(pl.Int32).alias("month"),
        pl.col("date").str.slice(11, 2).cast(pl.Int32).alias("hour"),
    ])


def _anomaly_counts(anomalies_path: Path, years: list[int], by: list[str], last_date: str) -> pl.DataFrame:
    """
    Counts anomalies per group from the anomaly files: valid ones (both prices > 0),
    all rows (old definition) and rows with a zero price (needed to correct the denominator).
    """
    files = [str(anomalies_path / f"{y}_all_anomalies.parquet") for y in years]
    return (
        _with_ym_hour(pl.scan_parquet(files))
        .filter(pl.col("date").str.slice(0, 10) <= last_date)
        .group_by(by)
        .agg([
            VALID.sum().alias("anomalies"),
            pl.len().alias("anomalies_all"),
            ZERO.sum().alias("zero_rows"),
        ])
        .collect()
    )


def _update_counts(parquet_base: Path, year: int, by: list[str], last_date: str) -> pl.DataFrame:
    """
    Counts updates per group directly from the price parquet files (only possible for years we have locally).
    """
    return (
        _with_ym_hour(pl.scan_parquet(str(parquet_base / str(year) / "*.parquet")))
        .filter(pl.col("date").str.slice(0, 10) <= last_date)
        .group_by(by)
        .agg([
            (pl.col("diesel").is_not_null() & pl.col("e10").is_not_null() & VALID).sum().alias("updates"),
            pl.len().alias("updates_all"),
            # old definition, counted from the prices because new anomaly files are already filtered
            (pl.col("diesel").is_not_null() & pl.col("e10").is_not_null() & (pl.col("diesel") >= pl.col("e10"))).sum().alias("anomalies_all"),
        ])
        .collect()
    )


def build_monthly_anomaly_rate(anomalies_path: Path, parquet_base: Path, legacy_updates: Path,
                               start_year: int, end_year: int, last_date: str, cache_path: Path) -> pl.DataFrame:
    """
    Rebuilds the monthly anomaly rate cache with valid rows only.
    For years whose price files are not available locally, the total number of updates per month
    comes from legacy_updates (reconstructed from the old cache, matches the hourly caches exactly);
    rows with a zero price are subtracted from it.
    """
    local_years = [y for y in range(start_year, end_year) if (parquet_base / str(y)).exists()]
    legacy_years = [y for y in range(start_year, end_year) if y not in local_years]

    anomalies = _anomaly_counts(anomalies_path, list(range(start_year, end_year)), ["year", "month"], last_date)

    legacy = (
        pl.read_parquet(legacy_updates)
        .filter(pl.col("year").is_in(legacy_years))
        .join(anomalies, on=["year", "month"])
        .with_columns((pl.col("updates_all") - pl.col("zero_rows")).alias("updates"))
    )
    local = pl.concat([
        _update_counts(parquet_base, y, ["year", "month"], last_date).join(anomalies.drop("anomalies_all"), on=["year", "month"])
        for y in local_years
    ])

    cols = ["year", "month", "anomalies", "updates", "anomalies_all", "updates_all"]
    rate = (
        pl.concat([legacy.select(cols), local.select(cols)], how="vertical_relaxed")
        .with_columns([
            (pl.col("anomalies") / pl.col("updates")).alias("anomaly_rate"),
            (pl.col("anomalies_all") / pl.col("updates_all")).alias("anomaly_rate_incl_zero"),  # old definition
        ])
        .sort(["year", "month"])
    )
    rate.write_parquet(cache_path, compression="zstd", compression_level=19)
    return rate


def build_hourly_anomaly_rate(anomalies_path: Path, parquet_base: Path, years: list[int], last_date: str) -> None:
    """
    Rebuilds the hourly caches (hourly_anomaly_rate_YYYY.parquet) with valid rows only.
    For years without local price files the old cache provides the total updates per hour.
    """
    for year in years:
        cache_path = anomalies_path / f"hourly_anomaly_rate_{year}.parquet"
        anomalies = _anomaly_counts(anomalies_path, [year], ["hour"], last_date)

        if (parquet_base / str(year)).exists():
            updates = _update_counts(parquet_base, year, ["hour"], last_date)
        else:
            # old cache: updates = all rows, so the zero rows have to be removed
            updates = (
                pl.read_parquet(cache_path)
                .select(["hour", pl.col("updates").alias("updates_all")])
                .join(anomalies.select(["hour", "zero_rows"]), on="hour")
                .with_columns((pl.col("updates_all") - pl.col("zero_rows")).alias("updates"))
                .drop("zero_rows")
            )

        hourly = (
            updates.join(anomalies.select(["hour", "anomalies"]), on="hour")
            .with_columns((pl.col("anomalies") / pl.col("updates")).alias("anomaly_rate"))
            .select(["hour", "updates", "anomalies", "anomaly_rate"])
            .sort("hour")
        )
        hourly.write_parquet(cache_path, compression="zstd", compression_level=19)
    print("Hourly anomaly rates rebuilt.")


def station_time_share(parquet_base: Path, year: int, last_date: str, max_gap_hours: int = 72) -> pl.DataFrame:
    """
    Time-weighted anomaly share per station: every observation counts for the time until the
    station's next observation (capped at max_gap_hours, so closed stations do not dominate).
    Independent of how often a station reports, unlike anomalies / updates.
    """
    return (
        pl.scan_parquet(str(parquet_base / str(year) / "*.parquet"))
        .filter(pl.col("date").str.slice(0, 10) <= last_date)
        .filter(pl.col("diesel").is_not_null() & pl.col("e10").is_not_null() & VALID)
        .select([
            "station_uuid",
            pl.col("date").str.slice(0, 19).str.to_datetime("%Y-%m-%d %H:%M:%S").alias("ts"),
            (pl.col("diesel") >= pl.col("e10")).alias("anomaly"),
        ])
        .sort(["station_uuid", "ts"])
        .with_columns(
            ((pl.col("ts").shift(-1).over("station_uuid") - pl.col("ts")).dt.total_minutes() / 60)
            .clip(upper_bound=max_gap_hours)
            .alias("hours")
        )
        .drop_nulls("hours")
        .group_by("station_uuid")
        .agg([
            pl.col("hours").sum().alias("observed_hours"),
            (pl.col("hours") * pl.col("anomaly")).sum().alias("anomaly_hours"),
            pl.len().alias("updates"),
            pl.col("anomaly").sum().alias("anomalies"),
        ])
        .with_columns((pl.col("anomaly_hours") / pl.col("observed_hours")).alias("anomaly_rate"))
        .collect()
    )


def anomaly_episodes(parquet_base: Path, year: int, last_date: str) -> pl.DataFrame:
    """
    Anomaly episodes per station: a run of consecutive observations with diesel >= e10.
    Duration = first to last observation of the run, episodes with duration 0 (single observation) are dropped.
    Reconstructed from the stored 2026 results of the original duration script (median 1.15 h vs. 1.18 h).
    Output has the same columns as real_anomaly_durations_*.parquet (start, duration_min).
    """
    return (
        pl.scan_parquet(str(parquet_base / str(year) / "*.parquet"))
        .filter(pl.col("date").str.slice(0, 10) <= last_date)
        .filter(pl.col("diesel").is_not_null() & pl.col("e10").is_not_null() & VALID)
        .select([
            "station_uuid",
            pl.col("date").str.slice(0, 19).str.to_datetime("%Y-%m-%d %H:%M:%S").alias("ts"),
            (pl.col("diesel") >= pl.col("e10")).alias("anomaly"),
        ])
        .sort(["station_uuid", "ts"])
        .with_columns(
            (pl.col("anomaly") != pl.col("anomaly").shift(1).over("station_uuid"))
            .fill_null(True).cum_sum().over("station_uuid").alias("episode")  # new id whenever the state flips
        )
        .filter(pl.col("anomaly"))
        .group_by(["station_uuid", "episode"])
        .agg([pl.col("ts").min().alias("start"), pl.col("ts").max().alias("end")])
        .with_columns((pl.col("end") - pl.col("start")).dt.total_minutes().alias("duration_min"))
        .filter(pl.col("duration_min") > 0)
        .select(["station_uuid", "start", "end", "duration_min"])
        .collect()
    )


def duration_summary(episodes: pl.DataFrame, label_expr: pl.Expr) -> pl.DataFrame:
    """
    Box plot statistics in hours per label (e.g. year or rule period).
    """
    return (
        episodes
        .with_columns([(pl.col("duration_min") / 60).alias("duration_h"), label_expr.alias("label")])
        .group_by("label")
        .agg([
            pl.col("duration_h").quantile(0.25).alias("q1"),
            pl.col("duration_h").median().alias("median"),
            pl.col("duration_h").quantile(0.75).alias("q3"),
            pl.col("duration_h").min().alias("lowerfence"),
            pl.col("duration_h").max().alias("upperfence"),
            pl.len().alias("episodes"),
        ])
        .sort("label")
    )


def plot_anomaly_rate_side_by_side(rate: pl.DataFrame, slots: pl.DataFrame) -> go.Figure:
    """
    Left: monthly anomaly rate per update 2021-2026 (corrected and old definition).
    Right: 2026 only, per update vs. time-weighted share of stations.
    """
    from plotly.subplots import make_subplots

    rate_df = pd.DataFrame(rate.to_dicts())  # to_dicts instead of to_pandas, pyarrow is not installed
    rate_df["date"] = pd.to_datetime(rate_df[["year", "month"]].assign(day=1))
    tw = pd.DataFrame(
        slots.group_by(pl.col("slot").dt.truncate("1mo").alias("date"))
        .agg(pl.col("anomaly_share").mean())
        .sort("date").to_dicts()
    )
    r26 = rate_df[rate_df["year"] == 2026]

    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38], horizontal_spacing=0.07,
                        subplot_titles=["Anomaly rate per update, 2021-2026", "2026: per update vs. time-weighted"])
    fig.add_trace(go.Scatter(x=rate_df["date"], y=rate_df["anomaly_rate_incl_zero"] * 100, name="old definition (incl. E10 = 0)",
                             mode="lines", line=dict(width=1.5, color="#b4b3ad", dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=rate_df["date"], y=rate_df["anomaly_rate"] * 100, name="per update (both prices > 0)",
                             mode="lines+markers", marker=dict(size=5), line=dict(width=2, color="steelblue")), row=1, col=1)
    fig.add_trace(go.Scatter(x=r26["date"], y=r26["anomaly_rate"] * 100, name="per update (both prices > 0)", showlegend=False,
                             mode="lines+markers", marker=dict(size=7), line=dict(width=2, color="steelblue")), row=1, col=2)
    fig.add_trace(go.Scatter(x=tw["date"], y=tw["anomaly_share"] * 100, name="time-weighted share of stations",
                             mode="lines+markers", marker=dict(size=7), line=dict(width=2, color="#eb6834")), row=1, col=2)
    for col in (1, 2):
        fig.add_vline(x=pd.Timestamp("2026-04-01"), line_dash="dash", line_color="firebrick", line_width=1, row=1, col=col)
    fig.update_yaxes(title_text="Anomaly Rate (%)", range=[0, 102], row=1, col=1)
    fig.update_yaxes(range=[0, 102], row=1, col=2)
    fig.update_xaxes(tickformat="%Y-%m", tickangle=45, row=1, col=1)
    fig.update_xaxes(tickformat="%b", row=1, col=2)
    fig.update_layout(title="E10/Diesel Anomaly Rate per Month (red line: 12 PM rule)", hovermode="x unified",
                      template="plotly_white", height=500, legend=dict(orientation="h", y=-0.25))
    return fig


def plot_anomalies_per_year_side_by_side(rate: pl.DataFrame, last_label: str) -> go.Figure:
    """
    Left: total anomalies per year (valid rows). Right: anomaly rate per year (anomalies / updates),
    which stays comparable when the number of updates changes (12 PM rule, partial year).
    """
    from plotly.subplots import make_subplots

    year_data = pd.DataFrame(
        rate.group_by("year").agg([pl.col("anomalies").sum(), pl.col("updates").sum()]).sort("year").to_dicts()
    )
    year_data["count_m"] = year_data["anomalies"] / 1_000_000
    year_data["rate"] = year_data["anomalies"] / year_data["updates"] * 100
    year_data["label"] = year_data["year"].astype(str)
    year_data.loc[year_data.index[-1], "label"] = last_label  # mark the partial year

    fig = make_subplots(rows=1, cols=2, subplot_titles=["Total anomalies (millions)", "Anomaly rate (% of updates)"])
    fig.add_trace(go.Bar(x=year_data["label"], y=year_data["count_m"], marker_color="steelblue", opacity=0.7,
                         text=year_data["count_m"].map("{:.1f}M".format), textposition="outside", showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=year_data["label"], y=year_data["rate"], marker_color="steelblue", opacity=0.7,
                         text=year_data["rate"].map("{:.1f}%".format), textposition="outside", showlegend=False), row=1, col=2)
    fig.update_yaxes(range=[0, year_data["count_m"].max() * 1.15], row=1, col=1)
    fig.update_yaxes(range=[0, year_data["rate"].max() * 1.15], row=1, col=2)
    fig.update_layout(title="Anomalies per Year", bargap=0.3, template="plotly_white", height=450)
    return fig


def plot_anomaly_rate_by_hour_side_by_side(anomalies_path: Path, years: list[int], slots: pl.DataFrame,
                                           slots_from: str) -> go.Figure:
    """
    One panel per year with the per-update rate by hour, plus a last panel with the time-weighted
    share of stations by hour (from the 15-minute grid, starting at slots_from).
    """
    from plotly.subplots import make_subplots

    titles = [f"{y}: per update" for y in years] + [f"{slots_from[:4]} from {slots_from[5:]}: time-weighted"]
    fig = make_subplots(rows=1, cols=len(titles), shared_yaxes=True, subplot_titles=titles, horizontal_spacing=0.03)
    for col, year in enumerate(years, start=1):
        hourly = pl.read_parquet(anomalies_path / f"hourly_anomaly_rate_{year}.parquet")
        fig.add_trace(go.Bar(x=hourly["hour"].to_list(), y=hourly["anomaly_rate"].to_list(), marker_color="steelblue",
                             showlegend=False, hovertemplate="Hour: %{x}<br>Anomaly Rate: %{y:.3f}<extra></extra>"), row=1, col=col)
    tw = (
        slots.filter(pl.col("slot") >= pl.lit(slots_from).str.to_datetime())
        .group_by(pl.col("slot").dt.hour().alias("hour")).agg(pl.col("anomaly_share").mean()).sort("hour")
    )
    fig.add_trace(go.Bar(x=tw["hour"].to_list(), y=tw["anomaly_share"].to_list(), marker_color="#eb6834", showlegend=False,
                         hovertemplate="Hour: %{x}<br>Share: %{y:.3f}<extra></extra>"), row=1, col=len(titles))
    for col in range(1, len(titles) + 1):
        fig.add_vline(x=11.5, line_dash="dash", line_color="firebrick", line_width=1, row=1, col=col)
        fig.update_xaxes(title_text="Hour of Day", dtick=6, row=1, col=col)
    fig.update_yaxes(title_text="Anomaly Rate", range=[0, 1], row=1, col=1)
    fig.update_layout(title="Anomaly Rate by Hour of Day (dashed: 12:00)", template="plotly_white", height=450, bargap=0.1)
    return fig


def plot_top_stations_maps_side_by_side(left: pl.DataFrame, right: pl.DataFrame, titles: list[str], top_n: int = 100) -> go.Figure:
    """
    Two maps next to each other with the top N stations by anomaly rate each.
    Both frames need: name, latitude, longitude, anomaly_rate.
    """
    fig = go.Figure()
    for i, (df, title) in enumerate(zip([left, right], titles)):
        data = pd.DataFrame(df.sort("anomaly_rate", descending=True).head(top_n).to_dicts())
        subplot = "mapbox" if i == 0 else "mapbox2"
        fig.add_trace(go.Scattermapbox(
            lat=data["latitude"], lon=data["longitude"], mode="markers", subplot=subplot,
            marker=dict(size=9, color=data["anomaly_rate"], colorscale="Turbo", showscale=i == 1,
                        colorbar=dict(title="rate", x=1.0)),
            text=data["name"], customdata=data["anomaly_rate"],
            hovertemplate="%{text}<br>Anomaly Rate: %{customdata:.3f}<extra></extra>", showlegend=False,
        ))
        fig.add_annotation(text=title, x=0.23 if i == 0 else 0.77, y=1.06, xref="paper", yref="paper", showarrow=False,
                           font=dict(size=14))
    mapbox = dict(style="open-street-map", center=dict(lat=51.2, lon=10.3), zoom=4.6)
    fig.update_layout(
        mapbox=dict(domain=dict(x=[0, 0.48], y=[0, 1]), **mapbox),
        mapbox2=dict(domain=dict(x=[0.52, 1], y=[0, 1]), **mapbox),
        height=620, margin=dict(l=0, r=0, t=70, b=0),
        title=f"Top {top_n} Gas Stations by Anomaly Rate",
    )
    return fig


def plot_duration_summary(summary: pl.DataFrame) -> go.Figure:
    """
    Left: median anomaly duration per label. Right: box plots from precomputed quartiles (log scale).
    summary needs: label, q1, median, q3, lowerfence, upperfence.
    """
    from plotly.subplots import make_subplots

    df = pd.DataFrame(summary.to_dicts())
    df["label"] = df["label"].astype(str)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Median Anomaly Duration (hours)", "Anomaly Duration Distribution (hours, log)"])
    fig.add_trace(go.Scatter(x=df["label"], y=df["median"], mode="lines+markers+text", text=df["median"].round(1),
                             textposition="top center", line=dict(color="steelblue", width=2), showlegend=False), row=1, col=1)
    for row in df.itertuples():
        fig.add_trace(go.Box(x=[row.label], q1=[row.q1], median=[row.median], q3=[row.q3],
                             lowerfence=[max(row.lowerfence, 0.01)], upperfence=[row.upperfence],
                             name=row.label, marker_color="steelblue", showlegend=False), row=1, col=2)
    fig.update_yaxes(type="log", row=1, col=2)
    fig.update_layout(title="Anomaly Duration by Year", template="plotly_white", height=480)
    return fig
