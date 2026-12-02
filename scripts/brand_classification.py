"""
Shared brand vs. free (independent) station classification.

One definition for all research questions (RQ3 Autobahn regression, RQ4 brand vs. free):
the brand name is trimmed, upper-cased, known variants are mapped to their canonical
brand (BRAND_ALIASES), and a station counts as brand station only if the result is an
exact match in BRANDS. Everything else, including stations without a brand entry,
counts as free station.

The lists are the ones of the original RQ4 analysis (scripts/RQ4/RQ4_brands_vs_free_csvs.py).
"""
import polars as pl

BRANDS: list[str] = [
    "ARAL", "SHELL", "JET", "TOTAL", "ESSO", "AVIA", "TOTAL ENERGIES", "HEM", "HOYER", "ORLEN",
    "Q1", "STAR", "RAIFFEISEN", "AGIP", "OMV", "OIL!", "WESTFALEN", "ENI",
]

# Known brand variants in the data: mapped to their canonical brand name above.
BRAND_ALIASES: dict[str, str] = {
    "AVIA SCHMIDT":                    "AVIA",
    "AVIA XPRESS":                     "AVIA",
    "AVIA XPRESS AUTOMATENTANKSTELLE": "AVIA",
    "SHELL BASEDOW":                   "SHELL",
    "HOYER BEI DODENHOF":              "HOYER",
    "HOYER TANK-TREFF LINDAU":         "HOYER",
    "WESTFALEN TANKSTELLE":            "WESTFALEN",
    "WESTFALEN-TANKSTELLE":            "WESTFALEN",
    # names used in the station files since 2026 (not present in the old stations.parquet)
    "TOTALENERGIES":                   "TOTAL",
    "TOTALENERGIES AUTOHOF":           "TOTAL",
    "TOTALENERGIES TRUCKSTOP":         "TOTAL",
    "AGIP ENI":                        "AGIP",
}

BRAND_STATION = "brand_station"
FREE_STATION = "free_station"


def normalized_brand_expr(brand_col: str = "brand") -> pl.Expr:
    """Trimmed, upper-cased brand name with known aliases mapped to the canonical brand."""
    return (
        pl.col(brand_col)
        .str.strip_chars()
        .str.to_uppercase()
        .replace(BRAND_ALIASES)
    )


def station_type_expr(brand_col: str = "brand") -> pl.Expr:
    """'brand_station' for an exact match in BRANDS (after normalization), else 'free_station'."""
    brand = normalized_brand_expr(brand_col)
    return (
        pl.when(brand.is_not_null() & brand.is_in(BRANDS))
        .then(pl.lit(BRAND_STATION))
        .otherwise(pl.lit(FREE_STATION))
    )


def classify_stations(df: pl.DataFrame | pl.LazyFrame, brand_col: str = "brand"):
    """Adds the columns brand_normalized and station_type to a station table."""
    return df.with_columns(
        normalized_brand_expr(brand_col).alias("brand_normalized"),
        station_type_expr(brand_col).alias("station_type"),
    )
