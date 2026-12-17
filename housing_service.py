"""
Karachi Housing Finder: Pure Pandas + NumPy + SQLite service
============================================================
Task 1: ETL pipeline        -> run_housing_etl()
Task 2: SQLite joins        -> query_all_listings(), query_area_summary(), query_empty_areas()
Task 3: Closest home finder -> find_similar_homes()

Verify with:
  pytest -v tests/test_housing.py
"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
import numpy as np
import pandas as pd

# Use this mapping in Task 1 to standardize messy raw neighborhood strings
AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}

MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]

CLEAN_COLUMNS = ["listing_id", "title", "area_id", "area_name", "bedrooms", "baths", "sqft", "price_crore", "year_built"]


def run_housing_etl(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
    db_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """
    Task 1: Build a repeatable (idempotent) ETL pipeline.
      - Input:  untouched areas_df (6 rows) and raw_listings_df (23 rows)
      - Output: (clean_df with 20 rows, report dict) + SQLite DB + quality_report.json
    """
    # Work on a copy so the caller's raw DataFrame is never changed.
    clean = raw_listings_df.copy()
    report = {"raw_listings": len(clean)}

    # 1. Remove duplicate listings (same listing_id appearing twice).
    before = len(clean)
    clean = clean.drop_duplicates(subset=["listing_id"])
    report["duplicates_removed"] = before - len(clean)

    # 2. Normalize messy area names (" dha phase 6 ", "DHA-6" -> "DHA Phase 6"), then attach area_id.
    clean["area_name"] = clean["area_raw"].astype(str).str.strip().str.lower().map(AREA_MAP)
    area_lookup = dict(zip(areas_df["area_name"], areas_df["area_id"]))
    clean["area_id"] = clean["area_name"].map(area_lookup)
    report["unmapped_areas"] = int(clean["area_id"].isna().sum())

    # 3a. Drop impossible prices (zero or negative).
    before = len(clean)
    clean = clean[clean["price_crore"] > 0]
    report["negative_prices_dropped"] = before - len(clean)

    # 3b. Drop extreme outliers using the IQR rule: anything above Q3 + 1.5 * IQR.
    q1 = clean["price_crore"].quantile(0.25)
    q3 = clean["price_crore"].quantile(0.75)
    upper_limit = q3 + 1.5 * (q3 - q1)
    before = len(clean)
    clean = clean[clean["price_crore"] <= upper_limit]
    report["outlier_prices_dropped"] = before - len(clean)
    report["price_upper_limit"] = round(float(upper_limit), 2)

    # 4. Keep rows with blank year_built (no blind dropna!). Int64 allows whole numbers with blanks.
    clean["year_built"] = clean["year_built"].astype("Int64")
    report["missing_year_built_kept"] = int(clean["year_built"].isna().sum())
    report["clean_listings"] = len(clean)

    clean = clean[CLEAN_COLUMNS].reset_index(drop=True)

    # 5. Load: save both tables to SQLite. if_exists="replace" makes re-runs give the same result.
    # `closing(...)` makes sure the connection is closed when the block ends.
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        areas_df.to_sql("areas", conn, if_exists="replace", index=False)
        clean.to_sql("listings", conn, if_exists="replace", index=False)
        conn.commit()

    report_path = db_path.parent / "quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return clean, report


def query_all_listings(db_path: Path) -> pd.DataFrame:
    """Task 2a: Return all clean listings joined with neighborhood `zone` from SQLite."""
    sql = """
        SELECT l.listing_id, l.title, a.area_name, a.zone,
               l.bedrooms, l.baths, l.sqft, l.price_crore, l.year_built
        FROM listings l
        INNER JOIN areas a ON l.area_id = a.area_id
        ORDER BY l.listing_id ASC
    """
    with closing(sqlite3.connect(db_path)) as conn:
        df = pd.read_sql_query(sql, conn)
    # SQLite gives blank years back as decimals (2021.0); show them as whole numbers again.
    df["year_built"] = df["year_built"].astype("Int64")
    return df


def query_area_summary(db_path: Path, min_listings: int = 1) -> pd.DataFrame:
    """Task 2b: INNER JOIN + GROUP BY + parameterized HAVING COUNT(l.listing_id) >= ?."""
    sql = """
        SELECT a.area_name, a.zone,
               COUNT(l.listing_id)          AS listings,
               ROUND(AVG(l.price_crore), 2) AS avg_price_crore,
               ROUND(AVG(l.sqft), 0)        AS avg_sqft
        FROM listings l
        INNER JOIN areas a ON l.area_id = a.area_id
        GROUP BY a.area_name, a.zone
        HAVING COUNT(l.listing_id) >= ?
        ORDER BY avg_price_crore DESC
    """
    with closing(sqlite3.connect(db_path)) as conn:
        # `?` + params keeps the query safe from SQL injection (never build SQL with f-strings).
        return pd.read_sql_query(sql, conn, params=(min_listings,))


def query_empty_areas(db_path: Path) -> pd.DataFrame:
    """Task 2c: LEFT JOIN + WHERE l.listing_id IS NULL to find areas with zero listings."""
    sql = """
        SELECT a.area_id, a.area_name, a.zone
        FROM areas a
        LEFT JOIN listings l ON a.area_id = l.area_id
        WHERE l.listing_id IS NULL
        ORDER BY a.area_name
    """
    with closing(sqlite3.connect(db_path)) as conn:
        return pd.read_sql_query(sql, conn)


def find_similar_homes(
    listings_df: pd.DataFrame,
    target_bedrooms: int,
    target_sqft: int,
    target_price_crore: float,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Task 3: Rank the closest matching Karachi homes by [bedrooms, sqft, price_crore].
    Uses min-max scaling (0..1) + Euclidean distance (`np.linalg.norm(home_vec - target_vec)`).
    """
    # 1. Put the 3 features into a NumPy table: one row per home, one column per feature.
    raw_matrix = listings_df[MATCH_FEATURE_COLS].to_numpy(dtype=np.float64)

    # 2. Min-max scale each column to 0..1, so sqft (1800) doesn't drown out bedrooms (3).
    col_min = raw_matrix.min(axis=0)
    col_max = raw_matrix.max(axis=0)
    # If every home has the same value in a column, the span is 0; use 1 to avoid dividing by zero.
    safe_span = np.where(col_max - col_min == 0, 1.0, col_max - col_min)
    norm_matrix = (raw_matrix - col_min) / safe_span

    # 3. Scale the buyer's wish list with the SAME min and span, so both use the same ruler.
    target_raw = np.array([float(target_bedrooms), float(target_sqft), float(target_price_crore)])
    target_norm = (target_raw - col_min) / safe_span

    # 4. Euclidean distance = straight-line distance between each home and the target (0 = identical).
    distances = np.linalg.norm(norm_matrix - target_norm, axis=1)

    # 5. Turn distance into a 0..100% match. sqrt(3) is the biggest possible distance on a 0..1 ruler.
    max_dist = float(np.sqrt(len(MATCH_FEATURE_COLS)))
    match_pct = np.round(np.clip(1.0 - distances / max_dist, 0.0, 1.0) * 100, 1)

    ranked = listings_df.copy()
    ranked["match_pct"] = match_pct
    # Stretch goal: price per square foot in rupees (1 Crore = 10,000,000 PKR).
    ranked["price_per_sqft"] = (ranked["price_crore"] * 10_000_000 / ranked["sqft"]).round(0).astype(int)
    return ranked.sort_values("match_pct", ascending=False).head(top_n).reset_index(drop=True)
