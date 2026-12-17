"""
Karachi Housing Finder (Streamlit UI)
=====================================
Run: streamlit run app.py

REAL-WORLD PROBLEM STATEMENT:
- A Karachi property portal receives messy housing listings with inconsistent neighborhood
  names (" dha phase 6 ", "DHA-6", "gulshan"), duplicate listings, and typo prices (-2.5 Cr,
  999 Cr). Homebuyers want to pick their preferred bedrooms, sq ft, and budget and instantly
  see the closest matching homes, plus honest neighborhood and bedroom price charts.

Work order:
1. Complete Tasks 1-3 in `housing_service.py` until `pytest` passes green.
2. Complete Task 4 (the 3 honest charts + "How to read" captions) in View 3 below.
"""

from html import escape
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from housing_service import (
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "cleaned" / "karachi_housing.db"

st.set_page_config(page_title="Karachi Housing Finder", page_icon="🏠", layout="wide")

# Page styling. Colors use semi-transparent grays so cards look right in both light and dark mode.
st.markdown(
    """
<style>
.hero {
    background: linear-gradient(120deg, #0b6e4f 0%, #12a06e 100%);
    color: #ffffff;
    padding: 28px 32px;
    border-radius: 14px;
    margin-bottom: 18px;
}
.hero__eyebrow { font-size: 0.8rem; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.85; }
.hero__title { font-size: 2.1rem; font-weight: 700; margin: 4px 0 6px; line-height: 1.2; }
.hero__text { font-size: 1rem; opacity: 0.92; margin: 0; }

.home-card {
    border: 1px solid rgba(128, 128, 128, 0.25);
    background: rgba(128, 128, 128, 0.05);
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 16px;
}
.home-card__top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
.home-card__match { background: #12a06e; color: #ffffff; font-size: 0.75rem; font-weight: 600;
                    padding: 3px 10px; border-radius: 999px; }
.home-card__match--best { background: #e8a317; }
.home-card__zone { font-size: 0.75rem; opacity: 0.7; }
.home-card__price { font-size: 1.5rem; font-weight: 700; color: #12a06e; }
.home-card__price small { font-size: 0.85rem; font-weight: 600; }
.home-card__title { font-weight: 600; margin-top: 2px; }
.home-card__location { font-size: 0.85rem; opacity: 0.75; margin-bottom: 10px; }
.home-card__specs { display: flex; gap: 14px; font-size: 0.85rem; flex-wrap: wrap; }
.home-card__bar { height: 6px; background: rgba(128, 128, 128, 0.2); border-radius: 999px; margin: 12px 0 8px; }
.home-card__bar div { height: 100%; background: #12a06e; border-radius: 999px; }
.home-card__footer { font-size: 0.8rem; opacity: 0.7; }
</style>
""",
    unsafe_allow_html=True,
)


def listing_card(home: pd.Series, is_best: bool) -> str:
    """Build the HTML for one property card (escape() stops listing text from breaking the HTML)."""
    year = "N/A" if pd.isna(home["year_built"]) else str(home["year_built"])
    match_class = "home-card__match home-card__match--best" if is_best else "home-card__match"
    match_label = f"⭐ Best match · {home['match_pct']}%" if is_best else f"{home['match_pct']}% match"
    # No indentation inside the HTML: Markdown treats indented lines as code blocks.
    return (
        '<div class="home-card">'
        f'<div class="home-card__top"><span class="{match_class}">{match_label}</span>'
        f'<span class="home-card__zone">{escape(home["zone"])} Zone</span></div>'
        f'<div class="home-card__price">PKR {home["price_crore"]:.2f} <small>Crore</small></div>'
        f'<div class="home-card__title">{escape(home["title"])}</div>'
        f'<div class="home-card__location">📍 {escape(home["area_name"])}, Karachi</div>'
        '<div class="home-card__specs">'
        f'<span>🛌 {home["bedrooms"]} Beds</span><span>🛁 {home["baths"]} Baths</span>'
        f'<span>📐 {home["sqft"]:,} sq ft</span></div>'
        f'<div class="home-card__bar"><div style="width:{home["match_pct"]}%"></div></div>'
        f'<div class="home-card__footer">PKR {home["price_per_sqft"]:,} / sq ft · Built {year} · {home["listing_id"]}</div>'
        "</div>"
    )


areas_raw_df = pd.read_csv(RAW_DIR / "areas.csv")
listings_raw_df = pd.read_csv(RAW_DIR / "listings_raw.csv")

# Step 1: Run student's ETL (shows a friendly TODO reminder until Task 1 is implemented)
try:
    if "housing_report" not in st.session_state or not DB_PATH.exists():
        _, initial_report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
        st.session_state["housing_report"] = initial_report
    report = st.session_state["housing_report"]
    listings_df = query_all_listings(DB_PATH)
except NotImplementedError as todo_err:
    st.warning(f"**Starter TODO:** {todo_err}")
    st.info("Open `week2/day2/04_takehome_karachi_housing/housing_service.py` and follow the `# TODO` hints.")
    with st.expander("Preview Untouched Raw Data (`data/raw/`)", expanded=True):
        st.dataframe(listings_raw_df, width="stretch", hide_index=True)
    st.stop()

st.markdown(
    '<div class="hero">'
    '<div class="hero__eyebrow">Karachi · Property Search</div>'
    '<div class="hero__title">Find your next home in Karachi</div>'
    f'<p class="hero__text">{report["clean_listings"]} verified listings across '
    f'{listings_df["area_name"].nunique()} neighborhoods. Pick bedrooms, size and budget '
    "to see the closest matches.</p>"
    "</div>",
    unsafe_allow_html=True,
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Raw Listings", report["raw_listings"], border=True)
col2.metric("Duplicates Removed", report["duplicates_removed"], border=True)
col3.metric(
    "Bad / Outlier Prices Dropped",
    report["negative_prices_dropped"] + report["outlier_prices_dropped"],
    border=True,
)
col4.metric("Clean Karachi Homes", report["clean_listings"], border=True)

st.divider()

active_view = st.radio(
    "Select View:",
    options=[
        "1. Find Similar Homes (Matcher)",
        "2. Neighborhood SQL Explorer",
        "3. Honest EDA Charts (Task 4)",
        "4. Raw vs Clean ETL Audit",
    ],
    horizontal=True,
    key="takehome_housing_view",
)

if active_view == "1. Find Similar Homes (Matcher)":
    with st.container(border=True):
        st.subheader("🔍 Pick Your Ideal Home Specs")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            target_bedrooms = st.radio("Bedrooms", options=[2, 3, 4, 5], index=1, horizontal=True, key="bed_choice")
        with c2:
            target_sqft = st.slider(
                "Area (Sq Ft)", min_value=900, max_value=4500, value=1800, step=100, key="sqft_choice"
            )
        with c3:
            target_price = st.slider(
                "Target Budget (PKR Crore)", min_value=1.0, max_value=12.0, value=3.8, step=0.2, key="price_choice"
            )
        with c4:
            area_options = ["All Areas"] + sorted(listings_df["area_name"].unique().tolist())
            selected_area = st.selectbox("Area Filter (optional)", area_options, key="area_filter")

    candidate_df = listings_df if selected_area == "All Areas" else listings_df[listings_df["area_name"] == selected_area]
    try:
        matches_df = find_similar_homes(
            candidate_df,
            target_bedrooms=target_bedrooms,
            target_sqft=target_sqft,
            target_price_crore=target_price,
            top_n=5,
        )
        st.markdown(f"#### Top {len(matches_df)} matching homes")
        # Show the cards in rows of 3.
        for row_start in range(0, len(matches_df), 3):
            row = matches_df.iloc[row_start : row_start + 3]
            for col, (position, home) in zip(st.columns(3), row.iterrows()):
                col.markdown(listing_card(home, is_best=position == 0), unsafe_allow_html=True)

        with st.expander("View results as a table"):
            st.dataframe(matches_df, width="stretch", hide_index=True)
    except NotImplementedError as todo_err:
        st.warning(f"**Starter TODO:** {todo_err}")

elif active_view == "2. Neighborhood SQL Explorer":
    st.subheader("SQLite Joins & `HAVING`")
    min_listings = st.radio("Minimum Listings (`HAVING COUNT(*) >= ?`)", options=[1, 3, 4], index=0, horizontal=True)
    try:
        st.markdown("**Active Neighborhoods (`INNER JOIN + HAVING`):**")
        st.dataframe(query_area_summary(DB_PATH, min_listings=min_listings), width="stretch", hide_index=True)
        st.markdown("**Neighborhoods With ZERO Listings (`LEFT JOIN + IS NULL`):**")
        st.dataframe(query_empty_areas(DB_PATH), width="stretch", hide_index=True)
    except NotImplementedError as todo_err:
        st.warning(f"**Starter TODO:** {todo_err}")

elif active_view == "3. Honest EDA Charts (Task 4)":
    st.subheader("Karachi Housing Market Charts")
    sns.set_theme(style="whitegrid")
    # Give each neighborhood one fixed color, so it looks the same in every chart.
    area_names = sorted(listings_df["area_name"].unique())
    area_palette = dict(zip(area_names, sns.color_palette(n_colors=len(area_names))))

    chart_col1, chart_col2 = st.columns(2)

    # Chart 1: Median Price by Neighborhood (median, so one expensive home can't distort the bar).
    with chart_col1:
        median_by_area = (
            listings_df.groupby("area_name", as_index=False)["price_crore"]
            .median()
            .sort_values("price_crore", ascending=False)
        )
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(
            data=median_by_area, x="area_name", y="price_crore",
            hue="area_name", palette=area_palette, legend=False, ax=ax,
        )
        # Honest chart: y-axis starts at 0, so bar heights compare fairly.
        ax.set_ylim(0, median_by_area["price_crore"].max() * 1.2)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.2f Cr", padding=3)
        ax.set_title("Median Price by Neighborhood")
        ax.set_xlabel("Neighborhood")
        ax.set_ylabel("Median Price (PKR Crore)")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.info(
            "**How to read:** Each bar is one neighborhood. Taller bar = a typical home there costs more. "
            "The number on top is the median (middle) price, so one very expensive home can't pull it up."
        )

    # Chart 2: Median Price by Bedrooms.
    with chart_col2:
        median_by_bed = listings_df.groupby("bedrooms", as_index=False)["price_crore"].median()
        median_by_bed["bed_label"] = median_by_bed["bedrooms"].astype(str) + " Bed"
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(data=median_by_bed, x="bed_label", y="price_crore", hue="bed_label", legend=False, ax=ax)
        ax.set_ylim(0, median_by_bed["price_crore"].max() * 1.2)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.2f Cr", padding=3)
        ax.set_title("Median Price by Bedrooms")
        ax.set_xlabel("Bedrooms")
        ax.set_ylabel("Median Price (PKR Crore)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.info(
            "**How to read:** Each bar is a home size by bedroom count. Going left to right, "
            "you can see how much the typical price rises with every extra bedroom."
        )

    # Chart 3: Size vs Price, one dot per home, colored by neighborhood.
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.scatterplot(
        data=listings_df, x="sqft", y="price_crore",
        hue="area_name", hue_order=area_names, palette=area_palette, s=110, ax=ax,
    )
    ax.set_ylim(0, listings_df["price_crore"].max() * 1.1)
    ax.legend(title="Neighborhood", loc="upper left")
    ax.set_title("Area (Sq Ft) vs Price (PKR Crore)")
    ax.set_xlabel("Area (Sq Ft)")
    ax.set_ylabel("Price (PKR Crore)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.info(
        "**How to read:** Every dot is 1 home. Further right = bigger; higher up = pricier. "
        "Dots of the same color are in the same neighborhood. A dot higher than others of the same size "
        "means that neighborhood charges more per square foot."
    )

else:
    st.subheader("Raw vs Clean ETL Audit")
    if st.button("Re-Run Repeatable ETL Pipeline", type="primary"):
        _, fresh_report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
        st.session_state["housing_report"] = fresh_report
        st.success("ETL re-ran cleanly! Row counts remain identical.")
    left_col, right_col = st.columns([2, 1])
    with left_col:
        st.dataframe(listings_raw_df, width="stretch", hide_index=True)
    with right_col:
        st.json(report)
