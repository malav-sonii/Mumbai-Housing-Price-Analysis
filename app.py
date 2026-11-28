"""Local Streamlit presentation demo for the supplied Mumbai housing CSV."""
from pathlib import Path
import heapq
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Mumbai1.csv"
st.set_page_config(page_title="Mumbai Housing Price Analysis", page_icon="🏙️", layout="wide")
st.title("Mumbai Housing Price Analysis")
st.caption("A local, interactive analysis of Mumbai property listings")

def indian_number(value, decimals=0):
    """Format a number with Indian digit grouping: 12,34,567.89."""
    value = float(value)
    sign = "-" if value < 0 else ""
    rendered = f"{abs(value):.{decimals}f}"
    whole, dot, fraction = rendered.partition(".")
    if len(whole) > 3:
        last_three, leading = whole[-3:], whole[:-3]
        pairs = []
        while leading:
            pairs.insert(0, leading[-2:])
            leading = leading[:-2]
        whole = ",".join(pairs + [last_three])
    return sign + whole + (dot + fraction if dot else "")

def inr(value, decimals=0):
    return f"₹{indian_number(value, decimals)}"

if not DATA.exists():
    st.error("Mumbai1.csv is missing. Put it in the data folder beside app.py.")
    st.stop()

raw = pd.read_csv(DATA)
df = raw.loc[:, ~raw.columns.str.match(r"^Unnamed")].copy()
df = df.dropna(subset=["Price", "Area"]).copy()
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["Area"] = pd.to_numeric(df["Area"], errors="coerce")
df["No. of Bedrooms"] = pd.to_numeric(df["No. of Bedrooms"], errors="coerce")
df = df.dropna(subset=["Price", "Area", "No. of Bedrooms"])
df = df[(df["Price"] > 0) & (df["Area"] > 0)].copy()
amenity_cols = [c for c in df.columns if c not in ["Price", "Area", "Location", "No. of Bedrooms", "New/Resale"]]
df["Amenity_Count"] = df[amenity_cols].sum(axis=1)

st.sidebar.header("Filter the listings")
locations = ["All locations"] + sorted(df["Location"].dropna().unique().tolist())
chosen_location = st.sidebar.selectbox("Location", locations)
if chosen_location != "All locations":
    df = df[df["Location"] == chosen_location].copy()
st.sidebar.caption(f"All statistics and charts update for {len(df):,} selected listings.")

price = df["Price"].astype(float)
area_sqft = df["Area"].astype(float)
bedrooms = df["No. of Bedrooms"].astype(float)
q1, median, q3 = price.quantile([.25, .5, .75]).tolist()
iqr = q3 - q1
mode_price = price.mode().iloc[0]
skew_price = float(price.skew())
log_skew = float(np.log(price).skew())
correlation = float(np.corrcoef(area_sqft, price)[0, 1])

def fit_ols(y, predictors):
    x = np.column_stack([np.ones(len(predictors[0]))] + [np.asarray(v, dtype=float) for v in predictors])
    beta = np.linalg.lstsq(x, np.asarray(y, dtype=float), rcond=None)[0]
    fitted = x @ beta
    resid = np.asarray(y, dtype=float) - fitted
    r2 = 1 - (resid @ resid) / (((y - np.mean(y)) ** 2).sum())
    return beta, fitted, resid, float(r2)

simple_beta, simple_fit, simple_resid, simple_r2 = fit_ols(price, [area_sqft])
# Multiple regression uses area, bedroom count, and the ten most common locations.
top_locations = df["Location"].value_counts().head(10).index.tolist()
if df["Location"].nunique() > 1:
    loc_dummies = pd.get_dummies(df["Location"].where(df["Location"].isin(top_locations), "Other"), dtype=float)
    loc_dummies = loc_dummies.drop(columns=["Other"], errors="ignore")
else:
    # No location indicator is needed when the user filters to one location.
    loc_dummies = pd.DataFrame(index=df.index)
location_columns = list(loc_dummies.columns)
multi_features = [area_sqft, bedrooms] + [loc_dummies[c] for c in location_columns]
multi_features = [area_sqft, bedrooms, df["Amenity_Count"].astype(float), df["New/Resale"].astype(float)] + [loc_dummies[c] for c in location_columns]
multi_names = ["Area (sq ft)", "Bedrooms", "Amenity count", "New/Resale source code"] + [f"Location: {c}" for c in location_columns]
multi_beta, multi_fit, multi_resid, multi_r2 = fit_ols(price, multi_features)

# A deliberately synthetic point is added only to a temporary sensitivity copy.
extreme_price = float(price.max() * 10)
extreme_area = float(area_sqft.min())
with_outlier_price = pd.concat([price, pd.Series([extreme_price])], ignore_index=True)
with_outlier_area = pd.concat([area_sqft, pd.Series([extreme_area])], ignore_index=True)
outlier_values = {
    "Mean": (float(price.mean()), float(with_outlier_price.mean())),
    "Median": (float(price.median()), float(with_outlier_price.median())),
    "Std. deviation": (float(price.std()), float(with_outlier_price.std())),
    "Pearson r (area vs price)": (correlation, float(np.corrcoef(with_outlier_area, with_outlier_price)[0, 1])),
}

# Independent median algorithms for the project DSA demonstration.
sorted_values = sorted(price.tolist())
mid = len(sorted_values) // 2
sort_median = sorted_values[mid] if len(sorted_values) % 2 else (sorted_values[mid - 1] + sorted_values[mid]) / 2
lower, upper = [], []
running_median = None
for value in price:
    x = float(value)
    if not lower or x <= -lower[0]:
        heapq.heappush(lower, -x)
    else:
        heapq.heappush(upper, x)
    if len(lower) > len(upper) + 1:
        heapq.heappush(upper, -heapq.heappop(lower))
    elif len(upper) > len(lower):
        heapq.heappush(lower, -heapq.heappop(upper))
    if len(lower) == len(upper):
        running_median = (-lower[0] + upper[0]) / 2
    else:
        running_median = -lower[0]

# SQLite grouped median query for the DBMS demonstration.
with sqlite3.connect(":memory:") as conn:
    df[["Location", "Price", "Area", "No. of Bedrooms"]].to_sql("properties", conn, index=False, if_exists="replace")
    grouped = pd.read_sql_query("""
        WITH ranked AS (
          SELECT Location, Price,
                 ROW_NUMBER() OVER (PARTITION BY Location ORDER BY Price) AS rn,
                 COUNT(*) OVER (PARTITION BY Location) AS n
          FROM properties
        )
        SELECT Location, COUNT(*) AS listings,
               AVG(CASE WHEN rn IN ((n + 1) / 2, (n + 2) / 2) THEN Price END) AS median_price
        FROM ranked GROUP BY Location ORDER BY listings DESC LIMIT 12
    """, conn)

tab_overview, tab_stats, tab_models, tab_outlier, tab_db = st.tabs([
    "Overview", "Statistics", "Regression & residuals", "Outlier experiment", "SQL & median algorithms"
])

with tab_overview:
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Listings analyzed", f"{len(df):,}")
    c2.metric("Locations", f"{df['Location'].nunique():,}")
    c3.metric("Median price", inr(median))
    c4.metric("Median area", f"{area_sqft.median():,.0f} sq ft")
    st.info("One row is a property listing. Prices are in Indian rupees (₹), and area is in square feet. The first CSV column is an exported row index and is excluded from analysis.")
    st.write("**Question:** How are Mumbai listing prices related to property area, bedroom count, and location?")
    st.write(f"In the supplied file, the average price is {inr(price.mean())}, compared with a median price of {inr(median)}. The difference reflects a strongly right-skewed price distribution.")
    st.subheader("Listing preview")
    st.dataframe(df.head(12), hide_index=True, use_container_width=True)

with tab_stats:
    st.subheader("Price distribution")
    left, right = st.columns(2)
    cutoff_95 = float(price.quantile(.95))
    core_prices = price[price <= cutoff_95]
    upper_tail = price[price > cutoff_95]
    fig, (ax_core, ax_tail) = plt.subplots(1, 2, figsize=(8, 3.6), gridspec_kw={"width_ratios": [3, 1]})
    ax_core.hist(core_prices, bins=32, color="#2878B5", edgecolor="white")
    ax_core.set(title="Main 95% of listings", xlabel="Price (₹ crore)", ylabel="Listings")
    ax_tail.hist(upper_tail, bins=12, color="#D48645", edgecolor="white")
    ax_tail.set(title="Top 5% tail", xlabel="Price (₹ crore)", ylabel="Listings")
    for ax in (ax_core, ax_tail):
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"₹{x/1e7:.1f}"))
        ax.grid(axis="y", alpha=.15)
    ax_core.text(.02, .96, f"n={len(core_prices):,}", transform=ax_core.transAxes, va="top", fontsize=8)
    ax_tail.text(.04, .96, f"n={len(upper_tail):,}", transform=ax_tail.transAxes, va="top", fontsize=8)
    fig.suptitle("Listing prices — split scale to show the long upper tail", fontsize=11)
    fig.tight_layout()
    left.pyplot(fig, use_container_width=True)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(np.log(price), bins=35, color="#2878B5", edgecolor="white")
    ax.set(title="Log of price", xlabel="Natural log of price (₹)", ylabel="Listings")
    right.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(f"The first panel shows {len(core_prices):,} listings up to the 95th percentile; the separate tail panel shows all {len(upper_tail):,} higher-priced listings. No records are removed. The log-price chart below includes every listing.")
    stat_rows = []
    for name, series in [("Price (₹)", price), ("Area (sq ft)", area_sqft), ("Bedrooms", bedrooms)]:
        q_1, q_3 = series.quantile([.25, .75])
        stat_rows.append({"Measure": name, "Mean": series.mean(), "Median": series.median(), "Mode": series.mode().iloc[0],
                          "Q1": q_1, "Q3": q_3, "IQR": q_3-q_1, "Skewness": series.skew()})
    st.dataframe(pd.DataFrame(stat_rows).style.format({col: (lambda v: f"{indian_number(v, 2)}") for col in ["Mean", "Median", "Mode", "Q1", "Q3", "IQR"]} | {"Skewness": "{:.3f}"}), hide_index=True, use_container_width=True)
    st.caption(f"Price skewness: {skew_price:.2f}; after log transform: {log_skew:.2f}. The log transform reduces the long right tail.")
    st.write("**Interpretation:** the mean is above the median because a small number of very expensive listings stretch the right tail. The median is more resistant to these extreme prices.")
    st.write("**Bootstrap 95% confidence intervals for the selected listings** (percentile method; 500 resamples):")
    @st.cache_data(show_spinner=False)
    def bootstrap_price_ci(values, reps=500):
        vals = np.asarray(values, dtype=float)
        rng = np.random.default_rng(20261127)
        means, medians = [], []
        for start in range(0, reps, 50):
            sample = rng.choice(vals, size=(min(50, reps-start), len(vals)), replace=True)
            means.extend(sample.mean(axis=1))
            medians.extend(np.median(sample, axis=1))
        return np.quantile(means, [.025, .975]), np.quantile(medians, [.025, .975])
    mean_ci, median_ci = bootstrap_price_ci(price.to_numpy())
    st.write(f"Mean: {inr(mean_ci[0])}–{inr(mean_ci[1])}  |  Median: {inr(median_ci[0])}–{inr(median_ci[1])}")
    st.subheader("Median listing price by location")
    loc_summary = (df.groupby("Location", as_index=False)
                   .agg(listings=("Price", "size"), median_price=("Price", "median"))
                   .nlargest(10, "listings").sort_values("median_price"))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(loc_summary["Location"], loc_summary["median_price"] / 1e7, color="#3c89ad")
    ax.set(title="Top 10 locations by listing count", xlabel="Median listing price (₹ crore)", ylabel="Location")
    ax.grid(axis="x", alpha=.2)
    for y, (_, row) in enumerate(loc_summary.iterrows()):
        ax.text(row["median_price"] / 1e7, y, f"  n={int(row['listings'])}", va="center", fontsize=8)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab_models:
    st.subheader("Price and area")
    a, b, c = st.columns(3)
    a.metric("Pearson correlation", f"{correlation:.3f}")
    b.metric("Simple model R²", f"{simple_r2:.3f}")
    c.metric("Multiple model R²", f"{multi_r2:.3f}")
    area_cut = float(area_sqft.quantile(.95))
    price_cut = float(price.quantile(.95))
    scatter_core = (area_sqft <= area_cut) & (price <= price_cut)
    scatter_tail = ~scatter_core
    fig, (ax_core, ax_tail) = plt.subplots(1, 2, figsize=(9, 4.5), gridspec_kw={"width_ratios": [3, 1]})
    ax_core.scatter(area_sqft[scatter_core], price[scatter_core], s=10, alpha=.15, color="#2878B5", rasterized=True)
    ax_tail.scatter(area_sqft[scatter_tail], price[scatter_tail], s=12, alpha=.32, color="#D48645", rasterized=True)
    for ax, subset, title in [(ax_core, scatter_core, "Main range"), (ax_tail, scatter_tail, "Upper tail")]:
        xline = np.linspace(float(area_sqft[subset].min()), float(area_sqft[subset].max()), 100)
        ax.plot(xline, simple_beta[0] + simple_beta[1]*xline, color="#D04A59", linewidth=2)
        ax.set(title=f"{title} (n={int(subset.sum()):,})", xlabel="Area (sq ft)", ylabel="Price (₹ crore)")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"₹{x/1e7:.1f}"))
        ax.grid(alpha=.16)
    ax_core.text(.02, .97, f"Area ≤ {indian_number(area_cut)} sq ft\nPrice ≤ {inr(price_cut)}", transform=ax_core.transAxes, va="top", fontsize=8, bbox={"facecolor":"white","alpha":.8,"edgecolor":"none"})
    fig.suptitle("Listing price vs. area — split panels retain the full sample")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(f"Main panel: area and price at or below their respective 95th percentiles ({int(scatter_core.sum()):,} listings). Tail panel: all other listings ({int(scatter_tail.sum()):,}). Every selected listing appears in one panel.")
    st.write(f"Simple regression: estimated price = {inr(simple_beta[0])} + {inr(simple_beta[1])} per additional square foot. This describes an average association in these listings, not a guaranteed price change.")
    st.write("Multiple regression uses area, bedroom count, amenity count, the source New/Resale code, and indicators for the ten most common locations. All other locations form the reference group. The source does not explain whether code 0 or 1 means New or Resale, so the model keeps the numeric code and does not guess.")
    coef_table = pd.DataFrame({"Feature": ["Intercept"] + multi_names, "Coefficient (₹)": multi_beta})
    st.dataframe(coef_table.head(8).style.format({"Coefficient (₹)": lambda v: inr(v)}), hide_index=True, use_container_width=True)
    residual_low, residual_high = np.quantile(multi_resid, [.025, .975])
    fitted_cut = float(np.quantile(multi_fit, .95))
    residual_core = (multi_fit <= fitted_cut) & (multi_resid >= residual_low) & (multi_resid <= residual_high)
    residual_tail = ~residual_core
    fig, (ax_core, ax_tail) = plt.subplots(1, 2, figsize=(9, 3.7), gridspec_kw={"width_ratios": [3, 1]})
    for ax, mask, title, color in [(ax_core, residual_core, "Main residual range", "#2878B5"), (ax_tail, residual_tail, "Tail points", "#D48645")]:
        ax.scatter(multi_fit[mask], multi_resid[mask], s=9, alpha=.2, color=color, rasterized=True)
        ax.axhline(0, color="#D04A59", linewidth=1.5)
        ax.set(title=f"{title} (n={int(mask.sum()):,})", xlabel="Fitted price (₹ crore)", ylabel="Residual (₹ crore)")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"₹{x/1e7:.1f}"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"₹{x/1e7:.1f}"))
        ax.grid(alpha=.16)
    fig.suptitle("Multiple regression residuals vs. fitted values")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(f"Residuals are observed prices minus fitted prices. The main panel contains fitted values up to their 95th percentile and residuals between the 2.5th and 97.5th percentiles; the tail panel shows every other observation. All {len(df):,} listings are included across the two panels. RMSE: {inr(np.sqrt(np.mean(multi_resid**2)))}.")

with tab_outlier:
    st.subheader("Effect of one extreme value")
    st.write("The added record is artificial and is used only for this required sensitivity experiment. It is not included in the normal analysis or listing preview.")
    st.caption(f"Synthetic point: area {indian_number(extreme_area)} sq ft and price {inr(extreme_price)} (10 times the observed maximum price).")
    comp = pd.DataFrame([{"Measure": k, "Original listings": inr(v[0], 2) if i < 3 else f"{v[0]:.3f}", "With synthetic point": inr(v[1], 2) if i < 3 else f"{v[1]:.3f}"} for i,(k,v) in enumerate(outlier_values.items())])
    st.dataframe(comp, hide_index=True, use_container_width=True)
    st.write("The experiment shows how one extreme paired value can move the mean and standard deviation, while the median is more resistant. Correlation can also change when the unusual point affects both variables.")

with tab_db:
    st.subheader("Database and data-structures results")
    st.write("Grouped medians are calculated with a SQLite window-function query over the supplied listings.")
    grouped["median_price"] = grouped["median_price"].map(inr)
    st.dataframe(grouped.rename(columns={"Location":"Location", "listings":"Listings", "median_price":"Median price"}), hide_index=True, use_container_width=True)
    st.write("**Median algorithm comparison**")
    st.write(f"Sorting-based median: {inr(sort_median)}  |  Two-heap running median: {inr(running_median)}  |  Pandas median: {inr(price.median())}")
    st.caption("Sorting takes O(n log n) time. A two-heap method maintains the running median as values arrive.")

with st.expander("Data quality note"):
    st.write(f"Raw file: {len(raw):,} rows and {raw.shape[1]} columns. The unnamed first column is a row index, not a property feature. The analyzed fields have {df[['Price','Area','Location','No. of Bedrooms']].isna().sum().sum()} missing values after type conversion. Exact duplicate rows in the raw file: {raw.duplicated().sum()}.")
    st.write("The file contains no listing-date column, so this demo cannot verify when the listings were collected. Treat these as prices in the supplied listings, not confirmed final transaction prices.")
