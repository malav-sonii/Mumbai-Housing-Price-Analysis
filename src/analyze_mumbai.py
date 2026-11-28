"""Reproducible Project 15 analysis for the supplied Mumbai listing CSV."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr
from statsmodels.stats.diagnostic import het_breuschpagan

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "Mumbai1.csv"
OUT = ROOT / "output"
CHARTS = OUT / "charts"
OUT.mkdir(exist_ok=True)
CHARTS.mkdir(exist_ok=True)
RNG = np.random.default_rng(20261127)


def clean_data() -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(SOURCE)
    original_shape = list(raw.shape)
    df = raw.loc[:, ~raw.columns.astype(str).str.match(r"^Unnamed")].copy()
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.select_dtypes(include="object"):
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace("", pd.NA)
    numeric = [c for c in df.columns if c not in ("Location",)]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    missing_before = int(df.isna().sum().sum())
    required = ["Price", "Area", "Location", "No. of Bedrooms"]
    invalid_positive = int(((df["Price"] <= 0) | (df["Area"] <= 0)).sum())
    df = df.dropna(subset=required)
    df = df[(df["Price"] > 0) & (df["Area"] > 0)].copy()
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    amenity_cols = [c for c in df.columns if c not in required + ["New/Resale"]]
    # Verify binary coded amenities before using them as counts.
    binary_checks = {c: sorted(df[c].dropna().unique().tolist()) for c in amenity_cols}
    df["Amenity_Count"] = df[amenity_cols].sum(axis=1)
    report = {
        "source_file": "data/Mumbai1.csv",
        "raw_rows": original_shape[0], "raw_columns": original_shape[1],
        "removed_exported_index_columns": original_shape[1] - (len(raw.columns) - sum(str(c).startswith("Unnamed") for c in raw.columns)),
        "missing_values_after_index_removal_before_cleaning": missing_before,
        "rows_with_nonpositive_price_or_area_removed": invalid_positive,
        "exact_duplicate_rows_removed": duplicates,
        "clean_rows": len(df), "clean_columns_including_derived_amenity_count": len(df.columns),
        "unique_locations": int(df["Location"].nunique()),
        "new_resale_codes": {str(k): int(v) for k, v in df["New/Resale"].value_counts().sort_index().items()},
        "amenity_values_verified": binary_checks,
        "notes": [
            "The unnamed first column is an exported row index and is excluded.",
            "No listing-date column exists; recency cannot be assessed.",
            "Prices are asking/listing values in the supplied file, not verified sale prices.",
            "New/Resale codes remain numeric because the source does not document their labels.",
        ],
    }
    df.to_csv(OUT / "cleaned_mumbai.csv", index=False)
    (OUT / "data_quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return df, report


def descriptive(series: pd.Series) -> dict:
    q = series.quantile([.25, .5, .75])
    modes = series.mode()
    return {"count": int(series.count()), "mean": float(series.mean()), "median": float(q.loc[.5]),
            "mode": float(modes.iloc[0]), "mode_count": int(series.value_counts().iloc[0]),
            "q1": float(q.loc[.25]), "q3": float(q.loc[.75]), "iqr": float(q.loc[.75]-q.loc[.25]),
            "std_sample": float(series.std()), "skewness": float(series.skew()),
            "minimum": float(series.min()), "maximum": float(series.max())}


def bootstrap_ci(series: pd.Series, reps: int = 1500) -> dict:
    vals = series.to_numpy(dtype=float)
    means, medians = np.empty(reps), np.empty(reps)
    # Batch to keep peak memory low while resampling rows with replacement.
    batch = 100
    for start in range(0, reps, batch):
        b = min(batch, reps-start)
        sample = RNG.choice(vals, size=(b, len(vals)), replace=True)
        means[start:start+b] = sample.mean(axis=1)
        medians[start:start+b] = np.median(sample, axis=1)
    return {"replicates": reps, "confidence_level": .95,
            "mean_ci_percentile": np.quantile(means, [.025, .975]).tolist(),
            "median_ci_percentile": np.quantile(medians, [.025, .975]).tolist(),
            "method": "Percentile bootstrap; 1,500 row-resamples with replacement; seed 20261127"}


def fit_models(df: pd.DataFrame) -> dict:
    y = df["Price"].astype(float)
    simple_x = sm.add_constant(df[["Area"]].astype(float))
    simple = sm.OLS(y, simple_x).fit(cov_type="HC3")
    top = df["Location"].value_counts().head(10).index.tolist()
    loc = df["Location"].where(df["Location"].isin(top), "Other")
    dummies = pd.get_dummies(loc, prefix="Location", dtype=float)
    # Keep the "Other" category as the explicit reference group.
    dummies = dummies.drop(columns=["Location_Other"], errors="ignore")
    x = pd.concat([df[["Area", "No. of Bedrooms", "Amenity_Count", "New/Resale"]].astype(float).reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    x = sm.add_constant(x)
    multi = sm.OLS(y.reset_index(drop=True), x).fit(cov_type="HC3")
    fitted, resid = multi.fittedvalues.to_numpy(), multi.resid.to_numpy()
    bp = het_breuschpagan(multi.resid, multi.model.exog)
    # Formula-fit without location dummies is included as a clarity benchmark.
    result = {
        "simple": {"formula": "Price ~ Area", "n": int(simple.nobs), "intercept": float(simple.params["const"]),
                   "area_slope_per_sqft": float(simple.params["Area"]), "area_slope_95ci": [float(v) for v in simple.conf_int().loc["Area"]],
                   "r_squared": float(simple.rsquared), "adjusted_r_squared": float(simple.rsquared_adj)},
        "multiple": {"formula": "Price ~ Area + Bedrooms + Amenity_Count + New/Resale + indicators for top 10 locations (Other reference)",
                     "n": int(multi.nobs), "r_squared": float(multi.rsquared), "adjusted_r_squared": float(multi.rsquared_adj),
                     "rmse": float(np.sqrt(np.mean(resid**2))), "mae": float(np.mean(np.abs(resid))),
                     "residual_mean": float(np.mean(resid)), "residual_std": float(np.std(resid, ddof=1)),
                     "breusch_pagan_lm": float(bp[0]), "breusch_pagan_p_value": float(bp[1]),
                     "coefficients": {str(k): {"estimate": float(v), "robust_95ci": [float(z) for z in multi.conf_int().loc[k]]}
                                      for k, v in multi.params.items()},
                     "reference_location_group": "Other (all locations outside top 10 by row count)",
                     "interpretation_note": "Each slope is an adjusted association holding the model's other predictors fixed; not a causal effect."},
    }
    pd.DataFrame({"observed_price": y, "fitted_price": multi.fittedvalues, "residual": multi.resid}).to_csv(OUT / "multiple_model_residuals.csv", index=False)
    return result, simple, multi


def outlier_experiment(df: pd.DataFrame) -> dict:
    p, a = df["Price"].astype(float), df["Area"].astype(float)
    synthetic = {"Area": float(a.min()), "Price": float(p.max() * 10), "label": "Synthetic teaching point; excluded from source and clean data"}
    p2 = pd.concat([p, pd.Series([synthetic["Price"]])], ignore_index=True)
    a2 = pd.concat([a, pd.Series([synthetic["Area"]])], ignore_index=True)
    before_r = float(pearsonr(a, p).statistic)
    after_r = float(pearsonr(a2, p2).statistic)
    result = {"synthetic_point": synthetic, "comparison": {
        "mean": [float(p.mean()), float(p2.mean())], "median": [float(p.median()), float(p2.median())],
        "sample_standard_deviation": [float(p.std()), float(p2.std())], "pearson_r_area_price": [before_r, after_r]},
        "note": "One synthetic observation is appended only in this calculation; it is never written into cleaned_mumbai.csv."}
    pd.DataFrame([{"measure": k, "real_data": v[0], "with_synthetic_outlier": v[1], "change": v[1]-v[0]}
                  for k, v in result["comparison"].items()]).to_csv(OUT / "outlier_experiment.csv", index=False)
    return result


def median_algorithms(values: pd.Series) -> dict:
    arr = values.to_numpy(dtype=float)
    t0 = time.perf_counter(); ordered = sorted(arr.tolist()); sort_time = time.perf_counter()-t0
    n = len(ordered); sort_med = ordered[n//2] if n % 2 else (ordered[n//2-1]+ordered[n//2])/2
    import heapq
    low, high = [], []; running = None
    t0 = time.perf_counter()
    for val in arr:
        if not low or val <= -low[0]: heapq.heappush(low, -float(val))
        else: heapq.heappush(high, float(val))
        if len(low) > len(high)+1: heapq.heappush(high, -heapq.heappop(low))
        elif len(high) > len(low): heapq.heappush(low, -heapq.heappop(high))
        running = (-low[0]+high[0])/2 if len(low)==len(high) else -low[0]
    heap_time = time.perf_counter()-t0
    return {"n": len(arr), "pandas_median": float(np.median(arr)), "sorting_median": float(sort_med),
            "two_heap_final_running_median": float(running), "sorting_time_seconds_observed": sort_time,
            "two_heap_time_seconds_observed": heap_time,
            "complexities": {"sorting_median": "O(n log n) time; O(n) storage", "two_heap_running_median": "O(log n) insertion; O(1) median lookup; O(n) storage"}}


def sql_outputs(df: pd.DataFrame) -> None:
    db = OUT / "mumbai_housing.sqlite"
    with sqlite3.connect(db) as conn:
        df.to_sql("properties", conn, if_exists="replace", index=False)
        q = """WITH ranked AS (
          SELECT Location, Price, ROW_NUMBER() OVER (PARTITION BY Location ORDER BY Price) AS rn,
                 COUNT(*) OVER (PARTITION BY Location) AS n
          FROM properties
        )
        SELECT Location, COUNT(*) AS listings,
               AVG(CASE WHEN rn IN ((n+1)/2, (n+2)/2) THEN Price END) AS median_price
        FROM ranked GROUP BY Location ORDER BY listings DESC"""
        pd.read_sql_query(q, conn).to_csv(OUT / "sql_grouped_medians.csv", index=False)
        pd.read_sql_query("SELECT Location, COUNT(*) AS listings, AVG(Price) AS mean_price, MIN(Price) AS min_price, MAX(Price) AS max_price FROM properties GROUP BY Location ORDER BY listings DESC LIMIT 20", conn).to_csv(OUT / "sql_top_locations.csv", index=False)


def make_charts(df: pd.DataFrame, simple, multi) -> None:
    plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    cutoff = df.Price.quantile(.95)
    main_prices = df.loc[df.Price <= cutoff, "Price"]
    tail_prices = df.loc[df.Price > cutoff, "Price"]
    fig, (ax_main, ax_tail) = plt.subplots(1, 2, figsize=(8.2, 4.1), gridspec_kw={"width_ratios": [3, 1]})
    ax_main.hist(main_prices, bins=32, color="#3274a1", edgecolor="white")
    ax_tail.hist(tail_prices, bins=12, color="#d48645", edgecolor="white")
    ax_main.set(title="Main 95% of listings", xlabel="Listing price (₹ crore)", ylabel="Listings")
    ax_tail.set(title="Top 5% tail", xlabel="Listing price (₹ crore)", ylabel="Listings")
    for ax in (ax_main, ax_tail):
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"₹{x/1e7:.1f}"))
        ax.grid(axis="y", alpha=.15)
    ax_main.text(.02,.96,f"n={len(main_prices):,}",transform=ax_main.transAxes,va="top")
    ax_tail.text(.04,.96,f"n={len(tail_prices):,}",transform=ax_tail.transAxes,va="top")
    fig.suptitle("Listing price distribution — separated view of upper tail")
    fig.tight_layout(); fig.savefig(CHARTS/"price_histogram.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 4.1)); ax.hist(np.log(df.Price), bins=40, color="#4c956c", edgecolor="white")
    ax.set(xlabel="Natural log of listing price", ylabel="Number of listings", title="Log transform reduces price skewness")
    fig.tight_layout(); fig.savefig(CHARTS/"log_price_histogram.png"); plt.close(fig)
    area_cut, price_cut = df.Area.quantile(.95), df.Price.quantile(.95)
    main = (df.Area <= area_cut) & (df.Price <= price_cut)
    fig, (ax, tail) = plt.subplots(1,2,figsize=(8.4,4.2),gridspec_kw={"width_ratios":[3,1]})
    for a, mask, title, color in [(ax,main,"Main range","#3274a1"),(tail,~main,"Upper tail","#d48645")]:
        a.scatter(df.loc[mask,"Area"],df.loc[mask,"Price"],s=8,alpha=.18,color=color,rasterized=True)
        x=np.linspace(df.loc[mask,"Area"].min(),df.loc[mask,"Area"].max(),100)
        a.plot(x,simple.params["const"]+simple.params["Area"]*x,color="#c44e52",lw=2)
        a.set(title=f"{title} (n={int(mask.sum()):,})",xlabel="Area (square feet)",ylabel="Price (₹ crore)")
        a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f"₹{v/1e7:.1f}")); a.grid(alpha=.15)
    ax.text(.02,.97,f"Area ≤ {area_cut:,.0f} sq ft\nPrice ≤ ₹{price_cut/1e7:.2f} crore",transform=ax.transAxes,va="top",fontsize=7,bbox={"facecolor":"white","alpha":.8,"edgecolor":"none"})
    fig.suptitle("Listing price versus area — split panels show the full sample")
    fig.tight_layout(); fig.savefig(CHARTS/"area_price_regression.png"); plt.close(fig)
    fit=multi.fittedvalues.to_numpy(); res=multi.resid.to_numpy()
    fit_cut=np.quantile(fit,.95); rlo,rhi=np.quantile(res,[.025,.975])
    main_res=(fit<=fit_cut)&(res>=rlo)&(res<=rhi)
    fig,(ax,tail)=plt.subplots(1,2,figsize=(8.4,4.2),gridspec_kw={"width_ratios":[3,1]})
    for a,mask,title,color in [(ax,main_res,"Main residual range","#3274a1"),(tail,~main_res,"Tail points","#d48645")]:
        a.scatter(fit[mask],res[mask],s=8,alpha=.2,color=color,rasterized=True); a.axhline(0,color="#c44e52",lw=1.5)
        a.set(title=f"{title} (n={int(mask.sum()):,})",xlabel="Fitted price (₹ crore)",ylabel="Residual (₹ crore)")
        a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f"₹{v/1e7:.1f}")); a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f"₹{v/1e7:.1f}")); a.grid(alpha=.15)
    ax.text(.02,.97,"Fitted ≤ P95; residual between P2.5 and P97.5",transform=ax.transAxes,va="top",fontsize=7,bbox={"facecolor":"white","alpha":.8,"edgecolor":"none"})
    fig.suptitle("Multiple-model residuals versus fitted values")
    fig.tight_layout(); fig.savefig(CHARTS/"residuals_vs_fitted.png"); plt.close(fig)
    loc=df.groupby("Location").agg(listings=("Price","size"),median_price=("Price","median")).nlargest(10,"listings").sort_values("median_price")
    fig,ax=plt.subplots(figsize=(7.2,4.3)); ax.barh(loc.index,loc.median_price/1e7,color="#55a868"); ax.set(xlabel="Median listing price (₹ crore)",title="Median price in the 10 most represented locations"); fig.tight_layout(); fig.savefig(CHARTS/"location_medians.png"); plt.close(fig)


def main() -> None:
    df, quality = clean_data()
    price, area = df.Price.astype(float), df.Area.astype(float)
    stats = {"price_inr": descriptive(price), "area_sqft": descriptive(area), "bedrooms": descriptive(df["No. of Bedrooms"]),
             "log_price": descriptive(np.log(price)), "pearson_area_price": {"r": float(pearsonr(area, price).statistic), "p_value": float(pearsonr(area, price).pvalue)}}
    stats["price_bootstrap_ci"] = bootstrap_ci(price)
    models, simple, multi = fit_models(df)
    experiment = outlier_experiment(df)
    dsa = median_algorithms(price)
    sql_outputs(df)
    make_charts(df, simple, multi)
    results = {"project": "Project 15: Salary and Housing Price Analysis", "dataset": {"rows": len(df), "locations": int(df.Location.nunique()), "currency": "INR", "area_unit": "square feet", "date_column_present": False},
               "data_quality": quality, "descriptive_statistics": stats, "regression": models,
               "outlier_experiment": experiment, "median_algorithms": dsa,
               "interpretation": ["Median is more representative than mean for the strongly right-skewed listing-price distribution.", "Log transformation substantially reduces the price skewness.", "Area has a positive, moderately strong linear association with listing price in this sample.", "Regression coefficients are descriptive associations and do not establish causation."]}
    (OUT/"analysis_results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    # Small concise report consumable by the PDF builder and faculty.
    print(json.dumps({"n":len(df),"mean_price":stats["price_inr"]["mean"],"median_price":stats["price_inr"]["median"],"price_skew":stats["price_inr"]["skewness"],"log_price_skew":stats["log_price"]["skewness"],"pearson_r":stats["pearson_area_price"]["r"],"simple_slope":models["simple"]["area_slope_per_sqft"],"simple_r2":models["simple"]["r_squared"],"multiple_r2":models["multiple"]["r_squared"],"resid_rmse":models["multiple"]["rmse"],"outlier":experiment,"bootstrap":stats["price_bootstrap_ci"]},indent=2))


if __name__ == "__main__":
    main()
