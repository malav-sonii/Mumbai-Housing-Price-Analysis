# Mumbai Housing Price Analysis

## Main findings

- The supplied file contains **6,347 property listings** across **413 location labels**.
- Mean listing price is **₹1.52 crore**; median is **₹95 lakh**. A small upper tail pulls the mean above the median.
- Price skewness is **6.824**. Natural-log price skewness is **0.410**, so the log transform substantially reduces the right skew.
- The area-price Pearson correlation is **0.722**. It measures a positive linear association in this sample; it does not prove area causes a given price.
- Simple regression estimates about **₹26,173 more listing price per additional square foot**, with R² **0.522**.
- Multiple regression includes area, bedrooms, amenity count, the coded New/Resale field, and indicators for the ten most represented locations. R² is **0.564**. Coefficients are adjusted associations against the stated reference group.
- A clearly separate synthetic teaching point changes mean from ₹15.15M to ₹15.81M, median stays at ₹9.50M, sample SD rises from ₹20.16M to ₹56.26M, and area-price correlation falls from 0.722 to 0.242.

## Data cleaning decisions

The first unnamed column is an exported row index and was dropped. Text labels were trimmed, numeric columns parsed, non-positive prices/areas removed if present, and exact duplicate rows removed if present. A derived amenity count sums the 13 amenity indicator columns after confirming their observed values are 0 and 1. The raw source remains unchanged.

## Limitations to state in the presentation

The dataset has no date field, so listing recency cannot be verified. Prices are listed/asking amounts, not confirmed final transaction prices. The file does not provide a codebook for New/Resale; the original 0/1 codes are retained without assigning meanings. Dataset coverage and listing selection may not represent every home in Mumbai. High price skew and uneven residual spread limit the simple linear model; results describe this sample and are not causal or guaranteed predictions.

## Reproduction

Run `python src/analyze_mumbai.py` from this folder. It writes a cleaned CSV, JSON results, SQL outputs, regression residuals, and charts into `output/`. Run `run_demo.bat` for the local Streamlit dashboard.
