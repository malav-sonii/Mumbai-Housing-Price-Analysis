# Mumbai Housing Price Analysis

Complete, reproducible analysis of the supplied Mumbai housing listings: a local Streamlit demo, cleaned data, statistics, regression, and SQL/DSA demonstrations. The presentation/report PDF is assigned to a separate team member and is not included here.

## Start on Windows

Double-click `run_demo.bat`. It installs the packages listed in `requirements.txt` and starts the demo on this laptop. No cloud hosting is needed.

## Rebuild the analysis outputs

From this folder, run:

```powershell
python src/analyze_mumbai.py
```

The analysis script writes the cleaned CSV, data-quality log, JSON results, SQLite database, SQL output tables, regression residuals, charts, bootstrap confidence intervals and separate outlier experiment under `output/`. This folder contains the demo and analysis data; the presentation/report PDF will be prepared separately by the team member assigned to it.

## Dataset used

`data/Mumbai1.csv` is the file supplied for this demo. It contains 6,347 property listings, 19 columns including an exported row-index column, and 413 location labels. The analysis removes the index, trims labels, validates the numeric fields, removes invalid/duplicate records if present (none in this file), and derives a count from the 13 binary amenity indicators. It does not add artificial listings to the dataset.

The source file does not contain listing dates, so this project does not claim the listings are recent. Prices are listing prices in the supplied file, not verified final sale transactions.

## Required project outcomes covered

- Mean, median, mode, quartiles, IQR, skewness, histograms, and log transform
- Split-scale price histogram that shows the main 95% and the upper 5% tail in separate labeled panels
- Split-panel price-area scatter and residual diagnostic so dense main ranges and extreme values can both be read
- Pearson correlation; simple and multiple regression; coefficient interpretation; residual diagnostics
- SQL summaries, grouped medians, and percentile/rank queries
- Sorting-based median and two-heap running median
- Separate, clearly labeled extreme-outlier sensitivity experiment
- Bootstrap 95% confidence intervals for the mean and median

## Files to present

- `app.py` and `run_demo.bat`: local interactive demo
- `data/Mumbai1.csv`: original supplied dataset
- `output/cleaned_mumbai.csv`: cleaned data used by analysis
- `src/analyze_mumbai.py`: reproducible analysis commands
- `sql/queries.sql` and `output/mumbai_housing.sqlite`: DBMS component
- `output/charts/`: report charts
- `reports/interpretation_and_limitations.md`: result interpretation and caveats
