# Data Cleaning and EDA Project (Pandas, NumPy, Seaborn, Matplotlib)

A neat, end-to-end data analysis project that:
- Downloads a public dataset from the web (Seaborn's Titanic).
- Cleans and preprocesses the data with Pandas/NumPy.
- Produces exploratory data analysis (EDA) figures with Seaborn/Matplotlib.
- Generates a simple HTML report with key summaries and charts.

## Live Report

After each push to main, the report is built and published via GitHub Pages:

- https://zxay667.github.io/Dataanalysis1/

## Quickstart

1. Create and activate a virtual environment (recommended):
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .venv\\Scripts\\Activate.ps1
     ```
   - macOS/Linux (bash):
     ```bash
     python -m venv .venv
     source .venv/bin/activate
     ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the full pipeline (download -> clean -> EDA -> report):
   ```bash
   python run_all.py
   ```

4. Open the generated report:
   - `reports/report.html`

## Project Structure

```
data-cleaning-eda/
├─ data/
│  ├─ raw/
│  └─ processed/
├─ reports/
│  ├─ figures/
│  └─ tables/
├─ src/
│  ├─ data_cleaning.py
│  ├─ data_fetch.py
│  ├─ eda.py
│  ├─ report_generator.py
│  └─ util.py
├─ run_all.py
├─ requirements.txt
└─ README.md
```

## What’s Included
- Robust fetching with fallback from the Seaborn public repository.
- Cleaning operations: missing value imputation, type conversions, duplicates removal, IQR-based outlier winsorization, and feature engineering (family_size, is_alone, fare_per_person, age bands).
- Visuals: distributions, bar plots, box plots, heatmap, and optional pairplot.
- Tabular summaries saved under `reports/tables`.
- A lightweight HTML report stitching everything together.

## Notes
- The dataset is sourced from: https://github.com/mwaskom/seaborn-data (Titanic).
- If internet is unavailable, the code tries using `seaborn.load_dataset('titanic')` as a fallback.
