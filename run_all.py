import os
from pathlib import Path

from src.util import ensure_dirs, get_logger
from src.data_fetch import fetch_titanic_to_raw, load_csv
from src.data_cleaning import clean_titanic
from src.eda import generate_all_figures_and_tables
from src.report_generator import build_html_report


def main():
    root = Path(__file__).parent
    data_raw = root / "data" / "raw"
    data_processed = root / "data" / "processed"
    reports_dir = root / "reports"
    figures_dir = reports_dir / "figures"
    tables_dir = reports_dir / "tables"

    ensure_dirs(data_raw, data_processed, figures_dir, tables_dir)
    log = get_logger("pipeline")

    # 1) Fetch
    log.info("Fetching Titanic dataset ...")
    raw_csv = fetch_titanic_to_raw(data_raw)

    # 2) Load raw
    log.info(f"Loading raw CSV: {raw_csv}")
    df_raw = load_csv(raw_csv)

    # 3) Clean
    log.info("Cleaning dataset ...")
    df_clean = clean_titanic(df_raw)
    processed_csv = data_processed / "titanic_clean.csv"
    df_clean.to_csv(processed_csv, index=False)
    log.info(f"Saved processed CSV: {processed_csv}")

    # 4) EDA (figures + tables)
    log.info("Generating EDA figures and tables ...")
    eda_outputs = generate_all_figures_and_tables(df_clean, figures_dir, tables_dir)

    # 5) Report
    log.info("Building HTML report ...")
    report_path = reports_dir / "report.html"
    build_html_report(df_clean, eda_outputs, report_path)
    log.info(f"Done. Report at: {report_path}")


if __name__ == "__main__":
    main()
