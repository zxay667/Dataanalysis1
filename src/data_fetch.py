from __future__ import annotations

import io
from pathlib import Path
import requests
import pandas as pd
import seaborn as sns

from .util import get_logger

SEABORN_TITANIC_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"


def fetch_titanic_to_raw(raw_dir: Path) -> Path:
    """Download Titanic CSV to data/raw/. Fallback to seaborn.load_dataset if needed."""
    log = get_logger("fetch")
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / "titanic.csv"

    # Try direct HTTP download first
    try:
        log.info(f"Downloading from {SEABORN_TITANIC_URL}")
        resp = requests.get(SEABORN_TITANIC_URL, timeout=20)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        log.info(f"Saved to {out_path}")
        return out_path
    except Exception as e:
        log.warning(f"HTTP download failed ({e}); falling back to seaborn.load_dataset")

    # Fallback: use seaborn to fetch, then save
    df = sns.load_dataset("titanic")
    df.to_csv(out_path, index=False)
    log.info(f"Saved (fallback) to {out_path}")
    return out_path


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)
