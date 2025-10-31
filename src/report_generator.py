from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import pandas as pd
from jinja2 import Template


HTML_TEMPLATE = Template(
    """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Data Cleaning & EDA Report - Titanic</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 1100px; margin: 0 auto; padding: 2rem; color: #222; }
    h1, h2, h3 { color: #1f2937; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
    figure { margin: 0; }
    figcaption { font-size: 0.9rem; color: #555; margin-top: 0.25rem; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border: 1px solid #ddd; padding: 8px; font-size: 0.9rem; }
    th { background: #f3f4f6; }
    .muted { color: #666; }
    .small { font-size: 0.9rem; }
    .note { background: #fffbeb; border-left: 4px solid #f59e0b; padding: 0.75rem 1rem; margin: 1rem 0; }
  </style>
</head>
<body>
  <h1>Data Cleaning & Exploratory Data Analysis - Titanic</h1>

  <h2>Dataset Overview</h2>
  <ul>
    <li>Rows: {{ n_rows }}</li>
    <li>Columns: {{ n_cols }}</li>
  </ul>

  <div class="note small">Columns (first 20): {{ columns|join(', ') }}</div>

  <h2>Key Figures</h2>
  <div class="grid">
    {% for key, path in figures.items() %}
      <figure>
        <img src="{{ rel(path) }}" alt="{{ key }}" style="width:100%; height:auto;" />
        <figcaption>{{ key.replace('_',' ').title() }}</figcaption>
      </figure>
    {% endfor %}
  </div>

  <h2>Summary Tables</h2>
  {% for key, table_html in tables_html.items() %}
    <h3>{{ key.replace('_',' ').title() }}</h3>
    {{ table_html | safe }}
  {% endfor %}

  <footer class="muted small" style="margin-top: 2rem;">
    Exploratory Data Analysis Report.
  </footer>
</body>
</html>
    """
)


def _read_table_html(path: Path, max_rows: int = 20) -> str:
    try:
        df = pd.read_csv(path)
    except Exception:
        return f"<p class=\"muted\">Could not read table: {path.name}</p>"
    if len(df) > max_rows:
        df = df.head(max_rows)
    return df.to_html(index=False, classes=["small"])  # lightweight


def build_html_report(df: pd.DataFrame, outputs: Dict[str, Any], out_path: Path) -> Path:
    figures = outputs.get("figures", {})
    tables = outputs.get("tables", {})

    def rel(p: Path) -> str:
        # Make paths relative to the report location
        return str(Path(p).relative_to(out_path.parent))

    tables_html = {k: _read_table_html(v) for k, v in tables.items()}

    html = HTML_TEMPLATE.render(
        n_rows=len(df),
        n_cols=df.shape[1],
        columns=list(df.columns)[:20],
        figures=figures,
        tables_html=tables_html,
        rel=rel,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
