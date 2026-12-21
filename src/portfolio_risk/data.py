"""Loaders for the Kenneth R. French Data Library files used by this project.

The files mix a title block, a monthly table and (in some files) an annual table. The monthly table starts at a row whose
first field is a six-digit YYYYMM date, and ends at the first blank line after it. Missing values (-99.99, -999) become NaN.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

MISSING = (-99.99, -999.0)
INDUSTRY_MARKER = "Average Value Weighted Returns -- Monthly"
_DATE = re.compile(r"\d{6}")


def read_kf_monthly(zip_path: Path, marker: Optional[str] = None) -> pd.DataFrame:
    """Monthly table from a French CSV zip, in decimal returns, indexed by month end."""
    with zipfile.ZipFile(zip_path) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    lo = 0
    if marker is not None:
        lo = next(i for i, line in enumerate(lines) if marker in line) + 1
    header: Optional[str] = None
    prev_nonblank: Optional[str] = None
    rows = []
    started = False
    for line in lines[lo:]:
        s = line.strip()
        first = s.split(",")[0].strip() if s else ""
        if _DATE.fullmatch(first):
            if not started:
                header = prev_nonblank
                started = True
            rows.append([x.strip() for x in s.split(",")])
        elif started:
            break  # blank line or start of the annual section ends the monthly table
        if s:
            prev_nonblank = s
    if header is None or not rows:
        raise ValueError(f"no monthly table found in {zip_path}")
    cols = [c.strip() for c in header.split(",")]
    cols[0] = "date"
    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m") + pd.offsets.MonthEnd(0)
    df = df.set_index("date").apply(pd.to_numeric, errors="coerce")
    df = df.replace(list(MISSING), np.nan) / 100.0  # percent to decimal
    return df.dropna(how="all")


def load_panel(data_dir: Path) -> pd.DataFrame:
    """Industry returns plus factors on the common sample (all 30 industries and all factors present)."""
    raw = Path(data_dir) / "raw"
    ind = read_kf_monthly(raw / "30_Industry_Portfolios_CSV.zip", INDUSTRY_MARKER)
    ff = read_kf_monthly(raw / "F-F_Research_Data_Factors_CSV.zip")
    mom = read_kf_monthly(raw / "F-F_Momentum_Factor_CSV.zip")
    ff = ff.rename(columns={c: c.strip() for c in ff.columns})
    mom = mom.rename(columns={c: c.strip() for c in mom.columns})
    panel = ind.join(ff, how="inner").join(mom[["Mom"]], how="inner")
    panel = panel.dropna(how="any")
    panel["Mkt"] = panel["Mkt-RF"] + panel["RF"]
    return panel
