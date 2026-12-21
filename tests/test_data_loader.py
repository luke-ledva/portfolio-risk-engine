"""Parser tests on a synthetic file with the same layout as the French CSVs (no network, no real data)."""
import io
import zipfile

import numpy as np
import pandas as pd

from portfolio_risk.data import INDUSTRY_MARKER, read_kf_monthly


def _zip(tmp_path, name, text):
    p = tmp_path / f"{name}.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(f"{name}.csv", text)
    return p


INDUSTRY_TEXT = f"""This file was created by something, with commas, in its title.
Missing data are indicated by -99.99 or -999.

  {INDUSTRY_MARKER}
,Food,Beer,Smoke
192601,   1.00,  -2.00,  -99.99
192602,   3.00,   4.00,   5.00

  Average Equal Weighted Returns -- Monthly
,Food,Beer,Smoke
192601,   9.00,   9.00,   9.00

2026,   0.33,   0.25,   0.17
"""

FACTOR_TEXT = """Title line, with a comma.
,Mkt-RF,SMB,HML,RF
192601,   2.00,  -1.00,   0.50,   0.10
192602,  -3.00,   0.00,   1.00,   0.10

Copyright line
"""


def test_industry_block_is_selected_by_marker_and_missing_values_become_nan(tmp_path):
    p = _zip(tmp_path, "ind", INDUSTRY_TEXT)
    df = read_kf_monthly(p, INDUSTRY_MARKER)
    assert list(df.columns) == ["Food", "Beer", "Smoke"]
    assert len(df) == 2  # annual and equal-weighted tables are excluded
    assert np.isnan(df.loc["1926-01-31", "Smoke"])
    assert df.loc["1926-01-31", "Food"] == 0.01  # percent to decimal
    assert df.index[0] == pd.Timestamp("1926-01-31")  # month end


def test_factor_block_with_commas_in_title_is_parsed(tmp_path):
    p = _zip(tmp_path, "ff", FACTOR_TEXT)
    df = read_kf_monthly(p)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert np.isclose(df.loc["1926-02-28", "Mkt-RF"], -0.03)
    assert len(df) == 2
