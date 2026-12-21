"""Factor exposure regressions for strategy excess returns."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import ols_newey_west

FACTORS = ["Mkt-RF", "SMB", "HML", "Mom"]


def factor_regression(excess: pd.Series, factors: pd.DataFrame, lags: int = 12) -> dict:
    """Regress excess returns on the four factors with an intercept (alpha). Newey-West standard errors."""
    df = pd.concat([excess.rename("y"), factors[FACTORS]], axis=1).dropna()
    X = np.column_stack([np.ones(len(df)), df[FACTORS].to_numpy(float)])
    out = ols_newey_west(df["y"].to_numpy(float), X, lags=lags)
    names = ["alpha"] + FACTORS
    return {name: {"beta": float(out["beta"][i]), "se": float(out["se"][i]), "t": float(out["t"][i]),
                   "p": float(out["p"][i])} for i, name in enumerate(names)} | {"r2": out["r2"], "n": out["n"]}
