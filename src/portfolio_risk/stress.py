"""Historical stress: realised out-of-sample paths in episodes, and a static replay of ex-ante weights."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPISODES = {
    "1987 crash": ("1987-10-31", "1987-10-31"),
    "1990 Gulf war": ("1990-07-31", "1990-09-30"),
    "2000-02 dot-com bust": ("2000-03-31", "2002-10-31"),
    "2007-09 financial crisis": ("2007-10-31", "2009-03-31"),
    "2020 COVID crash": ("2020-02-29", "2020-03-31"),
    "2022 rate shock": ("2022-01-31", "2022-10-31"),
}


def episode_target_index(oos_dates: pd.DatetimeIndex, start: str) -> int | None:
    """Index into the out-of-sample target array for the first month of an episode.

    The decision for month j is made from data before month j and applied to month j's return. The weights in force
    during an episode that starts in month j are therefore the target at index j. None if the episode starts before the
    out-of-sample period."""
    a = pd.Timestamp(start)
    if a < oos_dates[0]:
        return None
    return int(np.searchsorted(oos_dates.to_numpy(), a.to_datetime64(), side="left"))


def realised_episode(net: pd.Series, start: str, end: str) -> dict:
    s = net.loc[start:end]
    if s.empty:
        return {"months": 0, "cumulative": np.nan, "worst_month": np.nan}
    return {"months": int(len(s)), "cumulative": float(np.prod(1 + s.to_numpy()) - 1),
            "worst_month": float(s.min())}


def static_replay(weights: np.ndarray, industry_returns: pd.DataFrame, start: str, end: str) -> dict:
    """Hold fixed weights through the episode, using the industry returns that occurred (no rebalancing, no costs)."""
    R = industry_returns.loc[start:end].to_numpy(float)
    if len(R) == 0:
        return {"months": 0, "cumulative": np.nan, "worst_month": np.nan}
    port = R @ weights
    return {"months": int(len(port)), "cumulative": float(np.prod(1 + port) - 1), "worst_month": float(port.min())}
