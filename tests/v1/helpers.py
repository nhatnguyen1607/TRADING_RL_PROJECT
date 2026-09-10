import numpy as np
import pandas as pd


def frame(n=100):
    dates = pd.bdate_range("2020-01-01", periods=n)
    f = pd.DataFrame({f"Close_{a}": 100*np.exp(np.cumsum(.001 + .01*np.sin(np.arange(n)/(j+2))))
                      for j,a in enumerate(["SPY", "SH", "TLT"])}, index=dates)
    f["signal"] = np.arange(n, dtype=float)
    f.attrs.update(feature_cols=["signal"], asset_cols=["Close_SPY", "Close_SH", "Close_TLT"],
                   tickers=["SPY", "SH", "TLT"])
    return f
