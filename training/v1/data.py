"""Point-in-time alignment and training-only preprocessing; no network operations."""
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def validate_index(index):
    index = pd.DatetimeIndex(index)
    if index.empty or index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("A nonempty, unique, increasing timestamp index is required")
    return index


def index_hash(index):
    return hashlib.sha256("\n".join(pd.DatetimeIndex(index).astype(str)).encode()).hexdigest()


@dataclass(frozen=True)
class AvailabilityRule:
    # Date-only market data: next session close, explicitly MODELED, not observed.
    lag_sessions: int = 1
    max_staleness: str = "7D"
    publication_verified: bool = False
    publication_sensitive: bool = False

    def __post_init__(self):
        if self.lag_sessions < 0 or (not self.publication_verified and self.lag_sessions < 1):
            raise ValueError("Unverified daily sources require at least one session lag")
        if pd.Timedelta(self.max_staleness) < pd.Timedelta(0):
            raise ValueError("Negative staleness")


def align_available(events, cutoffs, calendar, rule, value_columns):
    """Backward as-of on availability, never on the reference date.

    Clock fields, if supplied, must share the cutoffs' timezone convention. Returned
    audit columns distinguish actual timestamps from modeled delivery assumptions.
    Publication-sensitive series cannot be rescued with an arbitrary one-day lag.
    """
    cutoffs, calendar = validate_index(cutoffs), validate_index(calendar)
    if rule.publication_sensitive and not rule.publication_verified:
        raise ValueError("EXCLUDED_UNVERIFIED_PUBLICATION_SOURCE")
    e = events.copy()
    if not value_columns or not set(value_columns).issubset(e):
        raise ValueError("Missing declared feature columns")
    e["observation_date"] = pd.to_datetime(e["observation_date"])
    if e["observation_date"].isna().any():
        raise ValueError("Invalid observation timestamp")
    if rule.publication_verified:
        if "available_at" not in e:
            raise ValueError("Verified publication requires available_at")
        e["available_at"] = pd.to_datetime(e["available_at"])
        provenance = "VERIFIED_PROVIDED_TIMESTAMP"
    else:
        # A non-session reference date moves to the following session, then lag.
        positions = calendar.searchsorted(e["observation_date"], side="left") + rule.lag_sessions
        e["available_at"] = [calendar[p] if p < len(calendar) else pd.NaT for p in positions]
        provenance = "MODELED_NEXT_SESSION_AVAILABILITY"
    e = e.dropna(subset=["available_at"])
    if (e["available_at"] < e["observation_date"]).any():
        raise ValueError("Availability precedes observation")
    if e["available_at"].duplicated().any():
        raise ValueError("Ambiguous duplicate release timestamp; aggregate explicitly")
    # Missing releases stay missing; do not implicitly resurrect previous releases.
    e = e.sort_values("available_at")
    left = pd.DataFrame({"cutoff": cutoffs})
    out = pd.merge_asof(left, e[["observation_date", "available_at", *value_columns]],
                        left_on="cutoff", right_on="available_at", direction="backward",
                        tolerance=pd.Timedelta(rule.max_staleness))
    out.index = cutoffs
    out["availability_provenance"] = provenance
    if (out["available_at"] > out["cutoff"]).any():
        raise AssertionError("Future release selected")
    return out


class FoldScaler:
    def fit(self, features, train_start, train_end, *, fold, run_id, stage="model_selection"):
        validate_index(features.index)
        if stage != "model_selection":
            raise ValueError("Final refit requires a separately implemented stage")
        lo, hi = pd.Timestamp(train_start), pd.Timestamp(train_end)
        selected = features.loc[lo:hi]
        from .lockbox import guard_dates
        guard_dates(selected.index,fitting=True)
        if selected.empty or not np.isfinite(selected.to_numpy(dtype=float)).all():
            raise ValueError("Training features must be nonempty and finite")
        self.columns = list(features.columns)
        self.scaler = StandardScaler().fit(selected)
        self.metadata = dict(fold=fold, run_id=run_id, stage=stage, scaler_type="StandardScaler",
                             fit_start=str(selected.index.min()), fit_end=str(selected.index.max()),
                             train_end=str(hi), fit_row_count=len(selected), feature_names=self.columns,
                             fit_index_hash=index_hash(selected.index))
        assert selected.index.max() <= hi
        return self

    def transform(self, features):
        if list(features.columns) != self.columns:
            raise ValueError("Scaler feature schema mismatch")
        validate_index(features.index)
        if not np.isfinite(features.to_numpy(dtype=float)).all():
            raise ValueError("Missing/nonfinite features require explicit warmup/masking")
        return pd.DataFrame(self.scaler.transform(features), index=features.index, columns=self.columns)

    def snapshot(self):
        return {**self.metadata, "mean": self.scaler.mean_.tolist(), "scale": self.scaler.scale_.tolist(),
                "variance": self.scaler.var_.tolist()}

    def save(self, path):
        with open(path, "x", encoding="utf-8") as f:
            json.dump(self.snapshot(), f, indent=2, allow_nan=False)


def technical_features(bars):
    """Reuse the historical technical formulas on finite price bars only.

    No loader/download is called. VIX is deliberately unavailable; a separately
    named trailing realized-volatility feature is supplied instead. NaNs generated
    by warmup remain NaN; initial rows are never backfilled.
    """
    from utils.data_loader import calculate_technical_indicators
    validate_index(bars.index)
    columns = ["Open", "High", "Low", "Close", "Volume"]
    if not np.isfinite(bars[columns].to_numpy(dtype=float)).all() or (bars["Close"] <= 0).any():
        raise ValueError("Missing/invalid OHLCV: do not fill execution data")
    frame = bars[columns].copy()
    frame["VIX"] = 1.0  # unused legacy formula input, never exposed as an observed feature
    result = calculate_technical_indicators(frame)
    names = ["Return", "Dist_SMA20", "Dist_SMA50", "Open_rel", "High_rel", "Low_rel", "Vol_rel",
             "RSI", "MACD", "Momentum_10", "Momentum_20", "Momentum_60", "Volatility_20",
             "SMA20_Slope", "SMA50_Slope", "Trend_Regime"]
    return result[names].replace([np.inf, -np.inf], np.nan)


FEATURE_GROUPS = {
    "F0": ("market",), "F1": ("market", "technical"),
    "F2": ("market", "macro"), "F3": ("market", "options"),
    "F4": ("market", "relations"), "F5": ("market", "technical", "macro", "options", "relations"),
    "F6": ("market", "technical", "macro", "relations"),
    "F7": ("market", "technical", "macro", "options"),
}


def select_features(groups, code):
    required = FEATURE_GROUPS[code]
    missing = [g for g in required if g not in groups or groups[g].empty]
    if missing:
        raise ValueError(f"Unavailable causal groups for {code}: {missing}")
    frames = [groups[g] for g in required]
    if any(not x.index.equals(frames[0].index) for x in frames):
        raise ValueError("Feature groups must use the same eligible calendar")
    result = pd.concat(frames, axis=1)
    if not result.columns.is_unique:
        raise ValueError("Duplicate feature columns")
    return result
