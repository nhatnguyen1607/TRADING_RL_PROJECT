"""FINAL_LOCKBOX_2025: opt-in is mandatory for final evaluation, never model fitting."""
import pandas as pd

LOCKBOX_START=pd.Timestamp('2025-01-01')
LOCKBOX_END=pd.Timestamp('2026-01-01')


def guard_dates(dates,*,allow_lockbox=False,fitting=False):
    values=pd.DatetimeIndex(pd.to_datetime(dates))
    if values.hasnans:raise ValueError('Invalid dates in lockbox guard')
    if values.tz is not None:values=values.tz_convert('America/New_York').tz_localize(None)
    if (values>=LOCKBOX_END).any():raise ValueError('2026+ is outside the primary V1 dataset')
    if (values>=LOCKBOX_START).any() and (fitting or not allow_lockbox):
        raise PermissionError('FINAL_LOCKBOX_2025 is closed for development; final evaluation requires explicit allow_lockbox')


def development_dates(index):
    index=pd.DatetimeIndex(index)
    return index[index<LOCKBOX_START]
