"""Chronological partitions and label-endpoint isolation, including inner stacking."""
from dataclasses import dataclass, asdict
import pandas as pd
from .data import validate_index, FoldScaler


@dataclass(frozen=True)
class Fold:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_n: int
    val_n: int
    test_n: int

    def __post_init__(self):
        if not self.train_start <= self.train_end < self.validation_start <= self.validation_end < self.test_start <= self.test_end:
            raise ValueError("Fold partitions overlap or are unordered")
        if min(self.train_n,self.val_n,self.test_n) < 1:
            raise ValueError("Empty fold")

    def bounds(self, partition):
        if partition not in {"train","validation","test"}: raise ValueError("Unknown partition")
        return getattr(self,partition+"_start"),getattr(self,partition+"_end")


def walk_forward(index, train_n=756, val_n=252, test_n=252, step_n=None, expanding=True):
    index=validate_index(index); step_n=test_n if step_n is None else step_n
    if min(train_n,val_n,test_n,step_n)<1 or step_n<test_n:
        raise ValueError("Require positive lengths and non-overlapping test windows")
    folds=[]; origin=0
    while origin+train_n+val_n+test_n<=len(index):
        train_first=0 if expanding else origin
        train_last=origin+train_n-1
        val_first=train_last+1;val_last=val_first+val_n-1
        test_first=val_last+1;test_last=test_first+test_n-1
        folds.append(Fold(len(folds), index[train_first],index[train_last],index[val_first],index[val_last],
                          index[test_first],index[test_last],train_last-train_first+1,val_n,test_n))
        origin+=step_n
    if not folds: raise ValueError("Insufficient coverage for requested robust fold lengths")
    return folds


def fold_table(folds):
    return pd.DataFrame([asdict(f) for f in folds])


def prepare_fold(features, fold, run_id):
    scaler=FoldScaler().fit(features,fold.train_start,fold.train_end,fold=fold.fold_id,run_id=run_id)
    # Transform history needed as context, never refit on a later partition.
    transformed=scaler.transform(features.loc[:fold.test_end])
    return transformed,scaler


def partition_context(frame, fold, partition, window_size):
    start,end=fold.bounds(partition)
    validate_index(frame.index)
    first=frame.index.get_loc(start)
    # No training feature context before train_start is necessary; warm up inside train.
    if partition=="train":
        context=frame.loc[start:end].copy()
        if len(context)<=window_size+1: raise ValueError("Training partition too short")
        start=context.index[window_size]
    else:
        if first<window_size: raise ValueError("Insufficient past partition context")
        context=frame.iloc[first-window_size:frame.index.get_loc(end)+1].copy()
    context.attrs=dict(frame.attrs)
    return context,start,end


def assert_fit_isolation(records, fold):
    """Gate-training fixture now; no gate implementation or test labels accepted."""
    required={"expert_fit_end","decision_cutoff","reward_end"}
    if not required.issubset(records): raise ValueError("Missing stacking provenance")
    r=records.copy()
    for c in required:r[c]=pd.to_datetime(r[c])
    valid=(r.expert_fit_end<r.decision_cutoff)&(r.decision_cutoff<r.reward_end)
    valid &= (r.decision_cutoff>=fold.train_start)&(r.reward_end<=fold.train_end)
    if r.empty or not valid.all(): raise ValueError("Gate training violates chronological fit/label isolation")

