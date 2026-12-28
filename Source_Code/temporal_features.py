import numpy as np
import pandas as pd

# adds hour_sin, hour_cos and lag_1 / lag_2 of the chosen columns, using earlier rows only
# df must already be sorted by time; lag_group=None means one global time series
def add_temporal_features(df, time_col, lag_cols, lag_group=None):
    out = df.copy()
    hour = out[time_col].dt.hour + out[time_col].dt.minute / 60
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    for col in lag_cols:
        for k in (1, 2):
            if lag_group is None:
                out[f"{col}_lag_{k}"] = out[col].shift(k)
            else:
                out[f"{col}_lag_{k}"] = out.groupby(lag_group)[col].shift(k)
    return out
