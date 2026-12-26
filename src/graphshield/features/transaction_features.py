"""Point-in-time transaction-raw features (knowable at the transaction timestamp)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

_TWO_PI = 2.0 * math.pi


def compute_transaction_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Compute raw transaction features. Purely a function of the row itself.

    Args:
        transactions: Transactions table with parsed UTC ``timestamp`` and a
            ``tx_type`` column (renamed from ``type``).

    Returns:
        DataFrame indexed like ``transactions`` with the raw feature columns.
    """
    ts = pd.to_datetime(transactions["timestamp"], utc=True)
    hour_of_day = ts.dt.hour + ts.dt.minute / 60.0
    day_of_week = ts.dt.day_of_week

    amount = transactions["amount"].astype("float64")
    origin = transactions["origin_country"].astype("string").fillna("")
    destination = transactions["destination_country"].astype("string").fillna("")

    out = pd.DataFrame(
        {
            "log_amount": np.log1p(amount),
            "is_payment": (transactions["tx_type"] == "PAYMENT").astype("int64"),
            "hour_sin": np.sin(_TWO_PI * hour_of_day / 24.0),
            "hour_cos": np.cos(_TWO_PI * hour_of_day / 24.0),
            "dow_sin": np.sin(_TWO_PI * day_of_week / 7.0),
            "dow_cos": np.cos(_TWO_PI * day_of_week / 7.0),
            "is_cross_border": (origin != destination).astype("int64"),
        },
        index=transactions.index,
    )
    return out
