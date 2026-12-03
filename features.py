import pandas as pd

CAT = ["theatre", "format", "seat_category", "day_of_week"]
NUM = ["is_weekend", "is_holiday", "is_peak_time", "is_matinee",
       "movie_popularity_score", "advance_booking_days", "occupancy_pct", "hour"]
SLOTS = {"Morning (before 12)": (0, 12), "Afternoon (12-5 PM)": (12, 17),
         "Evening (5-9 PM)": (17, 21), "Night (after 9 PM)": (21, 25)}


def add_hour(df):
    df = df.copy()
    df["hour"] = df.showtime.str[:2].astype(int) + df.showtime.str[3:].astype(int) / 60
    return df


def build_features(df, columns=None):
    """Model inputs only. Listed price, discount and fees are NOT used (they would leak the target)."""
    X = pd.get_dummies(add_hour(df)[CAT + NUM], columns=CAT, dtype=float)
    return X if columns is None else X.reindex(columns=columns, fill_value=0.0)
