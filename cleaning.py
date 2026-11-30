"""Row-level cleaning steps for the Spotify songs dataset.

Every function takes a DataFrame and returns a new one, so the raw data is
never modified in place.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

TEXT_COLS = ["track_name", "track_artist", "track_album_name",
             "playlist_name", "playlist_genre", "playlist_subgenre"]


def load_raw(path):
    """Read the untouched csv."""
    return pd.read_csv(Path(path))


def normalize_whitespace(df, cols=TEXT_COLS):
    """Trim and collapse repeated spaces. Returns (df, n_changed_per_column)."""
    out = df.copy()
    changed = {}
    for c in cols:
        new = out[c].str.replace(r"\s+", " ", regex=True).str.strip()
        changed[c] = int((out[c].notna() & (out[c] != new)).sum())
        out[c] = new
    return out, changed


def drop_unidentifiable(df):
    """Drop rows where both track name and artist are missing."""
    mask = df["track_name"].isna() & df["track_artist"].isna()
    return df.loc[~mask].copy(), int(mask.sum())


def failed_audio_mask(df):
    """Rows where the audio analysis clearly failed (placeholder zeros)."""
    return (df["tempo"] == 0) & (df["danceability"] == 0) & (df["valence"] == 0)


def drop_failed_audio(df):
    mask = failed_audio_mask(df)
    return df.loc[~mask].copy(), int(mask.sum())


def parse_release_date(df):
    """Convert the mixed-precision date string into a datetime.

    The source has YYYY-MM-DD, YYYY-MM and YYYY values. Month/year-only values
    are set to the first day of the period and the original precision is kept
    in `release_date_precision` so nothing is silently over-stated.
    """
    out = df.copy()
    s = out["track_album_release_date"]
    out["release_date_precision"] = np.select(
        [s.str.len() == 10, s.str.len() == 7, s.str.len() == 4],
        ["day", "month", "year"], default="unknown")
    out["release_date"] = pd.to_datetime(s, format="mixed", errors="coerce")
    return out.drop(columns="track_album_release_date")


def standardize_artist_names(df):
    """Make artist spelling consistent across case variants.

    For each case-insensitive name the most frequent spelling is used.
    """
    out = df.copy()
    key = out["track_artist"].str.casefold()
    canon = (out.assign(_k=key).groupby(["_k", "track_artist"]).size()
             .reset_index(name="n").sort_values(["_k", "n"], ascending=[True, False])
             .drop_duplicates("_k").set_index("_k")["track_artist"])
    new = key.map(canon)
    n_changed = int((out["track_artist"].notna() & (out["track_artist"] != new)).sum())
    out["track_artist"] = new
    return out, n_changed


def flag_label_conflicts(df):
    """Flag (track_id, playlist_id) pairs that show up with different genre labels."""
    out = df.copy()
    out["playlist_label_conflict"] = out.duplicated(["track_id", "playlist_id"], keep=False)
    return out


def clean_rows(raw):
    """Run the row-level cleaning steps and keep a log of what each one did."""
    log = []
    df = raw.copy()

    def record(step, before, after, note):
        log.append({"step": step, "rows_before": before, "rows_after": after, "note": note})

    n = len(df)
    df, ch = normalize_whitespace(df)
    record("normalize_whitespace", n, len(df),
           "cells changed: " + ", ".join(f"{k}={v}" for k, v in ch.items() if v))

    n = len(df)
    df, k = drop_unidentifiable(df)
    record("drop_unidentifiable", n, len(df), f"{k} rows with no track name and no artist")

    n = len(df)
    df, k = drop_failed_audio(df)
    record("drop_failed_audio", n, len(df), f"{k} row with placeholder zero audio features")

    n = len(df)
    df, k = standardize_artist_names(df)
    record("standardize_artist_names", n, len(df), f"{k} artist cells re-spelled")

    n = len(df)
    df = parse_release_date(df)
    record("parse_release_date", n, len(df),
           "precision: " + ", ".join(f"{k}={v}" for k, v in df["release_date_precision"].value_counts().items()))

    n = len(df)
    df = flag_label_conflicts(df)
    record("flag_label_conflicts", n, len(df),
           f"{int(df['playlist_label_conflict'].sum())} rows flagged (kept)")

    return df.reset_index(drop=True), pd.DataFrame(log)


# ---------------------------------------------------------------------------
# Missing-data experiment (controlled, see notebook 03)
# ---------------------------------------------------------------------------
PREDICTORS = ["energy", "acousticness", "danceability", "valence",
              "speechiness", "instrumentalness", "tempo"]


def imputation_experiment(tracks, target="loudness", fractions=(0.1, 0.2),
                          seeds=range(10), genre_col="primary_genre"):
    """Hide a random share of `target`, impute it four ways, compare with truth.

    This is a simulation on a copy of the data; the real dataset is untouched.
    Returns one row per (fraction, seed, method).
    """
    d = tracks[[target, genre_col] + PREDICTORS].dropna().reset_index(drop=True)
    y = d[target].to_numpy()
    X = pd.concat([d[PREDICTORS], pd.get_dummies(d[genre_col], dtype=float)], axis=1)
    X_scaled = StandardScaler().fit_transform(X)
    true_sd = y.std()
    true_corr = np.corrcoef(y, d["energy"])[0, 1]
    rows = []
    for frac in fractions:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            miss = rng.choice(len(d), size=int(frac * len(d)), replace=False)
            obs = np.setdiff1d(np.arange(len(d)), miss)
            preds = {}
            preds["mean"] = np.full(len(miss), y[obs].mean())
            gm = d.iloc[obs].groupby(genre_col)[target].median()
            preds["genre_median"] = d.iloc[miss][genre_col].map(gm).to_numpy()
            lr = LinearRegression().fit(X.iloc[obs], y[obs])
            preds["regression"] = lr.predict(X.iloc[miss])
            knn = KNeighborsRegressor(n_neighbors=5).fit(X_scaled[obs], y[obs])
            preds["knn_k5"] = knn.predict(X_scaled[miss])
            for name, p in preds.items():
                filled = y.copy()
                filled[miss] = p
                err = p - y[miss]
                rows.append({
                    "missing_frac": frac, "seed": seed, "method": name,
                    "rmse": float(np.sqrt(np.mean(err ** 2))),
                    "mae": float(np.mean(np.abs(err))),
                    "sd_ratio": float(filled.std() / true_sd),
                    "corr_energy_gap": float(np.corrcoef(filled, d["energy"])[0, 1] - true_corr),
                })
    return pd.DataFrame(rows)
