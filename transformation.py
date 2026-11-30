"""Feature construction, table building and summaries."""
import numpy as np
import pandas as pd

KEY_NAMES = ["C", "C#/Db", "D", "D#/Eb", "E", "F", "F#/Gb", "G", "G#/Ab", "A", "A#/Bb", "B"]
AUDIO_FEATURES = ["danceability", "energy", "speechiness", "acousticness",
                  "instrumentalness", "liveness", "valence"]
OUTLIER_COLS = AUDIO_FEATURES + ["loudness", "tempo", "duration_ms"]

TRACK_COLS = ["track_id", "track_name", "track_artist", "track_album_id",
              "track_album_name", "release_date", "release_date_precision",
              "track_popularity"] + AUDIO_FEATURES + ["key", "mode", "loudness", "tempo", "duration_ms"]
BRIDGE_COLS = ["track_id", "playlist_id", "playlist_name", "playlist_genre",
               "playlist_subgenre", "playlist_label_conflict"]


def iqr_outliers(df, cols=OUTLIER_COLS, k=1.5):
    """Boolean frame: True where a value is outside Q1-k*IQR / Q3+k*IQR."""
    flags = {}
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        flags[c] = (df[c] < q1 - k * iqr) | (df[c] > q3 + k * iqr)
    return pd.DataFrame(flags)


def build_tracks(df):
    """One row per track_id, with derived variables."""
    # a track should carry the same attributes on every row it appears in
    for c in ["track_name", "track_artist", "track_popularity", "track_album_id", "tempo"]:
        if (df.groupby("track_id")[c].nunique(dropna=False) > 1).any():
            raise ValueError(f"track_id is not consistent for column {c}")

    tracks = df.drop_duplicates("track_id")[TRACK_COLS].set_index("track_id")

    # genre info comes from the playlists the track sits in
    cnt = (df.groupby(["track_id", "playlist_genre"]).size().reset_index(name="n")
           .sort_values(["track_id", "n", "playlist_genre"], ascending=[True, False, True]))
    tracks["primary_genre"] = cnt.drop_duplicates("track_id").set_index("track_id")["playlist_genre"]
    tracks["n_genres"] = df.groupby("track_id")["playlist_genre"].nunique()
    tracks["n_playlists"] = df.groupby("track_id")["playlist_id"].nunique()
    tracks["is_multi_genre"] = tracks["n_genres"] > 1
    tracks = tracks.reset_index()

    # feature construction
    tracks["release_year"] = tracks["release_date"].dt.year
    tracks["release_decade"] = (tracks["release_year"] // 10 * 10).astype(int).astype(str) + "s"
    tracks["duration_min"] = tracks["duration_ms"] / 60000
    tracks["key_name"] = tracks["key"].map(dict(enumerate(KEY_NAMES)))
    tracks["mode_label"] = tracks["mode"].map({1: "major", 0: "minor"})
    tracks["tempo_band"] = pd.cut(tracks["tempo"], [0, 90, 120, 140, np.inf],
                                  labels=["slow", "moderate", "upbeat", "fast"]).astype(str)
    tracks["popularity_tier"] = pd.cut(tracks["track_popularity"], [-1, 29, 59, 100],
                                       labels=["low", "medium", "high"]).astype(str)
    tracks["is_short_track"] = tracks["duration_ms"] < 60000
    tracks["is_positive_loudness"] = tracks["loudness"] > 0

    # scaling (z-score) for the three variables on very different scales
    for c in ["loudness", "tempo", "duration_min"]:
        tracks[f"{c}_z"] = (tracks[c] - tracks[c].mean()) / tracks[c].std()

    # outlier flags: marked, not removed
    tracks["iqr_outlier_count"] = iqr_outliers(tracks).sum(axis=1)

    # possible re-releases: same title, artist and audio fingerprint, different id
    sig = ["track_name", "track_artist", "danceability", "energy", "tempo", "duration_ms"]
    key = tracks[sig].assign(track_name=tracks["track_name"].str.casefold(),
                             track_artist=tracks["track_artist"].str.casefold())
    tracks["is_near_duplicate"] = key.duplicated(sig, keep=False)
    tracks["near_duplicate_extra"] = key.duplicated(sig, keep="first")
    return tracks


def build_bridge(df):
    """One row per track x playlist x genre label."""
    return df[BRIDGE_COLS].drop_duplicates().reset_index(drop=True)


def integrate(tracks, bridge):
    """Join the two derived tables back together and check the result."""
    merged = bridge.merge(tracks, on="track_id", how="left", validate="many_to_one")
    assert len(merged) == len(bridge), "merge changed the number of rows"
    assert merged["track_name"].notna().all(), "bridge rows without a matching track"
    return merged


def genre_summary(tracks):
    """Aggregation: track-level summary per primary genre."""
    g = tracks.groupby("primary_genre")
    out = g.agg(n_tracks=("track_id", "size"),
                mean_popularity=("track_popularity", "mean"),
                median_popularity=("track_popularity", "median"),
                mean_danceability=("danceability", "mean"),
                mean_energy=("energy", "mean"),
                mean_valence=("valence", "mean"),
                mean_tempo=("tempo", "mean"),
                mean_duration_min=("duration_min", "mean")).round(3)
    return out.sort_values("mean_popularity", ascending=False).reset_index()


def popularity_sensitivity(merged, tracks):
    """Mean popularity by genre under three ways of handling repeated tracks."""
    a = merged.groupby("playlist_genre")["track_popularity"].mean().rename("A_all_rows")
    b = tracks.groupby("primary_genre")["track_popularity"].mean().rename("B_unique_track_id")
    c = (tracks[~tracks["near_duplicate_extra"]]
         .groupby("primary_genre")["track_popularity"].mean().rename("C_unique_no_near_dups"))
    t = pd.concat([a, b, c], axis=1).round(2)
    t.index.name = "genre"
    for col in list(t.columns):
        t[col.split("_")[0] + "_rank"] = t[col].rank(ascending=False).astype(int)
    return t.reset_index()
