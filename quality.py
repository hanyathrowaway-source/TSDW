"""Data quality assessment on the raw data: evidence for the issue log."""
import pandas as pd

from .cleaning import failed_audio_mask
from .transformation import OUTLIER_COLS, iqr_outliers


def missingness_table(raw):
    """Count and share of missing values per column (all columns)."""
    n = raw.isna().sum()
    return pd.DataFrame({"missing": n, "missing_pct": (100 * n / len(raw)).round(3)}) \
        .sort_values("missing", ascending=False)


def duplicate_profile(raw):
    """Different notions of duplicate, from strict to loose."""
    uniq = raw.drop_duplicates("track_id")
    sig = ["track_name", "track_artist", "danceability", "energy", "tempo", "duration_ms"]
    uniq = uniq.assign(track_name=uniq["track_name"].str.casefold(),
                       track_artist=uniq["track_artist"].str.casefold())
    return pd.Series({
        "rows": len(raw),
        "exact duplicate rows": int(raw.duplicated().sum()),
        "rows with a repeated track_id": int(raw.duplicated("track_id").sum()),
        "repeated (track_id, playlist_id) pairs": int(raw.duplicated(["track_id", "playlist_id"]).sum()),
        "unique track_id": int(raw["track_id"].nunique()),
        "tracks sharing title+artist+audio fingerprint (extra copies)": int(uniq.duplicated(sig).sum()),
    })


def outlier_table(raw):
    uniq = raw.drop_duplicates("track_id")
    fl = iqr_outliers(uniq)
    return pd.DataFrame({"n_outliers": fl.sum(), "pct": (100 * fl.mean()).round(2)}) \
        .sort_values("n_outliers", ascending=False)


def build_issue_log(raw):
    """Create the quality issue log from evidence computed on the raw file."""
    n = len(raw)
    uniq = raw.drop_duplicates("track_id")
    sig = ["track_name", "track_artist", "danceability", "energy", "tempo", "duration_ms"]
    near = int(uniq.assign(track_name=uniq["track_name"].str.casefold(),
                           track_artist=uniq["track_artist"].str.casefold()).duplicated(sig).sum())
    miss_rows = raw[raw["track_name"].isna()]
    prec = raw["track_album_release_date"].str.len().map({10: "day", 7: "month", 4: "year"}).value_counts()
    case_groups = raw["track_artist"].dropna().groupby(raw["track_artist"].dropna().str.casefold()).nunique()
    ws_rows = int(raw["playlist_name"].str.contains(r"\s{2,}").sum())
    conflict_pairs = raw[raw.duplicated(["track_id", "playlist_id"], keep=False)]
    multi_genre_tracks = int((raw.groupby("track_id")["playlist_genre"].nunique() > 1).sum())
    multi_genre_playlists = int((raw.groupby("playlist_id")["playlist_genre"].nunique() > 1).sum())
    sub_map = raw.groupby("playlist_subgenre")["playlist_genre"].nunique()
    out_tbl = outlier_table(raw)
    top_out = ", ".join(f"{i} {int(r.n_outliers)} ({r.pct}%)" for i, r in out_tbl.head(4).iterrows())
    any_out = iqr_outliers(uniq).any(axis=1)
    any_out.index = uniq["track_id"].values
    out_rows = int(raw["track_id"].map(any_out).fillna(False).sum())
    failed = int(failed_audio_mask(raw).sum())
    short = int((raw["duration_ms"] < 60000).sum())
    loud_pos = int((raw["loudness"] > 0).sum())
    pop0 = int((raw["track_popularity"] == 0).sum())

    rows = [
        ("Q01", "Missing values", "track_name, track_artist, track_album_name",
         f"{len(miss_rows)} rows ({100*len(miss_rows)/n:.3f}%) have all three fields empty at the same time "
         f"({miss_rows['track_id'].nunique()} distinct track_id); no other column has nulls",
         "Genuine error", len(miss_rows),
         "Cannot be imputed (free text identifiers); drop or keep with placeholder",
         "Dropped: rows cannot be identified and are 0.015% of the data"),
        ("Q02", "Missing values", "all 20 other columns",
         "0 missing values in the audio features, popularity, date, playlist columns",
         "No issue", 0, "None needed",
         "Documented as absent; imputation is tested with a controlled experiment instead (notebook 03)"),
        ("Q03", "Duplicates", "all columns",
         f"{int(raw.duplicated().sum())} exact duplicate rows", "No issue", 0, "None needed",
         "Documented as absent"),
        ("Q04", "Duplicates", "track_id",
         f"{int(raw.duplicated('track_id').sum())} rows ({100*raw.duplicated('track_id').mean():.1f}%) repeat a track_id; "
         f"{raw['track_id'].nunique()} unique tracks vs {n} rows. Track attributes are identical across repeats; "
         "only the playlist columns differ",
         "Valid but redundant", int(raw.duplicated("track_id").sum()),
         "Separate track attributes from playlist membership",
         "Split into a tracks table (one row per track_id) and a track_playlist table"),
        ("Q05", "Duplicates / inconsistent categories", "playlist_genre, playlist_subgenre",
         f"{conflict_pairs.duplicated(['track_id','playlist_id']).sum()} repeated (track_id, playlist_id) pairs "
         f"that differ only in genre/subgenre label ({multi_genre_playlists} playlists carry labels from more than one genre)",
         "Structural inconsistency", int(len(conflict_pairs)),
         "Keep both memberships, flag them, do not average labels",
         "Kept and flagged with playlist_label_conflict"),
        ("Q06", "Potential duplicates", "track_name, track_artist, audio features",
         f"{near} tracks have a different track_id but the same title, artist and identical danceability, energy, tempo and duration "
         "(likely the same recording on several albums)",
         "Valid but possibly redundant", near,
         "Flag and test the effect rather than delete",
         "Kept and flagged (is_near_duplicate); effect tested in the sensitivity analysis"),
        ("Q07", "Invalid values", "tempo, danceability, valence, duration_ms",
         f"{failed} row with tempo=0, danceability=0, valence=0, speechiness=0, liveness=0 and duration 4000 ms "
         "(all audio features are placeholders from a failed analysis)",
         "Genuine error", failed,
         "Drop (values are not real measurements)",
         "Dropped"),
        ("Q08", "Invalid values vs unusual values", "loudness",
         f"{loud_pos} rows have loudness above 0 dB (max {raw['loudness'].max():.3f}); the documentation says typical values are below 0 dB",
         "Valid but unusual", loud_pos, "Keep; heavily compressed masters can exceed 0 dBFS in this estimate",
         "Kept and flagged (is_positive_loudness)"),
        ("Q09", "Invalid values vs unusual values", "duration_ms",
         f"{short} rows are shorter than 60 s (min {raw['duration_ms'].min()} ms, includes the failed-analysis row)",
         "Valid but unusual", short, "Keep; short intros/skits exist on streaming platforms",
         "Kept and flagged (is_short_track)"),
        ("Q10", "Invalid values vs unusual values", "track_popularity",
         f"{pop0} rows ({100*pop0/n:.1f}%) have popularity 0",
         "Valid but unusual", pop0, "Keep; 0 is inside the documented range 0-100",
         "Kept; tested in the sensitivity analysis"),
        ("Q11", "Incorrect data types", "track_album_release_date",
         "Stored as text with three formats: " + ", ".join(f"{k}={v}" for k, v in prec.items()),
         "Genuine error", n, "Parse to datetime, keep original precision",
         "Converted to release_date + release_date_precision"),
        ("Q12", "Incorrect data types", "key, mode",
         "Categorical codes stored as integers (key 0-11, mode 0/1)",
         "Representation issue", n, "Keep the code, add readable labels",
         "Added key_name and mode_label"),
        ("Q13", "Inconsistent categories", "track_artist",
         f"{int((case_groups > 1).sum())} artist names appear in more than one spelling (case differences)",
         "Genuine error", int((case_groups > 1).sum()), "Use the most frequent spelling",
         "Standardized"),
        ("Q14", "Inconsistent categories", "playlist_name",
         f"{ws_rows} rows contain repeated spaces inside the name", "Genuine error", ws_rows,
         "Collapse repeated whitespace", "Normalized"),
        ("Q15", "Inconsistent categories", "playlist_subgenre -> playlist_genre",
         f"{int((sub_map > 1).sum())} subgenres map to more than one genre (24 subgenres, 6 genres)",
         "No issue", 0, "None needed", "Documented as absent"),
        ("Q16", "Outliers", ", ".join(OUTLIER_COLS),
         f"IQR rule (1.5x) on unique tracks; {int(any_out.sum())} tracks have at least one flagged value; most affected: " + top_out,
         "Valid but unusual", out_rows,
         "Keep: values are inside valid ranges and reflect real music (e.g. instrumental tracks)",
         "Kept; flagged with iqr_outlier_count"),
        ("Q17", "Structural inconsistencies", "playlist_genre",
         f"Genre belongs to the playlist, not the track: {multi_genre_tracks} tracks appear under more than one genre",
         "Structural inconsistency", multi_genre_tracks,
         "Define a track-level genre explicitly",
         "Added primary_genre (most frequent), n_genres, is_multi_genre"),
    ]
    cols = ["issue_id", "category", "columns", "evidence", "classification",
            "affected_rows", "proposed_treatment", "final_decision"]
    log = pd.DataFrame(rows, columns=cols)
    log["affected_pct_of_rows"] = (100 * log["affected_rows"] / n).round(3)
    return log
