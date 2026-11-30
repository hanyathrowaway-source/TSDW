"""Automated validation checks (PASS/FAIL) and data quality indicators."""
import numpy as np
import pandas as pd

from .transformation import AUDIO_FEATURES

REQUIRED_TRACK_COLS = ["track_id", "track_name", "track_artist", "track_popularity",
                       "release_date", "release_year", "primary_genre"] + AUDIO_FEATURES + \
                      ["key", "mode", "loudness", "tempo", "duration_ms", "duration_min"]
REQUIRED_BRIDGE_COLS = ["track_id", "playlist_id", "playlist_genre", "playlist_subgenre"]


def _result(name, passed, detail):
    return {"check": name, "result": "PASS" if passed else "FAIL", "detail": detail}


def domain_violations(df):
    """Number of rows breaking each domain rule (works on raw or processed data)."""
    v = {}
    v["track_popularity outside 0-100"] = int((~df["track_popularity"].between(0, 100)).sum())
    for c in AUDIO_FEATURES:
        v[f"{c} outside 0-1"] = int((~df[c].between(0, 1)).sum())
    v["mode not in {0,1}"] = int((~df["mode"].isin([0, 1])).sum())
    v["key outside -1..11"] = int((~df["key"].between(-1, 11)).sum())
    v["tempo <= 0"] = int((df["tempo"] <= 0).sum())
    v["duration_ms <= 0"] = int((df["duration_ms"] <= 0).sum())
    v["failed audio analysis (all-zero placeholder)"] = int(
        ((df["tempo"] == 0) & (df["danceability"] == 0) & (df["valence"] == 0)).sum())
    return v


def run_checks(tracks, bridge, merged):
    """Return a table with one PASS/FAIL line per validation check."""
    res = []

    # 1. required columns
    miss_t = [c for c in REQUIRED_TRACK_COLS if c not in tracks.columns]
    miss_b = [c for c in REQUIRED_BRIDGE_COLS if c not in bridge.columns]
    res.append(_result("V1 required columns exist", not miss_t and not miss_b,
                       f"missing in tracks: {miss_t or 'none'}; missing in bridge: {miss_b or 'none'}"))

    # 2. data types
    bad = [c for c in AUDIO_FEATURES + ["loudness", "tempo", "duration_ms", "track_popularity"]
           if not pd.api.types.is_numeric_dtype(tracks[c])]
    if not pd.api.types.is_datetime64_any_dtype(tracks["release_date"]):
        bad.append("release_date")
    res.append(_result("V2 data types are correct", not bad,
                       f"wrong dtype: {bad or 'none'}; release_date is {tracks['release_date'].dtype}"))

    # 3. domain constraints
    viol = {k: n for k, n in domain_violations(tracks).items() if n}
    res.append(_result("V3 values satisfy domain constraints", not viol,
                       f"violations: {viol or 'none'}"))

    # 4. identifier uniqueness
    dup_ids = int(tracks["track_id"].duplicated().sum())
    dup_bridge = int(bridge.duplicated(["track_id", "playlist_id", "playlist_genre",
                                        "playlist_subgenre"]).sum())
    res.append(_result("V4 identifiers are unique where required", dup_ids == 0 and dup_bridge == 0,
                       f"duplicate track_id in tracks: {dup_ids}; duplicate keys in bridge: {dup_bridge}"))

    # 5. no missing identifying fields
    nulls = int(tracks[["track_id", "track_name", "track_artist"]].isna().sum().sum())
    res.append(_result("V5 identifying fields are complete", nulls == 0,
                       f"null cells in track_id/track_name/track_artist: {nulls}"))

    # 6. derived variables are consistent
    dur_ok = np.allclose(tracks["duration_min"] * 60000, tracks["duration_ms"])
    year_ok = bool((tracks["release_year"] == tracks["release_date"].dt.year).all())
    prim_ok = bool(tracks.merge(bridge[["track_id", "playlist_genre"]].drop_duplicates(),
                                left_on=["track_id", "primary_genre"],
                                right_on=["track_id", "playlist_genre"], how="left")
                   ["playlist_genre"].notna().all())
    res.append(_result("V6 derived variables are internally consistent", dur_ok and year_ok and prim_ok,
                       f"duration_min matches duration_ms: {dur_ok}; release_year matches date: {year_ok}; "
                       f"primary_genre appears in the track's playlists: {prim_ok}"))

    # 7. merge keeps the intended structure
    orphan = int((~bridge["track_id"].isin(tracks["track_id"])).sum())
    res.append(_result("V7 merge preserves intended structure",
                       len(merged) == len(bridge) and orphan == 0,
                       f"bridge rows={len(bridge)}, merged rows={len(merged)}, bridge rows without a track={orphan}"))

    # 8. each subgenre belongs to a single genre
    sub = bridge.groupby("playlist_subgenre")["playlist_genre"].nunique()
    res.append(_result("V8 subgenre maps to one genre", bool((sub == 1).all()),
                       f"subgenres with more than one genre: {int((sub > 1).sum())}"))

    return pd.DataFrame(res)


def quality_indicators(df, track_table=None):
    """Five indicators in percent (higher is better), computed the same way
    on the raw data and on the processed data.

    `df` is row-level (one row per playlist entry). `track_table`, if given,
    is used for the track-level uniqueness indicator.
    """
    out = {}
    id_cols = ["track_name", "track_artist", "track_album_name"]
    out["Completeness of identifying fields (%)"] = 100 * df[id_cols].notna().all(axis=1).mean()

    viol_rows = (
        ~df["track_popularity"].between(0, 100)
        | ~df[AUDIO_FEATURES].apply(lambda s: s.between(0, 1)).all(axis=1)
        | ~df["mode"].isin([0, 1]) | ~df["key"].between(-1, 11)
        | (df["tempo"] <= 0) | (df["duration_ms"] <= 0)
        | ((df["tempo"] == 0) & (df["danceability"] == 0) & (df["valence"] == 0))
    )
    out["Validity: rows passing all domain rules (%)"] = 100 * (1 - viol_rows.mean())

    date_col = "release_date" if "release_date" in df.columns else "track_album_release_date"
    typed = pd.api.types.is_datetime64_any_dtype(df[date_col])
    out["Type conformity: release date stored as datetime (%)"] = 100.0 if typed else 0.0

    text = df[["playlist_name", "track_artist"]].dropna()
    ws_ok = ~(text["playlist_name"].str.contains(r"\s{2,}") | text["track_artist"].str.contains(r"\s{2,}"))
    cf = df["track_artist"].dropna()
    spell_ok = cf.groupby(cf.str.casefold()).transform("nunique") == 1
    out["Consistency: clean spacing and single artist spelling (%)"] = 100 * (ws_ok & spell_ok.reindex(ws_ok.index, fill_value=True)).mean()

    tt = df if track_table is None else track_table
    out["Uniqueness: share of distinct track_id in track table (%)"] = 100 * tt["track_id"].nunique() / len(tt)
    return {k: round(v, 3) for k, v in out.items()}
