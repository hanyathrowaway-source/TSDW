"""Run the whole preprocessing pipeline from the raw csv.

Usage (from the repository root):
    python -m src.pipeline
"""
from pathlib import Path

from .cleaning import clean_rows, load_raw
from .quality import build_issue_log
from .transformation import (build_bridge, build_tracks, genre_summary,
                             integrate, popularity_sensitivity)
from .validation import quality_indicators, run_checks

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "spotify_songs.csv"


def main():
    raw = load_raw(RAW)

    # cleaning (row level)
    clean, log = clean_rows(raw)
    clean.to_csv(ROOT / "data" / "interim" / "spotify_clean_rows.csv", index=False)
    log.to_csv(ROOT / "reports" / "cleaning_log.csv", index=False)

    # transformation + integration
    tracks = build_tracks(clean)
    bridge = build_bridge(clean)
    merged = integrate(tracks, bridge)
    tracks.to_csv(ROOT / "data" / "processed" / "tracks.csv", index=False)
    bridge.to_csv(ROOT / "data" / "processed" / "track_playlist.csv", index=False)
    merged.to_csv(ROOT / "data" / "processed" / "spotify_processed.csv", index=False)
    genre_summary(tracks).to_csv(ROOT / "reports" / "genre_summary.csv", index=False)
    popularity_sensitivity(merged, tracks).to_csv(ROOT / "reports" / "sensitivity_genre_popularity.csv", index=False)

    # quality log, validation, before/after
    build_issue_log(raw).to_csv(ROOT / "reports" / "quality_issue_log.csv", index=False)
    checks = run_checks(tracks, bridge, merged)
    checks.to_csv(ROOT / "reports" / "validation_results.csv", index=False)

    before = quality_indicators(raw)
    after = quality_indicators(merged, track_table=tracks)
    import pandas as pd
    comp = pd.DataFrame({"indicator": list(before), "before": list(before.values()),
                         "after": [after[k] for k in before]})
    comp["change"] = (comp["after"] - comp["before"]).round(3)
    comp.to_csv(ROOT / "reports" / "quality_comparison.csv", index=False)

    print(log.to_string(index=False))
    print()
    print(checks[["check", "result"]].to_string(index=False))
    print()
    print(comp.to_string(index=False))
    print(f"\nraw rows={len(raw)}  clean rows={len(clean)}  tracks={len(tracks)}  bridge={len(bridge)}")
    return checks


if __name__ == "__main__":
    main()
