# Data Wrangling Final Project: Spotify Songs

Final project for **Teknik Sampling dan Data Wrangling**, Bachelor of Data Science, Institut Teknologi Sepuluh Nopember (ITS).
Dataset: **Spotify Genre Data** (`spotify_songs.csv`).

> **Status: Week 14 checkpoint.** Data understanding, quality assessment, cleaning, transformation, integration and a first round of validation are done. The EDA notebook, final report and Kaggle notebook are planned for Weeks 15-16.

## Objectives

1. Describe the structure of the Spotify songs file and document it (data dictionary).
2. Find and quantify data quality problems and separate real errors from valid but unusual values.
3. Build a reproducible cleaning and transformation pipeline and compare alternative preprocessing choices.
4. Validate the result automatically and prepare analysis-ready tables.

Analytical questions (answered in Week 15): (1) how audio profiles differ between genres, (2) which audio features relate to popularity, (3) how loudness, duration and tempo changed across release decades.

## Dataset

| Item | Value |
|---|---|
| Source | TidyTuesday 2020-01-21, collected from the Spotify API with the `spotifyr` R package. Provided through the course dataset repository. |
| File | `data/raw/spotify_songs.csv` (kept unchanged) |
| Size | 32,833 rows x 23 columns, 1 file |
| Unit of observation | one track in one playlist (28,356 unique tracks, 471 playlists, 22,545 albums) |
| Genres | 6 playlist genres, 24 subgenres, releases from 1957 to 2020 |

## Methodology (checkpoint status)

| Step | What was done | Where |
|---|---|---|
| Understanding | profiling, identifiers, data dictionary, three questions, workflow diagram | `notebooks/01_data_understanding.ipynb` |
| Quality assessment | 7 categories checked, 17 items in the issue log, quality indicators | `notebooks/02_quality_assessment.ipynb`, `reports/quality_issue_log.csv` |
| Cleaning | whitespace, 6 unusable rows dropped, artist spelling, date parsing, label-conflict flags | `src/cleaning.py` |
| Missing data | controlled experiment: mean, genre median, regression, KNN on hidden `loudness` | notebook 03, `reports/missing_data_comparison.csv` |
| Transformation | date features, derived variables, z-scores, track-level genre, aggregation | `src/transformation.py` |
| Integration | `tracks` and `track_playlist` tables merged back and checked | `src/transformation.py` |
| Sensitivity | three ways of handling repeated tracks compared on genre popularity | `reports/sensitivity_genre_popularity.csv` |
| Validation | 8 PASS/FAIL checks, before/after quality indicators | `src/validation.py`, `reports/validation_results.csv`, `reports/quality_comparison.csv` |

## Preliminary findings

- The file is a playlist-entry table, not a track table: 13.6% of rows repeat a `track_id`, and the genre belongs to the playlist, so about 6% of tracks sit under more than one genre.
- Real errors are few: 5 rows with no title or artist, 1 row with placeholder audio values, 7 artist names with spelling variants, doubled spaces in 1,257 playlist names, and a text-typed date column with three formats.
- Loudness imputation test: regression had the lowest error (RMSE about 2.07 dB) versus about 3.0 dB for mean or genre-median filling.
- Counting playlist rows instead of unique tracks raises mean popularity per genre by roughly 2-4 points (popular tracks sit on more playlists), but the genre ranking does not change.
- After cleaning, all 8 validation checks return PASS.

## Repository structure

```text
data/raw/          original csv (unchanged)
data/interim/      row-level cleaned file
data/processed/    tracks.csv, track_playlist.csv, spotify_processed.csv
notebooks/         01 understanding, 02 quality assessment, 03 cleaning and transformation
src/               cleaning.py, transformation.py, validation.py, quality.py, pipeline.py
reports/           data_dictionary, quality_issue_log, quality_comparison, validation_results, other tables
figures/           figures used in the notebooks and slides
```

## Reproducibility

Tested with Python 3.12, pandas 3.0, scikit-learn 1.9. From the repository root:

```bash
pip install -r requirements.txt
python -m src.pipeline          # raw csv -> processed tables + reports (all relative paths)
jupyter notebook notebooks/     # run notebooks 01-03 in order
```

The pipeline reads only `data/raw/spotify_songs.csv` and rewrites everything in `data/interim/`, `data/processed/` and `reports/`.

## Member contributions

| Member | Student ID | Contribution |
|---|---|---|
| George Eldzen Edison | 5052241024 | _fill in_ |
| _Member 2 name_ | _NRP_ | _fill in_ |

Individual contributions are also visible in the commit history.

## Kaggle notebook

Link: _to be added in Week 16_

## Use of AI tools

An AI assistant (Claude) was used to help draft parts of the code, notebooks and documentation. The group is responsible for reviewing, running and verifying everything submitted.

## Data source and licence

Data from the TidyTuesday repository (rfordatascience/tidytuesday, 2020-01-21), originally gathered with the `spotifyr` package by Charlie Thompson, Josiah Parry, Donal Phipps and Tom Wolff. Please check the original repository for terms of use.
