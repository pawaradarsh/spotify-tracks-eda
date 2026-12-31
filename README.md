# Spotify Tracks – Exploratory Data Analysis

## Project Overview

Exploratory Data Analysis of Spotify tracks using Python, looking at popularity, genres, audio features and track duration.

## Business Problem

A music team wants to know how popularity differs across genres and track types, and whether audio features move together with popularity.

## Dataset

| Item | Detail |
|---|---|
| Source | [Kaggle: predict Spotify track popularity](https://www.kaggle.com/competitions/predict-spotify-track-popularity/data) |
| File | `train.csv` (Spotify tracks data) |
| Size | 91,200 rows, 21 columns |
| After removing duplicates | 90,921 rows |
| Unique track IDs | 74,637 |
| Genres | 114 |

The data file is not included in this repository.

## Tools and Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn

## Workflow and Data Preparation

1. Checked structure, data types and missing values (none found).
2. Removed 279 rows that were duplicates apart from the `id` column.
3. Trimmed extra spaces from text columns.
4. Created `duration_min` from `duration_ms`.
5. Analysed popularity, genres, explicit tracks, correlations and duration.

## Key Insights

- **Popularity:** the average is 33.27 and the median is 35. A large group of tracks has a score close to 0.
- **Genres:** `pop-film` (59.08), `k-pop` (56.56) and `chill` (53.74) have the highest average popularity. `iranian` (2.12) and `romance` (3.60) have the lowest.
- **Explicit tracks:** average popularity is 36.48, against 32.97 for non-explicit tracks.
- **Audio features:** energy and loudness rise together (0.76). Acousticness and energy move in opposite directions (-0.73). Danceability and valence have a moderate link (0.48).
- **Popularity and audio features:** danceability (0.03) and energy (0.00) show almost no linear relationship with popularity.
- **Duration:** the average is 3.80 minutes. 4,479 tracks are outliers by the IQR method and were kept. The data includes a track with 0 duration.

## Recommendations

1. Compare a track with others in its own genre, because popularity differs widely between genres.
2. Do not rely on danceability or energy alone to judge likely popularity.
3. Investigate the tracks with scores near 0 and the zero-duration record before further modelling.

## Visualizations

![Popularity distribution](images/popularity_distribution.png)

![Top genres by popularity](images/top_genres_popularity.png)

![Correlation heatmap](images/correlation_heatmap.png)

## Project Folder Structure

```text
├── python
│   └── spotify_eda.py
├── images
└── README.md
```

## How to Run

Install `pandas`, `numpy`, `matplotlib` and `seaborn`. Place `train.csv` in the folder you run the script from, then run `python python/spotify_eda.py`.

## Limitations

- A track can appear under more than one genre, so it is counted more than once.
- Correlation does not prove cause.
- The results describe this dataset only.
