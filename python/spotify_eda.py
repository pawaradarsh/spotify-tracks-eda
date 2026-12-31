
# ==========================================================
# SPOTIFY TRACKS - EXPLORATORY DATA ANALYSIS (EDA)
# Tools: Python, Pandas, NumPy, Matplotlib, Seaborn
# Dataset: train.csv
# ==========================================================


# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# # 2. LOAD DATASET
df = pd.read_csv("train.csv")

print("\n========== DATASET LOADED ==========")
print(df.head())


# 3. DATA UNDERSTANDING
print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== DATASET INFORMATION ==========")
df.info()

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())


# 4. DATA QUALITY CHECK
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())

if "track_id" in df.columns:
    print("\nUnique Track IDs:", df["track_id"].nunique())


# 5. DATA CLEANING
# Remove unnecessary spaces from text columns

text_columns = df.select_dtypes(include=["object", "str"]).columns

for col in text_columns:
    df[col] = df[col].str.strip()

# # Convert duration from milliseconds to minutes
if "duration_ms" in df.columns:
    df["duration_min"] = df["duration_ms"] / 60000

print("\n========== CLEANED DATA ==========")
print(df.head())

# Remove duplicate rows (ignoring the id column)
before = len(df)
df = df.drop_duplicates(subset=[c for c in df.columns if c != "id"]).copy()
print("Duplicate rows removed:", before - len(df))

# 6. POPULARITY ANALYSIS
if "popularity" in df.columns:

    print("\n========== POPULARITY ANALYSIS ==========")
    print("Average Popularity:", df["popularity"].mean())
    print("Median Popularity:", df["popularity"].median())
    print("Maximum Popularity:", df["popularity"].max())
    print("Minimum Popularity:", df["popularity"].min())

    plt.figure(figsize=(8, 5))
    sns.histplot(df["popularity"], bins=20, kde=True)
    plt.title("Distribution of Track Popularity")
    plt.xlabel("Popularity")
    plt.ylabel("Number of Tracks")
    plt.show()


# 7. GENRE-WISE TRACK COUNT
if "track_genre" in df.columns:

    genre_count = df["track_genre"].value_counts().head(10)

    print("\n========== TOP 10 GENRES BY TRACK COUNT ==========")
    print(genre_count)

    plt.figure(figsize=(10, 5))
    sns.barplot(x=genre_count.values, y=genre_count.index)
    plt.title("Top 10 Genres by Number of Tracks")
    plt.xlabel("Number of Tracks")
    plt.ylabel("Genre")
    plt.show()


# 8. GENRE-WISE AVERAGE POPULARITY
if "track_genre" in df.columns and "popularity" in df.columns:

    genre_popularity = (
        df.groupby("track_genre")["popularity"]
        .mean()
        .sort_values(ascending=False)
    )

    print("\n========== TOP 10 GENRES BY POPULARITY ==========")
    print(genre_popularity.head(10))

    print("\n========== BOTTOM 10 GENRES BY POPULARITY ==========")
    print(genre_popularity.tail(10))

    plt.figure(figsize=(10, 5))
    sns.barplot(
        x=genre_popularity.head(10).values,
        y=genre_popularity.head(10).index
    )
    plt.title("Top 10 Genres by Average Popularity")
    plt.xlabel("Average Popularity")
    plt.ylabel("Genre")
    plt.show()

    


# 9. EXPLICIT VS NON-EXPLICIT TRACKS
if "explicit" in df.columns and "popularity" in df.columns:

    explicit_analysis = df.groupby("explicit")["popularity"].mean()

    print("\n========== EXPLICIT VS NON-EXPLICIT ==========")
    print(explicit_analysis)

    plt.figure(figsize=(7, 5))
    sns.barplot(
        x=explicit_analysis.index.astype(str),
        y=explicit_analysis.values
    )
    plt.title("Average Popularity: Explicit vs Non-Explicit")
    plt.xlabel("Explicit")
    plt.ylabel("Average Popularity")
    plt.show()


# 10. AUDIO FEATURE CORRELATION
audio_features = [
    "popularity",
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo"
]

available_features = [
    col for col in audio_features if col in df.columns
]

if len(available_features) >= 2:

    correlation = df[available_features].corr()

    print("\n========== CORRELATION ==========")
    print(correlation)

    plt.figure(figsize=(11, 8))
    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )
    plt.title("Correlation Between Spotify Audio Features")
    plt.tight_layout()
    plt.show()


# 11. DANCEABILITY VS ENERGY
if "danceability" in df.columns and "energy" in df.columns:

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="danceability",
        y="energy",
        alpha=0.4
    )
    plt.title("Danceability vs Energy")
    plt.xlabel("Danceability")
    plt.ylabel("Energy")
    plt.show()


# 12. TRACK DURATION ANALYSIS
if "duration_min" in df.columns:

    print("\n========== TRACK DURATION ==========")
    print("Average Duration:", df["duration_min"].mean())
    print("Shortest Track:", df["duration_min"].min())
    print("Longest Track:", df["duration_min"].max())

    plt.figure(figsize=(8, 5))
    sns.histplot(df["duration_min"], bins=30, kde=True)
    plt.title("Distribution of Track Duration")
    plt.xlabel("Duration (Minutes)")
    plt.ylabel("Number of Tracks")
    plt.show()


# 13. DURATION OUTLIER DETECTION USING IQR
if "duration_min" in df.columns:

    Q1 = df["duration_min"].quantile(0.25)
    Q3 = df["duration_min"].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df["duration_min"] < lower_limit) |
        (df["duration_min"] > upper_limit)
    ]

    print("\n========== DURATION OUTLIERS ==========")
    print("Lower Limit:", lower_limit)
    print("Upper Limit:", upper_limit)
    print("Number of Outliers:", len(outliers))

    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df["duration_min"])
    plt.title("Track Duration - Outlier Detection")
    plt.xlabel("Duration (Minutes)")
    plt.show()


# # 14. FINAL SUMMARY
print("\n========== FINAL PROJECT SUMMARY ==========")

print("Total Tracks:", len(df))

if "track_genre" in df.columns:
    print("Total Genres:", df["track_genre"].nunique())

if "popularity" in df.columns:
    print("Average Popularity:", round(df["popularity"].mean(), 2))

if "duration_min" in df.columns:
    print("Average Duration:", round(df["duration_min"].mean(), 2), "Minutes")

print("\n========== EDA COMPLETED SUCCESSFULLY ==========")
