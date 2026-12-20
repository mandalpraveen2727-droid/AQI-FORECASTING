
import pandas as pd
import numpy as np
import os

# ==========================================
# 1. LOAD DATASETS
# ==========================================

print("Loading datasets...")

air = pd.read_csv("data/raw/air_quality_daily.csv")
weather = pd.read_csv("data/raw/weather_daily.csv")
cities = pd.read_csv("data/raw/cities.csv")

air["date"] = pd.to_datetime(air["date"])
weather["date"] = pd.to_datetime(weather["date"])

print("Air records:", len(air))
print("Weather records:", len(weather))
print("Cities:", len(cities))

# ==========================================
# 2. REMOVE DUPLICATE CITY-DATE RECORDS
# ==========================================

air = air.drop_duplicates(["date", "city"])
weather = weather.drop_duplicates(["date", "city"])

# ==========================================
# 3. MERGE AIR QUALITY AND WEATHER
# ==========================================

print("\nMerging datasets...")

data = pd.merge(
    air,
    weather,
    on=["date", "city"],
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\nWeather matching:")
print(data["_merge"].value_counts())

print(
    "Weather match percentage:",
    round((data["_merge"] == "both").mean() * 100, 2),
    "%"
)

data.drop(columns="_merge", inplace=True)

# ==========================================
# 4. MERGE CITY INFORMATION
# ==========================================

data = pd.merge(
    data,
    cities,
    on="city",
    how="left",
    validate="many_to_one"
)

print("\nCity information missing:")
print(data[["state", "region", "latitude", "longitude"]].isnull().sum())

# ==========================================
# 5. SORT DATA
# ==========================================

data = data.sort_values(
    ["city", "date"]
).reset_index(drop=True)

# ==========================================
# 6. FEATURE ENGINEERING
# ==========================================

print("\nCreating time-series features...")

# Calendar features
data["day"] = data["date"].dt.day
data["month"] = data["date"].dt.month
data["year"] = data["date"].dt.year
data["day_of_week"] = data["date"].dt.dayofweek

# Cyclical calendar features
data["month_sin"] = np.sin(
    2 * np.pi * data["month"] / 12
)

data["month_cos"] = np.cos(
    2 * np.pi * data["month"] / 12
)

# Historical AQI features
grouped_aqi = data.groupby("city")["india_aqi_pm"]
grouped_date = data.groupby("city")["date"]

data["aqi_lag_1"] = grouped_aqi.shift(1)
data["aqi_lag_7"] = grouped_aqi.shift(7)

previous_date = grouped_date.shift(1)
seventh_previous_date = grouped_date.shift(7)

# Only accept lags from the exact expected dates
data.loc[
    data["date"] - previous_date != pd.Timedelta(days=1),
    "aqi_lag_1"
] = np.nan

data.loc[
    data["date"] - seventh_previous_date != pd.Timedelta(days=7),
    "aqi_lag_7"
] = np.nan

# Rolling averages including current day's AQI
data["aqi_rolling_3"] = (
    grouped_aqi.transform(
        lambda x: x.rolling(3, min_periods=3).mean()
    )
)

data["aqi_rolling_7"] = (
    grouped_aqi.transform(
        lambda x: x.rolling(7, min_periods=7).mean()
    )
)

# Ensure rolling windows contain consecutive dates
date_gaps = (
    data.groupby("city")["date"]
    .diff()
)

# Rolling windows are valid only when their dates are consecutive
for window, column in [(3, "aqi_rolling_3"), (7, "aqi_rolling_7")]:
    consecutive = (
        data.groupby("city")["date"]
        .transform(
            lambda x: x.diff().eq(pd.Timedelta(days=1))
            .rolling(window - 1, min_periods=window - 1)
            .sum()
        )
    )
    data.loc[consecutive != window - 1, column] = np.nan

# ==========================================
# 7. CREATE NEXT-DAY TARGET
# ==========================================

print("Creating next-day AQI target...")

data["target_date"] = (
    data.groupby("city")["date"].shift(-1)
)

data["target_aqi"] = (
    data.groupby("city")["india_aqi_pm"].shift(-1)
)

# Only retain observations with an actual next-calendar-day target
data["target_date_difference"] = (
    data["target_date"] - data["date"]
)

data = data[
    data["target_date_difference"] == pd.Timedelta(days=1)
].copy()

# ==========================================
# 8. FINAL DATASET
# ==========================================

data = data.sort_values(
    ["date", "city"]
).reset_index(drop=True)

os.makedirs("data/processed", exist_ok=True)

output_path = "data/processed/aqi_preprocessed.csv"

data.to_csv(output_path, index=False)

# ==========================================
# 9. REPORT
# ==========================================

print("\n===================================")
print("PREPROCESSING COMPLETED")
print("===================================")

print("Final dataset shape:", data.shape)

print("\nDate range:")
print(data["date"].min(), "to", data["date"].max())

print("\nCities:", data["city"].nunique())

print("\nTarget statistics:")
print(data["target_aqi"].describe())

print("\nMissing values in important features:")
print(
    data[
        [
            "aqi_lag_1",
            "aqi_lag_7",
            "aqi_rolling_3",
            "aqi_rolling_7",
            "target_aqi"
        ]
    ].isnull().sum()
)

print("\nSaved dataset:", output_path)
