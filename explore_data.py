
import pandas as pd
import matplotlib.pyplot as plt
import os

# ------------------------------------------------
# 1. Load datasets
# ------------------------------------------------

air = pd.read_csv("data/raw/air_quality_daily.csv")
weather = pd.read_csv("data/raw/weather_daily.csv")
cities = pd.read_csv("data/raw/cities.csv")

# Convert date columns
air["date"] = pd.to_datetime(air["date"])
weather["date"] = pd.to_datetime(weather["date"])

print("\n========== DATE COVERAGE ==========")

print("Air quality:")
print("Start:", air["date"].min())
print("End:", air["date"].max())

print("\nWeather:")
print("Start:", weather["date"].min())
print("End:", weather["date"].max())

# ------------------------------------------------
# 2. Check city coverage
# ------------------------------------------------

print("\n========== CITY ANALYSIS ==========")

print("Cities in air dataset:", air["city"].nunique())
print("Cities in weather dataset:", weather["city"].nunique())
print("Cities in city dataset:", cities["city"].nunique())

print("\nAir quality records per city:")
print(air["city"].value_counts().head(15))

# ------------------------------------------------
# 3. Check city-date duplicates
# ------------------------------------------------

print("\n========== DUPLICATE KEY CHECK ==========")

print("Air duplicates:",
      air.duplicated(["date", "city"]).sum())

print("Weather duplicates:",
      weather.duplicated(["date", "city"]).sum())

# ------------------------------------------------
# 4. Merge datasets
# ------------------------------------------------

merged = pd.merge(
    air,
    weather,
    on=["date", "city"],
    how="left",
    suffixes=("", "_weather"),
    indicator=True
)

print("\n========== MERGE ANALYSIS ==========")

print("Air records:", len(air))
print("Merged records:", len(merged))

print("\nWeather matching:")
print(merged["_merge"].value_counts())

print("Weather match percentage:",
      round((merged["_merge"] == "both").mean() * 100, 2), "%")

merged.drop(columns=["_merge"], inplace=True)

# ------------------------------------------------
# 5. AQI statistics
# ------------------------------------------------

print("\n========== AQI STATISTICS ==========")

print(merged["india_aqi_pm"].describe())

print("\nAQI category distribution:")
print(merged["india_aqi_pm_category"].value_counts())

print("\nAverage AQI by city:")
print(
    merged.groupby("city")["india_aqi_pm"]
    .mean()
    .sort_values(ascending=False)
    .head(15)
)

# ------------------------------------------------
# 6. Visualizations
# ------------------------------------------------

os.makedirs("reports/figures", exist_ok=True)

# AQI category distribution
plt.figure(figsize=(10, 5))

merged["india_aqi_pm_category"].value_counts().plot(
    kind="bar"
)

plt.title("AQI Category Distribution")
plt.xlabel("AQI Category")
plt.ylabel("Number of Records")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("reports/figures/aqi_distribution.png")
plt.close()

# Average AQI by city
city_aqi = (
    merged.groupby("city")["india_aqi_pm"]
    .mean()
    .sort_values(ascending=False)
    .head(15)
)

plt.figure(figsize=(12, 6))
city_aqi.plot(kind="bar")

plt.title("Top 15 Cities by Average PM-based AQI")
plt.xlabel("City")
plt.ylabel("Average AQI")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("reports/figures/city_aqi_comparison.png")
plt.close()

# Historical AQI trend for Delhi
delhi = merged[merged["city"] == "Delhi"].sort_values("date")

plt.figure(figsize=(12, 5))
plt.plot(delhi["date"], delhi["india_aqi_pm"])

plt.title("Historical AQI Trend - Delhi")
plt.xlabel("Date")
plt.ylabel("AQI")
plt.tight_layout()

plt.savefig("reports/figures/delhi_aqi_trend.png")
plt.close()

print("\nEDA completed successfully!")
print("Charts saved in reports/figures/")
