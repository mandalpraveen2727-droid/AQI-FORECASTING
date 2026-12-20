
import pandas as pd

PATH = "data/processed/aqi_preprocessed.csv"

df = pd.read_csv(PATH)

df["date"] = pd.to_datetime(df["date"])
df["target_date"] = pd.to_datetime(df["target_date"])

print("=" * 60)
print("PREPROCESSED DATA VALIDATION")
print("=" * 60)

# 1. Dataset information
print("\nShape:", df.shape)
print("Unique cities:", df["city"].nunique())
print("Unique dates:", df["date"].nunique())

# 2. Check duplicate city-date combinations
print("\nDuplicate city-date records:",
      df.duplicated(["city", "date"]).sum())

# 3. Check target alignment
valid_target = (
    df["target_date"] - df["date"]
).eq(pd.Timedelta(days=1))

print("\nCorrect next-day targets:",
      valid_target.sum())

print("Incorrect target dates:",
      (~valid_target).sum())

# 4. City-wise coverage
coverage = df.groupby("city").agg(
    records=("date", "count"),
    first_date=("date", "min"),
    last_date=("date", "max")
)

print("\nCity coverage:")
print(coverage.to_string())

# 5. Date gaps
print("\nMissing daily observations per city:")

gap_results = {}

for city, group in df.groupby("city"):
    dates = group["date"].sort_values()

    expected = pd.date_range(
        dates.min(),
        dates.max(),
        freq="D"
    )

    missing = len(expected.difference(dates))

    gap_results[city] = missing

print(pd.Series(gap_results).sort_values(ascending=False).head(15))

# 6. Check missing values
print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# 7. Chronological split boundaries
unique_dates = sorted(df["date"].unique())

n = len(unique_dates)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_cutoff = pd.Timestamp(unique_dates[train_end - 1])
val_cutoff = pd.Timestamp(unique_dates[val_end - 1])

print("\nChronological split boundaries:")
print("Training dates: Up to", train_cutoff.date())
print("Validation dates:",
      pd.Timestamp(unique_dates[train_end]).date(),
      "to", val_cutoff.date())

print("Testing dates: After",
      pd.Timestamp(unique_dates[val_end]).date())
print("\nVALIDATION COMPLETED!")
