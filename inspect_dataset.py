
import pandas as pd
import os

# Project dataset directory
DATA_DIR = "data/raw"

files = {
    "Air Quality": "air_quality_daily.csv",
    "Weather": "weather_daily.csv",
    "Cities": "cities.csv"
}

for name, filename in files.items():

    path = os.path.join(DATA_DIR, filename)

    print("\n" + "=" * 65)
    print(f"DATASET: {name}")
    print("=" * 65)

    if not os.path.exists(path):
        print("File not found:", path)
        continue

    df = pd.read_csv(path)

    # Basic information
    print("\nDataset shape:", df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 5 records:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    # Missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # Duplicate records
    print("\nDuplicate rows:", df.duplicated().sum())

    # Numerical statistics
    print("\nNumerical statistics:")
    print(df.describe().round(2))

print("\n\nDATASET INSPECTION COMPLETED!")
