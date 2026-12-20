
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PREDICTION_PATH = os.path.join(
    ROOT, "reports", "test_predictions.csv"
)

FIGURE_DIR = os.path.join(ROOT, "reports", "figures")
REPORT_DIR = os.path.join(ROOT, "reports")

os.makedirs(FIGURE_DIR, exist_ok=True)

# --------------------------------------------------
# 2. LOAD PREDICTIONS
# --------------------------------------------------

print("\nLoading test predictions...")

df = pd.read_csv(PREDICTION_PATH)

required_columns = [
    "city",
    "date",
    "target_date",
    "actual_aqi",
    "predicted_aqi"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Prediction file is missing required columns.")

df["actual_aqi"] = pd.to_numeric(
    df["actual_aqi"], errors="coerce"
)

df["predicted_aqi"] = pd.to_numeric(
    df["predicted_aqi"], errors="coerce"
)

df = df.dropna(
    subset=["actual_aqi", "predicted_aqi"]
).copy()

print("Total test predictions:", len(df))
print("Unique cities:", df["city"].nunique())

# --------------------------------------------------
# 3. CALCULATE ERRORS
# --------------------------------------------------

df["error"] = df["actual_aqi"] - df["predicted_aqi"]

df["absolute_error"] = df["error"].abs()

df["squared_error"] = df["error"] ** 2

# --------------------------------------------------
# 4. OVERALL MODEL METRICS
# --------------------------------------------------

actual = df["actual_aqi"]
predicted = df["predicted_aqi"]

mae = mean_absolute_error(actual, predicted)

rmse = np.sqrt(mean_squared_error(actual, predicted))

r2 = r2_score(actual, predicted)

print("\n" + "=" * 50)
print("OVERALL TEST PERFORMANCE")
print("=" * 50)

print(f"MAE:  {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R2:   {r2:.4f}")

# --------------------------------------------------
# 5. AQI CATEGORY ANALYSIS
# --------------------------------------------------

# Conventional Indian AQI bands.
# These are used here to group test predictions.

bins = [-1, 50, 100, 200, 300, 400, 500]

labels = [
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe"
]

df["aqi_category"] = pd.cut(
    df["actual_aqi"],
    bins=bins,
    labels=labels
)

category_results = []

for category, group in df.groupby(
    "aqi_category", observed=False
):
    if len(group) == 0:
        continue

    category_results.append({
        "AQI Category": str(category),
        "Records": len(group),
        "MAE": mean_absolute_error(
            group["actual_aqi"],
            group["predicted_aqi"]
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                group["actual_aqi"],
                group["predicted_aqi"]
            )
        )
    })

category_df = pd.DataFrame(category_results)

print("\n" + "=" * 50)
print("PERFORMANCE BY AQI CATEGORY")
print("=" * 50)

print(category_df.to_string(index=False))

category_df.to_csv(
    os.path.join(REPORT_DIR, "category_performance.csv"),
    index=False
)

# --------------------------------------------------
# 6. CITY-WISE PERFORMANCE
# --------------------------------------------------

city_results = []

for city, group in df.groupby("city"):

    city_results.append({
        "City": city,
        "Records": len(group),
        "MAE": mean_absolute_error(
            group["actual_aqi"],
            group["predicted_aqi"]
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                group["actual_aqi"],
                group["predicted_aqi"]
            )
        )
    })

city_df = pd.DataFrame(city_results)

city_df = city_df.sort_values(
    "MAE", ascending=False
)

print("\n" + "=" * 50)
print("10 CITIES WITH HIGHEST MAE")
print("=" * 50)

print(city_df.head(10).to_string(index=False))

city_df.to_csv(
    os.path.join(REPORT_DIR, "city_performance.csv"),
    index=False
)

# --------------------------------------------------
# 7. SAVE OVERALL METRICS
# --------------------------------------------------

metrics = {
    "model": "XGBoost",
    "test_records": int(len(df)),
    "cities": int(df["city"].nunique()),
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2": float(r2)
}

with open(
    os.path.join(REPORT_DIR, "evaluation_metrics.json"),
    "w"
) as file:
    json.dump(metrics, file, indent=4)

# Save predictions with calculated errors and categories.

df.to_csv(
    os.path.join(REPORT_DIR, "evaluation_predictions.csv"),
    index=False
)

# --------------------------------------------------
# 8. PLOT 1: ACTUAL VS PREDICTED
# --------------------------------------------------

plt.figure(figsize=(9, 7))

plt.scatter(
    actual,
    predicted,
    alpha=0.35
)

plt.plot(
    [0, 500],
    [0, 500],
    linestyle="--",
    linewidth=2,
    label="Perfect prediction"
)

plt.xlabel("Actual AQI")
plt.ylabel("Predicted AQI")

plt.title("Actual vs Predicted AQI - XGBoost")

plt.xlim(0, 500)
plt.ylim(0, 500)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "actual_vs_predicted.png"),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 9. PLOT 2: ERROR DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(9, 6))

plt.hist(
    df["error"],
    bins=50,
    edgecolor="black"
)

plt.axvline(
    0,
    linestyle="--",
    linewidth=2,
    label="Zero error"
)

plt.xlabel("Prediction Error (Actual - Predicted)")
plt.ylabel("Number of Predictions")

plt.title("AQI Prediction Error Distribution")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "error_distribution.png"),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 10. PLOT 3: CITY-WISE MAE
# --------------------------------------------------

plot_city_df = city_df.sort_values(
    "MAE", ascending=True
)

plt.figure(figsize=(11, 12))

plt.barh(
    plot_city_df["City"],
    plot_city_df["MAE"]
)

plt.xlabel("Mean Absolute Error")
plt.ylabel("City")

plt.title("XGBoost Prediction Error Across 50 Cities")

plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "city_wise_mae.png"),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 11. PLOT 4: AQI CATEGORY MAE
# --------------------------------------------------

if not category_df.empty:

    plt.figure(figsize=(9, 6))

    plt.bar(
        category_df["AQI Category"],
        category_df["MAE"]
    )

    plt.xlabel("Actual AQI Category")
    plt.ylabel("Mean Absolute Error")

    plt.title("Model Error Across AQI Categories")

    plt.xticks(rotation=25)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(FIGURE_DIR, "category_wise_mae.png"),
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# 12. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 50)
print("MODEL EVALUATION COMPLETED!")
print("=" * 50)

print("\nGenerated reports:")
print("reports/evaluation_metrics.json")
print("reports/evaluation_predictions.csv")
print("reports/category_performance.csv")
print("reports/city_performance.csv")

print("\nGenerated graphs:")
print("reports/figures/actual_vs_predicted.png")
print("reports/figures/error_distribution.png")
print("reports/figures/city_wise_mae.png")
print("reports/figures/category_wise_mae.png")
