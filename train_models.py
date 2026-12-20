
import os
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. LOAD PROCESSED DATA
# ==========================================

print("Loading processed dataset...")

df = pd.read_csv("data/processed/aqi_preprocessed.csv")

df["date"] = pd.to_datetime(df["date"])

print("Dataset shape:", df.shape)

# ==========================================
# 2. SELECT FEATURES
# ==========================================

numeric_features = [
    "india_aqi_pm",
    "pm2_5_mean",
    "pm2_5_max",
    "pm10_mean",
    "pm10_max",
    "no2_mean",
    "so2_mean",
    "o3_8h_max",
    "co_8h_max",
    "dust_mean",
    "aod_mean",
    "hours_available",
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_max",
    "precipitation_sum",
    "precipitation_hours",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "weather_code",
    "latitude",
    "longitude",
    "elevation_m",
    "day",
    "month",
    "year",
    "day_of_week",
    "month_sin",
    "month_cos",
    "aqi_lag_1",
    "aqi_lag_7",
    "aqi_rolling_3",
    "aqi_rolling_7"
]

categorical_features = [
    "city",
    "state",
    "region"
]

feature_columns = numeric_features + categorical_features

X = df[feature_columns].copy()
y = df["target_aqi"].copy()

# ==========================================
# 3. CHRONOLOGICAL TRAIN / VALIDATION / TEST
# ==========================================

print("\nCreating chronological splits...")

unique_dates = sorted(df["date"].unique())

n_dates = len(unique_dates)

train_end = int(n_dates * 0.70)
val_end = int(n_dates * 0.85)

train_cutoff = pd.Timestamp(unique_dates[train_end - 1])
val_cutoff = pd.Timestamp(unique_dates[val_end - 1])

train_mask = df["date"] <= train_cutoff

val_mask = (
    (df["date"] > train_cutoff) &
    (df["date"] <= val_cutoff)
)

test_mask = df["date"] > val_cutoff

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_val = X.loc[val_mask]
y_val = y.loc[val_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("\nTraining ends:", train_cutoff.date())
print("Validation ends:", val_cutoff.date())
print("Testing ends:", df.loc[test_mask, "date"].max().date())

# ==========================================
# 4. PREPROCESSING PIPELINES
# ==========================================

def create_preprocessor(scale=False):

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor

# ==========================================
# 5. DEFINE MODELS
# ==========================================

models = {
    "Linear Regression": Pipeline([
        ("preprocessor", create_preprocessor(scale=True)),
        ("model", LinearRegression())
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", RandomForestRegressor(
            n_estimators=250,
            max_depth=20,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42
        ))
    ]),

    "XGBoost": Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", XGBRegressor(
            n_estimators=400,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1,
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            n_jobs=-1,
            random_state=42
        ))
    ])
}

# ==========================================
# 6. TRAIN AND VALIDATE MODELS
# ==========================================

results = []
trained_models = {}

print("\nStarting model training...")

for name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)
    print("=" * 50)

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)

    rmse = mean_squared_error(
        y_val, predictions
    ) ** 0.5

    r2 = r2_score(y_val, predictions)

    print("Validation MAE:", round(mae, 3))
    print("Validation RMSE:", round(rmse, 3))
    print("Validation R2:", round(r2, 4))

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    trained_models[name] = model

# ==========================================
# 7. COMPARE MODELS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("RMSE")

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

# ==========================================
# 8. SELECT BEST VALIDATION MODEL
# ==========================================

best_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_name]

print("\nBest validation model:", best_name)

# ==========================================
# 9. FINAL TEST EVALUATION
# ==========================================

print("\nEvaluating selected model on test data...")

test_predictions = best_model.predict(X_test)

test_mae = mean_absolute_error(
    y_test, test_predictions
)

test_rmse = mean_squared_error(
    y_test, test_predictions
) ** 0.5

test_r2 = r2_score(
    y_test, test_predictions
)

print("\n========== FINAL TEST RESULTS ==========")

print("Selected model:", best_name)
print("Test MAE:", round(test_mae, 3))
print("Test RMSE:", round(test_rmse, 3))
print("Test R2:", round(test_r2, 4))

# ==========================================
# 10. SAVE MODEL AND RESULTS
# ==========================================

joblib.dump(
    best_model,
    "models/best_aqi_model.joblib"
)

metadata = {
    "model_name": best_name,
    "target": "target_aqi",
    "prediction_horizon": "next_calendar_day",
    "features": feature_columns,
    "train_cutoff": str(train_cutoff.date()),
    "validation_cutoff": str(val_cutoff.date()),
    "test_mae": float(test_mae),
    "test_rmse": float(test_rmse),
    "test_r2": float(test_r2)
}

with open("models/model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

# Save test predictions for further analysis
prediction_results = pd.DataFrame({
    "city": df.loc[test_mask, "city"].values,
    "date": df.loc[test_mask, "date"].values,
    "target_date": df.loc[test_mask, "target_date"].values,
    "actual_aqi": y_test.values,
    "predicted_aqi": test_predictions
})

prediction_results.to_csv(
    "reports/test_predictions.csv",
    index=False
)

print("\nModel saved successfully!")
print("Location: models/best_aqi_model.joblib")
print("Training completed!")
