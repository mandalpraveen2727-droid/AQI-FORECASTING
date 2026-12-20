
# India AQI Forecasting System

### Next-Day Air Quality Index Prediction for 50 Indian Cities

An interactive machine learning-based dashboard that predicts the next-day Air Quality Index (AQI) for 50 cities across India using historical air quality, weather, and geographical data.

## Project Overview

The India AQI Forecasting System uses machine learning to estimate next-day AQI values and help users understand historical air pollution patterns across Indian cities.

The project uses an XGBoost regression model and provides an interactive Streamlit dashboard for exploring predictions, historical trends, and model performance.

## Key Features

- Next-calendar-day AQI prediction.
- Coverage of 50 Indian cities.
- Interactive city and historical date selection.
- India-wide AQI overview.
- Historical AQI trend analysis.
- Actual vs. predicted AQI comparison.
- City-wise model performance analysis.
- AQI category-wise error analysis.
- Interactive charts and visualizations.

## Technology Stack

- **Programming Language:** Python
- **Machine Learning:** XGBoost, Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Dashboard:** Streamlit
- **Model Storage:** Joblib

## Dataset

The project uses air quality and weather data from the Hugging Face dataset:

`AkshayKarthick/india-weather-air-quality`

The dataset contains daily observations for 50 Indian cities.

- Historical coverage: 5 August 2022 – 18 December 2026
- Cities covered: 50
- Preprocessed records: 79,850

The air quality data includes pollutant measurements and AQI indicators. These values should not be interpreted as official CPCB ground-monitoring measurements.

## Machine Learning Model

Three regression algorithms were evaluated:

1. Linear Regression
2. Random Forest Regressor
3. XGBoost Regressor

XGBoost achieved the best validation performance and was selected as the final model.

### Test Performance

| Metric | Result |
|---|---:|
| MAE | 15.43 |
| RMSE | 28.37 |
| R² Score | 0.8579 |

The evaluation was performed on a chronological held-out test set.

## Project Structure

```text
AQI-Forecasting/
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── processed/
│       └── aqi_preprocessed.csv
│
├── models/
│   ├── best_aqi_model.joblib
│   └── model_metadata.json
│
├── reports/
│   ├── category_performance.csv
│   ├── city_performance.csv
│   ├── evaluation_metrics.json
│   └── figures/
│
├── src/
│   ├── inspect_dataset.py
│   ├── explore_data.py
│   ├── preprocess_data.py
│   ├── validate_preprocessed.py
│   ├── train_models.py
│   └── evaluate_model.py
│
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/mandalpraveen2727-droid/India-AQI-Forecasting.git
cd India-AQI-Forecasting
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser.

## Important Limitations

- The current dashboard functions as a historical forecast simulator, not a live AQI forecasting service.
- Users select a historical observation date, and the model predicts the following day's AQI.
- Actual next-day AQI is displayed for retrospective comparison.
- Prediction quality varies across cities and AQI categories.
- The model performs better on Good and Satisfactory AQI days than on highly polluted days.
- Predictions depend on the availability and quality of input features.

## Future Improvements

- Integrate real-time air quality and weather data.
- Develop a live next-day forecasting pipeline.
- Improve prediction accuracy during severe pollution events.
- Add more Indian cities.
- Explore time-series and deep learning approaches.
- Deploy the application for wider public access.

## Disclaimer

This project is developed for academic and research purposes. Predictions are estimates and should not be used as a substitute for official air quality monitoring, public health guidance, or emergency alerts.

## Author

Developed as an academic machine learning project.
