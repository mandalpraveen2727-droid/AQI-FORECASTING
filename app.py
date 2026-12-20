
import os
import json
import joblib
import streamlit as st
import pandas as pd
import plotly.express as px

# =====================================================
# 1. PATH CONFIGURATION
# =====================================================

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    ROOT, "data", "processed", "aqi_preprocessed.csv"
)

MODEL_PATH = os.path.join(
    ROOT, "models", "best_aqi_model.joblib"
)

METADATA_PATH = os.path.join(
    ROOT, "models", "model_metadata.json"
)

# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="India AQI Forecast",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(120deg, #102a43, #176b87);
    padding: 30px;
    border-radius: 15px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
}

.hero p {
    color: #d9edf7;
    font-size: 16px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

.section-heading {
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 10px;
}

.small-note {
    color: #64748b;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 4. LOAD PROJECT FILES
# =====================================================

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)

    data["date"] = pd.to_datetime(data["date"])
    data["target_date"] = pd.to_datetime(data["target_date"])

    return data


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r") as file:
        return json.load(file)


try:
    df = load_data()
    model = load_model()
    metadata = load_metadata()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# =====================================================
# 5. AQI CATEGORY
# =====================================================

def get_aqi_category(aqi):

    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    else:
        return "Severe"


def get_category_color(category):

    colors = {
        "Good": "#16a34a",
        "Satisfactory": "#65a30d",
        "Moderate": "#eab308",
        "Poor": "#f97316",
        "Very Poor": "#dc2626",
        "Severe": "#7f1d1d"
    }

    return colors.get(category, "#64748b")


# =====================================================
# 6. PREDICTION FUNCTION
# =====================================================

features = metadata["features"]

missing_features = [
    feature for feature in features
    if feature not in df.columns
]

if missing_features:
    st.error(f"Missing model features: {missing_features}")
    st.stop()


def predict_aqi(records):

    X = records[features].copy()

    predictions = model.predict(X)

    return predictions.clip(0, 500)


# =====================================================
# 7. HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <h1>🌍 India AQI Forecasting System</h1>
    <p>
        AI-powered next-day air quality prediction
        across 50 Indian cities.
    </p>
    <p>
        Machine Learning | XGBoost | Weather and Pollution Analysis
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 8. SIDEBAR
# =====================================================

st.sidebar.title("⚙️ Forecast Settings")

cities = sorted(df["city"].unique())

selected_city = st.sidebar.selectbox(
    "Select City",
    cities
)

city_data = df[df["city"] == selected_city].sort_values("date")

available_dates = sorted(
    city_data["date"].dt.date.unique()
)

selected_date = st.sidebar.selectbox(
    "Observation Date",
    available_dates,
    index=len(available_dates) - 1
)

selected_date = pd.Timestamp(selected_date)

st.sidebar.divider()

st.sidebar.info(
    "This dashboard uses historical observations "
    "to demonstrate next-day predictions."
)

st.sidebar.caption(
    "Model: XGBoost"
)


# =====================================================
# 9. SELECTED CITY PREDICTION
# =====================================================

selected_record = city_data[
    city_data["date"] == selected_date
]

if selected_record.empty:
    st.error("No data available for this selection.")
    st.stop()

record = selected_record.iloc[0]

predicted_aqi = float(
    predict_aqi(selected_record)[0]
)

actual_aqi = float(record["target_aqi"])

target_date = record["target_date"]

predicted_category = get_aqi_category(predicted_aqi)

actual_category = get_aqi_category(actual_aqi)

prediction_error = abs(actual_aqi - predicted_aqi)


# =====================================================
# 10. TOP METRICS
# =====================================================

st.markdown(
    '<div class="section-heading">📊 Dashboard Overview</div>',
    unsafe_allow_html=True
)

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Selected City",
    selected_city
)

m2.metric(
    "Predicted AQI",
    f"{predicted_aqi:.1f}",
    predicted_category
)

m3.metric(
    "Actual AQI",
    f"{actual_aqi:.1f}",
    actual_category
)

m4.metric(
    "Prediction Error",
    f"{prediction_error:.2f}"
)

st.caption(
    f"Observation: {selected_date.date()} | "
    f"Forecast target: {target_date.date()}"
)

st.divider()


# =====================================================
# 11. TABS
# =====================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 AQI Forecast",
    "🇮🇳 India Overview",
    "📈 Historical Analysis",
    "🤖 Model Performance"
])


# =====================================================
# TAB 1: FORECAST
# =====================================================

with tab1:

    st.subheader(f"Next-Day Forecast: {selected_city}")

    category_color = get_category_color(predicted_category)

    st.markdown(
        f"""
        <div style="
            background:{category_color};
            padding:25px;
            border-radius:15px;
            color:white;
            text-align:center;
        ">
            <h2 style="color:white;">Predicted AQI</h2>
            <h1 style="color:white;font-size:55px;">
                {predicted_aqi:.1f}
            </h1>
            <h3 style="color:white;">
                {predicted_category}
            </h3>
            <p style="color:white;">
                Forecast for {target_date.date()}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    st.subheader("Pollution and Weather Observations")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("PM2.5 Mean", f"{record['pm2_5_mean']:.2f}")
    c2.metric("PM10 Mean", f"{record['pm10_mean']:.2f}")
    c3.metric("Temperature", f"{record['temperature_2m_mean']:.1f} °C")
    c4.metric("Humidity", f"{record['relative_humidity_2m_mean']:.1f}%")

    st.subheader("Prediction vs Actual")

    comparison = pd.DataFrame({
        "Type": ["Predicted AQI", "Actual AQI"],
        "AQI": [predicted_aqi, actual_aqi]
    })

    fig = px.bar(
        comparison,
        x="Type",
        y="AQI",
        color="Type",
        text="AQI",
        title="Next-Day Prediction Comparison"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "Actual AQI is shown only because this is a historical "
        "simulation. It would not be available for a genuine future forecast."
    )


# =====================================================
# TAB 2: INDIA-WIDE OVERVIEW
# =====================================================

with tab2:

    st.subheader("India-Wide City Comparison")

    # Use the same observation date for every city.
    all_city_records = df[
        df["date"] == selected_date
    ].copy()

    if all_city_records.empty:

        st.warning("No city data available for this date.")

    else:

        all_city_records["predicted_aqi"] = predict_aqi(
            all_city_records
        )

        all_city_records["actual_aqi"] = (
            all_city_records["target_aqi"]
        )

        all_city_records["category"] = (
            all_city_records["predicted_aqi"].apply(
                get_aqi_category
            )
        )

        st.metric(
            "Cities Compared",
            all_city_records["city"].nunique()
        )

        st.caption(
            f"Forecast date: "
            f"{all_city_records['target_date'].iloc[0].date()}"
        )

        # City comparison chart

        chart_data = all_city_records.sort_values(
            "predicted_aqi",
            ascending=False
        )

        fig = px.bar(
            chart_data,
            x="city",
            y="predicted_aqi",
            color="predicted_aqi",
            color_continuous_scale="RdYlGn_r",
            title="Predicted AQI Across Indian Cities",
            labels={
                "city": "City",
                "predicted_aqi": "Predicted AQI"
            }
        )

        fig.update_layout(
            xaxis_tickangle=-45
        )

        st.plotly_chart(fig, use_container_width=True)

        # Top and bottom cities

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Highest Predicted AQI")

            highest = chart_data.head(10)[
                ["city", "predicted_aqi", "category"]
            ]

            st.dataframe(
                highest,
                hide_index=True,
                use_container_width=True
            )

        with col2:

            st.markdown("### Lowest Predicted AQI")

            lowest = chart_data.tail(10).sort_values(
                "predicted_aqi"
            )[
                ["city", "predicted_aqi", "category"]
            ]

            st.dataframe(
                lowest,
                hide_index=True,
                use_container_width=True
            )

        st.markdown("### Complete City Forecast Table")

        st.dataframe(
            chart_data[
                [
                    "city",
                    "predicted_aqi",
                    "category",
                    "actual_aqi"
                ]
            ].sort_values(
                "predicted_aqi",
                ascending=False
            ),
            hide_index=True,
            use_container_width=True
        )


# =====================================================
# TAB 3: HISTORICAL ANALYSIS
# =====================================================

with tab3:

    st.subheader(f"Historical AQI: {selected_city}")

    history = city_data[
        city_data["date"] <= selected_date
    ].tail(90)

    fig = px.line(
        history,
        x="date",
        y="india_aqi_pm",
        markers=True,
        title="Historical AQI Trend",
        labels={
            "date": "Date",
            "india_aqi_pm": "AQI"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Historical AQI Distribution")

    fig2 = px.histogram(
        city_data,
        x="india_aqi_pm",
        nbins=30,
        title="AQI Distribution"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Recent Observations")

    st.dataframe(
        history[
            [
                "date",
                "india_aqi_pm",
                "pm2_5_mean",
                "pm10_mean"
            ]
        ].sort_values(
            "date",
            ascending=False
        ).head(15),
        hide_index=True,
        use_container_width=True
    )


# =====================================================
# TAB 4: MODEL PERFORMANCE
# =====================================================

with tab4:

    st.subheader("XGBoost Model Evaluation")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Test MAE",
        f"{metadata['test_mae']:.3f}"
    )

    c2.metric(
        "Test RMSE",
        f"{metadata['test_rmse']:.3f}"
    )

    c3.metric(
        "Test R²",
        f"{metadata['test_r2']:.4f}"
    )

    st.info(
        "The model was selected using validation RMSE "
        "and evaluated on a separate chronological test period."
    )

    st.subheader("Performance by AQI Category")

    category_path = os.path.join(
        ROOT, "reports", "category_performance.csv"
    )

    if os.path.exists(category_path):

        category_df = pd.read_csv(category_path)

        fig = px.bar(
            category_df,
            x="AQI Category",
            y="MAE",
            color="MAE",
            color_continuous_scale="Reds",
            title="Prediction Error by AQI Category"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            category_df,
            hide_index=True,
            use_container_width=True
        )

    st.subheader("City-Wise Model Performance")

    city_path = os.path.join(
        ROOT, "reports", "city_performance.csv"
    )

    if os.path.exists(city_path):

        city_df = pd.read_csv(city_path)

        fig = px.bar(
            city_df.sort_values("MAE", ascending=False).head(15),
            x="City",
            y="MAE",
            title="15 Cities With Highest Prediction Error"
        )

        st.plotly_chart(fig, use_container_width=True)


# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.markdown("""
<div style="text-align:center; color:gray;">

**India AQI Forecasting System**

Developed using Python | Pandas | Scikit-learn |
XGBoost | Streamlit | Plotly

Experimental machine learning project.
Predictions are estimates, not official CPCB measurements
or health advisories.

</div>
""", unsafe_allow_html=True)
