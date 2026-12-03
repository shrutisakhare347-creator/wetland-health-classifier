# app.py
# Streamlit web app for the Wetland Health Index Classifier

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
from sklearn.preprocessing import LabelEncoder

# Add src folder to path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from utils import get_threat_breakdown, get_health_color, get_health_emoji

# --- Page config ---
st.set_page_config(
    page_title="Wetland Health Classifier",
    page_icon="🌿",
    layout="wide"
)

# --- Country list ---
COUNTRIES = ["India", "Brazil", "USA", "Australia", "Kenya",
             "Indonesia", "Germany", "China", "Canada", "Bangladesh"]

le = LabelEncoder()
le.fit(COUNTRIES)

# --- Train model if it doesn't exist ---
def train_if_needed():
    if not os.path.exists("models/wetland_model.joblib"):
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        df = pd.read_csv("data/wetland_data.csv")
        le_train = LabelEncoder()
        df["country_code"] = le_train.fit_transform(df["country"])
        FEATURES = ["wetland_area_ha", "water_quality_index", "threat_score",
                    "agri_runoff", "urban_pressure", "drainage_conversion",
                    "invasive_species", "climate_water_stress", "year", "country_code"]
        X = df[FEATURES]
        y = df["health_class"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=100, random_state=42))
        ])
        pipeline.fit(X_train, y_train)
        os.makedirs("models", exist_ok=True)
        joblib.dump(pipeline, "models/wetland_model.joblib")

# --- Load model ---
@st.cache_resource
def load_model():
    train_if_needed()
    return joblib.load("models/wetland_model.joblib")

# --- Load dataset ---
@st.cache_data
def load_data():
    return pd.read_csv("data/wetland_data.csv")

# Load everything at startup
model = load_model()
df = load_data()

# --- Tabs ---
tab1, tab2, tab3 = st.tabs(["🔍 Classifier", "📊 Data Explorer", "ℹ️ About"])

# ===================== TAB 1: CLASSIFIER =====================
with tab1:
    st.title("🌿 Wetland Health Index Classifier")
    st.markdown("Enter the wetland's details in the sidebar to get a health prediction.")

    # --- Sidebar inputs ---
    st.sidebar.header("Wetland Parameters")

    country = st.sidebar.selectbox("Country", COUNTRIES)
    year = st.sidebar.slider("Year", 2010, 2024, 2020)
    area = st.sidebar.number_input("Wetland Area (ha)", min_value=1.0,
                                    max_value=100000.0, value=500.0, step=10.0)
    wqi = st.sidebar.slider("Water Quality Index (0–100)", 0.0, 100.0, 50.0)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Threat Factors (0–100)")
    agri     = st.sidebar.slider("Agricultural Runoff",  0.0, 100.0, 50.0)
    urban    = st.sidebar.slider("Urban Pressure",       0.0, 100.0, 50.0)
    drainage = st.sidebar.slider("Drainage Conversion",  0.0, 100.0, 50.0)
    invasive = st.sidebar.slider("Invasive Species",     0.0, 100.0, 40.0)
    climate  = st.sidebar.slider("Climate Water Stress", 0.0, 100.0, 50.0)

    # Calculate threat score
    threat_score = (0.30 * agri + 0.25 * urban + 0.20 * drainage +
                    0.10 * invasive + 0.15 * climate)

    # Encode country
    country_code = le.transform([country])[0]

    # Build input for model
    input_data = pd.DataFrame([{
        "wetland_area_ha":      area,
        "water_quality_index":  wqi,
        "threat_score":         threat_score,
        "agri_runoff":          agri,
        "urban_pressure":       urban,
        "drainage_conversion":  drainage,
        "invasive_species":     invasive,
        "climate_water_stress": climate,
        "year":                 year,
        "country_code":         country_code
    }])

    # --- Predict ---
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    classes = model.classes_
    confidence = dict(zip(classes, (probabilities * 100).round(1)))

    # --- Display results ---
    color = get_health_color(prediction)
    emoji = get_health_emoji(prediction)

    st.markdown(f"""
    <div style='background-color:{color}22; border-left: 6px solid {color};
    padding: 20px; border-radius: 8px; margin-bottom: 20px;'>
    <h2 style='color:{color}; margin:0;'>{emoji} {prediction}</h2>
    <p style='margin:5px 0 0 0; color:#555;'>Predicted Health Class</p>
    </div>
    """, unsafe_allow_html=True)

    # Confidence scores
    st.subheader("Confidence Scores")
    col1, col2, col3 = st.columns(3)
    col1.metric("🟢 Healthy",  f"{confidence.get('Healthy', 0):.1f}%")
    col2.metric("🟡 At Risk",  f"{confidence.get('At Risk', 0):.1f}%")
    col3.metric("🔴 Degraded", f"{confidence.get('Degraded', 0):.1f}%")

    st.markdown(f"**Calculated Threat Score:** {threat_score:.1f} / 100")

    # Threat breakdown chart
    st.subheader("Threat Factor Breakdown")
    fig = get_threat_breakdown(agri, urban, drainage, invasive, climate)
    st.plotly_chart(fig)

# ===================== TAB 2: DATA EXPLORER =====================
with tab2:
    st.title("📊 Data Explorer")
    st.markdown("> ⚠️ This dataset is **synthetic** (artificially generated for learning purposes).")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", len(df))
    col2.metric("Countries", df["country"].nunique())
    col3.metric("Years", f"{df['year'].min()}–{df['year'].max()}")

    st.subheader("Class Distribution")
    st.bar_chart(df["health_class"].value_counts())

    st.subheader("Sample Data")
    st.dataframe(df.head(20))

# ===================== TAB 3: ABOUT =====================
with tab3:
    st.title("ℹ️ About This Project")
    st.markdown("""
    ## Wetland Health Index Classifier

    This app classifies wetlands as **Healthy**, **At Risk**, or **Degraded**
    based on environmental features.

    ### Features used
    - Wetland area, water quality index, threat score
    - 5 threat factors: agricultural runoff, urban pressure,
      drainage conversion, invasive species, climate water stress

    ### Model
    - Algorithm: Random Forest Classifier
    - Accuracy: ~85%
    - Training data: 3,000 synthetic wetland records

    ### Data disclaimer
    > The dataset is **synthetic** — generated with realistic logic inspired by
    > the Ramsar Sites Information Service and WRI Aqueduct patterns.
    > It is for **learning purposes only** and does not represent real measurements.

    ### Built with
    Python · scikit-learn · Streamlit · Plotly · pandas
    """)