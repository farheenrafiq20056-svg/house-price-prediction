"""
app.py
-------
Streamlit web app for House Price Prediction using a Linear Regression
model trained with LabelEncoder-encoded categorical features.

Run with:
    streamlit run app.py

Requires linear_regression_model.pkl, label_encoders.pkl and
feature_columns.pkl in the same folder (created by train_model.py).
"""

import pickle
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# Page config
# ---------------------------------------------------------
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered",
)

# ---------------------------------------------------------
# Load model, encoders, and column order (cached so it loads once)
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open("linear_regression_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    with open("feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)
    return model, encoders, feature_columns

try:
    model, encoders, feature_columns = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found. Run `python train_model.py` first in this "
        "same folder to generate linear_regression_model.pkl, "
        "label_encoders.pkl and feature_columns.pkl."
    )
    st.stop()

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.title("🏠 House Price Prediction")
st.write(
    "Enter house details below to get an estimated price from a "
    "Linear Regression model trained on the Housing dataset."
)

st.divider()
st.subheader("Enter House Details")

# ---------------------------------------------------------
# Input form
# ---------------------------------------------------------
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input("Area (sq ft)", min_value=100, max_value=50000, value=3000, step=50)
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3, step=1)
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2, step=1)
        stories = st.number_input("Stories", min_value=1, max_value=5, value=2, step=1)
        parking = st.number_input("Parking spaces", min_value=0, max_value=5, value=2, step=1)

    with col2:
        mainroad = st.selectbox("On main road?", list(encoders["mainroad"].classes_))
        guestroom = st.selectbox("Has guest room?", list(encoders["guestroom"].classes_))
        basement = st.selectbox("Has basement?", list(encoders["basement"].classes_))
        hotwaterheating = st.selectbox("Hot water heating?", list(encoders["hotwaterheating"].classes_))
        airconditioning = st.selectbox("Air conditioning?", list(encoders["airconditioning"].classes_))
        prefarea = st.selectbox("Preferred area?", list(encoders["prefarea"].classes_))
        furnishingstatus = st.selectbox("Furnishing status", list(encoders["furnishingstatus"].classes_))

    submitted = st.form_submit_button("Predict Price 💰", use_container_width=True)

# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------
if submitted:
    sample_data = {
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "parking": parking,
        "prefarea": prefarea,
        "furnishingstatus": furnishingstatus,
    }

    sample_df = pd.DataFrame([sample_data])

    # Apply the SAME fitted label encoders used during training
    for col, enc in encoders.items():
        sample_df[col] = enc.transform(sample_df[col].astype(str))

    # Ensure column order matches training exactly
    sample_df = sample_df[feature_columns]

    prediction = model.predict(sample_df)[0]

    st.success("Prediction complete!")
    st.metric("Estimated House Price", f"₹ {prediction:,.2f}")

    st.caption(
        "Note: This is an estimate from a Linear Regression model trained "
        "on historical data. Actual market prices may vary."
    )

    with st.expander("See the encoded input sent to the model"):
        st.dataframe(sample_df, use_container_width=True)

st.divider()
st.caption("Built with Streamlit • Linear Regression model")
