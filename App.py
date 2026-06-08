import streamlit as st
import pickle
import numpy as np
import pandas as pd

# PAGE CONFIG

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# LOAD MODEL AND SCALER

with open("gb_model.pkl", "rb") as f:
    model, scaler = pickle.load(f)

# CUSTOM CSS

st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}

.stButton > button {
    width: 100%;
    height: 50px;
    border-radius: 10px;
    font-size: 18px;
    font-weight: bold;
    background-color: #1f77b4;
    color: white;
}

.title {
    text-align: center;
    color: #1f4e79;
}
</style>
""", unsafe_allow_html=True)

# TITLE

st.markdown(
    "<h1 class='title'>🏠 House Price Prediction App</h1>",
    unsafe_allow_html=True
)

st.write("### Enter House Details")

# SIDEBAR

st.sidebar.header("About Project")

st.sidebar.info(
    """
    This project predicts house prices using
    Machine Learning with Linear Regression.
    """
)

# MODEL PERFORMANCE

st.sidebar.subheader("📈 Model Performance")

st.sidebar.success("R² Score : 0.9984")

st.sidebar.info("MAE : 8,174.58")

st.sidebar.info("RMSE : 10,071.48")

st.sidebar.info("MAPE : 1.66%")

# USER INPUTS

col1, col2 = st.columns(2)

with col1:

    square_footage = st.number_input(
        "Square Footage",
        min_value=500,
        max_value=10000,
        value=None,
        placeholder="Please enter square footage"
    )

    num_bedrooms = st.number_input(
        "Bedrooms",
        min_value=1,
        max_value=10,
        value=None,
        placeholder="Please enter number of bedrooms"
    )

    num_bathrooms = st.number_input(
        "Bathrooms",
        min_value=1,
        max_value=10,
        value=None,
        placeholder="Please enter number of bathrooms"
    )

    year_built = st.number_input(
        "Year Built",
        min_value=1950,
        max_value=2026,
        value=None,
        placeholder="Please enter year built"
    )

with col2:

    lot_size = st.number_input(
        "Lot Size",
        min_value=0.1,
        max_value=10.0,
        value=None,
        placeholder="Please enter lot size"
    )

    garage_size = st.number_input(
        "Garage Size",
        min_value=0,
        max_value=2,
        value=None,
        placeholder="Please enter garage size"
    )

    neighborhood_quality = st.select_slider(
        "Neighborhood Quality",
        options=[1,2,3,4,5,6,7,8,9,10],
        value=5
    )

# PREDICT BUTTON

if st.button("Predict House Price"):

    # CHECK EMPTY VALUES

    if None in [
        square_footage,
        num_bedrooms,
        num_bathrooms,
        year_built,
        lot_size,
        garage_size
    ]:

        st.warning("⚠️ Please enter all values")

    else:

        # CREATE INPUT ARRAY

        data = np.array([[
            square_footage,
            num_bedrooms,
            num_bathrooms,
            year_built,
            lot_size,
            garage_size,
            neighborhood_quality
        ]])

        # SCALE INPUT DATA

        data = scaler.transform(data)

        # PREDICTION

        prediction = model.predict(data)

        # SCALE FOR REALISTIC INDIAN VALUES

        predicted_price = prediction[0] * 10

        # DISPLAY RESULT

        st.subheader("🏡 Prediction Result")

        if predicted_price >= 10000000:

            final_price = predicted_price / 10000000

            st.success(
                f"Estimated House Price: ₹ {final_price:.2f} Crore"
            )

        elif predicted_price >= 100000:

            final_price = predicted_price / 100000

            st.success(
                f"Estimated House Price: ₹ {final_price:.2f} Lakh"
            )

        else:

            st.success(
                f"Estimated House Price: ₹ {predicted_price:,.2f}"
            )

        # HOUSE SUMMARY

        st.subheader("📋 House Summary")

        summary = pd.DataFrame({
            "Feature": [
                "Square Footage",
                "Bedrooms",
                "Bathrooms",
                "Year Built",
                "Lot Size",
                "Garage Size",
                "Neighborhood Quality"
            ],
            "Value": [
                f"{square_footage:,}",
                num_bedrooms,
                num_bathrooms,
                year_built,
                lot_size,
                garage_size,
                neighborhood_quality
            ]
        })

        st.table(summary)

        # PROPERTY METRICS

        st.subheader("📊 Property Metrics")

        c1, c2, c3 = st.columns(3)

        c1.metric("Bedrooms", num_bedrooms)

        c2.metric("Bathrooms", num_bathrooms)

        c3.metric("Garage", garage_size)

    