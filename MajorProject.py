# -------------------------------------------------------------
# STREAMLIT APP FOR GRADIENT BOOSTING CAR PRICE PREDICTION
# -------------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# -------------------------------------------------------------
# PAGE CONFIGURATION (must come right after imports)
# -------------------------------------------------------------
st.set_page_config(page_title="Car Price Prediction App", layout="centered")

st.write("✅ Streamlit app started!")  # 👈 ensures something shows

# -------------------------------------------------------------
# LOAD THE TRAINED MODEL
# -------------------------------------------------------------
try:
    if not os.path.exists("gb_model.pkl"):
        st.error("⚠️ Model file 'gb_model.pkl' not found. Please put it in this folder.")
        st.stop()

    with open("gb_model.pkl", "rb") as f:
        model = pickle.load(f)
    st.success("✅ Model loaded successfully!")

except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

# -------------------------------------------------------------
# APP UI
# -------------------------------------------------------------
st.title("🚗 Car Selling Price Prediction App")
st.write("Enter your car details below to get the **predicted selling price**.")

# -------------------------------------------------------------
# USER INPUTS
# -------------------------------------------------------------
brand = st.text_input("Car Brand", "Toyota")
vehicle_age = st.slider("Vehicle Age (years)", 0, 20, 5)
km_driven = st.number_input("Kilometers Driven", 0, 300000, 50000)
fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
transmission = st.selectbox("Transmission Type", ["Manual", "Automatic"])
seller_type = st.selectbox("Seller Type", ["Dealer", "Individual"])
mileage = st.number_input("Mileage (km/l)", 5.0, 40.0, 18.0)
engine = st.number_input("Engine Capacity (CC)", 500, 5000, 1200)
max_power = st.number_input("Max Power (BHP)", 20.0, 400.0, 90.0)
seats = st.slider("Seats", 2, 10, 5)

# -------------------------------------------------------------
# PREPARE INPUT DATA (same structure as model training)
# -------------------------------------------------------------
input_data = pd.DataFrame({
    "brand": [brand],
    "vehicle_age": [vehicle_age],
    "km_driven": [np.log1p(km_driven)],  # same log transform as training
    "fuel_type": [fuel_type],
    "transmission_type": [transmission],
    "seller_type": [seller_type],
    "mileage": [mileage],
    "engine": [engine],
    "max_power": [max_power],
    "seats": [seats]
})

# -------------------------------------------------------------
# MAKE PREDICTION
# -------------------------------------------------------------
if st.button("🔮 Predict Selling Price"):
    try:
        prediction = model.predict(input_data)
        predicted_price = np.expm1(prediction[0])  # reverse log if applicable
        st.success(f"💰 Predicted Selling Price: **{predicted_price:,.2f} currency units**")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

# -------------------------------------------------------------
# FOOTER
# -------------------------------------------------------------
st.markdown("---")
st.caption("Developed by Pilasande Dalasile • Gradient Boosting Model")

