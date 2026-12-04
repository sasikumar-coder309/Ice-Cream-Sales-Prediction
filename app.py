
# Ice Cream Sales Prediction - Streamlit App

import streamlit as st
import pandas as pd
import joblib

# Load saved model
model = joblib.load("ice_cream_model.pkl")

# Application title
st.title("Ice Cream Sales Prediction")

st.write("Enter your details below:")

# Temperature input
temperature = st.number_input(
    "Temperature (°C)",
    min_value=0.0,
    max_value=50.0,
    value=25.0
)

# Advertisements input
advertisements = st.number_input(
    "Number of Advertisements",
    min_value=0,
    max_value=20,
    value=3
)

# Prediction button
if st.button("Predict Sales"):

    # Create input DataFrame
    input_data = pd.DataFrame({
        "Temperature": [temperature],
        "Advertisements": [advertisements]
    })

    # Predict sales
    prediction = model.predict(input_data)

    # Display result
    st.success(
        f"Predicted Daily Sales: ₹{prediction[0] * 100:.2f}"
    )

# Footer
st.write("Polynomial Regression using Machine Learning")

