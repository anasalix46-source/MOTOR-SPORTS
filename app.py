
import streamlit as st
import pandas as pd
import joblib
import re

st.set_page_config(
    page_title="BikePrice AI",
    page_icon="🏍️",
    layout="wide"
)

# Load complete trained model
bundle = joblib.load("model.pkl")

model = bundle["model"]
brands = bundle["brands"]
locations = bundle["locations"]
owners = bundle["owners"]
evaluation = pd.DataFrame(bundle["evaluation"])

st.title("🏍️ BikePrice AI")
st.subheader("Used Bike Price Prediction System")

st.write(
    "Estimate the market price of a used motorcycle "
    "using Machine Learning."
)

st.divider()

st.header("Enter Bike Details")

col1, col2 = st.columns(2)

with col1:
    model_name = st.text_input(
        "Bike Model Name",
        placeholder="Example: Bajaj Pulsar 150cc"
    )

    model_year = st.number_input(
        "Model Year",
        min_value=1980,
        max_value=2035,
        value=2020
    )

    kms_driven = st.number_input(
        "Kilometres Driven",
        min_value=0,
        max_value=1000000,
        value=15000
    )

    owner = st.selectbox(
        "Owner Type",
        owners
    )

with col2:
    location = st.selectbox(
        "Location",
        locations
    )

    mileage = st.number_input(
        "Mileage (KMPL)",
        min_value=0.0,
        max_value=200.0,
        value=40.0
    )

    power = st.number_input(
        "Power (BHP)",
        min_value=0.0,
        max_value=500.0,
        value=15.0
    )

st.divider()

if st.button("Predict Bike Price", type="primary"):

    if not model_name.strip():
        st.error("Please enter the bike model name.")

    else:
        brand = model_name.strip().split()[0]

        cc_match = re.search(
            r'(\d+(?:\.\d+)?)\s*cc',
            model_name,
            re.IGNORECASE
        )

        engine_cc = (
            float(cc_match.group(1))
            if cc_match else None
        )

        input_data = pd.DataFrame([{
            "model_year": model_year,
            "kms_driven": kms_driven,
            "mileage": mileage,
            "power": power,
            "engine_cc": engine_cc,
            "owner": owner,
            "location": location,
            "brand": brand
        }])

        prediction = model.predict(input_data)[0]

        st.success("Price Prediction Completed!")

        st.metric(
            "Estimated Bike Price",
            f"₹ {max(0, prediction):,.0f}"
        )

        st.caption(
            "This is an estimated price based on the trained dataset."
        )

st.divider()

st.header("Model Performance")

st.write("Selected Model:", bundle["model_name"])

st.dataframe(
    evaluation,
    use_container_width=True,
    hide_index=True
)

st.caption("BikePrice AI | Machine Learning Project")
