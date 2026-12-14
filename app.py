import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="MotoValue AI",
    page_icon="🏍️",
    layout="wide"
)

# Load trained files
with open("MotoValue_AI_Model.pkl", "rb") as file:
    model = pickle.load(file)

with open("MotoValue_AI_Scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

with open("MotoValue_AI_Features.pkl", "rb") as file:
    features = pickle.load(file)

st.title("🏍️ MotoValue AI")
st.subheader("International Sports Motorcycle Price Prediction System")

st.write(
    "Enter motorcycle details to estimate its market price."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    bike_name = st.selectbox(
        "Select Motorcycle Model",
        sorted([f.replace("bike_name_", "") for f in features
                if f.startswith("bike_name_")])
    )

with col2:
    year = st.number_input(
        "Manufacturing Year",
        min_value=1982,
        max_value=2026,
        value=2023
    )

mileage = st.number_input(
    "Mileage",
    min_value=0.0,
    max_value=200000.0,
    value=2500.0
)

if st.button("Predict Motorcycle Price"):
    input_data = pd.DataFrame(
        0,
        index=[0],
        columns=features
    )

    input_data["year"] = year
    input_data["mileage"] = mileage

    bike_column = "bike_name_" + bike_name

    if bike_column in input_data.columns:
        input_data[bike_column] = 1

    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)[0]

    st.success("Price Prediction Completed!")

    st.metric(
        label="Estimated Motorcycle Price",
        value=f"{prediction:,.2f}"
    )

    st.caption(
        "This is an estimated price based on the trained machine learning model."
    )

st.divider()
st.caption("MotoValue AI | Machine Learning Project")
