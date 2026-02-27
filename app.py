import streamlit as st
import numpy as np
import pandas as pd
import pickle


st.set_page_config(
    page_title="Insurance Premium Prediction",
    page_icon="💰",
    layout="centered"
)

st.title("💰 Insurance Premium Prediction")
st.write(
    "Predict annual medical insurance expenses based on demographic "
    "and lifestyle information using a trained Gradient Boosting model."
)


@st.cache_resource
def load_model():
    with open("insurance_gradient_boosting_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

st.header("🧾 Enter Customer Details")

age = st.slider("Age", min_value=18, max_value=64, value=30)
sex = st.selectbox("Sex", ["male", "female"])
bmi = st.slider("BMI", min_value=15.0, max_value=55.0, value=25.0, step=0.1)
children = st.slider("Number of Children", min_value=0, max_value=5, value=0)
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox(
    "Region",
    ["southwest", "southeast", "northwest", "northeast"]
)


sex_encoded = 1 if sex == "male" else 0
smoker_encoded = 1 if smoker == "yes" else 0

region_mapping = {
    "southwest": 0,
    "southeast": 1,
    "northwest": 2,
    "northeast": 3
}
region_encoded = region_mapping[region]

input_data = pd.DataFrame([{
    "age": age,
    "sex": sex_encoded,
    "bmi": bmi,
    "children": children,
    "smoker": smoker_encoded,
    "region": region_encoded
}])


if st.button("Predict Insurance Expense"):
    prediction = model.predict(input_data)[0]

    st.subheader("📊 Predicted Annual Insurance Expense")
    st.success(f"₹ {prediction:,.2f}")

    st.caption(
        "Note: This prediction is based on historical patterns and "
        "does not account for individual medical history."
    )

st.markdown("---")
st.caption(
    "Built using Gradient Boosting Regression | "
    "For educational and demonstration purposes"
)