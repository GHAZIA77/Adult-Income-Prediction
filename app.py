# Requirement 8: Streamlit User Interface

import streamlit as st
import requests
import joblib
import pandas as pd

# Load model information
info = joblib.load("model_info.pkl")

# App title
st.title("Adult Income Predictor")
st.write("Enter personal details to predict income.")

# User input fields
age = st.number_input("Age", 17, 90, 30)
workclass = st.text_input("Workclass", "Private")
fnlwgt = st.number_input("Final Weight", value=200000)
education = st.text_input("Education", "Bachelors")
education_num = st.number_input("Education Number", 1, 16, 13)
marital_status = st.text_input("Marital Status", "Never-married")
occupation = st.text_input("Occupation", "Sales")
relationship = st.text_input("Relationship", "Not-in-family")
race = st.text_input("Race", "White")
sex = st.selectbox("Sex", ["Male", "Female"])
capital_gain = st.number_input("Capital Gain", value=0)
capital_loss = st.number_input("Capital Loss", value=0)
hours_per_week = st.number_input("Hours Per Week", 1, 100, 40)
native_country = st.text_input("Native Country", "United-States")

# Send data to API and display prediction
if st.button("Predict Income"):

    data = {
        "age": age,
        "workclass": workclass,
        "fnlwgt": fnlwgt,
        "education": education,
        "education_num": education_num,
        "marital_status": marital_status,
        "occupation": occupation,
        "relationship": relationship,
        "race": race,
        "sex": sex,
        "capital_gain": capital_gain,
        "capital_loss": capital_loss,
        "hours_per_week": hours_per_week,
        "native_country": native_country
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=data
        )

        response.raise_for_status()
        st.success(response.json()["prediction"])

    except requests.exceptions.RequestException:
        st.error("API is not running!")

# Display model performance
st.subheader("Model Performance")
st.write("Model:", info["name"])
st.write("Accuracy:", round(info["accuracy"] * 100, 2), "%")

# Display top five important features
st.subheader("Top 5 Important Features")
st.dataframe(pd.DataFrame(info["top5"]))