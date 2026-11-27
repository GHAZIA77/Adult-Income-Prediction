import streamlit as st
import pandas as pd
import joblib

model = joblib.load("adult_income_model.pkl")
info = joblib.load("model_info.pkl")

st.title("Adult Income Predictor")
st.write("Enter personal details to predict income.")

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

if st.button("Predict Income"):

    data = pd.DataFrame([{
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
    }])

    data["capital_total"] = data["capital_gain"] + data["capital_loss"]

    prediction = model.predict(data)[0]

    if prediction == 1:
        st.success("Above $50,000")
    else:
        st.success("$50,000 or Below")

st.subheader("Model Performance")
st.write("Model:", info["name"])
st.write("Accuracy:", round(info["accuracy"] * 100, 2), "%")

st.subheader("Top 5 Important Features")
st.dataframe(pd.DataFrame(info["top5"]))