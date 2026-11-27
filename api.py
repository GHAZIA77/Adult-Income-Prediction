from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

model = joblib.load("adult_income_model.pkl")

class Person(BaseModel):
    age: int
    workclass: str
    fnlwgt: int
    education: str
    education_num: int
    marital_status: str
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: int
    capital_loss: int
    hours_per_week: int
    native_country: str

@app.get("/")
def home():
    return {"message": "Income Prediction API"}

@app.post("/predict")
def predict(person: Person):
    data = pd.DataFrame([person.model_dump()])

    data['capital_total'] = data['capital_gain'] + data['capital_loss']

    prediction = model.predict(data)[0]

    if prediction == 1:
        result = "Above $50,000"
    else:
        result = "$50,000 or Below"

    return {"prediction": result}