from fastapi import FastAPI
import joblib
import pandas as pd
import json

app = FastAPI()

# Load model
model = joblib.load('../models/model.pkl')

# Load training columns
with open('../models/columns.json', 'r') as f:
    columns = json.load(f)

@app.get("/")
def home():
    return {"message": "Retail Demand Prediction API is running"}

@app.post("/predict")
def predict(data: dict):
    try:
        # Convert input to dataframe
        df = pd.DataFrame([data])

        # Add missing columns
        for col in columns:
            if col not in df.columns:
                df[col] = 0

        # Ensure correct column order
        df = df[columns]

        prediction = model.predict(df)

        return {"prediction": float(prediction[0])}

    except Exception as e:
        return {"error": str(e)}