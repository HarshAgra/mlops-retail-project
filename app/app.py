import streamlit as st
import joblib
import pandas as pd
import json

# Load model
model = joblib.load('models/model.pkl')

# Load columns
with open('models/columns.json', 'r') as f:
    columns = json.load(f)

st.title("Retail Demand Prediction")

st.write("Enter inputs:")

# Basic inputs
store = st.number_input("Store", value=1)
promo = st.number_input("Promo", value=1)
year = st.number_input("Year", value=2015)
month = st.number_input("Month", value=7)
day = st.number_input("Day", value=15)
dayofweek = st.number_input("Day of Week", value=3)

if st.button("Predict"):
    data = {
        "Store": store,
        "Promo": promo,
        "year": year,
        "month": month,
        "day": day,
        "dayofweek": dayofweek
    }

    df = pd.DataFrame([data])

    # Add missing columns
    for col in columns:
        if col not in df.columns:
            df[col] = 0

    df = df[columns]

    prediction = model.predict(df)

    st.success(f"Predicted Sales: {prediction[0]}")