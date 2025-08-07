import streamlit as st
import pandas as pd
import pickle

# Title
st.title("🚗 Car Price Predictor")
st.write("Predict the selling price of a used car based on input features.")

# Load trained model pipeline
try:
    with open("LinearRegressionModel.pkl", "rb") as f:
        pipe = pickle.load(f)
except FileNotFoundError:
    st.error("❌ Model file 'LinearRegressionModel.pkl' not found.")
    st.stop()

# Extract categories from the encoder inside the pipeline
try:
    ohe_categories = pipe.named_steps['columntransformer'].transformers_[0][1].categories_
    car_names, car_companies, fuel_types = ohe_categories
except Exception as e:
    st.error(f"❌ Could not extract OneHotEncoder categories: {e}")
    st.stop()

# UI inputs
company = st.selectbox("Company", car_companies)
selected_car_names = [name for name in car_names if name.startswith(company)]
name = st.selectbox("Car Name", selected_car_names)
fuel_type = st.selectbox("Fuel Type", fuel_types)
year = st.number_input("Year of Purchase", min_value=1990, max_value=2025, step=1)
kms_driven = st.number_input("Kilometers Driven", min_value=0)

# Predict Button
if st.button("Predict Price"):
    # Prepare input
    input_df = pd.DataFrame([[name, company, fuel_type, year, kms_driven]],
                            columns=["name", "company", "fuel_type", "year", "kms_driven"])
    # Predict
    try:
        prediction = pipe.predict(input_df)[0]
        st.success(f"💰 Estimated Price: ₹ {round(prediction):,}")
    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")
