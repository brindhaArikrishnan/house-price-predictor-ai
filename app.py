import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from src.model_utils import load_or_train_model, predict_price, validate_input, LIMITS

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")


@st.cache_resource(show_spinner="Loading model (first time takes ~1 minute)...")
def get_model():
    return load_or_train_model()


model = get_model()

st.title("🏠 California House Price Predictor")
st.write("Enter the details below and click **Predict Price**.")

col1, col2 = st.columns(2)
with col1:
    med_inc = st.number_input("Median Income (in $10k)", *LIMITS["MedInc"], 3.0)
    ave_rooms = st.number_input("Average Rooms", *LIMITS["AveRooms"], 5.0)
    population = st.number_input("Population", *LIMITS["Population"], 1000)
    latitude = st.number_input("Latitude", *LIMITS["Latitude"], 34.0)
with col2:
    house_age = st.number_input("House Age (years)", *LIMITS["HouseAge"], 20)
    ave_bedrms = st.number_input("Average Bedrooms", *LIMITS["AveBedrms"], 1.0)
    ave_occup = st.number_input("Average Occupancy", *LIMITS["AveOccup"], 3.0)
    longitude = st.number_input("Longitude", *LIMITS["Longitude"], -118.0)

if st.button("Predict Price"):
    values = {
        "MedInc": med_inc, "HouseAge": house_age, "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms, "Population": population,
        "AveOccup": ave_occup, "Latitude": latitude, "Longitude": longitude,
    }
    errors = validate_input(values)
    if errors:
        for e in errors:
            st.error(e)
    else:
        st.success(f"Predicted House Price: ${predict_price(model, values):,.0f}")
