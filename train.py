"""Run: python src/train.py  -> trains the model and creates model.pkl"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib
from sklearn.datasets import fetch_california_housing
from src.model_utils import train_model, MODEL_PATH

df = fetch_california_housing(as_frame=True).frame
model, score = train_model(df)
print("R2 score:", round(score, 4))
joblib.dump(model, MODEL_PATH)
print("Model saved to", MODEL_PATH)
