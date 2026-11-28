"""Helper functions: training, saving, loading, validation, prediction."""
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]

# Allowed (min, max) range for each input - used for input validation
LIMITS = {
    "MedInc": (0.0, 15.0),
    "HouseAge": (1, 60),
    "AveRooms": (1.0, 15.0),
    "AveBedrms": (0.5, 5.0),
    "Population": (1, 40000),
    "AveOccup": (1.0, 10.0),
    "Latitude": (32.0, 42.0),
    "Longitude": (-125.0, -114.0),
}

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model.pkl")


def train_model(df, target="MedHouseVal"):
    """Train a Random Forest and return (model, r2_score)."""
    X = df[FEATURES]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=50, max_depth=15, random_state=42)
    model.fit(X_train, y_train)
    score = r2_score(y_test, model.predict(X_test))
    return model, score


def load_or_train_model():
    """Load model.pkl if it exists, otherwise download data, train and save."""
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    from sklearn.datasets import fetch_california_housing
    df = fetch_california_housing(as_frame=True).frame
    model, _ = train_model(df)
    try:
        joblib.dump(model, MODEL_PATH)
    except OSError:
        pass
    return model


def validate_input(values):
    """Return a list of error messages (empty list = input is valid)."""
    errors = []
    for name in FEATURES:
        if name not in values:
            errors.append(f"{name} is missing")
            continue
        low, high = LIMITS[name]
        if not (low <= values[name] <= high):
            errors.append(f"{name} must be between {low} and {high}")
    return errors


def predict_price(model, values):
    """Return predicted price in dollars."""
    errors = validate_input(values)
    if errors:
        raise ValueError("; ".join(errors))
    row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    return float(model.predict(row)[0]) * 100000
