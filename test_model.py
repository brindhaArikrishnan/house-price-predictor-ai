import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from src.model_utils import FEATURES, train_model, validate_input, predict_price

GOOD = {"MedInc": 3.0, "HouseAge": 20, "AveRooms": 5.0, "AveBedrms": 1.0,
        "Population": 1000, "AveOccup": 3.0, "Latitude": 34.0, "Longitude": -118.0}


def fake_df(n=300):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.random((n, len(FEATURES))), columns=FEATURES)
    df["MedHouseVal"] = df["MedInc"] * 2 + rng.random(n) * 0.1
    return df


def test_valid_input_has_no_errors():
    assert validate_input(GOOD) == []


def test_out_of_range_input_is_rejected():
    bad = dict(GOOD, MedInc=99)
    assert len(validate_input(bad)) == 1


def test_missing_input_is_rejected():
    bad = dict(GOOD)
    del bad["Latitude"]
    assert "Latitude is missing" in validate_input(bad)


def test_model_trains_and_predicts():
    model, score = train_model(fake_df())
    assert score > 0.5
    assert predict_price(model, GOOD) > 0


def test_predict_raises_on_bad_input():
    model, _ = train_model(fake_df())
    try:
        predict_price(model, dict(GOOD, HouseAge=500))
        assert False, "should have raised ValueError"
    except ValueError:
        pass
