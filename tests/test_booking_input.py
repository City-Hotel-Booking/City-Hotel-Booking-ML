import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.booking_input import BookingInputError, validate_booking_input
from src.features.policy import get_features
from src.preprocessing.builders import build_preprocessor
from src.settings import load_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config.yaml")
BOOKING_EXAMPLE = ROOT / "docs" / "examples" / "booking.json"


@pytest.fixture
def booking():
    booking = json.loads(BOOKING_EXAMPLE.read_text(encoding="utf-8"))
    booking["Children"] = 1
    return booking


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_output_uses_policy_order_and_normalizes_form_values(task, booking):
    supplied = dict(reversed(list(booking.items())))
    supplied.update(Adults=" 2.0 ", MarketSegment=" Direct ")
    row = validate_booking_input(task, supplied, config=CONFIG)

    assert list(row.columns) == get_features(task, CONFIG)
    assert row.to_dict(orient="records") == [booking]
    assert supplied["Adults"] == " 2.0 "


@pytest.mark.parametrize("missing", [None, "", " NA ", "n/a", "null", "NaN", pd.NA])
def test_explicitly_unknown_children_remains_missing(booking, missing):
    booking["Children"] = missing
    row = validate_booking_input("regression", booking)
    assert pd.isna(row.at[0, "Children"])


def test_omitted_children_and_unseen_category_use_the_real_preprocessor(booking):
    train = pd.DataFrame([dict(booking, Children=2), dict(booking, Children=4)])
    preprocessor = build_preprocessor("classification", CONFIG, model_family="linear").fit(train)
    del booking["Children"]
    booking["Meal"] = "New package"
    row = validate_booking_input("classification", booking, config=CONFIG)
    expected = row.assign(Children=3)

    assert pd.isna(row.at[0, "Children"])
    assert row.at[0, "Meal"] == "New package"
    np.testing.assert_allclose(preprocessor.transform(row), preprocessor.transform(expected))


@pytest.mark.parametrize(("field", "value"), [
    ("LeadTime", -1),
    ("LeadTime", 2**53),
    ("Adults", False),
    ("Adults", "2.000000000000000000000001"),
    ("Adults", "two"),
    ("Babies", float("inf")),
    ("Babies", float("nan")),
    ("IsRepeatedGuest", 2),
    ("ArrivalDateYear", 10000),
    ("ArrivalDateWeekNumber", 54),
    ("ArrivalDateDayOfMonth", 0),
    ("ArrivalDateMonth", "Jul"),
    ("Meal", ["BB"]),
    ("Meal", "NULL"),
])
def test_bad_values_have_field_specific_errors(booking, field, value):
    booking[field] = value
    with pytest.raises(BookingInputError) as caught:
        validate_booking_input("classification", booking)
    assert set(caught.value.field_errors) == {field}


def test_missing_and_disallowed_fields_are_reported_together(booking):
    del booking["Adults"]
    booking.update(ADR=100, IsCanceled=0, ReservationStatus="Check-Out", adult_count=2)
    with pytest.raises(BookingInputError) as caught:
        validate_booking_input("regression", booking)

    assert caught.value.field_errors["Adults"] == "A value is required."
    for field in ("ADR", "IsCanceled", "ReservationStatus", "adult_count"):
        assert field in caught.value.field_errors["unexpected_fields"]


def test_arrival_date_must_exist_but_week_uses_h2_convention(booking):
    booking.update(
        ArrivalDateYear=2016,
        ArrivalDateMonth="February",
        ArrivalDateDayOfMonth=29,
        ArrivalDateWeekNumber=10,
    )
    row = validate_booking_input("classification", booking)
    assert row.at[0, "ArrivalDateWeekNumber"] == 10

    booking["ArrivalDateYear"] = 2017
    with pytest.raises(BookingInputError, match="valid date"):
        validate_booking_input("classification", booking)


def test_rejects_invalid_request_shape_and_task(booking):
    with pytest.raises(BookingInputError, match="JSON object"):
        validate_booking_input("regression", [booking])
    with pytest.raises(ValueError, match="supports regression and classification"):
        validate_booking_input("clustering", booking)


@pytest.mark.parametrize(("task", "estimator", "target", "method"), [
    ("regression", LinearRegression, [80, 95, 120], "predict"),
    ("classification", LogisticRegression, [0, 1, 1], "predict_proba"),
])
def test_demo_payload_works_with_reloaded_pipeline(task, estimator, target, method, tmp_path):
    booking = json.loads(BOOKING_EXAMPLE.read_text(encoding="utf-8"))
    features = get_features(task, CONFIG)
    train = pd.DataFrame([
        dict(booking, LeadTime=8, Children=0),
        dict(booking, LeadTime=26, Children=2),
        dict(booking, LeadTime=60, Children=1),
    ], columns=features)
    pipeline = Pipeline([
        ("preprocess", build_preprocessor(task, CONFIG, model_family="linear")),
        ("model", estimator()),
    ]).fit(train, target)
    artifact = tmp_path / "smoke_test_pipeline.joblib"
    joblib.dump(pipeline, artifact)
    reloaded = joblib.load(artifact)

    row = validate_booking_input(task, booking, config=CONFIG)
    expected = getattr(pipeline, method)(pd.DataFrame([booking], columns=features))
    result = getattr(reloaded, method)(row)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, expected)
