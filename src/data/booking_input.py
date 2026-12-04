"""Validate ADR and cancellation inputs against the H2 feature policy."""

from collections.abc import Mapping
from datetime import date
from decimal import Decimal, InvalidOperation
from math import nan
from numbers import Real

import pandas as pd

from src.data.schema import CATEGORICAL_COLUMNS, INTEGER_COLUMNS, MISSING_TOKENS, MONTHS
from src.features.policy import get_features


# Counts must survive conversion to float64 in the preprocessor.
DEFAULT_COUNT_RANGE = (0, 2**53 - 1)
INTEGER_RANGES = {
    "ArrivalDateYear": (1, 9999),
    "ArrivalDateWeekNumber": (1, 53),
    "ArrivalDateDayOfMonth": (1, 31),
    "IsRepeatedGuest": (0, 1),
}


class BookingInputError(ValueError):
    """Validation errors keyed by field."""

    def __init__(self, field_errors: dict[str, str]) -> None:
        self.field_errors = field_errors
        super().__init__(
            "; ".join(f"{field}: {message}" for field, message in field_errors.items())
        )


def _validate_value(field: str, value: object) -> int | float | str:
    if isinstance(value, str):
        value = value.strip()
        if value.upper() in MISSING_TOKENS:
            value = None
    if value is None or value is pd.NA:
        if field == "Children":
            return nan
        raise ValueError("A value is required.")

    if field not in INTEGER_COLUMNS:
        if not isinstance(value, str):
            raise ValueError("Enter an H2 category as text.")
        if field == "ArrivalDateMonth" and value not in MONTHS:
            raise ValueError("Use the full English month name, for example July.")
        return value

    if isinstance(value, bool) or not isinstance(value, (Real, Decimal, str)):
        raise ValueError("Enter a finite whole number.")
    try:
        # Preserve fractional digits that a float could round away.
        number = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("Enter a finite whole number.") from None
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError("Enter a finite whole number.")

    field_range = INTEGER_RANGES.get(field)
    lower, upper = field_range or DEFAULT_COUNT_RANGE
    if lower <= number <= upper:
        return int(number)
    if field_range is not None:
        raise ValueError(f"Enter a whole number from {lower} to {upper}.")
    raise ValueError("Enter a nonnegative whole number that fits in the model input.")


def validate_booking_input(
    task: str, booking: Mapping[str, object], *, config: dict | None = None
) -> pd.DataFrame:
    """Return one row in feature order. Only Children may be missing."""
    if task not in ("regression", "classification"):
        raise ValueError("Booking validation supports regression and classification.")
    features = get_features(task, config)
    allowed_fields = set(features)
    unsupported = allowed_fields.difference(INTEGER_COLUMNS, CATEGORICAL_COLUMNS)
    if unsupported:
        raise ValueError(f"Booking validation needs rules for: {', '.join(sorted(unsupported))}.")
    if not isinstance(booking, Mapping):
        raise BookingInputError({"booking": "Provide one booking as a JSON object."})

    errors = {}
    extra = booking.keys() - allowed_fields
    if extra:
        field_names = ", ".join(sorted(repr(field) for field in extra))
        errors["unexpected_fields"] = f"Remove: {field_names}."

    cleaned = {}
    for field in features:
        try:
            cleaned[field] = _validate_value(field, booking.get(field))
        except ValueError as exc:
            errors[field] = str(exc)

    date_fields = ("ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth")
    if all(field in cleaned for field in date_fields):
        year, month, day = (cleaned[field] for field in date_fields)
        try:
            date(year, MONTHS.index(month) + 1, day)
        except ValueError:
            errors["ArrivalDateDayOfMonth"] = "The arrival year, month and day must form a valid date."

    if errors:
        raise BookingInputError(errors)
    return pd.DataFrame([cleaned], columns=features)
