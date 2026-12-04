# Booking input for ADR and cancellation inference

Pass one booking with exact H2 labels. Use `get_features(task, config)` for the
form and pass the same task and config to the validator. The returned one-row
DataFrame goes directly to the fitted pipeline.

```python
from src.data.booking_input import BookingInputError, validate_booking_input
from src.features.policy import get_features

fields = get_features(task, config)
try:
    row = validate_booking_input(task, booking, config=config)
except BookingInputError as exc:
    for field, message in exc.field_errors.items():
        print(f"{field}: {message}")
else:
    prediction = pipeline.predict(row)
```

Use `regression` or `classification` as the task. The `booking` and
`unexpected_fields` keys in `field_errors` describe request-wide errors.
For cancellation labels based on `predict_proba`, use the saved class and
threshold metadata.

## Field rules for `m1-draft-1`

| Inputs | Accepted values |
| --- | --- |
| `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateDayOfMonth` | A valid date with a full English month name such as `July`. |
| `ArrivalDateWeekNumber` | The H2 week number, 1–53. Training dates match Sunday-start weeks with January 1 in week 1. Confirm the PMS convention and year boundaries before deriving this field. |
| `LeadTime`, `Adults`, `Children`, `Babies`, `PreviousCancellations`, `PreviousBookingsNotCanceled` | Whole numbers from zero to `2**53 - 1`, including numeric text. The upper bound keeps counts exact when the pipeline converts them to `float64`. |
| `IsRepeatedGuest` | `0` or `1`, including numeric text. |
| `Meal`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `CustomerType` | Nonempty H2 category text. The validator trims outer whitespace and preserves case. The fitted encoder handles unseen categories. |

Only `Children` is optional. Omit it or use `null`, blank text, `NULL`, `NA`,
`N/A` or `NAN` when unknown. The fitted preprocessor imputes it. Use `0` for a
known zero. The validator rejects keys outside the active feature list,
including outcomes and `row_id`.

## Demonstration payload

Use [booking.json](examples/booking.json) for either task.

| Demonstration | Expected behavior |
| --- | --- |
| Use the payload as provided. | `Children` stays missing for the pipeline. |
| Set `Children` to `0`. | `Children` stays zero. |
| Set `LeadTime` to `-1`. | `field_errors["LeadTime"]` reports the invalid count. |
| Add `ReservationStatus` or `IsCanceled`. | `field_errors["unexpected_fields"]` names the extra field. |

Run `python -m pytest -q tests/test_booking_input.py` to check validation and
reload a temporary pipeline for each task.

For the provisional booking-entry use case, supply only guest history known
at entry and label ADR as the predicted recorded rate. See the
[data review](../reports/data_review_m2.md) for timing limits and pending decisions.
