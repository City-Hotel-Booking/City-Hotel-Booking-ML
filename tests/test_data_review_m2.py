import csv
import json
from hashlib import sha256

import pytest

from src.data.review_m2 import build_training_review


@pytest.fixture
def frozen_source(tmp_path):
    data_outputs = tmp_path / "evidence"
    data_outputs.mkdir()
    dataset = tmp_path / "H2.csv"
    with dataset.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "ADR", "IsCanceled", "StaysInWeekendNights", "StaysInWeekNights",
            "Adults", "Children", "Babies", "ArrivalDateYear", "ArrivalDateMonth",
            "ArrivalDateDayOfMonth", "ArrivalDateWeekNumber", "IsRepeatedGuest",
            "PreviousCancellations", "PreviousBookingsNotCanceled",
        ])
        writer.writerows([
            [0, 1, 0, 0, 0, 0, 0, 2016, "January", 3, 2, 0, 0, 0],
            [7777, 1, 1, 0, 1, 0, 0, 2016, "January", 3, 53, 1, 4, 4],
            [120, 0, 1, 0, 0, "NA", 0, 2016, "January", 3, 2, 0, 2, 0],
            [35, 0, 0, 2, 1, 0, 0, 2016, "January", 3, 2, 1, 0, 3],
            [9999, 1, 1, 0, 1, 0, 0, 2016, "January", 3, 53, 1, 4, 4],
        ])
    (data_outputs / "split_manifest.csv").write_text(
        "row_id,split\n3,train\n0,train\n4,test\n2,train\n1,validation\n",
        encoding="utf-8",
    )
    metadata = {
        "data_checksum_sha256": sha256(dataset.read_bytes()).hexdigest(),
        "split_version": "fixture-split",
    }
    (data_outputs / "split_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return {
        "data": {"raw_path": dataset.name},
        "decisions": {"split_version": "fixture-split"},
        "paths": {"data_outputs": data_outputs.name},
    }, dataset


def test_review_uses_frozen_training_rows_and_preserves_unknown_guests(tmp_path, frozen_source):
    config, _ = frozen_source
    review = build_training_review(config, tmp_path)

    assert review["subset"] == "train"
    assert review["training_rows"] == 3
    adr = review["adr_review"]
    assert adr["maximum_finite_adr"] == 120
    assert adr["zero_guests_complete_counts"] == 1
    assert adr["canceled"] == 1
    assert adr["candidate_population_sizes"]["positive_adr_only"] == {
        "retained": 2,
        "excluded_from_finite_adr": 1,
        "retained_cancellations": 0,
    }
    assert review["input_review"] == {
        "missing_children": 1,
        "comparable_arrival_weeks": 3,
        "week_differs_from_iso": 3,
        "week_differs_from_sunday_start": 0,
        "repeated_guest": 1,
        "positive_previous_cancellations": 1,
        "positive_previous_bookings_not_canceled": 1,
        "either_positive_history_count": 2,
    }


def test_review_rejects_changed_source(tmp_path, frozen_source):
    config, dataset = frozen_source
    changed = dataset.read_text(encoding="utf-8").replace("9999", "9998")
    dataset.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="checksum differs"):
        build_training_review(config, tmp_path)
