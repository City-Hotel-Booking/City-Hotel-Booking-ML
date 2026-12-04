"""Reproduce Zeina's training-only M2 evidence without changing the split."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.data.load import arrival_dates, read_dataset
from src.data.prepare import load_manifest
from src.settings import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_training_review(config: dict, project_root: Path) -> dict:
    """Summarize ADR population and booking fields on the frozen training set."""
    data_outputs = project_root / config["paths"]["data_outputs"]
    metadata = json.loads((data_outputs / "split_metadata.json").read_text(encoding="utf-8"))
    if metadata["split_version"] != config["decisions"]["split_version"]:
        raise ValueError("Split version differs from the frozen manifest.")
    dataset = read_dataset(project_root / config["data"]["raw_path"])
    if dataset.checksum != metadata["data_checksum_sha256"]:
        raise ValueError("H2 source checksum differs from the frozen manifest.")
    manifest = load_manifest(project_root, config=config)
    if len(manifest) != len(dataset.data):
        raise ValueError("Split manifest does not match the source row IDs.")
    train_ids = manifest.loc[manifest["split"].eq("train"), "row_id"]
    train = dataset.data.loc[train_ids]

    adr = train["ADR"].astype(float)
    finite = np.isfinite(adr)
    finite_count = int(finite.sum())
    if not finite_count:
        raise ValueError("The training population has no finite ADR values.")
    nights = train["StaysInWeekendNights"] + train["StaysInWeekNights"]
    guests = train[["Adults", "Children", "Babies"]].sum(axis=1, min_count=3)
    zero_adr = adr.eq(0)
    zero_nights = nights.eq(0)
    zero_guests = guests.eq(0)
    canceled = train["IsCanceled"].eq(1)
    positive_adr = finite & adr.gt(0)
    positive_nights = finite & nights.gt(0)
    not_canceled = finite & train["IsCanceled"].eq(0)
    candidates = {
        "all_finite_adr": finite,
        "positive_adr_only": positive_adr,
        "positive_nights_only": positive_nights,
        "noncanceled_only": not_canceled,
        "noncanceled_positive_adr_and_nights": not_canceled & positive_adr & positive_nights,
    }
    candidate_sizes = {}
    for name, keep in candidates.items():
        retained = int(keep.sum())
        candidate_sizes[name] = {
            "retained": retained,
            "excluded_from_finite_adr": finite_count - retained,
            "retained_cancellations": int((keep & canceled).sum()),
        }

    dates = arrival_dates(train)
    published_week = train["ArrivalDateWeekNumber"]
    comparable = dates.notna() & published_week.notna()
    dates = dates[comparable]
    published_week = published_week[comparable]
    # H2 training dates match Sunday-start weeks with January 1 in week 1.
    january_first = dates.dt.to_period("Y").dt.start_time
    sunday_offset = (january_first.dt.day_of_week + 1) % 7
    sunday_week = (dates.dt.day_of_year - 1 + sunday_offset) // 7 + 1

    previous_cancellations = train["PreviousCancellations"].gt(0)
    previous_not_canceled = train["PreviousBookingsNotCanceled"].gt(0)
    return {
        "dataset_sha256": dataset.checksum,
        "split_version": metadata["split_version"],
        "subset": "train",
        "training_rows": len(train),
        "adr_review": {
            "finite_rows": finite_count,
            "maximum_finite_adr": float(adr[finite].max()),
            "zero_adr": int(zero_adr.sum()),
            "zero_nights": int(zero_nights.sum()),
            "zero_guests_complete_counts": int(zero_guests.sum()),
            "canceled": int(canceled.sum()),
            "zero_adr_and_zero_nights": int((zero_adr & zero_nights).sum()),
            "zero_adr_and_zero_guests": int((zero_adr & zero_guests).sum()),
            "zero_nights_and_zero_guests": int((zero_nights & zero_guests).sum()),
            "zero_adr_and_canceled": int((zero_adr & canceled).sum()),
            "zero_adr_nights_or_guests": int((zero_adr | zero_nights | zero_guests).sum()),
            "candidate_population_sizes": candidate_sizes,
        },
        "input_review": {
            "missing_children": int(train["Children"].isna().sum()),
            "comparable_arrival_weeks": len(published_week),
            "week_differs_from_iso": int(published_week.ne(dates.dt.isocalendar().week).sum()),
            "week_differs_from_sunday_start": int(published_week.ne(sunday_week).sum()),
            "repeated_guest": int(train["IsRepeatedGuest"].eq(1).sum()),
            "positive_previous_cancellations": int(previous_cancellations.sum()),
            "positive_previous_bookings_not_canceled": int(previous_not_canceled.sum()),
            "either_positive_history_count": int((previous_cancellations | previous_not_canceled).sum()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, help="Override the M2 evidence JSON path.")
    args = parser.parse_args()
    config = load_config(PROJECT_ROOT / args.config)
    result = build_training_review(config, PROJECT_ROOT)
    output = args.output or Path(config["paths"]["data_outputs"]) / "m2_training_review.json"
    output = PROJECT_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"M2 data review: {result['training_rows']:,} training rows | {output}")


if __name__ == "__main__":
    main()
