"""Run the saved bike rental pipeline on rows with the hour.csv schema."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def build_features(rows):
    """Reproduce the notebook's selected inputs from raw hourly rows."""
    direct_features = [
        "season", "yr", "holiday", "workingday", "weathersit",
        "temp", "hum", "windspeed",
    ]
    time_columns = ["hr", "mnth", "weekday"]
    required_columns = direct_features + time_columns
    missing_columns = sorted(set(required_columns) - set(rows.columns))
    if missing_columns:
        raise ValueError(f"Missing input columns: {', '.join(missing_columns)}")

    inputs = rows[required_columns].apply(pd.to_numeric, errors="raise")
    if inputs.empty or not np.isfinite(inputs.to_numpy()).all():
        raise ValueError("Input must contain at least one row with finite values.")

    features = inputs[direct_features].copy()
    for column, feature, period, offset in (
        ("hr", "hour", 24, 0),
        ("mnth", "month", 12, 1),
        ("weekday", "weekday", 7, 0),
    ):
        values = inputs[column]
        if not (values.between(offset, offset + period - 1) & (values % 1 == 0)).all():
            raise ValueError(f"{column} must contain integers from {offset} to {offset + period - 1}.")
        angle = 2 * np.pi * (values - offset) / period
        features[f"{feature}_sin"] = np.sin(angle)
        features[f"{feature}_cos"] = np.cos(angle)

    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV with the original hourly input columns")
    parser.add_argument("--rows", type=int, help="Read only the first N input rows")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    pipeline = joblib.load(root / "Models" / "bike_rental_pipeline.joblib")
    rows = pd.read_csv(args.csv, nrows=args.rows)
    features = build_features(rows)
    predictions = pipeline.predict(features)
    if predictions.shape != (len(rows),) or not np.isfinite(predictions).all():
        raise ValueError("The pipeline returned invalid predictions.")

    result = pd.DataFrame({"Predicted rentals": predictions})
    if "dteday" in rows.columns:
        result.insert(0, "Date", rows["dteday"])
    result.insert(len(result.columns) - 1, "Hour", rows["hr"])
    print(result.to_csv(index=False, lineterminator="\n"), end="")


if __name__ == "__main__":
    main()
