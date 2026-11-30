"""Evaluate baseline forecasts by horizon with a rolling origin."""

import argparse
import csv
from datetime import date, timedelta
import json
from pathlib import Path
from statistics import mean


def load_series(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["date", "units"]:
            raise ValueError("Expected date,units.")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed row at line {reader.line_num}.")
            day, units = date.fromisoformat(row["date"]), int(row["units"])
            if units < 0 or (rows and day - rows[-1][0] != timedelta(days=1)):
                raise ValueError(f"Invalid units or nonconsecutive date at row {reader.line_num}.")
            rows.append((day, units))
    return rows


def forecast(training, period, horizon):
    seasonal = training[-period:]
    naive = training[-1]
    return {
        "naive": [naive] * horizon,
        "moving_mean": [mean(seasonal)] * horizon,
        "seasonal_naive": [seasonal[i % period] for i in range(horizon)],
    }


def evaluate(rows, minimum, period, horizon, step):
    if period < 1 or horizon < 1 or step < 1 or minimum < period or len(rows) < minimum + horizon:
        raise ValueError("Need a positive period, horizon and step, with enough training and evaluation rows.")
    units = [value for _, value in rows]
    metrics = {method: [{"abs_error": 0.0, "actual": 0, "count": 0} for _ in range(horizon)]
               for method in ("naive", "moving_mean", "seasonal_naive")}
    origins = []
    for split in range(minimum, len(units) - horizon + 1, step):
        predictions = forecast(units[split-period:split], period, horizon)
        actual = units[split:split+horizon]
        origins.append({"trained_through": rows[split - 1][0].isoformat(), "actual": actual,
                        "predictions": predictions})
        for method, predictions_for_method in predictions.items():
            for idx, (truth, guess) in enumerate(zip(actual, predictions_for_method)):
                total = metrics[method][idx]
                total["abs_error"] += abs(truth - guess)
                total["actual"] += truth
                total["count"] += 1
    report = {}
    for method, horizons in metrics.items():
        report[method] = [{"horizon": i + 1, "observations": v["count"],
                           "mae": round(v["abs_error"] / v["count"], 4),
                           "wape": round(v["abs_error"] / v["actual"], 4) if v["actual"] else None}
                          for i, v in enumerate(horizons)]
    return {"folds": len(origins), "per_horizon": report, "origins": origins}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    parser.add_argument("--minimum", type=int, default=14)
    parser.add_argument("--period", type=int, default=7)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--step", type=int, default=3)
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(load_series(args.series), args.minimum, args.period, args.horizon, args.step), indent=2))
    except (OSError, ValueError, TypeError, csv.Error) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
