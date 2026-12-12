import csv
import json
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"
EXPECTED_ROWS = 144614025
EXPECTED_POSITIVES = 19239642
BATCH_SIZE = 262144
LOCKED_THRESHOLD = 0.108
BIN_COUNT = 20
THRESHOLDS = np.arange(1001, dtype=np.float64) / 1000
MODELS = ("xgb_probability", "lstm_probability", "xgb_calibrated_probability", "lstm_calibrated_probability", "ensemble_probability")

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

class Calibration:
    def __init__(self):
        self.count = np.zeros(BIN_COUNT, dtype=np.int64)
        self.positive = np.zeros(BIN_COUNT, dtype=np.float64)
        self.probability = np.zeros(BIN_COUNT, dtype=np.float64)

    def update(self, probabilities, labels):
        require(np.isfinite(probabilities).all(), "Nonfinite probabilities")
        require(np.all((probabilities >= 0) & (probabilities <= 1)), "Invalid probability range")
        indices = np.minimum(np.searchsorted(np.linspace(0, 1, BIN_COUNT + 1), probabilities, side="right") - 1, BIN_COUNT - 1)
        self.count += np.bincount(indices, minlength=BIN_COUNT)
        self.positive += np.bincount(indices, weights=labels, minlength=BIN_COUNT)
        self.probability += np.bincount(indices, weights=probabilities, minlength=BIN_COUNT)

    def finalize(self, name):
        total = int(self.count.sum())
        require(total > 0, "Empty calibration distribution")
        rows = []
        errors = []
        for index in range(BIN_COUNT):
            count = int(self.count[index])
            predicted = float(self.probability[index] / count) if count else None
            observed = float(self.positive[index] / count) if count else None
            error = abs(predicted - observed) if count else None
            if count:
                errors.append(error)
            rows.append({"model": name, "bin": index, "lower_bound": index / BIN_COUNT, "upper_bound": (index + 1) / BIN_COUNT, "count": count, "positive_count": int(self.positive[index]), "mean_probability": predicted, "observed_rate": observed, "absolute_error": error})
        mean_probability = float(self.probability.sum() / total)
        prevalence = float(self.positive.sum() / total)
        ece = sum(row["count"] * row["absolute_error"] for row in rows if row["count"]) / total
        summary = {"rows": total, "mean_probability": mean_probability, "prevalence": prevalence, "mean_probability_minus_prevalence": mean_probability - prevalence, "ece": ece, "mce": max(errors), "nonempty_bins": len(errors)}
        return rows, summary

class ThresholdSweep:
    def __init__(self):
        self.positive = np.zeros(len(THRESHOLDS), dtype=np.int64)
        self.negative = np.zeros(len(THRESHOLDS), dtype=np.int64)

    def update(self, probabilities, labels):
        indices = np.searchsorted(THRESHOLDS, probabilities, side="right") - 1
        self.positive += np.bincount(indices[labels == 1], minlength=len(THRESHOLDS))
        self.negative += np.bincount(indices[labels == 0], minlength=len(THRESHOLDS))

    def finalize(self):
        tp = np.cumsum(self.positive[::-1])[::-1]
        fp = np.cumsum(self.negative[::-1])[::-1]
        positives = int(self.positive.sum())
        negatives = int(self.negative.sum())
        rows = []
        for index, threshold in enumerate(THRESHOLDS):
            true_positive = int(tp[index])
            false_positive = int(fp[index])
            true_negative = negatives - false_positive
            false_negative = positives - true_positive
            sensitivity = true_positive / positives if positives else None
            specificity = true_negative / negatives if negatives else None
            precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else None
            npv = true_negative / (true_negative + false_negative) if true_negative + false_negative else None
            f1_denominator = 2 * true_positive + false_positive + false_negative
            rows.append({"threshold": float(threshold), "tp": true_positive, "tn": true_negative, "fp": false_positive, "fn": false_negative, "sensitivity": sensitivity, "specificity": specificity, "precision": precision, "npv": npv, "f1": 2 * true_positive / f1_denominator if f1_denominator else None, "accuracy": (true_positive + true_negative) / (positives + negatives), "balanced_accuracy": (sensitivity + specificity) / 2 if sensitivity is not None and specificity is not None else None, "predicted_positive_rate": (true_positive + false_positive) / (positives + negatives)})
        return rows

def verify_components():
    rng = np.random.default_rng(42)
    probabilities = np.concatenate((rng.random(10000), THRESHOLDS, np.nextafter(THRESHOLDS[1:], 0), np.nextafter(THRESHOLDS[:-1], 1)))
    labels = rng.integers(0, 2, len(probabilities), dtype=np.int8)
    sweep = ThresholdSweep()
    sweep.update(probabilities[:5000], labels[:5000])
    sweep.update(probabilities[5000:], labels[5000:])
    rows = sweep.finalize()
    for row in rows:
        predicted = probabilities >= row["threshold"]
        expected = (int(np.sum(predicted & (labels == 1))), int(np.sum(~predicted & (labels == 0))), int(np.sum(predicted & (labels == 0))), int(np.sum(~predicted & (labels == 1))))
        actual = (row["tp"], row["tn"], row["fp"], row["fn"])
        require(actual == expected, f"Threshold boundary mismatch: {row['threshold']}")
    calibration = Calibration()
    calibration.update(np.array([0.0, 0.25, 0.75, 1.0]), np.array([0, 0, 1, 1]))
    bins, summary = calibration.finalize("synthetic")
    require(summary["rows"] == 4, "Calibration count mismatch")
    require(summary["nonempty_bins"] == 4, "Calibration bin mismatch")
    require(np.isclose(summary["ece"], 0.125), "ECE mismatch")
    require(np.isclose(summary["mce"], 0.25), "MCE mismatch")
    require(np.isclose(summary["mean_probability_minus_prevalence"], 0), "Mean calibration error mismatch")
    print("Threshold checks: 1001/1001 PASS")
    print("Calibration checks: 5/5 PASS")

def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)

def main():
    started = time.perf_counter()
    verify_components()
    reference = json.loads((RESULTS / "external_pointwise_metrics.json").read_text())
    discrimination = json.loads((RESULTS / "external_discrimination_metrics.json").read_text())
    require(reference["configuration_hash"] == discrimination["configuration_hash"], "Evaluation configuration mismatch")
    require(reference["rows"] == discrimination["rows"] == EXPECTED_ROWS, "Reference row mismatch")
    calibrations = {name: Calibration() for name in MODELS}
    sweep = ThresholdSweep()
    files = sorted(PREDICTIONS.glob("*.parquet"))
    require(len(files) == 32, "Prediction partition count mismatch")
    rows = positives = locked_positive = 0
    locked_counts = np.zeros(4, dtype=np.int64)
    for index, path in enumerate(files):
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=["label", *MODELS, "ensemble_prediction"]):
            require(all(column.null_count == 0 for column in batch.columns), "Null prediction values")
            labels = batch.column(0).to_numpy()
            require(np.all((labels == 0) | (labels == 1)), "Invalid labels")
            for column_index, name in enumerate(MODELS, start=1):
                probabilities = batch.column(column_index).to_numpy().astype(np.float64, copy=False)
                calibrations[name].update(probabilities, labels)
            ensemble = batch.column(len(MODELS)).to_numpy()
            saved = batch.column(len(MODELS) + 1).to_numpy()
            predicted = ensemble >= LOCKED_THRESHOLD
            require(np.array_equal(predicted, saved), "Locked classification mismatch")
            sweep.update(ensemble, labels)
            locked_counts += [np.sum(predicted & (labels == 1)), np.sum(~predicted & (labels == 0)), np.sum(predicted & (labels == 0)), np.sum(~predicted & (labels == 1))]
            rows += len(labels)
            positives += int(labels.sum())
            locked_positive += int(predicted.sum())
        print(f"Partition {index + 1:02d}/32: cumulative rows={rows:,}")
    require(rows == EXPECTED_ROWS and positives == EXPECTED_POSITIVES, "External population mismatch")
    require(positives == reference["positive_windows"], "Reference prevalence mismatch")
    calibration_rows = []
    summaries = {}
    for name, calibration in calibrations.items():
        bins, summary = calibration.finalize(name)
        require(summary["rows"] == rows, "Calibration coverage mismatch")
        require(int(calibration.positive.sum()) == positives, "Calibration positive count mismatch")
        calibration_rows.extend(bins)
        summaries[name] = summary
        print(f"{name}: mean probability={summary['mean_probability']:.8f} | ECE={summary['ece']:.8f} | MCE={summary['mce']:.8f}")
    threshold_rows = sweep.finalize()
    locked = threshold_rows[108]
    require(locked["threshold"] == LOCKED_THRESHOLD, "Locked threshold index mismatch")
    require(np.array_equal(locked_counts, [locked["tp"], locked["tn"], locked["fp"], locked["fn"]]), "Locked confusion matrix mismatch")
    require(tuple(locked_counts) == (18292292, 27679772, 97694611, 947350), "Previously verified confusion matrix mismatch")
    require(locked["tp"] + locked["fp"] == locked_positive, "Predicted positive count mismatch")
    require(all(row["tp"] + row["tn"] + row["fp"] + row["fn"] == rows for row in threshold_rows), "Threshold population mismatch")
    require(all(a["tp"] >= b["tp"] and a["fp"] >= b["fp"] for a, b in zip(threshold_rows, threshold_rows[1:])), "Threshold monotonicity mismatch")
    eligible = [row for row in threshold_rows if row["sensitivity"] >= 0.85]
    diagnostic = max(eligible, key=lambda row: (row["specificity"], row["sensitivity"], -row["threshold"]))
    print("Locked operating point:")
    print(json.dumps(locked, indent=2))
    print("External diagnostic operating point with sensitivity >= 0.85:")
    print(json.dumps(diagnostic, indent=2))
    print("Diagnostic threshold is NOT a replacement for the locked threshold.")
    report = {"configuration_hash": reference["configuration_hash"], "evaluation_unit": "prediction_window", "rows": rows, "positive_windows": positives, "prevalence": positives / rows, "calibration_bins": BIN_COUNT, "calibration_bin_method": "equal_width", "models": summaries, "locked_operating_point": locked, "diagnostic_operating_point": diagnostic, "diagnostic_only": True, "locked_threshold_unchanged": True, "elapsed_seconds": time.perf_counter() - started}
    write_csv(RESULTS / "external_calibration_bins.csv", calibration_rows)
    write_csv(RESULTS / "external_threshold_sweep.csv", threshold_rows)
    output = RESULTS / "external_calibration_threshold_metrics.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
    temporary.replace(output)
    print(f"Elapsed seconds: {time.perf_counter() - started:.3f}")
    print("Calibration and threshold analysis: PASS")

if __name__ == "__main__":
    main()
