import hashlib
import importlib
import json
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "results/predictions"
OUTPUT = ROOT / "results/external_pointwise_metrics.json"
reader = importlib.import_module("10_dataset_reader")
inf = importlib.import_module("11_frozen_inference")
EXPECTED_ROWS = reader.EXPECTED_WINDOWS
THRESHOLD = inf.THRESHOLD
EPSILON = 1e-15
MODELS = ["xgb_probability", "lstm_probability", "xgb_calibrated_probability", "lstm_calibrated_probability", "ensemble_probability"]

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def divide(numerator, denominator):
    return numerator / denominator if denominator else None

def main():
    started = time.perf_counter()
    summary = json.loads((PREDICTIONS / "run_summary.json").read_text())
    require(summary["status"] == "complete", 'summary["status"] == "complete"')
    require(summary["mode"] == "production", 'summary["mode"] == "production"')
    require(summary["rows"] == EXPECTED_ROWS, 'summary["rows"] == EXPECTED_ROWS')
    require(summary["partitions"] == reader.PARTITION_COUNT, "Partition count mismatch")
    configuration = json.loads((PREDICTIONS / "run_configuration.json").read_text())
    configuration_hash = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    require(configuration_hash == summary["configuration_hash"], "Configuration hash mismatch")
    parquet, groups, counts, stay_counts, static, cohort = reader.open_dataset()
    expected_positives = sum(int(count) * int(cohort[stay]["label"]) for stay, count in stay_counts.items())
    expected_predicted_positives = 0
    expected_manifest_positives = 0
    for partition in range(reader.PARTITION_COUNT):
        prediction_path = PREDICTIONS / f"partition_{partition:02d}.parquet"
        manifest = json.loads((PREDICTIONS / f"partition_{partition:02d}.json").read_text())
        require(manifest["configuration_hash"] == configuration_hash, f"Partition {partition}: configuration mismatch")
        require(manifest["partition"] == partition, f"Partition {partition}: identity mismatch")
        require(manifest["rows"] == int(counts[partition]) == reader.EXPECTED_PARTITION_ROWS[partition], f"Partition {partition}: row mismatch")
        require(manifest["bytes"] == prediction_path.stat().st_size, f"Partition {partition}: size mismatch")
        require(file_hash(prediction_path) == manifest["sha256"], f"Partition {partition}: checksum mismatch")
        expected_manifest_positives += manifest["positive_label_windows"]
        expected_predicted_positives += manifest["predicted_positive_windows"]
    require(expected_positives == expected_manifest_positives, "Cohort and manifest outcome counts disagree")
    print(f"Independently derived positive windows: {expected_positives:,}")
    print(f"Manifest predicted positive windows: {expected_predicted_positives:,}")
    print("Input and manifest integrity: PASS")
    del parquet, groups, counts, stay_counts, static, cohort
    statistics = {model: {"brier_sum": 0.0, "log_loss_sum": 0.0, "probability_sum": 0.0, "minimum": 1.0, "maximum": 0.0} for model in MODELS}
    rows = positives = tp = tn = fp = fn = 0
    for partition in range(reader.PARTITION_COUNT):
        partition_started = time.perf_counter()
        parquet = pq.ParquetFile(PREDICTIONS / f"partition_{partition:02d}.parquet")
        partition_rows = 0
        for batch in parquet.iter_batches(batch_size=262144, columns=["label", *MODELS, "ensemble_prediction"]):
            values = {name: batch.column(i).to_numpy(zero_copy_only=False) for i, name in enumerate(batch.schema.names)}
            labels = values["label"]
            require(np.all(np.isin(labels, [0, 1])), 'np.all(np.isin(labels, [0, 1]))')
            positive = labels == 1
            predicted = values["ensemble_prediction"] == 1
            require(np.all(np.isin(values["ensemble_prediction"], [0, 1])), 'np.all(np.isin(values["ensemble_prediction"], [0, 1]))')
            require(np.array_equal(predicted, values["ensemble_probability"] >= THRESHOLD), 'np.array_equal(predicted, values["ensemble_probability"] >= THRESHOLD)')
            tp += int(np.count_nonzero(positive & predicted))
            tn += int(np.count_nonzero(~positive & ~predicted))
            fp += int(np.count_nonzero(~positive & predicted))
            fn += int(np.count_nonzero(positive & ~predicted))
            positives += int(np.count_nonzero(positive))
            rows += len(labels)
            partition_rows += len(labels)
            for model in MODELS:
                probability = values[model].astype(np.float64)
                require(np.all(np.isfinite(probability)), 'np.all(np.isfinite(probability))')
                require(np.all((probability >= 0) & (probability <= 1)), 'np.all((probability >= 0) & (probability <= 1))')
                clipped = np.clip(probability, EPSILON, 1.0 - EPSILON)
                stats = statistics[model]
                stats["brier_sum"] += float(np.sum((probability - labels) ** 2))
                stats["log_loss_sum"] += float(-np.sum(np.where(positive, np.log(clipped), np.log1p(-clipped))))
                stats["probability_sum"] += float(np.sum(probability))
                stats["minimum"] = min(stats["minimum"], float(probability.min()))
                stats["maximum"] = max(stats["maximum"], float(probability.max()))
        require(partition_rows == parquet.metadata.num_rows, 'partition_rows == parquet.metadata.num_rows')
        print(f"Partition {partition:02d}: rows={partition_rows:,} | elapsed={time.perf_counter() - partition_started:.2f}s")
    require(rows == EXPECTED_ROWS, 'rows == EXPECTED_ROWS')
    require(positives == expected_positives, "Positive outcome count mismatch")
    require(tp + fp == expected_predicted_positives, "Predicted positive count mismatch")
    require(tp + tn + fp + fn == rows, 'tp + tn + fp + fn == rows')
    require(tp + fn == positives, 'tp + fn == positives')
    require(tn + fp == rows - positives, 'tn + fp == rows - positives')
    prevalence = positives / rows
    baseline_brier = prevalence * (1.0 - prevalence)
    baseline_log_loss = -prevalence * np.log(prevalence) - (1.0 - prevalence) * np.log1p(-prevalence)
    sensitivity = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    metrics = {"threshold": THRESHOLD, "true_positive": tp, "true_negative": tn, "false_positive": fp, "false_negative": fn, "accuracy": divide(tp + tn, rows), "sensitivity": sensitivity, "specificity": specificity, "precision": divide(tp, tp + fp), "negative_predictive_value": divide(tn, tn + fn), "f1": divide(2 * tp, 2 * tp + fp + fn), "balanced_accuracy": (sensitivity + specificity) / 2 if sensitivity is not None and specificity is not None else None, "predicted_positive_rate": divide(tp + fp, rows)}
    results = {}
    for model, stats in statistics.items():
        brier = stats["brier_sum"] / rows
        results[model] = {"brier_score": brier, "log_loss": stats["log_loss_sum"] / rows, "mean_probability": stats["probability_sum"] / rows, "minimum_probability": stats["minimum"], "maximum_probability": stats["maximum"], "brier_skill_score": 1.0 - brier / baseline_brier}
    report = {"checks": {"input_integrity": "PASS", "manifest_integrity": "PASS", "cohort_reconciliation": "PASS", "confusion_matrix_conservation": "PASS", "locked_threshold": "PASS"}, "configuration_hash": summary["configuration_hash"], "evaluation_unit": "window", "rows": rows, "positive_windows": positives, "negative_windows": rows - positives, "prevalence": prevalence, "baseline_brier_score": baseline_brier, "baseline_log_loss": float(baseline_log_loss), "log_loss_epsilon": EPSILON, "models": results, "ensemble_classification": metrics, "elapsed_seconds": time.perf_counter() - started}
    print(json.dumps(report, indent=2, allow_nan=False))
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(OUTPUT)
    print(f"Results saved: {OUTPUT}")
    print("Pointwise external evaluation: PASS")

if __name__ == "__main__":
    main()
