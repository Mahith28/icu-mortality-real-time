import importlib
import json
import csv
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ("xgb_calibrated_probability", "lstm_calibrated_probability", "ensemble_probability")
STRATEGIES = ("first_window", "last_window", "maximum_probability", "mean_probability")
THRESHOLD = 0.108
EPSILON = 1e-15
BATCH_SIZE = 262144

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def divide(numerator, denominator):
    return float(numerator / denominator) if denominator else None

def evaluate(labels, probabilities, classification=False):
    require(len(labels) == len(probabilities), "Metric length mismatch")
    require(np.isfinite(probabilities).all(), "Nonfinite probabilities")
    require(np.all((probabilities >= 0) & (probabilities <= 1)), "Invalid probabilities")
    require(np.unique(labels).size == 2, "Both classes required")
    result = {"stays": len(labels), "positive_stays": int(labels.sum()), "prevalence": float(labels.mean()), "auroc": float(roc_auc_score(labels, probabilities)), "average_precision": float(average_precision_score(labels, probabilities)), "brier_score": float(brier_score_loss(labels, probabilities)), "log_loss": float(log_loss(labels, np.clip(probabilities, EPSILON, 1 - EPSILON), labels=[0, 1])), "mean_probability": float(probabilities.mean())}
    if classification:
        predicted = probabilities >= THRESHOLD
        tp = int(np.sum(predicted & (labels == 1)))
        tn = int(np.sum(~predicted & (labels == 0)))
        fp = int(np.sum(predicted & (labels == 0)))
        fn = int(np.sum(~predicted & (labels == 1)))
        sensitivity = divide(tp, tp + fn)
        specificity = divide(tn, tn + fp)
        result.update({"threshold": THRESHOLD, "tp": tp, "tn": tn, "fp": fp, "fn": fn, "sensitivity": sensitivity, "specificity": specificity, "precision": divide(tp, tp + fp), "npv": divide(tn, tn + fn), "f1": divide(2 * tp, 2 * tp + fp + fn), "accuracy": divide(tp + tn, len(labels)), "balanced_accuracy": (sensitivity + specificity) / 2, "predicted_positive_rate": float(predicted.mean())})
    return result

def verify_components():
    labels = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([0.01, 0.05, 0.8, 0.9])
    metrics = evaluate(labels, scores, True)
    for key in ("auroc", "average_precision", "sensitivity", "specificity", "precision", "npv", "f1", "accuracy", "balanced_accuracy"):
        require(metrics[key] == 1.0, f"Synthetic metric mismatch: {key}")
    require((metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"]) == (2, 2, 0, 0), "Synthetic confusion mismatch")
    require(abs(metrics["brier_score"] - np.mean((scores - labels) ** 2)) < 1e-12, "Synthetic Brier mismatch")
    print("Stay-level metric component checks: 11/11 PASS")

def main():
    started = time.perf_counter()
    verify_components()
    reader = importlib.import_module("10_dataset_reader")
    parquet, groups, counts, stay_counts, static, cohort = reader.open_dataset()
    reference = json.loads((RESULTS / "external_pointwise_metrics.json").read_text())
    stay_ids = np.asarray(sorted(stay_counts), dtype=np.int64)
    n = len(stay_ids)
    labels = np.asarray([cohort[int(stay)]["label"] for stay in stay_ids], dtype=np.int8)
    expected = np.asarray([stay_counts[int(stay)] for stay in stay_ids], dtype=np.int64)
    discharge_offsets = np.asarray([cohort[int(stay)]["discharge_offset"] for stay in stay_ids], dtype=np.int64)
    require(n == 193716, "Stay population mismatch")
    require(int(expected.sum()) == reference["rows"], "Expected window mismatch")
    require(int(np.dot(expected, labels.astype(np.int64))) == reference["positive_windows"], "Expected positive mismatch")
    observed = np.zeros(n, dtype=np.int64)
    first_window = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    last_window = np.full(n, -1, dtype=np.int64)
    first = np.full((n, len(MODELS)), np.nan, dtype=np.float64)
    last = np.full((n, len(MODELS)), np.nan, dtype=np.float64)
    maximum = np.full((n, len(MODELS)), -np.inf, dtype=np.float64)
    sums = np.zeros((n, len(MODELS)), dtype=np.float64)
    files = sorted((RESULTS / "predictions").glob("*.parquet"))
    require(len(files) == 32, "Partition count mismatch")
    rows = positives = 0
    for partition, path in enumerate(files):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE, columns=["stay_id", "window_id", "label", *MODELS]):
            require(all(column.null_count == 0 for column in batch.columns), "Null prediction value")
            stays = batch.column(0).to_numpy()
            windows = batch.column(1).to_numpy()
            outcomes = batch.column(2).to_numpy()
            positions = np.searchsorted(stay_ids, stays)
            require(np.all(positions < n), "Unknown stay")
            require(np.array_equal(stay_ids[positions], stays), "Stay mapping mismatch")
            require(np.array_equal(labels[positions], outcomes), "Label mismatch")
            require(np.all(windows >= 0), "Negative window identifier")
            require(np.all((windows + 1) * 5 < discharge_offsets[positions]), "Window closing at or after discharge")
            scores = np.column_stack([batch.column(column).to_numpy() for column in range(3, 6)])
            require(np.isfinite(scores).all(), "Nonfinite scores")
            require(np.all((scores >= 0) & (scores <= 1)), "Invalid probabilities")
            order = np.lexsort((windows, positions))
            ordered_positions = positions[order]
            ordered_windows = windows[order]
            boundaries = np.flatnonzero(np.r_[True, ordered_positions[1:] != ordered_positions[:-1], True])
            require(not np.any((ordered_positions[1:] == ordered_positions[:-1]) & (ordered_windows[1:] == ordered_windows[:-1])), "Duplicate window within batch")
            first_indices = order[boundaries[:-1]]
            last_indices = order[boundaries[1:] - 1]
            first_positions = positions[first_indices]
            last_positions = positions[last_indices]
            update_first = windows[first_indices] < first_window[first_positions]
            update_last = windows[last_indices] > last_window[last_positions]
            first_selected = first_indices[update_first]
            last_selected = last_indices[update_last]
            first_window[positions[first_selected]] = windows[first_selected]
            last_window[positions[last_selected]] = windows[last_selected]
            first[positions[first_selected]] = scores[first_selected]
            last[positions[last_selected]] = scores[last_selected]
            observed += np.bincount(positions, minlength=n)
            for column in range(len(MODELS)):
                sums[:, column] += np.bincount(positions, weights=scores[:, column], minlength=n)
                np.maximum.at(maximum[:, column], positions, scores[:, column])
            rows += len(outcomes)
            positives += int(outcomes.sum())
        print(f"Partition {partition + 1:02d}/32: cumulative windows={rows:,}")
    require(rows == reference["rows"] and positives == reference["positive_windows"], "Population coverage mismatch")
    require(np.array_equal(observed, expected), "Per-stay window coverage mismatch")
    require(np.all(observed > 0), "Unrepresented stay")
    require(np.all(first_window <= last_window), "Invalid window ordering")
    require(np.isfinite(first).all() and np.isfinite(last).all() and np.isfinite(maximum).all(), "Incomplete stay aggregation")
    mean = sums / observed[:, None]
    require(np.all(maximum >= first) and np.all(maximum >= last), "Maximum probability mismatch")
    require(np.all(maximum + 1e-12 >= mean), "Mean exceeds maximum")
    single = observed == 1
    require(np.array_equal(first[single], last[single]), "Single-window first/last mismatch")
    require(np.array_equal(first[single], maximum[single]), "Single-window maximum mismatch")
    require(np.array_equal(first[single], mean[single]), "Single-window mean mismatch")
    for column, name in enumerate(MODELS):
        require(np.isclose(sums[:, column].sum() / rows, reference["models"][name]["mean_probability"], atol=1e-10, rtol=0), "Window-weighted probability reconciliation failed")
    arrays = {"first_window": first, "last_window": last, "maximum_probability": maximum, "mean_probability": mean}
    output_rows = []
    results = {}
    for strategy in STRATEGIES:
        results[strategy] = {}
        print(f"\nStrategy: {strategy}")
        for column, name in enumerate(MODELS):
            metrics = evaluate(labels, arrays[strategy][:, column], name == "ensemble_probability")
            results[strategy][name] = metrics
            output_rows.append({"strategy": strategy, "model": name, **metrics})
            print(f"{name}: AUROC={metrics['auroc']:.8f} | AP={metrics['average_precision']:.8f} | Brier={metrics['brier_score']:.8f} | Log loss={metrics['log_loss']:.8f}")
            if name == "ensemble_probability":
                print(f"Sensitivity={metrics['sensitivity']:.8f} | Specificity={metrics['specificity']:.8f} | Precision={metrics['precision']:.8f} | F1={metrics['f1']:.8f}")
    first_hours = (first_window + 1) * 5 / 60
    last_hours = (last_window + 1) * 5 / 60
    report = {"configuration_hash": reference["configuration_hash"], "evaluation_unit": "icu_stay", "represented_stays": n, "represented_patients": len({cohort[int(stay)]["uniquepid"] for stay in stay_ids}), "positive_stays": int(labels.sum()), "negative_stays": int(n - labels.sum()), "stay_prevalence": float(labels.mean()), "source_windows": rows, "single_window_stays": int(single.sum()), "locked_threshold": THRESHOLD, "first_prediction_hours_percentiles": dict(zip(("p0", "p25", "p50", "p75", "p95", "p100"), np.percentile(first_hours, [0, 25, 50, 75, 95, 100]).tolist())), "last_prediction_hours_percentiles": dict(zip(("p0", "p25", "p50", "p75", "p95", "p100"), np.percentile(last_hours, [0, 25, 50, 75, 95, 100]).tolist())), "retrospective_strategies": ["last_window", "maximum_probability", "mean_probability"], "strategies": results, "elapsed_seconds": time.perf_counter() - started}
    output = RESULTS / "external_stay_level_metrics.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
    temporary.replace(output)
    output = RESULTS / "external_stay_level_metrics.csv"
    temporary = output.with_suffix(".tmp")
    fieldnames = list(dict.fromkeys(key for row in output_rows for key in row))
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    temporary.replace(output)
    print(f"\nRepresented stays: {n:,}")
    print(f"Positive stays: {int(labels.sum()):,}")
    print(f"Stay prevalence: {labels.mean():.8f}")
    print(f"Single-window stays: {int(single.sum()):,}")
    print(f"First prediction hours percentiles: {report['first_prediction_hours_percentiles']}")
    print(f"Last prediction hours percentiles: {report['last_prediction_hours_percentiles']}")
    print(f"Elapsed seconds: {time.perf_counter() - started:.3f}")
    print("Stay-level external evaluation: PASS")

if __name__ == "__main__":
    main()
