import importlib
import json
import csv
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ("xgb_calibrated_probability", "lstm_calibrated_probability", "ensemble_probability")
THRESHOLD = 0.108
EPSILON = 1e-15
MIN_STAYS = 100
MIN_POSITIVE_STAYS = 10
MIN_NEGATIVE_STAYS = 10
BATCH_SIZE = 262144

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def divide(numerator, denominator):
    return float(numerator / denominator) if denominator else None

def evaluate(labels, scores, classification=False):
    n = len(labels)
    positives = int(labels.sum())
    negatives = n - positives
    require(n > 0 and len(scores) == n, "Invalid hospital population")
    require(np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1)), "Invalid probability")
    clipped = np.clip(scores, EPSILON, 1 - EPSILON)
    result = {"windows": n, "positive_windows": positives, "negative_windows": negatives, "prevalence": positives / n, "auroc": float(roc_auc_score(labels, scores)) if positives and negatives else None, "average_precision": float(average_precision_score(labels, scores)) if positives and negatives else None, "brier_score": float(np.mean((scores - labels) ** 2)), "log_loss": float(np.mean(-(labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped)))), "mean_probability": float(scores.mean())}
    if classification:
        predicted = scores >= THRESHOLD
        tp = int(np.sum(predicted & (labels == 1)))
        tn = int(np.sum(~predicted & (labels == 0)))
        fp = int(np.sum(predicted & (labels == 0)))
        fn = int(np.sum(~predicted & (labels == 1)))
        sensitivity = divide(tp, tp + fn)
        specificity = divide(tn, tn + fp)
        result.update({"tp": tp, "tn": tn, "fp": fp, "fn": fn, "sensitivity": sensitivity, "specificity": specificity, "precision": divide(tp, tp + fp), "npv": divide(tn, tn + fn), "f1": divide(2 * tp, 2 * tp + fp + fn), "accuracy": divide(tp + tn, n), "balanced_accuracy": (sensitivity + specificity) / 2 if sensitivity is not None and specificity is not None else None, "predicted_positive_rate": float(predicted.mean())})
    return result

def summarize(values):
    values = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if not len(values):
        return {"hospitals": 0}
    require(np.isfinite(values).all(), "Nonfinite hospital summary")
    percentiles = np.percentile(values, [0, 5, 25, 50, 75, 95, 100])
    return {"hospitals": len(values), "mean": float(values.mean()), **dict(zip(("minimum", "p5", "p25", "median", "p75", "p95", "maximum"), percentiles.tolist()))}

def verify_components():
    labels = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([0.01, 0.05, 0.8, 0.9])
    metrics = evaluate(labels, scores, True)
    require(metrics["auroc"] == 1, "Synthetic AUROC mismatch")
    require(metrics["average_precision"] == 1, "Synthetic AP mismatch")
    require(metrics["sensitivity"] == 1, "Synthetic sensitivity mismatch")
    require(metrics["specificity"] == 1, "Synthetic specificity mismatch")
    require(metrics["f1"] == 1, "Synthetic F1 mismatch")
    require((metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"]) == (2, 2, 0, 0), "Synthetic confusion mismatch")
    negative = evaluate(np.zeros(4, dtype=np.int8), scores, True)
    positive = evaluate(np.ones(4, dtype=np.int8), scores, True)
    require(negative["auroc"] is None and negative["average_precision"] is None, "Single-class negative discrimination mismatch")
    require(positive["auroc"] is None and positive["average_precision"] is None, "Single-class positive discrimination mismatch")
    require(negative["sensitivity"] is None, "Undefined sensitivity mismatch")
    require(positive["specificity"] is None, "Undefined specificity mismatch")
    require(negative["balanced_accuracy"] is None and positive["balanced_accuracy"] is None, "Undefined balanced accuracy mismatch")
    require(summarize([0.1, 0.2, 0.3])["median"] == 0.2, "Hospital summary mismatch")
    print("Hospital metric component checks: 12/12 PASS")

def main():
    started = time.perf_counter()
    verify_components()
    reader = importlib.import_module("10_dataset_reader")
    parquet, groups, counts, stay_counts, static, cohort = reader.open_dataset()
    reference = json.loads((RESULTS / "external_pointwise_metrics.json").read_text())
    stay_reference = json.loads((RESULTS / "external_stay_level_metrics.json").read_text())
    require(reference["configuration_hash"] == stay_reference["configuration_hash"], "Configuration mismatch")
    stay_ids = np.asarray(sorted(stay_counts), dtype=np.int64)
    labels = np.asarray([cohort[int(stay)]["label"] for stay in stay_ids], dtype=np.int8)
    expected = np.asarray([stay_counts[int(stay)] for stay in stay_ids], dtype=np.int64)
    hospital_ids = sorted({cohort[int(stay)]["hospitalid"] for stay in stay_ids})
    hospital_index = {hospital: index for index, hospital in enumerate(hospital_ids)}
    stay_hospitals = np.asarray([hospital_index[cohort[int(stay)]["hospitalid"]] for stay in stay_ids], dtype=np.int64)
    n = len(stay_ids)
    h = len(hospital_ids)
    require(n == stay_reference["represented_stays"] == 193716, "Stay population mismatch")
    require(int(labels.sum()) == stay_reference["positive_stays"], "Positive stay mismatch")
    require(h == 207, "Hospital population mismatch")
    require(int(expected.sum()) == reference["rows"], "Window population mismatch")
    require(int(np.dot(expected, labels.astype(np.int64))) == reference["positive_windows"], "Positive window mismatch")
    hospital_windows = np.zeros(h, dtype=np.int64)
    hospital_positives = np.zeros(h, dtype=np.int64)
    np.add.at(hospital_windows, stay_hospitals, expected)
    np.add.at(hospital_positives, stay_hospitals, expected * labels)
    hospital_stays = np.bincount(stay_hospitals, minlength=h)
    hospital_positive_stays = np.bincount(stay_hospitals, weights=labels, minlength=h).astype(np.int64)
    hospital_negative_stays = hospital_stays - hospital_positive_stays
    eligible = (hospital_stays >= MIN_STAYS) & (hospital_positive_stays >= MIN_POSITIVE_STAYS) & (hospital_negative_stays >= MIN_NEGATIVE_STAYS)
    require(eligible.any(), "No hospitals eligible for comparative summary")
    offsets = np.r_[0, np.cumsum(hospital_windows)]
    total_rows = int(offsets[-1])
    all_results = {}
    hospital_rows = []
    files = sorted((RESULTS / "predictions").glob("*.parquet"))
    require(len(files) == 32, "Partition count mismatch")
    for name in MODELS:
        model_started = time.perf_counter()
        probabilities = np.empty(total_rows, dtype=np.float64)
        outcomes = np.empty(total_rows, dtype=np.int8)
        cursors = offsets[:-1].copy()
        observed = np.zeros(n, dtype=np.int64)
        rows = positives = 0
        for partition, path in enumerate(files):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE, columns=["stay_id", "label", name]):
                require(all(column.null_count == 0 for column in batch.columns), "Null prediction value")
                stays = batch.column(0).to_numpy()
                batch_labels = batch.column(1).to_numpy()
                scores = batch.column(2).to_numpy()
                positions = np.searchsorted(stay_ids, stays)
                require(np.all(positions < n), "Unknown stay")
                require(np.array_equal(stay_ids[positions], stays), "Stay mapping mismatch")
                require(np.array_equal(labels[positions], batch_labels), "Outcome mismatch")
                require(np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1)), "Invalid probability")
                observed += np.bincount(positions, minlength=n)
                hospitals = stay_hospitals[positions]
                order = np.argsort(hospitals, kind="stable")
                ordered_hospitals = hospitals[order]
                boundaries = np.flatnonzero(np.r_[True, ordered_hospitals[1:] != ordered_hospitals[:-1], True])
                for left, right in zip(boundaries[:-1], boundaries[1:]):
                    index = ordered_hospitals[left]
                    start = cursors[index]
                    stop = start + right - left
                    require(stop <= offsets[index + 1], "Hospital buffer overflow")
                    selected = order[left:right]
                    probabilities[start:stop] = scores[selected]
                    outcomes[start:stop] = batch_labels[selected]
                    cursors[index] = stop
                rows += len(batch_labels)
                positives += int(batch_labels.sum())
            print(f"{name} partition {partition + 1:02d}/32: rows={rows:,}")
        require(rows == reference["rows"] and positives == reference["positive_windows"], "Population coverage mismatch")
        require(np.array_equal(observed, expected), "Per-stay coverage mismatch")
        require(np.array_equal(cursors, offsets[1:]), "Hospital buffer coverage mismatch")
        model_results = []
        for index, hospital in enumerate(hospital_ids):
            start, stop = offsets[index:index + 2]
            metrics = evaluate(outcomes[start:stop], probabilities[start:stop], name == "ensemble_probability")
            require(metrics["windows"] == hospital_windows[index], "Hospital window mismatch")
            require(metrics["positive_windows"] == hospital_positives[index], "Hospital outcome mismatch")
            record = {"hospital_id": int(hospital), "model": name, "stays": int(hospital_stays[index]), "positive_stays": int(hospital_positive_stays[index]), "negative_stays": int(hospital_negative_stays[index]), "comparative_summary_eligible": bool(eligible[index]), **metrics}
            model_results.append(record)
            hospital_rows.append(record)
        require(sum(row["windows"] for row in model_results) == rows, "Hospital total mismatch")
        for metric in ("brier_score", "log_loss", "mean_probability"):
            pooled = sum(row[metric] * row["windows"] for row in model_results) / rows
            require(np.isclose(pooled, reference["models"][name][metric], atol=1e-10, rtol=0), f"Pooled {metric} mismatch")
        if name == "ensemble_probability":
            require(tuple(sum(row[key] for row in model_results) for key in ("tp", "tn", "fp", "fn")) == (18292292, 27679772, 97694611, 947350), "Pooled confusion mismatch")
        all_results[name] = model_results
        del probabilities, outcomes
        print(f"{name}: {h} hospitals evaluated | elapsed={time.perf_counter() - model_started:.3f}s | PASS")
    summaries = {}
    for name, records in all_results.items():
        metrics = ["auroc", "average_precision", "brier_score", "log_loss", "mean_probability"]
        if name == "ensemble_probability":
            metrics.extend(["sensitivity", "specificity", "precision", "npv", "f1", "accuracy", "balanced_accuracy", "predicted_positive_rate"])
        summaries[name] = {"all_hospitals": {metric: summarize([row[metric] for row in records]) for metric in metrics}, "comparative_hospitals": {metric: summarize([row[metric] for row in records if row["comparative_summary_eligible"]]) for metric in metrics}}
        print(f"\n{name} | comparative hospitals")
        for metric, values in summaries[name]["comparative_hospitals"].items():
            if values["hospitals"]:
                print(f"{metric}: median={values['median']:.8f} | IQR=[{values['p25']:.8f}, {values['p75']:.8f}] | range=[{values['minimum']:.8f}, {values['maximum']:.8f}]")
    paired = {}
    for metric in ("auroc", "average_precision", "brier_score", "log_loss"):
        first = all_results[MODELS[0]]
        second = all_results[MODELS[2]]
        differences = []
        for a, b in zip(first, second):
            require(a["hospital_id"] == b["hospital_id"], "Hospital pairing mismatch")
            if a["comparative_summary_eligible"] and a[metric] is not None and b[metric] is not None:
                differences.append(a[metric] - b[metric])
        better = sum(value > 0 for value in differences) if metric in ("auroc", "average_precision") else sum(value < 0 for value in differences)
        paired[metric] = {"xgb_better_hospitals": int(better), "ensemble_better_hospitals": int(len(differences) - better - sum(value == 0 for value in differences)), "tied_hospitals": int(sum(value == 0 for value in differences)), "difference_summary": summarize(differences)}
        print(f"XGBoost versus ensemble | {metric}: {better}/{len(differences)} hospitals favour XGBoost")
    require(len(hospital_rows) == h * len(MODELS), "Incomplete hospital results")
    report = {"configuration_hash": reference["configuration_hash"], "evaluation_unit": "prediction_window", "grouping_unit": "hospital", "hospitals": h, "represented_stays": n, "source_windows": total_rows, "positive_windows": int(hospital_positives.sum()), "comparative_hospitals": int(eligible.sum()), "excluded_from_comparative_summary": int((~eligible).sum()), "single_class_hospitals": int(((hospital_positives == 0) | (hospital_positives == hospital_windows)).sum()), "comparative_criteria": {"minimum_stays": MIN_STAYS, "minimum_positive_stays": MIN_POSITIVE_STAYS, "minimum_negative_stays": MIN_NEGATIVE_STAYS}, "comparative_stays": int(hospital_stays[eligible].sum()), "comparative_windows": int(hospital_windows[eligible].sum()), "locked_threshold": THRESHOLD, "hospital_weighting": "equal_hospital_weight_in_summary", "hospital_stay_count_distribution": summarize(hospital_stays), "hospital_window_count_distribution": summarize(hospital_windows), "models": summaries, "xgb_minus_ensemble": paired, "elapsed_seconds": time.perf_counter() - started}
    output = RESULTS / "external_hospital_level_metrics.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
    temporary.replace(output)
    output = RESULTS / "external_hospital_level_metrics.csv"
    temporary = output.with_suffix(".tmp")
    fieldnames = list(dict.fromkeys(key for row in hospital_rows for key in row))
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(hospital_rows)
    temporary.replace(output)
    print(f"\nTotal hospitals: {h}")
    print(f"Comparative hospitals: {int(eligible.sum())}")
    print(f"Excluded from comparative summary: {int((~eligible).sum())}")
    print(f"Single-class hospitals: {report['single_class_hospitals']}")
    print(f"Comparative stays: {report['comparative_stays']:,}")
    print(f"Comparative windows: {report['comparative_windows']:,}")
    print(f"Elapsed seconds: {time.perf_counter() - started:.3f}")
    print("Hospital-level external evaluation: PASS")

if __name__ == "__main__":
    main()
