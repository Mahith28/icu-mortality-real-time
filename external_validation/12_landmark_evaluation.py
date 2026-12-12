import importlib
import json
import csv
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ("xgb_calibrated_probability", "lstm_calibrated_probability", "ensemble_probability")
LANDMARKS = (360, 1440, 2880)
FRESHNESS_MINUTES = 60
BATCH_SIZE = 262144
THRESHOLD = 0.108

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def update_landmark(positions, closing, scores, discharge, landmark, selected_times, selected_scores):
    valid = (closing <= landmark) & (discharge[positions] > landmark)
    indices = np.flatnonzero(valid)
    if not len(indices):
        return
    order = indices[np.lexsort((closing[indices], positions[indices]))]
    ordered_positions = positions[order]
    last = np.r_[ordered_positions[1:] != ordered_positions[:-1], True]
    candidates = order[last]
    candidates = candidates[closing[candidates] > selected_times[positions[candidates]]]
    selected_times[positions[candidates]] = closing[candidates]
    selected_scores[positions[candidates]] = scores[candidates]

def verify_components():
    positions = np.array([0, 1, 0, 2, 0, 1, 3])
    closing = np.array([360, 350, 355, 360, 365, 100, 100])
    discharge = np.array([500, 500, 360, 500])
    scores = np.arange(21, dtype=np.float64).reshape(7, 3) / 21
    selected_times = np.full(4, -1, dtype=np.int64)
    selected_scores = np.full((4, 3), np.nan)
    update_landmark(positions, closing, scores, discharge, 360, selected_times, selected_scores)
    require(np.array_equal(selected_times, [360, 350, -1, 100]), "Landmark selection mismatch")
    require(np.array_equal(selected_scores[0], scores[0]), "Exact boundary selection mismatch")
    require(np.array_equal(selected_scores[1], scores[1]), "Latest prediction mismatch")
    require(np.isnan(selected_scores[2]).all(), "Discharge boundary mismatch")
    require(np.array_equal(selected_scores[3], scores[6]), "Stale prediction selection mismatch")
    update_landmark(np.array([0]), np.array([200]), np.zeros((1, 3)), discharge, 360, selected_times, selected_scores)
    require(selected_times[0] == 360, "Earlier batch overwrote later prediction")
    require(np.array_equal(selected_scores[0], scores[0]), "Earlier batch overwrote later score")
    require(np.array_equal((selected_times >= 0) & (360 - selected_times <= 60), [True, True, False, False]), "Freshness filter mismatch")
    print("Landmark selection component checks: 8/8 PASS")

def main():
    started = time.perf_counter()
    verify_components()
    evaluator = importlib.import_module("12_stay_level_evaluation")
    reader = importlib.import_module("10_dataset_reader")
    parquet, groups, counts, stay_counts, static, cohort = reader.open_dataset()
    reference = json.loads((RESULTS / "external_pointwise_metrics.json").read_text())
    stay_reference = json.loads((RESULTS / "external_stay_level_metrics.json").read_text())
    require(reference["configuration_hash"] == stay_reference["configuration_hash"], "Configuration mismatch")
    require(evaluator.THRESHOLD == THRESHOLD, "Threshold mismatch")
    stay_ids = np.asarray(sorted(stay_counts), dtype=np.int64)
    n = len(stay_ids)
    labels = np.asarray([cohort[int(stay)]["label"] for stay in stay_ids], dtype=np.int8)
    discharge = np.asarray([cohort[int(stay)]["discharge_offset"] for stay in stay_ids], dtype=np.int64)
    expected = np.asarray([stay_counts[int(stay)] for stay in stay_ids], dtype=np.int64)
    require(n == stay_reference["represented_stays"] == 193716, "Stay population mismatch")
    require(int(labels.sum()) == stay_reference["positive_stays"], "Stay outcome mismatch")
    require(int(expected.sum()) == reference["rows"], "Expected window mismatch")
    selected_times = {landmark: np.full(n, -1, dtype=np.int64) for landmark in LANDMARKS}
    selected_scores = {landmark: np.full((n, len(MODELS)), np.nan, dtype=np.float64) for landmark in LANDMARKS}
    first_closing = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    observed = np.zeros(n, dtype=np.int64)
    files = sorted((RESULTS / "predictions").glob("*.parquet"))
    require(len(files) == 32, "Prediction partition count mismatch")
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
            require(np.array_equal(labels[positions], outcomes), "Outcome mismatch")
            require(np.all(windows >= 0), "Invalid window identifier")
            closing = (windows + 1) * 5
            require(np.all(closing < discharge[positions]), "Post-discharge prediction")
            scores = np.column_stack([batch.column(column).to_numpy() for column in range(3, 6)])
            require(np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1)), "Invalid probability")
            observed += np.bincount(positions, minlength=n)
            np.minimum.at(first_closing, positions, closing)
            for landmark in LANDMARKS:
                update_landmark(positions, closing, scores, discharge, landmark, selected_times[landmark], selected_scores[landmark])
            rows += len(outcomes)
            positives += int(outcomes.sum())
        print(f"Partition {partition + 1:02d}/32: cumulative windows={rows:,}")
    require(rows == reference["rows"] and positives == reference["positive_windows"], "Population coverage mismatch")
    require(np.array_equal(observed, expected), "Per-stay coverage mismatch")
    reports = {}
    output_rows = []
    for landmark in LANDMARKS:
        hours = landmark // 60
        times = selected_times[landmark]
        scores = selected_scores[landmark]
        ongoing = discharge > landmark
        available = times >= 0
        require(np.array_equal(available, ongoing & (first_closing <= landmark)), "Landmark availability mismatch")
        require(np.all(times[available] <= landmark), "Future prediction selected")
        require(np.all(times[available] < discharge[available]), "Invalid discharge boundary")
        require(np.isfinite(scores[available]).all(), "Missing selected probability")
        require(np.isnan(scores[~available]).all(), "Unexpected excluded probability")
        age = landmark - times
        fresh = available & (age <= FRESHNESS_MINUTES)
        require(np.all(age[available] >= 0), "Negative prediction staleness")
        require(int(ongoing.sum()) == int(available.sum()) + int((ongoing & ~available).sum()), "Landmark cohort reconciliation mismatch")
        report = {"landmark_hours": hours, "represented_stays": n, "ongoing_stays": int(ongoing.sum()), "ongoing_positive_stays": int(labels[ongoing].sum()), "discharged_at_or_before_landmark": int((~ongoing).sum()), "ongoing_without_prediction": int((ongoing & ~available).sum()), "ongoing_without_prediction_positive_stays": int(labels[ongoing & ~available].sum()), "available_stays": int(available.sum()), "fresh_stays": int(fresh.sum()), "stale_stays": int((available & ~fresh).sum()), "availability_fraction": float(available.sum() / ongoing.sum()), "fresh_fraction_of_available": float(fresh.sum() / available.sum()), "prediction_age_minutes_percentiles": dict(zip(("p0", "p25", "p50", "p75", "p95", "p99", "p100"), np.percentile(age[available], [0, 25, 50, 75, 95, 99, 100]).tolist())), "analyses": {}}
        print(f"\nLandmark: {hours} hours")
        print(f"Ongoing stays: {report['ongoing_stays']:,}")
        print(f"Ongoing without prediction: {report['ongoing_without_prediction']:,}")
        print(f"Available stays: {report['available_stays']:,}")
        print(f"Fresh stays: {report['fresh_stays']:,}")
        print(f"Prediction age percentiles: {report['prediction_age_minutes_percentiles']}")
        for analysis, mask in (("latest_available", available), ("fresh_within_60_minutes", fresh)):
            report["analyses"][analysis] = {}
            print(f"Analysis: {analysis} | stays={int(mask.sum()):,} | prevalence={labels[mask].mean():.8f}")
            for column, name in enumerate(MODELS):
                metrics = evaluator.evaluate(labels[mask], scores[mask, column], name == "ensemble_probability")
                report["analyses"][analysis][name] = metrics
                output_rows.append({"landmark_hours": hours, "analysis": analysis, "model": name, **metrics})
                print(f"{name}: AUROC={metrics['auroc']:.8f} | AP={metrics['average_precision']:.8f} | Brier={metrics['brier_score']:.8f} | Log loss={metrics['log_loss']:.8f}")
                if name == "ensemble_probability":
                    print(f"Sensitivity={metrics['sensitivity']:.8f} | Specificity={metrics['specificity']:.8f} | Precision={metrics['precision']:.8f} | F1={metrics['f1']:.8f}")
        reports[str(hours)] = report
    require(len(output_rows) == 18, "Incomplete landmark evaluation")
    report = {"configuration_hash": reference["configuration_hash"], "evaluation_unit": "icu_stay", "outcome": "hospital_mortality", "source_windows": rows, "represented_stays": n, "landmark_hours": [6, 24, 48], "selection_rule": "latest prediction with window closing at or before landmark and ICU discharge strictly after landmark", "freshness_minutes": FRESHNESS_MINUTES, "locked_threshold": THRESHOLD, "landmarks": reports, "elapsed_seconds": time.perf_counter() - started}
    output = RESULTS / "external_landmark_metrics.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
    temporary.replace(output)
    output = RESULTS / "external_landmark_metrics.csv"
    temporary = output.with_suffix(".tmp")
    fieldnames = list(dict.fromkeys(key for row in output_rows for key in row))
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    temporary.replace(output)
    print(f"\nElapsed seconds: {time.perf_counter() - started:.3f}")
    print("Fixed-time landmark evaluation: PASS")

if __name__ == "__main__":
    main()
