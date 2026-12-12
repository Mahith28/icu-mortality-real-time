import csv
import json
import time
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
INTERMEDIATE = RESULTS / "bootstrap_intermediate"
MODELS = ("xgb_calibrated_probability", "lstm_calibrated_probability", "ensemble_probability")
PATIENTS = 137535
ROWS = 144614025
POSITIVES = 19239642
BINS = 4096
REPLICATES = 2000
BATCH_SIZE = 16
SEED = 42
THRESHOLD = 0.108
TOLERANCE = 0.0001

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def divide(numerator, denominator):
    require(np.all(denominator > 0), "Undefined metric denominator")
    return numerator / denominator

def ranking_metrics(histogram):
    negative = histogram[:BINS][::-1]
    positive = histogram[BINS:][::-1]
    tp = np.cumsum(positive, axis=0)
    fp = np.cumsum(negative, axis=0)
    require(np.all(tp[-1] > 0) and np.all(fp[-1] > 0), "Missing bootstrap class")
    auc = np.sum(negative * (tp - 0.5 * positive), axis=0) / (tp[-1] * fp[-1])
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    ap = np.sum(positive * precision, axis=0) / tp[-1]
    return auc, ap

def classification_metrics(tp, tn, fp, fn):
    sensitivity = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    return {"sensitivity": sensitivity, "specificity": specificity, "precision": divide(tp, tp + fp), "npv": divide(tn, tn + fn), "f1": divide(2 * tp, 2 * tp + fp + fn), "accuracy": divide(tp + tn, tp + tn + fp + fn), "balanced_accuracy": (sensitivity + specificity) / 2, "predicted_positive_rate": divide(tp + fp, tp + tn + fp + fn)}

def summarize(values, point):
    require(values.shape == (REPLICATES,), "Bootstrap replicate count mismatch")
    require(np.isfinite(values).all(), "Nonfinite bootstrap metric")
    lower, upper = np.percentile(values, [2.5, 97.5])
    return {"point_estimate": float(point), "ci_lower": float(lower), "ci_upper": float(upper), "bootstrap_mean": float(values.mean()), "bootstrap_std": float(values.std(ddof=1)), "replicates": REPLICATES}

def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)

def verify_components():
    histogram = np.zeros((2 * BINS, 2), dtype=np.float64)
    histogram[0, 0] = 10
    histogram[-1, 0] = 10
    histogram[0, 1] = 10
    histogram[BINS, 1] = 10
    auc, ap = ranking_metrics(histogram)
    require(np.array_equal(auc, [1.0, 0.5]), "Synthetic AUROC mismatch")
    require(np.array_equal(ap, [1.0, 0.5]), "Synthetic AP mismatch")
    metrics = classification_metrics(np.array([8.0]), np.array([9.0]), np.array([1.0]), np.array([2.0]))
    require(np.isclose(metrics["sensitivity"][0], 0.8), "Synthetic sensitivity mismatch")
    require(np.isclose(metrics["specificity"][0], 0.9), "Synthetic specificity mismatch")
    require(np.isclose(metrics["accuracy"][0], 0.85), "Synthetic accuracy mismatch")
    require(np.isclose(metrics["balanced_accuracy"][0], 0.85), "Synthetic balanced accuracy mismatch")
    print("Bootstrap metric component checks: 6/6 PASS")

def main():
    started = time.perf_counter()
    verify_components()
    manifest = json.loads((INTERMEDIATE / "aggregation_manifest.json").read_text())
    pointwise = json.loads((RESULTS / "external_pointwise_metrics.json").read_text())
    discrimination = json.loads((RESULTS / "external_discrimination_metrics.json").read_text())
    require(manifest["status"] == "complete", "Incomplete aggregation")
    require(manifest["configuration_hash"] == pointwise["configuration_hash"] == discrimination["configuration_hash"], "Configuration mismatch")
    require(manifest["patients"] == PATIENTS and manifest["rows"] == ROWS and manifest["positive_windows"] == POSITIVES, "Population mismatch")
    require(manifest["bins"] == BINS and manifest["threshold"] == THRESHOLD, "Bootstrap configuration mismatch")
    with np.load(INTERMEDIATE / "patient_statistics.npz", allow_pickle=False) as data:
        statistics = {key: data[key] for key in data.files}
    require(all(value.shape == (PATIENTS,) for value in statistics.values()), "Patient statistics shape mismatch")
    require(all(np.isfinite(value).all() for value in statistics.values()), "Nonfinite patient statistics")
    require(all(np.all(value >= 0) for value in statistics.values()), "Negative patient statistics")
    require(int(statistics["rows"].sum()) == ROWS, "Window count mismatch")
    require(int(statistics["positives"].sum()) == POSITIVES, "Positive count mismatch")
    require(np.all(statistics["rows"] > 0), "Empty patient cluster")
    require(np.array_equal(statistics["tp"] + statistics["tn"] + statistics["fp"] + statistics["fn"], statistics["rows"]), "Patient confusion mismatch")
    require(np.array_equal(statistics["tp"] + statistics["fn"], statistics["positives"]), "Patient label mismatch")
    require(tuple(statistics[key].sum() for key in ("tp", "tn", "fp", "fn")) == (18292292, 27679772, 97694611, 947350), "Locked confusion mismatch")
    matrices = {}
    ones = np.ones(PATIENTS, dtype=np.float64)
    for name in MODELS:
        path = INTERMEDIATE / f"{name}_histogram.npz"
        require(path.stat().st_size == manifest["models"][name]["file_bytes"], "Histogram file size mismatch")
        matrix = load_npz(path)
        require(matrix.format == "csr" and matrix.shape == (2 * BINS, PATIENTS), "Sparse histogram shape mismatch")
        require(matrix.nnz == manifest["models"][name]["nnz"], "Sparse entry count mismatch")
        require(matrix.dtype == np.int32 and np.all(matrix.data > 0), "Invalid sparse counts")
        require(np.array_equal(np.asarray(matrix.sum(axis=0)).ravel(), statistics["rows"]), "Sparse patient coverage mismatch")
        require(np.array_equal(np.asarray(matrix[BINS:].sum(axis=0)).ravel(), statistics["positives"]), "Sparse patient positive mismatch")
        histogram = (matrix @ ones).reshape(-1, 1)
        auc, ap = ranking_metrics(histogram)
        require(abs(auc[0] - discrimination["models"][name]["auroc"]) <= TOLERANCE, "AUROC reference mismatch")
        require(abs(ap[0] - discrimination["models"][name]["average_precision"]) <= TOLERANCE, "AP reference mismatch")
        require(np.isclose(auc[0], manifest["models"][name]["binned_auroc"], atol=1e-12, rtol=0), "Aggregation AUROC mismatch")
        require(np.isclose(ap[0], manifest["models"][name]["binned_average_precision"], atol=1e-12, rtol=0), "Aggregation AP mismatch")
        for metric, key in (("brier_score", "brier_sum"), ("log_loss", "logloss_sum"), ("mean_probability", "probability_sum")):
            require(np.isclose(statistics[f"{name}_{key}"].sum() / ROWS, pointwise["models"][name][metric], atol=1e-10, rtol=0), "Additive metric reference mismatch")
        matrices[name] = matrix
        print(f"{name}: aggregation integrity PASS")
    metric_names = ("auroc", "average_precision", "brier_score", "log_loss", "mean_probability")
    classification_names = ("sensitivity", "specificity", "precision", "npv", "f1", "accuracy", "balanced_accuracy", "predicted_positive_rate")
    distributions = {name: {metric: np.empty(REPLICATES, dtype=np.float64) for metric in metric_names} for name in MODELS}
    classification = {metric: np.empty(REPLICATES, dtype=np.float64) for metric in classification_names}
    prevalence = np.empty(REPLICATES, dtype=np.float64)
    window_counts = np.empty(REPLICATES, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    sampling_probabilities = np.full(PATIENTS, 1 / PATIENTS, dtype=np.float64)
    for start in range(0, REPLICATES, BATCH_SIZE):
        stop = min(start + BATCH_SIZE, REPLICATES)
        weights = np.column_stack([rng.multinomial(PATIENTS, sampling_probabilities) for _ in range(stop - start)]).astype(np.float64)
        require(np.all(weights.sum(axis=0) == PATIENTS), "Resampled patient count mismatch")
        require(np.all(weights >= 0), "Negative bootstrap weights")
        sampled_rows = statistics["rows"] @ weights
        sampled_positives = statistics["positives"] @ weights
        require(np.all(sampled_rows > 0), "Empty bootstrap population")
        require(np.all((sampled_positives > 0) & (sampled_positives < sampled_rows)), "Missing bootstrap class")
        window_counts[start:stop] = sampled_rows
        prevalence[start:stop] = sampled_positives / sampled_rows
        for name, matrix in matrices.items():
            histogram = matrix @ weights
            require(np.array_equal(histogram.sum(axis=0), sampled_rows), "Weighted histogram coverage mismatch")
            require(np.array_equal(histogram[BINS:].sum(axis=0), sampled_positives), "Weighted histogram label mismatch")
            auc, ap = ranking_metrics(histogram)
            distributions[name]["auroc"][start:stop] = auc
            distributions[name]["average_precision"][start:stop] = ap
            distributions[name]["brier_score"][start:stop] = (statistics[f"{name}_brier_sum"] @ weights) / sampled_rows
            distributions[name]["log_loss"][start:stop] = (statistics[f"{name}_logloss_sum"] @ weights) / sampled_rows
            distributions[name]["mean_probability"][start:stop] = (statistics[f"{name}_probability_sum"] @ weights) / sampled_rows
        tp, tn, fp, fn = (statistics[key] @ weights for key in ("tp", "tn", "fp", "fn"))
        require(np.array_equal(tp + tn + fp + fn, sampled_rows), "Weighted confusion coverage mismatch")
        require(np.array_equal(tp + fn, sampled_positives), "Weighted confusion label mismatch")
        metrics = classification_metrics(tp, tn, fp, fn)
        for metric, values in metrics.items():
            classification[metric][start:stop] = values
        if stop % 160 == 0 or stop == REPLICATES:
            print(f"Bootstrap replicates: {stop:,}/{REPLICATES:,} | elapsed={time.perf_counter() - started:.2f}s")
    summaries = {}
    points = {}
    for name in MODELS:
        points[name] = {metric: discrimination["models"][name][metric] if metric in ("auroc", "average_precision") else pointwise["models"][name][metric] for metric in metric_names}
        summaries[name] = {}
        for metric, values in distributions[name].items():
            require(np.all(values >= 0), "Negative bootstrap metric")
            if metric != "log_loss":
                require(np.all(values <= 1), "Bootstrap metric exceeds one")
            summaries[name][metric] = summarize(values, points[name][metric])
    locked = classification_metrics(*(np.array([statistics[key].sum()], dtype=np.float64) for key in ("tp", "tn", "fp", "fn")))
    classification_summary = {}
    for metric, values in classification.items():
        require(np.all((values >= 0) & (values <= 1)), "Invalid classification metric")
        classification_summary[metric] = summarize(values, locked[metric][0])
    paired = {}
    for first, second in ((MODELS[0], MODELS[2]), (MODELS[1], MODELS[2]), (MODELS[0], MODELS[1])):
        comparison = f"{first}_minus_{second}"
        paired[comparison] = {}
        for metric in ("auroc", "average_precision", "brier_score", "log_loss"):
            differences = distributions[first][metric] - distributions[second][metric]
            paired[comparison][metric] = summarize(differences, points[first][metric] - points[second][metric])
    report = {"configuration_hash": manifest["configuration_hash"], "patients": PATIENTS, "rows": ROWS, "positive_windows": POSITIVES, "cluster_unit": "uniquepid", "evaluation_unit": "prediction_window", "replicates": REPLICATES, "seed": SEED, "confidence_level": 0.95, "confidence_interval_method": "percentile", "ranking_histogram_bins": BINS, "ranking_intervals_approximate": True, "ranking_point_estimates_exact": True, "paired_resampling": True, "locked_threshold": THRESHOLD, "models": summaries, "ensemble_classification": classification_summary, "paired_differences": paired, "prevalence": summarize(prevalence, POSITIVES / ROWS), "bootstrap_window_count_range": [int(window_counts.min()), int(window_counts.max())], "elapsed_seconds": time.perf_counter() - started}
    output = RESULTS / "external_patient_bootstrap_metrics.json"
    write_json(output, report)
    rows = []
    for name, metrics in summaries.items():
        for metric, values in metrics.items():
            rows.append({"model": name, "metric": metric, **values})
    for metric, values in classification_summary.items():
        rows.append({"model": "ensemble_locked_threshold", "metric": metric, **values})
    for name, metrics in paired.items():
        for metric, values in metrics.items():
            rows.append({"model": name, "metric": metric, **values})
    output = RESULTS / "external_patient_bootstrap_intervals.csv"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    for name, metrics in summaries.items():
        print(f"\n{name}")
        for metric, values in metrics.items():
            print(f"{metric}: {values['point_estimate']:.8f} | 95% CI [{values['ci_lower']:.8f}, {values['ci_upper']:.8f}]")
    print("\nEnsemble locked-threshold classification")
    for metric, values in classification_summary.items():
        print(f"{metric}: {values['point_estimate']:.8f} | 95% CI [{values['ci_lower']:.8f}, {values['ci_upper']:.8f}]")
    print("\nPaired model differences")
    for name, metrics in paired.items():
        print(name)
        for metric, values in metrics.items():
            print(f"{metric}: {values['point_estimate']:.8f} | 95% CI [{values['ci_lower']:.8f}, {values['ci_upper']:.8f}]")
    print(f"\nElapsed seconds: {time.perf_counter() - started:.3f}")
    print("Full patient-clustered bootstrap: PASS")

if __name__ == "__main__":
    main()
