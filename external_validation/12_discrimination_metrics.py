import gc
import hashlib
import importlib
import json
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score, average_precision_score

reader = importlib.import_module("10_dataset_reader")
ROOT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "results/predictions"
POINTWISE = ROOT / "results/external_pointwise_metrics.json"
OUTPUT = ROOT / "results/external_discrimination_metrics.json"
EXPECTED_ROWS = reader.EXPECTED_WINDOWS
PARTITIONS = reader.PARTITION_COUNT
BLOCK_SIZE = 1048576
MODELS = {"xgb_probability": np.float32, "lstm_probability": np.float32, "xgb_calibrated_probability": np.float64, "lstm_calibrated_probability": np.float64, "ensemble_probability": np.float64}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def exact_metrics(scores, labels, block_size=BLOCK_SIZE):
    require(scores.ndim == labels.ndim == 1, "Expected one-dimensional inputs")
    require(len(scores) == len(labels) and len(scores) > 0, "Invalid input lengths")
    require(block_size > 0, "Invalid block size")
    positives = int(np.count_nonzero(labels == 1))
    negatives = len(labels) - positives
    require(positives > 0 and negatives > 0, "Both outcome classes are required")
    order = np.argsort(scores, kind="quicksort")
    tp = fp = groups = 0
    roc_area = ap_area = 0.0
    pending_score = None
    pending_positive = pending_negative = 0
    for start in range(0, len(scores), block_size):
        end = min(start + block_size, len(scores))
        indices = order[len(scores) - end:len(scores) - start][::-1]
        sorted_scores = scores[indices]
        sorted_labels = labels[indices]
        boundaries = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
        group_scores = sorted_scores[boundaries]
        group_positive = np.add.reduceat(sorted_labels, boundaries, dtype=np.int64)
        group_sizes = np.diff(np.r_[boundaries, len(sorted_scores)])
        group_negative = group_sizes - group_positive
        if pending_score is not None:
            if pending_score == group_scores[0]:
                group_positive[0] += pending_positive
                group_negative[0] += pending_negative
            else:
                group_positive = np.r_[pending_positive, group_positive]
                group_negative = np.r_[pending_negative, group_negative]
        pending_score = group_scores[-1]
        pending_positive = int(group_positive[-1])
        pending_negative = int(group_negative[-1])
        gp = group_positive[:-1]
        gn = group_negative[:-1]
        if len(gp):
            cumulative_tp = tp + np.cumsum(gp, dtype=np.int64)
            cumulative_fp = fp + np.cumsum(gn, dtype=np.int64)
            roc_area += float(np.sum(gn.astype(np.float64) * (cumulative_tp - 0.5 * gp)))
            ap_area += float(np.sum(gp.astype(np.float64) * cumulative_tp / (cumulative_tp + cumulative_fp)))
            tp = int(cumulative_tp[-1])
            fp = int(cumulative_fp[-1])
            groups += len(gp)
    if pending_score is not None:
        tp += pending_positive
        fp += pending_negative
        roc_area += pending_negative * (tp - 0.5 * pending_positive)
        ap_area += pending_positive * tp / (tp + fp)
        groups += 1
    require(tp == positives and fp == negatives, "Ranking count conservation failed")
    auroc = roc_area / (positives * negatives)
    ap = ap_area / positives
    require(0.0 <= auroc <= 1.0 and 0.0 <= ap <= 1.0, "Invalid discrimination metrics")
    return {"auroc": auroc, "average_precision": ap, "unique_scores": groups, "positive_windows": positives, "negative_windows": negatives}

def verify_implementation():
    rng = np.random.default_rng(42)
    cases = [(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])), (np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])), (np.full(100, 0.5), np.tile([0, 1], 50)), (rng.random(10001), rng.integers(0, 2, 10001)), (rng.integers(0, 20, 10001).astype(np.float64) / 20, rng.integers(0, 2, 10001))]
    checks = 0
    for scores, labels in cases:
        labels = labels.astype(np.int8)
        expected_auc = roc_auc_score(labels, scores)
        expected_ap = average_precision_score(labels, scores)
        for block_size in [1, 7, 128, 1024, 1048576]:
            result = exact_metrics(scores, labels, block_size)
            require(abs(result["auroc"] - expected_auc) <= 1e-12, "Synthetic AUROC mismatch")
            require(abs(result["average_precision"] - expected_ap) <= 1e-12, "Synthetic AP mismatch")
            require(result["unique_scores"] == len(np.unique(scores)), "Synthetic tie-group mismatch")
            checks += 3
    print(f"Synthetic ranking checks: {checks}/{checks} PASS")

def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def verify_inputs():
    summary = json.loads((PREDICTIONS / "run_summary.json").read_text())
    configuration = json.loads((PREDICTIONS / "run_configuration.json").read_text())
    pointwise = json.loads(POINTWISE.read_text())
    config_hash = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    require(summary["status"] == "complete" and summary["mode"] == "production", "Incomplete production run")
    require(summary["rows"] == EXPECTED_ROWS and summary["partitions"] == PARTITIONS, "Production count mismatch")
    require(config_hash == summary["configuration_hash"] == pointwise["configuration_hash"], "Configuration mismatch")
    require(pointwise["rows"] == EXPECTED_ROWS, "Pointwise row count mismatch")
    require(bool(pointwise["checks"]) and all(value == "PASS" for value in pointwise["checks"].values()), "Pointwise integrity checks failed")
    positives = 0
    for partition in range(PARTITIONS):
        path = PREDICTIONS / f"partition_{partition:02d}.parquet"
        manifest = json.loads((PREDICTIONS / f"partition_{partition:02d}.json").read_text())
        require(manifest["configuration_hash"] == config_hash, f"Partition {partition}: configuration mismatch")
        require(manifest["partition"] == partition, f"Partition {partition}: identity mismatch")
        require(manifest["rows"] == reader.EXPECTED_PARTITION_ROWS[partition] == pq.ParquetFile(path).metadata.num_rows, f"Partition {partition}: row count mismatch")
        require(file_hash(path) == manifest["sha256"], f"Partition {partition}: checksum mismatch")
        positives += manifest["positive_label_windows"]
    require(positives == pointwise["positive_windows"], "Positive count mismatch")
    print("Prediction input integrity: PASS")
    return config_hash, positives

def load_labels(expected_positives):
    labels = np.empty(EXPECTED_ROWS, dtype=np.int8)
    offset = 0
    for partition in range(PARTITIONS):
        parquet = pq.ParquetFile(PREDICTIONS / f"partition_{partition:02d}.parquet")
        for batch in parquet.iter_batches(batch_size=262144, columns=["label"]):
            values = batch.column(0).to_numpy(zero_copy_only=False)
            require(np.all(np.isin(values, [0, 1])), "Invalid outcome label")
            labels[offset:offset + len(values)] = values
            offset += len(values)
    require(offset == EXPECTED_ROWS, "Label count mismatch")
    require(int(np.count_nonzero(labels)) == expected_positives, "Label prevalence mismatch")
    return labels

def load_scores(column, dtype):
    scores = np.empty(EXPECTED_ROWS, dtype=dtype)
    offset = 0
    for partition in range(PARTITIONS):
        parquet = pq.ParquetFile(PREDICTIONS / f"partition_{partition:02d}.parquet")
        for batch in parquet.iter_batches(batch_size=262144, columns=[column]):
            values = batch.column(0).to_numpy(zero_copy_only=False)
            require(values.dtype == np.dtype(dtype), f"{column}: unexpected probability precision")
            require(np.all(np.isfinite(values)), f"{column}: nonfinite probability")
            require(np.all((values >= 0) & (values <= 1)), f"{column}: invalid probability")
            scores[offset:offset + len(values)] = values
            offset += len(values)
    require(offset == EXPECTED_ROWS, f"{column}: score count mismatch")
    return scores

def main():
    started = time.perf_counter()
    verify_implementation()
    config_hash, positives = verify_inputs()
    labels = load_labels(positives)
    print(f"Loaded labels: {len(labels):,}")
    print(f"Outcome prevalence: {positives / len(labels):.10f}")
    results = {}
    for column, dtype in MODELS.items():
        model_started = time.perf_counter()
        print(f"Evaluating {column}")
        scores = load_scores(column, dtype)
        print(f"Loaded scores: {len(scores):,} | dtype={scores.dtype}")
        result = exact_metrics(scores, labels)
        result["elapsed_seconds"] = time.perf_counter() - model_started
        results[column] = result
        print(f"{column}: AUROC={result['auroc']:.10f} | AP={result['average_precision']:.10f} | unique_scores={result['unique_scores']:,} | elapsed={result['elapsed_seconds']:.2f}s")
        del scores
        gc.collect()
    report = {"configuration_hash": config_hash, "evaluation_unit": "window", "rows": EXPECTED_ROWS, "prevalence": positives / EXPECTED_ROWS, "method": "exact descending ranking with tie-group accumulation", "auprc_definition": "average_precision", "models": results, "checks": {"synthetic_reference_parity": "PASS", "input_integrity": "PASS", "ranking_count_conservation": "PASS"}, "elapsed_seconds": time.perf_counter() - started}
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(OUTPUT)
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Results saved: {OUTPUT}")
    print("Exact external discrimination evaluation: PASS")

if __name__ == "__main__":
    main()
