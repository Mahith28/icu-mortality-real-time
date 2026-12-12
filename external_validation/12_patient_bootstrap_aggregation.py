import importlib
import json
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix, save_npz

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "bootstrap_intermediate"
MODELS = ("xgb_calibrated_probability", "lstm_calibrated_probability", "ensemble_probability")
BINS = 4096
BATCH_SIZE = 262144
EXPECTED_PATIENTS = 137535
EXPECTED_STAYS = 193716
EXPECTED_ROWS = 144614025
EXPECTED_POSITIVES = 19239642
THRESHOLD = 0.108
EPSILON = 1e-15
TOLERANCE = 0.0001

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def ranking_metrics(positive, negative):
    positive = np.asarray(positive, dtype=np.float64)[::-1]
    negative = np.asarray(negative, dtype=np.float64)[::-1]
    tp = np.cumsum(positive)
    fp = np.cumsum(negative)
    require(tp[-1] > 0 and fp[-1] > 0, "Both classes required")
    auc = np.sum(negative * (tp - 0.5 * positive)) / (tp[-1] * fp[-1])
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    ap = np.sum(positive * precision) / tp[-1]
    return float(auc), float(ap)

def accumulate(target, indices, weights):
    target += np.bincount(indices, weights=weights, minlength=len(target))

def main():
    started = time.perf_counter()
    reader = importlib.import_module("10_dataset_reader")
    parquet, groups, counts, stay_counts, static, cohort = reader.open_dataset()
    reference = json.loads((RESULTS / "external_pointwise_metrics.json").read_text())
    discrimination = json.loads((RESULTS / "external_discrimination_metrics.json").read_text())
    require(reference["configuration_hash"] == discrimination["configuration_hash"], "Configuration mismatch")
    require(reference["rows"] == discrimination["rows"] == EXPECTED_ROWS, "Reference population mismatch")
    require(reference["log_loss_epsilon"] == EPSILON, "Log-loss epsilon mismatch")
    patients = sorted({cohort[stay]["uniquepid"] for stay in stay_counts})
    patient_index = {patient: index for index, patient in enumerate(patients)}
    require(len(patients) == EXPECTED_PATIENTS, "Patient count mismatch")
    require(len(stay_counts) == EXPECTED_STAYS, "Stay count mismatch")
    stay_ids = np.asarray(sorted(stay_counts), dtype=np.int64)
    stay_patients = np.asarray([patient_index[cohort[int(stay)]["uniquepid"]] for stay in stay_ids], dtype=np.int64)
    stay_labels = np.asarray([cohort[int(stay)]["label"] for stay in stay_ids], dtype=np.int8)
    stay_expected = np.asarray([stay_counts[int(stay)] for stay in stay_ids], dtype=np.int64)
    expected_patient_rows = np.zeros(EXPECTED_PATIENTS, dtype=np.int64)
    expected_patient_positives = np.zeros(EXPECTED_PATIENTS, dtype=np.int64)
    np.add.at(expected_patient_rows, stay_patients, stay_expected)
    np.add.at(expected_patient_positives, stay_patients, stay_expected * stay_labels)
    require(int(expected_patient_rows.sum()) == EXPECTED_ROWS, "Expected window mismatch")
    require(int(expected_patient_positives.sum()) == EXPECTED_POSITIVES, "Expected positive mismatch")
    files = sorted((RESULTS / "predictions").glob("*.parquet"))
    require(len(files) == 32, "Prediction partition count mismatch")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    completion = OUTPUT / "aggregation_manifest.json"
    if completion.exists():
        completion.unlink()
    statistics = {"rows": expected_patient_rows, "positives": expected_patient_positives}
    model_reports = {}
    for name in MODELS:
        model_started = time.perf_counter()
        matrix = csr_matrix((EXPECTED_PATIENTS, 2 * BINS), dtype=np.int32)
        brier = np.zeros(EXPECTED_PATIENTS, dtype=np.float64)
        logloss = np.zeros(EXPECTED_PATIENTS, dtype=np.float64)
        probability_sum = np.zeros(EXPECTED_PATIENTS, dtype=np.float64)
        confusion = np.zeros((4, EXPECTED_PATIENTS), dtype=np.float64)
        observed_stays = np.zeros(EXPECTED_STAYS, dtype=np.int64)
        expected_histogram = np.zeros(2 * BINS, dtype=np.int64)
        rows = positives = 0
        for partition, path in enumerate(files):
            chunks = []
            columns = ["stay_id", "label", name]
            if name == "ensemble_probability":
                columns.append("ensemble_prediction")
            for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE, columns=columns):
                require(all(column.null_count == 0 for column in batch.columns), "Null prediction value")
                stays = batch.column(0).to_numpy()
                labels = batch.column(1).to_numpy()
                probabilities = batch.column(2).to_numpy().astype(np.float64, copy=False)
                positions = np.searchsorted(stay_ids, stays)
                require(np.all(positions < len(stay_ids)), "Unknown stay")
                require(np.array_equal(stay_ids[positions], stays), "Stay mapping mismatch")
                require(np.array_equal(stay_labels[positions], labels), "Mortality label mismatch")
                require(np.isfinite(probabilities).all() and np.all((probabilities >= 0) & (probabilities <= 1)), "Invalid probabilities")
                patient_rows = stay_patients[positions]
                observed_stays += np.bincount(positions, minlength=EXPECTED_STAYS)
                indices = labels.astype(np.int64) * BINS + np.minimum((probabilities * BINS).astype(np.int64), BINS - 1)
                chunk = csr_matrix((np.ones(len(labels), dtype=np.int32), (patient_rows, indices)), shape=(EXPECTED_PATIENTS, 2 * BINS))
                chunks.append(chunk)
                expected_histogram += np.bincount(indices, minlength=2 * BINS)
                accumulate(brier, patient_rows, (probabilities - labels) ** 2)
                clipped = np.clip(probabilities, EPSILON, 1 - EPSILON)
                losses = -(labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped))
                accumulate(logloss, patient_rows, losses)
                accumulate(probability_sum, patient_rows, probabilities)
                if name == "ensemble_probability":
                    predicted = probabilities >= THRESHOLD
                    require(np.array_equal(predicted, batch.column(3).to_numpy()), "Locked classification mismatch")
                    accumulate(confusion[0], patient_rows, predicted & (labels == 1))
                    accumulate(confusion[1], patient_rows, ~predicted & (labels == 0))
                    accumulate(confusion[2], patient_rows, predicted & (labels == 0))
                    accumulate(confusion[3], patient_rows, ~predicted & (labels == 1))
                rows += len(labels)
                positives += int(labels.sum())
            require(bool(chunks), "Empty partition")
            partition_matrix = chunks[0]
            for chunk in chunks[1:]:
                partition_matrix = partition_matrix + chunk
            del chunks
            matrix = matrix + partition_matrix
            del partition_matrix, chunk
            print(f"{name} partition {partition + 1:02d}/32: rows={rows:,} | nnz={matrix.nnz:,}")
        matrix.sum_duplicates()
        matrix.sort_indices()
        require(rows == EXPECTED_ROWS and positives == EXPECTED_POSITIVES, "Population mismatch")
        require(np.array_equal(observed_stays, stay_expected), "Per-stay coverage mismatch")
        require(np.array_equal(np.asarray(matrix.sum(axis=1)).ravel(), expected_patient_rows), "Per-patient window mismatch")
        require(np.array_equal(np.asarray(matrix[:, BINS:].sum(axis=1)).ravel(), expected_patient_positives), "Per-patient positive mismatch")
        histogram = np.asarray(matrix.sum(axis=0)).ravel()
        require(np.array_equal(histogram, expected_histogram), "Global histogram mismatch")
        auc, ap = ranking_metrics(histogram[BINS:], histogram[:BINS])
        exact = discrimination["models"][name]
        require(abs(auc - exact["auroc"]) <= TOLERANCE, "AUROC approximation mismatch")
        require(abs(ap - exact["average_precision"]) <= TOLERANCE, "AP approximation mismatch")
        brier_score = float(brier.sum() / rows)
        log_loss = float(logloss.sum() / rows)
        mean_probability = float(probability_sum.sum() / rows)
        expected = reference["models"][name]
        require(np.isclose(brier_score, expected["brier_score"], atol=1e-10, rtol=0), "Brier score mismatch")
        require(np.isclose(log_loss, expected["log_loss"], atol=1e-10, rtol=0), "Log-loss mismatch")
        require(np.isclose(mean_probability, expected["mean_probability"], atol=1e-10, rtol=0), "Mean probability mismatch")
        statistics[f"{name}_brier_sum"] = brier
        statistics[f"{name}_logloss_sum"] = logloss
        statistics[f"{name}_probability_sum"] = probability_sum
        if name == "ensemble_probability":
            require(np.array_equal(confusion.sum(axis=0), expected_patient_rows), "Patient confusion coverage mismatch")
            require(np.array_equal(confusion[0] + confusion[3], expected_patient_positives), "Patient confusion label mismatch")
            require(tuple(confusion.sum(axis=1)) == (18292292, 27679772, 97694611, 947350), "Locked confusion mismatch")
            for index, key in enumerate(("tp", "tn", "fp", "fn")):
                statistics[key] = confusion[index].astype(np.int64)
        storage = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
        transpose = matrix.T.tocsr()
        require(np.array_equal(transpose @ np.ones(EXPECTED_PATIENTS, dtype=np.float64), histogram), "Transposed histogram mismatch")
        output = OUTPUT / f"{name}_histogram.npz"
        temporary = OUTPUT / f"{name}_histogram.tmp.npz"
        save_npz(temporary, transpose, compressed=False)
        temporary.replace(output)
        model_reports[name] = {"rows": rows, "positive_windows": positives, "nnz": int(matrix.nnz), "sparse_storage_bytes": storage, "file_bytes": output.stat().st_size, "binned_auroc": auc, "binned_average_precision": ap, "auroc_error": abs(auc - exact["auroc"]), "average_precision_error": abs(ap - exact["average_precision"]), "brier_score": brier_score, "log_loss": log_loss, "mean_probability": mean_probability, "elapsed_seconds": time.perf_counter() - model_started}
        print(json.dumps(model_reports[name], indent=2))
        print(f"{name}: aggregation PASS")
        del matrix, transpose
    output = OUTPUT / "patient_statistics.npz"
    temporary = OUTPUT / "patient_statistics.tmp.npz"
    np.savez(temporary, **statistics)
    temporary.replace(output)
    report = {"configuration_hash": reference["configuration_hash"], "patients": EXPECTED_PATIENTS, "stays": EXPECTED_STAYS, "rows": EXPECTED_ROWS, "positive_windows": EXPECTED_POSITIVES, "bins": BINS, "threshold": THRESHOLD, "cluster_unit": "uniquepid", "evaluation_unit": "prediction_window", "models": model_reports, "statistics_bytes": output.stat().st_size, "status": "complete", "elapsed_seconds": time.perf_counter() - started}
    temporary = OUTPUT / "aggregation_manifest.tmp.json"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
    temporary.replace(completion)
    print(f"Elapsed seconds: {time.perf_counter() - started:.3f}")
    print("Full patient-level bootstrap aggregation: PASS")

if __name__ == "__main__":
    main()
