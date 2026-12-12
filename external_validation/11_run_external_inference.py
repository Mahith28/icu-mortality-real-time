import argparse
import hashlib
import fcntl
import importlib
import json
import os
import shutil
import time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

reader = importlib.import_module("10_dataset_reader")
inf = importlib.import_module("11_frozen_inference")
features = inf.features
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "results" / "predictions"
BATCH_SIZE = inf.DEFAULT_LSTM_BATCH_SIZE
LSTM_DENSE = False
PARTITION_COUNT = reader.PARTITION_COUNT
EXPECTED_WINDOWS = reader.EXPECTED_WINDOWS
EXPECTED_STAYS = reader.EXPECTED_STAYS
THRESHOLD = inf.THRESHOLD
ESTIMATED_BYTES_PER_WINDOW = 38.471
SCHEMA = pa.schema([
    ("stay_id", pa.int64()),
    ("window_id", pa.int64()),
    ("label", pa.int8()),
    ("xgb_probability", pa.float32()),
    ("lstm_probability", pa.float32()),
    ("xgb_calibrated_probability", pa.float64()),
    ("lstm_calibrated_probability", pa.float64()),
    ("ensemble_probability", pa.float64()),
    ("ensemble_prediction", pa.int8())
])

def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()

def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)

def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    sync_directory(path.parent)

def configuration():
    return {
        "source_hashes": {name: file_hash(ROOT / name) for name in ("10_dataset_reader.py", "10_feature_engineering.py", "11_frozen_inference.py", "11_run_external_inference.py")},
        "input_hashes": {str(path): value for path, value in reader.EXPECTED_INPUT_HASHES.items()},
        "model_hashes": {str(path): value for path, value in inf.EXPECTED_HASHES.items()},
        "batch_size": BATCH_SIZE,
        "batch_policy": "consecutive_windows_within_stay",
        "partition_count": PARTITION_COUNT,
        "expected_windows": EXPECTED_WINDOWS,
        "expected_stays": EXPECTED_STAYS,
        "threshold": THRESHOLD,
        "xgb_weight": inf.XGB_WEIGHT,
        "lstm_weight": inf.LSTM_WEIGHT,
        "lstm_method": "dense" if LSTM_DENSE else "packed",
        "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32),
        "matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "numpy_version": np.__version__,
        "pyarrow_version": pa.__version__,
        "xgboost_version": inf.xgb.__version__,
        "compression": "zstd",
        "compression_level": 3
    }

def validate_completed(output, manifest, expected_rows, expected_stays, config_hash):
    if not output.is_file() or not manifest.is_file():
        return False
    record = json.loads(manifest.read_text())
    if record["configuration_hash"] != config_hash:
        raise RuntimeError(f"Configuration mismatch: {output.name}")
    if record["rows"] != expected_rows or record["stays"] != expected_stays:
        raise RuntimeError(f"Manifest count mismatch: {output.name}")
    parquet = pq.ParquetFile(output)
    if parquet.metadata.num_rows != expected_rows or not parquet.schema_arrow.equals(SCHEMA):
        raise RuntimeError(f"Invalid completed output: {output.name}")
    if file_hash(output) != record["sha256"]:
        raise RuntimeError(f"Completed output checksum mismatch: {output.name}")
    return True

def recover_pending_commit(output, manifest, temporary, expected_rows, expected_stays, config_hash):
    pending = manifest.with_suffix(".pending.json")
    if not pending.exists():
        return
    if manifest.exists():
        raise RuntimeError(f"Conflicting committed and pending manifests: {output.name}")
    if output.exists():
        if not validate_completed(output, pending, expected_rows, expected_stays, config_hash):
            raise RuntimeError(f"Invalid pending commit: {output.name}")
    elif temporary.exists():
        if not validate_completed(temporary, pending, expected_rows, expected_stays, config_hash):
            raise RuntimeError(f"Invalid pending temporary output: {output.name}")
        os.replace(temporary, output)
        sync_directory(output.parent)
    else:
        raise RuntimeError(f"Pending manifest has no matching prediction file: {output.name}")
    os.replace(pending, manifest)
    sync_directory(output.parent)
    print(f"Recovered pending commit: {output.name}", flush=True)

def process_partition(partition, dataset, models, output_dir, config_hash, selected_stays=None):
    parquet, groups, counts, stay_counts, static_features, cohort_labels = dataset
    booster, model, calibration, artifacts = models
    output = output_dir / f"partition_{partition:02d}.parquet"
    manifest = output_dir / f"partition_{partition:02d}.json"
    temporary = output.with_suffix(".parquet.tmp")
    expected_rows = int(counts[partition]) if selected_stays is None else sum(stay_counts[stay] for stay in selected_stays)
    expected_stays = sum(stay % PARTITION_COUNT == partition for stay in stay_counts) if selected_stays is None else len(selected_stays)
    recover_pending_commit(output, manifest, temporary, expected_rows, expected_stays, config_hash)
    if validate_completed(output, manifest, expected_rows, expected_stays, config_hash):
        print(f"Partition {partition:02d}: verified existing output, skipping", flush=True)
        return expected_rows, expected_stays
    if output.exists() or manifest.exists():
        raise RuntimeError(f"Incomplete committed output requires inspection: partition {partition}")
    if temporary.exists():
        temporary.unlink()
    required_bytes = int(expected_rows * ESTIMATED_BYTES_PER_WINDOW * 1.2)
    if shutil.disk_usage(output_dir).free < required_bytes + 2 * 1024**3:
        raise RuntimeError("Insufficient disk space for next partition")
    start = time.perf_counter()
    arrays = reader.load_partition_arrays(parquet, partition, groups, counts[partition])
    rows = 0
    stays = 0
    batches = 0
    positive_rows = 0
    predicted_positive = 0
    near_threshold = 0
    previous_stay = -1
    try:
        with pq.ParquetWriter(temporary, SCHEMA, compression="zstd", compression_level=3) as writer:
            for stay, windows, temporal, static, cohort in reader.iter_partition_stays(arrays, static_features, cohort_labels, stay_counts):
                if selected_stays is not None and stay not in selected_stays:
                    continue
                if stay <= previous_stay or stay % PARTITION_COUNT != partition:
                    raise RuntimeError("Invalid stay ordering")
                previous_stay = stay
                if len(windows) != stay_counts[stay] or np.any(np.diff(windows) <= 0):
                    raise RuntimeError(f"Invalid window ordering or count: {stay}")
                label = int(cohort["label"])
                if label not in (0, 1):
                    raise RuntimeError(f"Invalid label: {stay}")
                combined, normalized_static = features.prepare_lstm_features(temporal, static, artifacts)
                for offset in range(0, len(windows), BATCH_SIZE):
                    terminals = np.arange(offset, min(offset + BATCH_SIZE, len(windows)), dtype=np.int64)
                    n = len(terminals)
                    matrix = features.build_xgb_features(temporal[terminals], static)
                    sequences, mask, static_batch, lengths = features.build_lstm_batch(combined, normalized_static, terminals, artifacts)
                    xgb = inf.predict_xgb(booster, matrix, inplace=True)
                    lstm = inf.predict_lstm(model, sequences, mask, static_batch, dense=LSTM_DENSE, batch_size=BATCH_SIZE)
                    xgb_cal, lstm_cal, ensemble, prediction = inf.ensemble_predictions(xgb, lstm, calibration)
                    if len(ensemble) != n or not np.array_equal(prediction, (ensemble >= THRESHOLD).astype(np.int8)):
                        raise RuntimeError("Invalid ensemble output")
                    table = pa.Table.from_arrays([
                        pa.array(np.full(n, stay, dtype=np.int64)),
                        pa.array(windows[terminals], type=pa.int64()),
                        pa.array(np.full(n, label, dtype=np.int8)),
                        pa.array(xgb, type=pa.float32()),
                        pa.array(lstm, type=pa.float32()),
                        pa.array(xgb_cal, type=pa.float64()),
                        pa.array(lstm_cal, type=pa.float64()),
                        pa.array(ensemble, type=pa.float64()),
                        pa.array(prediction, type=pa.int8())
                    ], schema=SCHEMA)
                    writer.write_table(table)
                    rows += n
                    batches += 1
                    positive_rows += n * label
                    predicted_positive += int(prediction.sum())
                    near_threshold += int(np.count_nonzero(np.abs(ensemble - THRESHOLD) <= 1e-3))
                    del matrix, sequences, mask, static_batch, lengths, table
                stays += 1
                if stays % 500 == 0:
                    elapsed = time.perf_counter() - start
                    print(f"Partition {partition:02d}: stays={stays:,}/{expected_stays:,}, windows={rows:,}/{expected_rows:,}, rate={rows/elapsed:.1f}/s", flush=True)
        torch.cuda.synchronize()
        if rows != expected_rows or stays != expected_stays:
            raise RuntimeError(f"Partition count mismatch: {partition}")
        written = pq.ParquetFile(temporary)
        if written.metadata.num_rows != rows or not written.schema_arrow.equals(SCHEMA):
            raise RuntimeError("Written Parquet verification failed")
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        elapsed = time.perf_counter() - start
        record = {
            "partition": partition,
            "rows": rows,
            "stays": stays,
            "batches": batches,
            "positive_label_windows": positive_rows,
            "predicted_positive_windows": predicted_positive,
            "near_threshold_windows": near_threshold,
            "bytes": temporary.stat().st_size,
            "sha256": file_hash(temporary),
            "configuration_hash": config_hash,
            "elapsed_seconds": elapsed
        }
        pending = manifest.with_suffix(".pending.json")
        write_json(pending, record)
        os.replace(temporary, output)
        sync_directory(output_dir)
        os.replace(pending, manifest)
        sync_directory(output_dir)
        print(f"Partition {partition:02d} complete: stays={stays:,}, windows={rows:,}, seconds={elapsed:.2f}, rate={rows/elapsed:.1f}/s, size={record['bytes']/1024**2:.2f} MiB", flush=True)
        return rows, stays
    finally:
        del arrays
        if temporary.exists() and not manifest.with_suffix('.pending.json').exists():
            temporary.unlink()

def acquire_run_lock(output_dir):
    lock_path = output_dir.parent / f".{output_dir.name}.inference.lock"
    handle = open(lock_path, "a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(f"Another inference process is using {output_dir}")
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.smoke_test and args.output_dir is None:
        parser.error("--smoke-test requires --output-dir")
    if not args.smoke_test and args.output_dir is not None:
        parser.error("--output-dir is restricted to smoke testing")
    output_dir = args.output_dir.resolve() if args.smoke_test else OUTPUT_DIR
    if args.smoke_test and (output_dir == OUTPUT_DIR or OUTPUT_DIR in output_dir.parents):
        raise RuntimeError("Smoke test cannot write to production predictions")
    if not output_dir.is_relative_to(ROOT):
        raise RuntimeError("Output must remain inside external_validation")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_lock = acquire_run_lock(output_dir)
    start = time.perf_counter()
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    models = inf.load_models("cuda")
    if not torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32 or not torch.backends.cudnn.deterministic or torch.backends.cudnn.benchmark:
        raise RuntimeError("Incorrect inference precision configuration")
    dataset = reader.open_dataset()
    config = configuration()
    config["mode"] = "smoke_test" if args.smoke_test else "production"
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config_path = output_dir / "run_configuration.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise RuntimeError("Existing run configuration differs")
    else:
        if any(output_dir.iterdir()):
            raise RuntimeError("Output directory contains untracked files")
        write_json(config_path, config)
    partitions = (0,) if args.smoke_test else range(PARTITION_COUNT)
    selected_stays = None
    if args.smoke_test:
        candidates = sorted(stay for stay in dataset[3] if stay % PARTITION_COUNT == 0)
        rng = np.random.default_rng(42)
        selected_stays = set(rng.choice(candidates, size=16, replace=False).tolist())
    total_rows = 0
    total_stays = 0
    torch.cuda.reset_peak_memory_stats()
    print("Mode:", config["mode"], flush=True)
    print("Configuration SHA256:", config_hash, flush=True)
    print("Available disk GiB:", round(shutil.disk_usage(output_dir).free/1024**3, 3), flush=True)
    for partition in partitions:
        rows, stays = process_partition(partition, dataset, models, output_dir, config_hash, selected_stays)
        total_rows += rows
        total_stays += stays
        if not args.smoke_test:
            print(f"Overall progress: {total_rows:,}/{EXPECTED_WINDOWS:,} windows ({100*total_rows/EXPECTED_WINDOWS:.2f}%)", flush=True)
    expected_rows = sum(dataset[3][stay] for stay in selected_stays) if args.smoke_test else EXPECTED_WINDOWS
    expected_stays = len(selected_stays) if args.smoke_test else EXPECTED_STAYS
    if total_rows != expected_rows or total_stays != expected_stays:
        raise RuntimeError("Final prediction count mismatch")
    inf.verify_artifacts()
    features.load_frozen_artifacts(inf.MODEL_DIR)
    summary = {
        "mode": config["mode"],
        "configuration_hash": config_hash,
        "rows": total_rows,
        "stays": total_stays,
        "partitions": len(partitions),
        "status": "complete"
    }
    write_json(output_dir / "run_summary.json", summary)
    print("Total windows:", total_rows)
    print("Total stays:", total_stays)
    print("GPU peak allocated MiB:", round(torch.cuda.max_memory_allocated()/1024**2, 2))
    print("Elapsed seconds:", round(time.perf_counter()-start, 3))
    print("Frozen artifact integrity: PASS")
    print("Inference completed successfully")
    run_lock.close()

if __name__ == "__main__":
    main()
