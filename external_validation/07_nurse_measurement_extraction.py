import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq
import config
from verify_nurse_charting import file_identity, verify_unchanged, sha256_file, fsync_directory, verify_publication_support
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = config.INTERMEDIATE_DIR / "nurse_measurements"
INVENTORY_FILE = config.RESULTS_DIR / "nurse_label_inventory.json"
TEMPERATURE_FILE = OUTPUT_DIR / "temperature_raw.parquet"
GCS_FILE = OUTPUT_DIR / "gcs_raw.parquet"
REPORT_FILE = config.RESULTS_DIR / "nurse_measurement_extraction_report.json"
SUCCESS_FILE = config.RESULTS_DIR / "nurse_measurement_extraction_success.txt"
LOCK_FILE = config.RESULTS_DIR / "nurse_measurement_extraction.lock"
EXPECTED_SOURCE_SHA256 = "d10444dc6b530dfd198b42f2841de7b76045570fbf10b08e991c133006661c2c"
EXPECTED_INVENTORY_SHA256 = "617719d840ca7dd2b9a2af0f32da8651e6f82715c14552fc97f44899eb037649"
EXPECTED_CONFIG_SHA256 = "d811ee0c952c3123f91939c14439c554d2a2527ac8e160338425eefea482d81b"
EXPECTED_VERIFIER_SHA256 = "4161f385b4cdbf4d97df54b0d488f31f05a0b9d6b85ce5742cd0e2ecec25a98d"
EXPECTED_DISCOVERY_SHA256 = "bb931eb243644f2ecd814c8b16502e46a07185a3b0689e1a3b805679f7fc2263"
EXPECTED_SOURCE_ROWS = 151604232
EXPECTED_COMBINATIONS = 96
EXPECTED_TEMPERATURE_ROWS = 16548343
EXPECTED_GCS_ROWS = 13631496
BLOCK_SIZE = 32 * 1024 * 1024
MIN_FREE_BYTES = 4 * 1024 ** 3
PROGRESS_INTERVAL = 10000000
COLUMNS = ("nursingchartid", "patientunitstayid", "nursingchartoffset", "nursingchartentryoffset", "nursingchartcelltypecat", "nursingchartcelltypevallabel", "nursingchartcelltypevalname", "nursingchartvalue")
LABEL_COLUMNS = COLUMNS[4:7]
SCHEMA = pa.schema([pa.field(name, pa.string(), nullable=True) for name in COLUMNS])
TEMPERATURE_LABELS = {
    ("Vital Signs", "Temperature", "Temperature (C)"): 6267541,
    ("Vital Signs", "Temperature", "Temperature (F)"): 6267330,
    ("Vital Signs", "Temperature", "Temperature Location"): 4013472
}
GCS_LABELS = {
    ("Scores", "Glasgow coma score", "GCS Total"): 3248821,
    ("Scores", "Glasgow coma score", "Eyes"): 2753109,
    ("Scores", "Glasgow coma score", "Motor"): 2750386,
    ("Scores", "Glasgow coma score", "Verbal"): 2745419,
    ("Other Vital Signs and Infusions", "Best Motor Response", "Value"): 420119,
    ("Other Vital Signs and Infusions", "Best Verbal Response", "Value"): 419834,
    ("Other Vital Signs and Infusions", "Best Eye Response", "Value"): 366553,
    ("Other Vital Signs and Infusions", "Score (Glasgow Coma Scale)", "Value"): 250560,
    ("Other Vital Signs and Infusions", "Eye Opening", "Value"): 250077,
    ("Other Vital Signs and Infusions", "Motor Response", "Value"): 213325,
    ("Other Vital Signs and Infusions", "Verbal Response", "Value"): 213293
}
def check_disk(path):
    free_bytes = shutil.disk_usage(path).free
    if free_bytes < MIN_FREE_BYTES:
        raise RuntimeError(f"Insufficient free disk space: {free_bytes / 1024 ** 3:.2f} GiB")
    return free_bytes
def capture_artifact(path, expected_checksum=None):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise RuntimeError(f"Artifact is not a regular file: {path}")
    identity = file_identity(path)
    checksum, byte_count = sha256_file(path)
    verify_unchanged(path, identity)
    if byte_count != identity["size_bytes"]:
        raise RuntimeError(f"Artifact byte count mismatch: {path}")
    if expected_checksum is not None and checksum != expected_checksum:
        raise RuntimeError(f"Artifact checksum mismatch: {path}")
    return {"path": str(path), "identity": identity, "sha256": checksum}
def verify_artifact(snapshot, full_checksum=True):
    path = Path(snapshot["path"])
    verify_unchanged(path, snapshot["identity"])
    if full_checksum:
        checksum, byte_count = sha256_file(path)
        if checksum != snapshot["sha256"] or byte_count != snapshot["identity"]["size_bytes"]:
            raise RuntimeError(f"Artifact content changed: {path}")
    verify_unchanged(path, snapshot["identity"])
def verify_dependencies(dependencies, full_checksum=True):
    for snapshot in dependencies:
        verify_artifact(snapshot, full_checksum)
def inventory_counts(entries):
    if not isinstance(entries, list):
        raise RuntimeError("Inventory entries must be a list")
    counts = Counter()
    for entry in entries:
        labels = (entry["category"], entry["label"], entry["name"])
        count = entry["row_count"]
        if not all(isinstance(value, str) for value in labels):
            raise RuntimeError("Inventory contains non-string labels")
        if type(count) is not int or count <= 0:
            raise RuntimeError(f"Invalid inventory count: {labels}")
        if labels in counts:
            raise RuntimeError(f"Duplicate inventory combination: {labels}")
        counts[labels] = count
    return counts
def load_inventory(source_snapshot):
    with INVENTORY_FILE.open("r", encoding="utf-8") as file:
        report = json.load(file)
    if report["inventory_version"] != 1:
        raise RuntimeError("Unexpected inventory version")
    if report["source_path"] != source_snapshot["path"]:
        raise RuntimeError("Inventory source path mismatch")
    if report["source_sha256"] != source_snapshot["sha256"]:
        raise RuntimeError("Inventory source checksum mismatch")
    if report["source_identity"] != source_snapshot["identity"]:
        raise RuntimeError("Inventory source identity mismatch")
    if report["total_rows"] != EXPECTED_SOURCE_ROWS:
        raise RuntimeError("Inventory source row count mismatch")
    if report["unique_label_combinations"] != EXPECTED_COMBINATIONS:
        raise RuntimeError("Inventory combination count mismatch")
    if report["measurement_mapping_finalized"] is not False:
        raise RuntimeError("Unexpected finalized measurement mapping")
    counts = inventory_counts(report["inventory"])
    temperature = inventory_counts(report["temperature_candidates"])
    gcs = inventory_counts(report["gcs_candidates"])
    if len(counts) != EXPECTED_COMBINATIONS or sum(counts.values()) != EXPECTED_SOURCE_ROWS:
        raise RuntimeError("Inventory accounting mismatch")
    if temperature != Counter(TEMPERATURE_LABELS):
        raise RuntimeError("Temperature candidate inventory mismatch")
    if gcs != Counter(GCS_LABELS):
        raise RuntimeError("GCS candidate inventory mismatch")
    if set(temperature) & set(gcs):
        raise RuntimeError("Temperature and GCS label overlap")
    for labels, count in (temperature + gcs).items():
        if counts[labels] != count:
            raise RuntimeError(f"Candidate count differs from complete inventory: {labels}")
    if report["temperature_candidate_combinations"] != len(temperature) or report["gcs_candidate_combinations"] != len(gcs):
        raise RuntimeError("Candidate combination accounting mismatch")
    if report["temperature_candidate_rows"] != EXPECTED_TEMPERATURE_ROWS or sum(temperature.values()) != EXPECTED_TEMPERATURE_ROWS:
        raise RuntimeError("Temperature row accounting mismatch")
    if report["gcs_candidate_rows"] != EXPECTED_GCS_ROWS or sum(gcs.values()) != EXPECTED_GCS_ROWS:
        raise RuntimeError("GCS row accounting mismatch")
    return counts
def open_source(source):
    read_options = csv.ReadOptions(use_threads=False, block_size=BLOCK_SIZE, encoding="utf8")
    parse_options = csv.ParseOptions(delimiter=",", quote_char='"', double_quote=True, newlines_in_values=True, ignore_empty_lines=False)
    convert_options = csv.ConvertOptions(column_types={name: pa.string() for name in COLUMNS}, strings_can_be_null=False, quoted_strings_can_be_null=False, check_utf8=True)
    reader = csv.open_csv(source, read_options=read_options, parse_options=parse_options, convert_options=convert_options)
    if reader.schema.names != list(COLUMNS):
        reader.close()
        raise RuntimeError(f"Unexpected CSV schema: {reader.schema.names}")
    if not reader.schema.equals(SCHEMA, check_metadata=False):
        reader.close()
        raise RuntimeError(f"Unexpected CSV column types: {reader.schema}")
    return reader
def validate_table(table):
    if not table.schema.equals(SCHEMA, check_metadata=False):
        raise RuntimeError("Unexpected measurement table schema")
    for name in COLUMNS:
        if table[name].null_count != 0:
            raise RuntimeError(f"Unexpected Arrow null in raw string column: {name}")
def count_labels(table):
    counts = Counter()
    grouped = table.group_by(list(LABEL_COLUMNS), use_threads=False).aggregate([([], "count_all")])
    for row in grouped.to_pylist():
        labels = tuple(row[name] for name in LABEL_COLUMNS)
        counts[labels] += row["count_all"]
    if sum(counts.values()) != table.num_rows:
        raise RuntimeError("Batch label accounting mismatch")
    return counts
def selection_mask(table, selected_labels):
    mask = pa.array([False] * table.num_rows, type=pa.bool_())
    for category, label, name in selected_labels:
        category_match = pc.equal(table[LABEL_COLUMNS[0]], category)
        label_match = pc.equal(table[LABEL_COLUMNS[1]], label)
        name_match = pc.equal(table[LABEL_COLUMNS[2]], name)
        combination_match = pc.and_(pc.and_(category_match, label_match), name_match)
        mask = pc.or_(mask, combination_match)
    if mask.null_count:
        raise RuntimeError("Unexpected null selection mask")
    return mask
def table_fingerprint(table):
    table = table.combine_chunks()
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, SCHEMA) as writer:
        writer.write_table(table)
    return hashlib.sha256(sink.getvalue()).hexdigest()
def write_selection(writer, table, mask, fingerprints):
    selected = table.filter(mask)
    if selected.num_rows == 0:
        return 0
    validate_table(selected)
    fingerprint = table_fingerprint(selected)
    writer.write_table(selected, row_group_size=selected.num_rows)
    fingerprints.append({"rows": selected.num_rows, "sha256": fingerprint})
    return selected.num_rows
def verify_parquet(path, fingerprints, expected_counts):
    parquet = pq.ParquetFile(path)
    try:
        if not parquet.schema_arrow.equals(SCHEMA, check_metadata=False):
            raise RuntimeError(f"Parquet schema mismatch: {path}")
        if parquet.num_row_groups != len(fingerprints):
            raise RuntimeError(f"Parquet row group count mismatch: {path}")
        if parquet.metadata.num_rows != sum(expected_counts.values()):
            raise RuntimeError(f"Parquet metadata row count mismatch: {path}")
        observed_counts = Counter()
        observed_rows = 0
        for index, expected in enumerate(fingerprints):
            table = parquet.read_row_group(index, use_threads=False)
            validate_table(table)
            if table.num_rows != expected["rows"]:
                raise RuntimeError(f"Parquet row group size mismatch: {path}, group {index}")
            if table_fingerprint(table) != expected["sha256"]:
                raise RuntimeError(f"Parquet content fingerprint mismatch: {path}, group {index}")
            observed_counts.update(count_labels(table))
            observed_rows += table.num_rows
        if observed_counts != Counter(expected_counts):
            raise RuntimeError(f"Parquet label count mismatch: {path}")
        if observed_rows != sum(expected_counts.values()):
            raise RuntimeError(f"Parquet readback row count mismatch: {path}")
        return {"rows": observed_rows, "row_groups": parquet.num_row_groups, "schema_verified": True, "content_fingerprints_verified": True, "label_counts_verified": True}
    finally:
        parquet.close()
def fsync_file(path):
    with path.open("rb") as file:
        os.fsync(file.fileno())
def write_json(path, report):
    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    with path.open("r", encoding="utf-8") as file:
        restored = json.load(file)
    if restored != report:
        raise RuntimeError("Extraction report JSON round-trip mismatch")
def check_existing_outputs():
    for path in (TEMPERATURE_FILE, GCS_FILE, REPORT_FILE, SUCCESS_FILE):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Extraction output already exists: {path}")
def extract_measurements(source, temperature_path, gcs_path, expected_inventory):
    start = time.perf_counter()
    source_counts = Counter()
    temperature_fingerprints = []
    gcs_fingerprints = []
    total_rows = 0
    temperature_rows = 0
    gcs_rows = 0
    unselected_rows = 0
    next_progress = PROGRESS_INTERVAL
    with open_source(source) as reader:
        with pq.ParquetWriter(temperature_path, SCHEMA, compression="zstd", use_dictionary=True, write_statistics=True) as temperature_writer:
            with pq.ParquetWriter(gcs_path, SCHEMA, compression="zstd", use_dictionary=True, write_statistics=True) as gcs_writer:
                for batch in reader:
                    table = pa.Table.from_batches([batch])
                    validate_table(table)
                    batch_counts = count_labels(table)
                    source_counts.update(batch_counts)
                    total_rows += table.num_rows
                    if total_rows > EXPECTED_SOURCE_ROWS:
                        raise RuntimeError("Source row count exceeds expected total")
                    for labels, count in source_counts.items():
                        if labels not in expected_inventory or count > expected_inventory[labels]:
                            raise RuntimeError(f"Unexpected source label accounting: {labels}")
                    temperature_mask = selection_mask(table, TEMPERATURE_LABELS)
                    gcs_mask = selection_mask(table, GCS_LABELS)
                    if pc.any(pc.and_(temperature_mask, gcs_mask)).as_py():
                        raise RuntimeError("Overlapping temperature and GCS selection")
                    batch_temperature = write_selection(temperature_writer, table, temperature_mask, temperature_fingerprints)
                    batch_gcs = write_selection(gcs_writer, table, gcs_mask, gcs_fingerprints)
                    expected_temperature = sum(batch_counts[labels] for labels in TEMPERATURE_LABELS)
                    expected_gcs = sum(batch_counts[labels] for labels in GCS_LABELS)
                    if batch_temperature != expected_temperature or batch_gcs != expected_gcs:
                        raise RuntimeError("Batch selection accounting mismatch")
                    temperature_rows += batch_temperature
                    gcs_rows += batch_gcs
                    unselected_rows += table.num_rows - batch_temperature - batch_gcs
                    check_disk(OUTPUT_DIR)
                    if total_rows >= next_progress:
                        print(f"Processed rows: {total_rows:,}; temperature: {temperature_rows:,}; GCS: {gcs_rows:,}; elapsed minutes: {(time.perf_counter() - start) / 60:.2f}", flush=True)
                        while next_progress <= total_rows:
                            next_progress += PROGRESS_INTERVAL
    if total_rows != EXPECTED_SOURCE_ROWS:
        raise RuntimeError("Independent source row count mismatch")
    if source_counts != expected_inventory:
        raise RuntimeError("Independent complete label inventory mismatch")
    if temperature_rows != EXPECTED_TEMPERATURE_ROWS:
        raise RuntimeError("Extracted temperature row count mismatch")
    if gcs_rows != EXPECTED_GCS_ROWS:
        raise RuntimeError("Extracted GCS row count mismatch")
    if temperature_rows + gcs_rows + unselected_rows != total_rows:
        raise RuntimeError("Final extraction row accounting mismatch")
    fsync_file(temperature_path)
    fsync_file(gcs_path)
    check_disk(OUTPUT_DIR)
    print("Independent source row count: PASS")
    print("Independent complete label inventory: PASS")
    print("Exact measurement selection accounting: PASS")
    return {"total_rows": total_rows, "temperature_rows": temperature_rows, "gcs_rows": gcs_rows, "unselected_rows": unselected_rows, "unique_label_combinations": len(source_counts), "temperature_fingerprints": temperature_fingerprints, "gcs_fingerprints": gcs_fingerprints}
def publish_outputs(pairs, dependencies, source):
    published = []
    complete = False
    try:
        check_existing_outputs()
        verify_dependencies(dependencies)
        if config.nurse_charting_file().resolve() != source:
            raise RuntimeError("Configuration gate returned unexpected source")
        if not pairs or pairs[-1][1] != SUCCESS_FILE:
            raise RuntimeError("Success manifest must be the final publication artifact")
        for temporary, final in pairs[:-1]:
            os.link(temporary, final)
            published.append(final)
            fsync_directory(final.parent)
        verify_dependencies(dependencies, full_checksum=False)
        if config.nurse_charting_file().resolve() != source:
            raise RuntimeError("Configuration gate changed during publication")
        temporary, final = pairs[-1]
        os.link(temporary, final)
        published.append(final)
        fsync_directory(final.parent)
        complete = True
    finally:
        if not complete:
            for path in reversed(published):
                path.unlink(missing_ok=True)
                fsync_directory(path.parent)
def run_extraction():
    start = time.perf_counter()
    check_existing_outputs()
    for path in (TEMPERATURE_FILE, GCS_FILE, REPORT_FILE, SUCCESS_FILE):
        if not path.is_relative_to(ROOT) or not path.resolve().is_relative_to(ROOT.resolve()):
            raise RuntimeError(f"Extraction output is outside the external validation directory: {path}")
    if not config.RESULTS_DIR.is_dir() or not config.INTERMEDIATE_DIR.is_dir():
        raise RuntimeError("Required extraction parent directories are missing")
    OUTPUT_DIR.mkdir(mode=0o700, exist_ok=True)
    if OUTPUT_DIR.is_symlink() or not OUTPUT_DIR.is_dir():
        raise RuntimeError("Invalid nursing measurement output directory")
    check_disk(OUTPUT_DIR)
    check_disk(config.RESULTS_DIR)
    verify_publication_support(OUTPUT_DIR)
    verify_publication_support(config.RESULTS_DIR)
    if not pa.Codec.is_available("zstd"):
        raise RuntimeError("Zstandard compression unavailable")
    source = config.nurse_charting_file().resolve(strict=True)
    if config.expected_sha256(source) != EXPECTED_SOURCE_SHA256:
        raise RuntimeError("Official source checksum differs from pinned baseline")
    source_snapshot = capture_artifact(source, EXPECTED_SOURCE_SHA256)
    dependencies = [
        source_snapshot,
        capture_artifact(INVENTORY_FILE, EXPECTED_INVENTORY_SHA256),
        capture_artifact(Path(config.__file__), EXPECTED_CONFIG_SHA256),
        capture_artifact(ROOT / "verify_nurse_charting.py", EXPECTED_VERIFIER_SHA256),
        capture_artifact(ROOT / "07_nurse_label_discovery.py", EXPECTED_DISCOVERY_SHA256),
        capture_artifact(config.NURSE_VERIFICATION_RECORD),
        capture_artifact(config.CHECKSUM_FILE),
        capture_artifact(Path(__file__))
    ]
    expected_inventory = load_inventory(source_snapshot)
    verify_dependencies(dependencies, full_checksum=False)
    print("Source and dependency verification: PASS")
    print(f"Source: {source}")
    print(f"Available storage: {check_disk(OUTPUT_DIR) / 1024 ** 3:.2f} GiB")
    with tempfile.TemporaryDirectory(prefix=".nurse_extraction.", dir=OUTPUT_DIR) as output_temp:
        with tempfile.TemporaryDirectory(prefix=".nurse_extraction.", dir=config.RESULTS_DIR) as results_temp:
            temperature_temp = Path(output_temp) / TEMPERATURE_FILE.name
            gcs_temp = Path(output_temp) / GCS_FILE.name
            report_temp = Path(results_temp) / REPORT_FILE.name
            success_temp = Path(results_temp) / SUCCESS_FILE.name
            extraction = extract_measurements(source, temperature_temp, gcs_temp, expected_inventory)
            verify_dependencies(dependencies, full_checksum=False)
            print("Verifying temperature Parquet content")
            temperature_verification = verify_parquet(temperature_temp, extraction["temperature_fingerprints"], TEMPERATURE_LABELS)
            print("Verifying GCS Parquet content")
            gcs_verification = verify_parquet(gcs_temp, extraction["gcs_fingerprints"], GCS_LABELS)
            temperature_snapshot = capture_artifact(temperature_temp)
            gcs_snapshot = capture_artifact(gcs_temp)
            report = {"report_version": 1, "source": source_snapshot, "dependencies": dependencies, "python_csv_inventory_independently_verified": True, "independent_row_count_verified": True, "all_label_counts_verified": True, "total_source_rows": extraction["total_rows"], "unique_label_combinations": extraction["unique_label_combinations"], "temperature_rows": extraction["temperature_rows"], "gcs_rows": extraction["gcs_rows"], "unselected_rows": extraction["unselected_rows"], "output_schema": [{"name": field.name, "type": str(field.type), "nullable": field.nullable} for field in SCHEMA], "temperature_output": {"path": str(TEMPERATURE_FILE), "sha256": temperature_snapshot["sha256"], "size_bytes": temperature_snapshot["identity"]["size_bytes"], "verification": temperature_verification, "row_group_fingerprints": extraction["temperature_fingerprints"]}, "gcs_output": {"path": str(GCS_FILE), "sha256": gcs_snapshot["sha256"], "size_bytes": gcs_snapshot["identity"]["size_bytes"], "verification": gcs_verification, "row_group_fingerprints": extraction["gcs_fingerprints"]}, "pyarrow_version": pa.__version__, "csv_block_size_bytes": BLOCK_SIZE, "compression": "zstd", "raw_strings_preserved": True, "cohort_filter_applied": False, "temporal_filter_applied": False, "temperature_conversion_applied": False, "gcs_mapping_applied": False, "outcomes_accessed": False, "measurement_mapping_finalized": False, "elapsed_seconds_before_publication": time.perf_counter() - start}
            write_json(report_temp, report)
            report_snapshot = capture_artifact(report_temp)
            manifest_entries = [(TEMPERATURE_FILE, temperature_snapshot["sha256"]), (GCS_FILE, gcs_snapshot["sha256"]), (REPORT_FILE, report_snapshot["sha256"])]
            with success_temp.open("w", encoding="utf-8") as file:
                for path, checksum in manifest_entries:
                    file.write(f"{checksum}  {path.relative_to(ROOT)}\n")
                file.flush()
                os.fsync(file.fileno())
            pairs = [(temperature_temp, TEMPERATURE_FILE), (gcs_temp, GCS_FILE), (report_temp, REPORT_FILE), (success_temp, SUCCESS_FILE)]
            verify_artifact(temperature_snapshot)
            verify_artifact(gcs_snapshot)
            verify_artifact(report_snapshot)
            check_disk(OUTPUT_DIR)
            check_disk(config.RESULTS_DIR)
            publish_outputs(pairs, dependencies, source)
    print("Extraction publication: PASS")
    print(f"Total source rows: {extraction['total_rows']:,}")
    print(f"Temperature rows: {extraction['temperature_rows']:,}")
    print(f"GCS rows: {extraction['gcs_rows']:,}")
    print(f"Unselected rows: {extraction['unselected_rows']:,}")
    print(f"Temperature output: {TEMPERATURE_FILE}")
    print(f"GCS output: {GCS_FILE}")
    print(f"Extraction report: {REPORT_FILE}")
    print(f"Success manifest: {SUCCESS_FILE}")
    print(f"Total elapsed minutes: {(time.perf_counter() - start) / 60:.2f}")
def main():
    with LOCK_FILE.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run_extraction()
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
if __name__ == "__main__":
    main()