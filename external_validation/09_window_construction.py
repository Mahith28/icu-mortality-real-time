from pathlib import Path
import hashlib
import importlib
import json
import os
import shutil
import sys
import fcntl
import time
import duckdb
partitioning = None
screening = None
conflicts = None
aggregation = None
ROOT = Path(__file__).resolve().parent
INTERMEDIATE = ROOT / "intermediate"
RESULTS = ROOT / "results"
WINDOWS_DIR = INTERMEDIATE / "windows"
OUTPUT_FILE = WINDOWS_DIR / "five_minute_windows.parquet"
REPORT_FILE = RESULTS / "window_construction.json"
SUCCESS_FILE = RESULTS / "window_construction_success.txt"
COHORT_FILE = RESULTS / "cohort_labels_eligibility.parquet"
GIB = 1024 ** 3
MINIMUM_FREE_BYTES = 12 * GIB
PARTITION_COUNT = 32
EXPECTED_SOURCE_VITALS = {"periodic": ("Heart_Rate", "Respiratory_Rate", "SpO2"), "aperiodic": ("SBP", "DBP", "MAP"), "temperature": ("Temp",), "gcs": ("GCS_Eye", "GCS_Verbal", "GCS_Motor")}
SOURCES = {
    "periodic": (INTERMEDIATE / "vitals" / "vital_periodic.parquet", "patientunitstayid", 144308991, "8560998bbe2d7d6d11f76b31e38838873185698de126293544bd1ac54aea77a7"),
    "aperiodic": (INTERMEDIATE / "vitals" / "vital_aperiodic.parquet", "patientunitstayid", 21899215, "ea69e30b92e4d10aeecb9c236c1ddb5c578d56046329a9611f1fdfeb182e88ec"),
    "temperature": (INTERMEDIATE / "temperature" / "temperature_harmonized.parquet", "stay_id", 17163004, "a55f95ba4a3fe2f2046eb2030e6fcaa8f8ac8022056fa40e29a35851e3e1c4da"),
    "gcs": (INTERMEDIATE / "gcs" / "gcs_harmonized.parquet", "stay_id", 8111752, "ce4f04d870e70acbc76e186046db8c94f94c4e13be295d37dee611a3b18ad20f")
}
COHORT_HASH = "ebbee8e7369aa6b75af0a23ceba2045b7c834353bd6366c4bccb90c1337171e1"
MODULE_HASHES = {
    "09_window_partitioning.py": "a584af55d61b4b2eb46f72ce482509c7d2dffb6b6be5d8684b3a36cfeb166fcd",
    "09_window_screening.py": "a4d7b06382fafcfd333fb3eb308c87fa5bbbc814d3a62e2bbb85d6538621d0ba",
    "09_window_conflicts.py": "536a167680eb825de0da33a24bc1f75097223ca4e0acf4b676703ff513585f62",
    "09_window_aggregation.py": "6b092ea592c5d2470629bfd732953753779921c2991914cb4f95168d8c25f719"
}
def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
def verify_inputs():
    expected = {path: checksum for path, _, _, checksum in SOURCES.values()}
    expected[COHORT_FILE] = COHORT_HASH
    expected.update({ROOT / name: checksum for name, checksum in MODULE_HASHES.items()})
    verified = {}
    for path, checksum in expected.items():
        actual = sha256_file(path)
        if actual != checksum:
            raise RuntimeError(f"Checksum mismatch: {path}, expected={checksum}, actual={actual}")
        verified[str(path.relative_to(ROOT))] = actual
    return verified
def load_verified_modules():
    global partitioning, screening, conflicts, aggregation
    for name, expected in MODULE_HASHES.items():
        actual = sha256_file(ROOT / name)
        if actual != expected:
            raise RuntimeError(f"Module checksum mismatch: {name}")
    partitioning = importlib.import_module("09_window_partitioning")
    screening = importlib.import_module("09_window_screening")
    conflicts = importlib.import_module("09_window_conflicts")
    aggregation = importlib.import_module("09_window_aggregation")
def check_disk(path, minimum_bytes):
    available = shutil.disk_usage(path).free
    if available < minimum_bytes:
        raise RuntimeError(f"Insufficient disk space: available={available / GIB:.2f} GiB, required={minimum_bytes / GIB:.2f} GiB")
    return available
def configure_connection(connection, spill_dir):
    spill_dir.mkdir(parents=True, exist_ok=True)
    connection.execute("SET memory_limit = '6GiB'").fetchall()
    connection.execute("SET threads = 2").fetchall()
    connection.execute("SET preserve_insertion_order = false").fetchall()
    connection.execute("SET temp_directory = ?", [str(spill_dir)]).fetchall()
    connection.execute("SET max_temp_directory_size = '8GiB'").fetchall()
def partition_inputs(connection, work_dir):
    reports = {}
    for name, (path, stay_column, expected_rows, _) in SOURCES.items():
        check_disk(work_dir, 5 * GIB + 2 * path.stat().st_size)
        print(f"Partitioning {name}", flush=True)
        report = partitioning.partition_source(connection, path, work_dir / name, stay_column)
        if report["input_rows"] != expected_rows or report["output_rows"] != expected_rows or sum(report["partition_counts"].values()) != expected_rows:
            raise RuntimeError(f"Source partition count mismatch: {name}")
        if report["invalid_partitions"] or not report["content_fingerprint_verified"]:
            raise RuntimeError(f"Source partition verification failed: {name}")
        if any(key < 0 or key >= PARTITION_COUNT for key in report["partition_counts"]):
            raise RuntimeError(f"Invalid partition identifiers: {name}")
        reports[name] = report
        print(f"Partitioned {name}: {expected_rows:,} rows", flush=True)
    return reports
def create_partition_views(connection, work_dir, partition_id, partition_reports):
    counts = {}
    for name, (path, stay_column, _, _) in SOURCES.items():
        files = sorted((work_dir / name / f"partition_id={partition_id}").glob("*.parquet"))
        expected = partition_reports[name]["partition_counts"].get(partition_id, 0)
        if files:
            relation = connection.read_parquet([str(file) for file in files], hive_partitioning=False)
        else:
            if expected:
                raise RuntimeError(f"Missing partition files: {name}, partition={partition_id}")
            relation = connection.read_parquet(str(path)).limit(0)
        relation.create_view(f"{name}_input", replace=True)
        rows, invalid = connection.execute(f"SELECT COUNT(*), COUNT(*) FILTER (WHERE {stay_column} IS NULL OR {stay_column} <= 0 OR {stay_column} % {PARTITION_COUNT} != ?) FROM {name}_input", [partition_id]).fetchall()[0]
        if rows != expected or invalid:
            raise RuntimeError(f"Partition input mismatch: {name}, partition={partition_id}, rows={rows}, expected={expected}, invalid={invalid}")
        counts[name] = int(rows)
    return counts
def verify_source_accounting(counts, report):
    actual = {}
    for row in report["details"]:
        if row["rows"] == 0:
            continue
        key = (row["source"], row["vital_sign"])
        actual[key] = actual.get(key, 0) + row["rows"]
    expected = {(name, vital): counts[name] for name, vitals in EXPECTED_SOURCE_VITALS.items() for vital in vitals if name != "gcs" and counts[name]}
    actual_non_gcs = {key: count for key, count in actual.items() if key[0] != "gcs"}
    if actual_non_gcs != expected:
        raise RuntimeError("Source-specific screening accounting mismatch")
    if sum(count for key, count in actual.items() if key[0] == "gcs") != counts["gcs"]:
        raise RuntimeError("GCS screening accounting mismatch")
    if any(key[1] not in EXPECTED_SOURCE_VITALS["gcs"] for key in actual if key[0] == "gcs"):
        raise RuntimeError("Unknown GCS component in screening report")
def cleanup_partition(connection):
    for table in ("aggregated_windows", "vital_aggregates", "resolved_observations", "observation_conflict_groups", "screened_observations"):
        connection.execute(f"DROP TABLE IF EXISTS {table}").fetchall()
    for view in ("screening_inventory", "unified_observations", "periodic_input", "aperiodic_input", "temperature_input", "gcs_input"):
        connection.execute(f"DROP VIEW IF EXISTS {view}").fetchall()
def process_partition(connection, work_dir, partition_id, partition_reports):
    started = time.monotonic()
    timings = {}
    try:
        stage = time.monotonic()
        counts = create_partition_views(connection, work_dir, partition_id, partition_reports)
        expected_observations = 3 * counts["periodic"] + 3 * counts["aperiodic"] + counts["temperature"] + counts["gcs"]
        timings["input_seconds"] = time.monotonic() - stage
        stage = time.monotonic()
        screening_report = screening.screen_partition(connection)
        verify_source_accounting(counts, screening_report)
        timings["screening_seconds"] = time.monotonic() - stage
        if screening_report["total_observations"] != expected_observations:
            raise RuntimeError(f"Screening source accounting mismatch: partition={partition_id}")
        stage = time.monotonic()
        conflict_report = conflicts.resolve_partition_conflicts(connection)
        timings["conflict_seconds"] = time.monotonic() - stage
        if conflict_report["input_observations"] != screening_report["accepted_observations"]:
            raise RuntimeError(f"Screening/conflict accounting mismatch: partition={partition_id}")
        connection.execute("DROP TABLE screened_observations").fetchall()
        connection.execute("DROP TABLE observation_conflict_groups").fetchall()
        stage = time.monotonic()
        aggregation_report = aggregation.aggregate_partition(connection)
        timings["aggregation_seconds"] = time.monotonic() - stage
        if aggregation_report["input_observations"] != conflict_report["resolved_observations"]:
            raise RuntimeError(f"Conflict/aggregation accounting mismatch: partition={partition_id}")
        connection.execute("DROP TABLE resolved_observations").fetchall()
        connection.execute("DROP TABLE vital_aggregates").fetchall()
        stage = time.monotonic()
        output = work_dir / "window_parts" / f"part_{partition_id:02d}.parquet"
        connection.execute("COPY (SELECT * FROM aggregated_windows ORDER BY stay_id, window_id) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(output)]).fetchall()
        actual = connection.read_parquet(str(output)).aggregate("COUNT(*)").fetchall()[0][0]
        if actual != aggregation_report["windows"]:
            raise RuntimeError(f"Partition window output mismatch: partition={partition_id}")
        timings["export_seconds"] = time.monotonic() - stage
        return {"stage_timings": timings, "partition_id": partition_id, "source_rows": counts, "expected_observations": expected_observations, "screening": screening_report, "conflicts": conflict_report, "aggregation": aggregation_report, "elapsed_seconds": time.monotonic() - started}
    finally:
        active_error = sys.exc_info()[0] is not None
        try:
            cleanup_partition(connection)
        except Exception as error:
            if not active_error:
                raise
            print(f"Partition cleanup failed: {error}", file=sys.stderr, flush=True)
def validate_final_output(connection, output, reports, allow_empty=False):
    connection.read_parquet(str(output)).create_view("final_windows", replace=True)
    try:
        expected_columns = ["stay_id", "window_id"] + [f"{vital}_{statistic}" for vital in aggregation.VITAL_SIGNS for statistic in aggregation.STATISTICS] + [f"{vital}_{metadata}" for vital in aggregation.VITAL_SIGNS for metadata in aggregation.METADATA]
        relation = connection.table("final_windows")
        if relation.columns != expected_columns:
            raise RuntimeError("Final window schema mismatch")
        if list(map(str, relation.types)) != ["BIGINT"] * 2 + ["DOUBLE"] * (len(aggregation.VITAL_SIGNS) * len(aggregation.STATISTICS)) + ["BIGINT"] * (len(aggregation.VITAL_SIGNS) * len(aggregation.METADATA)):
            raise RuntimeError("Final window type mismatch")
        rows, distinct_keys, stays = connection.execute("SELECT COUNT(*), COUNT(DISTINCT (stay_id, window_id)), COUNT(DISTINCT stay_id) FROM final_windows").fetchall()[0]
        expected_rows = sum(report["aggregation"]["windows"] for report in reports)
        expected_stays = sum(report["aggregation"]["stays"] for report in reports)
        if (rows == 0 and not allow_empty) or rows != expected_rows or rows != distinct_keys or stays != expected_stays:
            raise RuntimeError(f"Final window accounting mismatch: rows={rows}, expected={expected_rows}, distinct={distinct_keys}, stays={stays}, expected_stays={expected_stays}")
        # A window must close strictly before ICU discharge.
        invalid = connection.execute("SELECT COUNT(*) FROM final_windows w LEFT JOIN screening_eligible_cohort c ON w.stay_id = c.stay_id WHERE c.stay_id IS NULL OR c.discharge_offset IS NULL OR c.discharge_offset <= 0 OR w.window_id IS NULL OR w.window_id < 0 OR w.window_id >= (c.discharge_offset - 1) // 5").fetchall()[0][0]
        if invalid:
            raise RuntimeError(f"Invalid final window eligibility or timing: {invalid}")
        return {"windows": int(rows), "distinct_windows": int(distinct_keys), "stays": int(stays), "columns": len(relation.columns), "invalid_windows": int(invalid)}
    finally:
        connection.execute("DROP VIEW IF EXISTS final_windows").fetchall()
def logical_fingerprint(connection, files):
    relation = connection.read_parquet([str(file) for file in files], hive_partitioning=False)
    columns = ", ".join('"' + name.replace('"', '""') + '"' for name in relation.columns)
    relation.create_view("fingerprint_input", replace=True)
    try:
        rows, total, xor = connection.execute(f"SELECT COUNT(*), SUM(hash({columns})::HUGEINT), BIT_XOR(hash({columns})) FROM fingerprint_input").fetchall()[0]
        return {"rows": int(rows), "hash_sum": str(total or 0), "hash_xor": str(xor or 0)}
    finally:
        connection.execute("DROP VIEW IF EXISTS fingerprint_input").fetchall()
def summarize_reports(reports):
    total = sum(report["expected_observations"] for report in reports)
    accepted = sum(report["screening"]["accepted_observations"] for report in reports)
    rejected = sum(report["screening"]["rejected_observations"] for report in reports)
    excluded = sum(report["conflicts"]["excluded_conflict_observations"] for report in reports)
    resolved = sum(report["conflicts"]["resolved_observations"] for report in reports)
    aggregated = sum(report["aggregation"]["aggregated_observations"] for report in reports)
    if total != accepted + rejected or accepted != excluded + resolved or resolved != aggregated:
        raise RuntimeError("Global observation accounting mismatch")
    status_counts = {reason: sum(report["screening"]["status_counts"][reason] for report in reports) for reason in screening.REJECTION_REASONS}
    if sum(status_counts.values()) != total or status_counts["accepted"] != accepted:
        raise RuntimeError("Global screening status mismatch")
    return {"total_observations": total, "accepted_observations": accepted, "screening_rejected_observations": rejected, "conflict_excluded_observations": excluded, "resolved_observations": resolved, "aggregated_observations": aggregated, "screening_status_counts": status_counts}
def publish_outputs(pairs):
    published = []
    try:
        for source, destination in pairs:
            with source.open("rb") as handle:
                os.fsync(handle.fileno())
            os.link(source, destination)
            published.append(destination)
        for directory in {destination.parent for _, destination in pairs}:
            descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    except BaseException:
        for destination in reversed(published):
            try:
                destination.unlink()
            except OSError as error:
                print(f"Publication rollback failed: {destination}: {error}", file=sys.stderr, flush=True)
        raise
def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with temporary.open("w") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
def checkpoint_identity(verified):
    return {"input_hashes": verified, "driver_sha256": sha256_file(Path(__file__)), "duckdb_version": duckdb.__version__, "partition_count": PARTITION_COUNT}
def validate_checkpoint(connection, work_dir, partition_id, partition_reports, identity):
    output = work_dir / "window_parts" / f"part_{partition_id:02d}.parquet"
    metadata = output.with_suffix(".json")
    if not metadata.is_file():
        if output.exists():
            output.unlink()
        return None
    checkpoint = json.loads(metadata.read_text())
    if checkpoint["identity"] != identity or checkpoint["partition_id"] != partition_id:
        raise RuntimeError(f"Checkpoint identity mismatch: partition={partition_id}")
    if not output.is_file() or sha256_file(output) != checkpoint["output_sha256"]:
        raise RuntimeError(f"Checkpoint output checksum mismatch: partition={partition_id}")
    report = checkpoint["report"]
    expected_counts = {name: partition_reports[name]["partition_counts"].get(partition_id, 0) for name in SOURCES}
    if report["partition_id"] != partition_id or report["source_rows"] != expected_counts:
        raise RuntimeError(f"Checkpoint source accounting mismatch: partition={partition_id}")
    expected = 3 * expected_counts["periodic"] + 3 * expected_counts["aperiodic"] + expected_counts["temperature"] + expected_counts["gcs"]
    if report["expected_observations"] != expected or report["screening"]["total_observations"] != expected:
        raise RuntimeError(f"Checkpoint observation mismatch: partition={partition_id}")
    verify_source_accounting(expected_counts, report["screening"])
    summarize_reports([report])
    if report["conflicts"]["input_observations"] != report["screening"]["accepted_observations"] or report["aggregation"]["input_observations"] != report["conflicts"]["resolved_observations"]:
        raise RuntimeError(f"Checkpoint stage accounting mismatch: partition={partition_id}")
    if report["conflicts"]["remaining_conflicts"] != 0:
        raise RuntimeError(f"Checkpoint unresolved conflicts: partition={partition_id}")
    validate_final_output(connection, output, [report], allow_empty=True)
    invalid = connection.read_parquet(str(output)).filter(f"stay_id IS NULL OR stay_id % {PARTITION_COUNT} != {partition_id}").aggregate("COUNT(*)").fetchall()[0][0]
    if invalid:
        raise RuntimeError(f"Checkpoint partition assignment mismatch: partition={partition_id}")
    return report
def save_checkpoint(work_dir, partition_id, report, identity):
    output = work_dir / "window_parts" / f"part_{partition_id:02d}.parquet"
    with output.open("rb") as handle:
        os.fsync(handle.fileno())
    atomic_json(output.with_suffix(".json"), {"identity": identity, "partition_id": partition_id, "output_sha256": sha256_file(output), "report": report})
def main():
    started = time.monotonic()
    load_verified_modules()
    if partitioning.PARTITION_COUNT != PARTITION_COUNT:
        raise RuntimeError("Partition configuration mismatch")
    for path in (OUTPUT_FILE, REPORT_FILE, SUCCESS_FILE):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    WINDOWS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if os.stat(WINDOWS_DIR).st_dev != os.stat(RESULTS).st_dev:
        raise RuntimeError("WINDOWS_DIR and RESULTS must share a filesystem for hard-link publication")
    verified = verify_inputs()
    identity = checkpoint_identity(verified)
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    work_dir = WINDOWS_DIR / f".window_work_{identity_hash[:20]}"
    lock_path = WINDOWS_DIR / ".window_construction.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another window construction run holds the lock") from error
        for directory in sorted(WINDOWS_DIR.glob(".window_work_*")):
            if directory.is_dir() and directory != work_dir:
                print(f"Warning: stale working directory retained: {directory}", file=sys.stderr, flush=True)
        for path in (OUTPUT_FILE, REPORT_FILE, SUCCESS_FILE):
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)
        check_disk(WINDOWS_DIR, 5 * GIB if work_dir.exists() else MINIMUM_FREE_BYTES)
        work_dir.mkdir(exist_ok=True)
        (work_dir / "window_parts").mkdir(exist_ok=True)
        print("Input integrity: PASS", flush=True)
        print(f"Working directory: {work_dir}", flush=True)
        connection = duckdb.connect()
        try:
            configure_connection(connection, work_dir / "spill")
            cohort_report = screening.create_eligible_cohort(connection, COHORT_FILE)
            json.dumps(cohort_report, allow_nan=False)
            partition_metadata = work_dir / "partition_inventory.json"
            if partition_metadata.is_file():
                inventory = json.loads(partition_metadata.read_text())
                if inventory["identity"] != identity:
                    raise RuntimeError("Partition inventory identity mismatch")
                partition_reports = inventory["reports"]
                for report in partition_reports.values():
                    report["partition_counts"] = {int(key): int(value) for key, value in report["partition_counts"].items()}
            else:
                if any((work_dir / "window_parts").glob("*.json")):
                    raise RuntimeError("Completed checkpoints exist without partition inventory")
                for name in SOURCES:
                    directory = work_dir / name
                    if directory.exists():
                        shutil.rmtree(directory)
                partition_reports = partition_inputs(connection, work_dir)
                atomic_json(partition_metadata, {"identity": identity, "reports": partition_reports})
            json.dumps(partition_reports, allow_nan=False)
            reports = []
            for partition_id in range(PARTITION_COUNT):
                try:
                    report = validate_checkpoint(connection, work_dir, partition_id, partition_reports, identity)
                except Exception as error:
                    raise RuntimeError(f"Checkpoint validation failed for partition {partition_id}. Inspect {work_dir} before restarting from the original inputs: {error}") from error
                if report is None:
                    check_disk(work_dir, 5 * GIB)
                    report = process_partition(connection, work_dir, partition_id, partition_reports)
                    save_checkpoint(work_dir, partition_id, report, identity)
                    report = validate_checkpoint(connection, work_dir, partition_id, partition_reports, identity)
                    print(f"Partition {partition_id + 1}/{PARTITION_COUNT}: windows={report['aggregation']['windows']:,}, elapsed={report['elapsed_seconds']:.2f}s", flush=True)
                else:
                    print(f"Partition {partition_id + 1}/{PARTITION_COUNT}: verified checkpoint reused", flush=True)
                reports.append(report)
                for name in SOURCES:
                    directory = work_dir / name / f"partition_id={partition_id}"
                    if directory.exists():
                        shutil.rmtree(directory)
            summary = summarize_reports(reports)
            for name, (_, _, expected_rows, _) in SOURCES.items():
                actual = sum(report["source_rows"][name] for report in reports)
                if actual != expected_rows:
                    raise RuntimeError(f"Global source row mismatch: {name}")
            files = [work_dir / "window_parts" / f"part_{partition_id:02d}.parquet" for partition_id in range(PARTITION_COUNT)]
            if any(not file.is_file() for file in files):
                raise RuntimeError("Missing window partition outputs")
            staged_output = work_dir / "five_minute_windows.parquet"
            if staged_output.exists():
                staged_output.unlink()
            check_disk(work_dir, sum(file.stat().st_size for file in files) + 5 * GIB)
            expected_fingerprint = logical_fingerprint(connection, files)
            connection.read_parquet([str(file) for file in files], hive_partitioning=False).create_view("window_parts_input", replace=True)
            connection.execute("COPY window_parts_input TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(staged_output)]).fetchall()
            connection.execute("DROP VIEW window_parts_input").fetchall()
            final_report = validate_final_output(connection, staged_output, reports)
            output_fingerprint = logical_fingerprint(connection, [staged_output])
            if output_fingerprint != expected_fingerprint:
                raise RuntimeError("Final window logical fingerprint mismatch")
        finally:
            connection.close()
        if verify_inputs() != verified or checkpoint_identity(verified) != identity:
            raise RuntimeError("Input or driver integrity changed during execution")
        output_hash = sha256_file(staged_output)
        report = {"status": "PASS", "identity": identity, "input_hashes": verified, "cohort": cohort_report, "partitioning": partition_reports, "partitions": reports, "observation_summary": summary, "final_output": final_report, "logical_fingerprint": output_fingerprint, "output_sha256": output_hash, "output_bytes": staged_output.stat().st_size, "elapsed_seconds": time.monotonic() - started}
        staged_report = work_dir / "window_construction.json"
        atomic_json(staged_report, report)
        staged_success = work_dir / "window_construction_success.txt"
        staged_success.write_text(f"{output_hash}  {OUTPUT_FILE.relative_to(ROOT)}\n{sha256_file(staged_report)}  {REPORT_FILE.relative_to(ROOT)}\n")
        publish_outputs([(staged_output, OUTPUT_FILE), (staged_report, REPORT_FILE), (staged_success, SUCCESS_FILE)])
        try:
            shutil.rmtree(work_dir)
        except OSError as error:
            print(f"Warning: outputs published successfully, but working directory cleanup failed: {error}", file=sys.stderr, flush=True)
    print("Input integrity after execution: PASS", flush=True)
    print(f"Window construction completed: {final_report['windows']:,} windows across {final_report['stays']:,} stays", flush=True)
    print(f"Elapsed minutes: {(time.monotonic() - started) / 60:.2f}", flush=True)
if __name__ == "__main__":
    main()