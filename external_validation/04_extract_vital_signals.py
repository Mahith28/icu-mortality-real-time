import os
import json
import hashlib
import shutil
import time
import fcntl
import config
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from config import EXTERNAL_DIR, VITAL_PERIODIC_FILE, VITAL_APERIODIC_FILE, CHECKSUM_FILE, COHORT_STATIC_FILE, COHORT_LABELS_FILE, RESULTS_DIR, VITALS_DIR
CHUNK_SIZE = 500000
MIN_FREE_BYTES = 4 * 1024**3
MAX_BITMAP_BYTES = 512 * 1024**2
BITMAP_BLOCK_IDS = 2**20
EXPECTED_COHORT_ROWS = 199108
EXPECTED_ELIGIBLE_ROWS = 199013
EXPECTED_VALID_DISCHARGE = 197811
EXPECTED_INVALID_DISCHARGE = 1202
EXPECTED_ZERO_DISCHARGE = 1200
EXPECTED_NEGATIVE_DISCHARGE = 2
EXPECTED_MISSING_DISCHARGE = 0
EXPECTED_INFINITE_DISCHARGE = 0
SCREENING_WARNING_PERCENTAGE = 1.0
FAHRENHEIT_WARNING_PERCENTAGE = 0.01
TEMPERATURE_BINS = np.linspace(0, 150, 1501)
STATIC_FILE = RESULTS_DIR / "harmonized_static_features.parquet"
ELIGIBILITY_FILE = RESULTS_DIR / "static_feature_eligibility.parquet"
STATIC_REPORT = RESULTS_DIR / "static_harmonization_report.json"
PERIODIC_OUTPUT = VITALS_DIR / "vital_periodic.parquet"
APERIODIC_OUTPUT = VITALS_DIR / "vital_aperiodic.parquet"
REPORT_FILE = RESULTS_DIR / "vital_extraction_report.json"
SUCCESS_FILE = RESULTS_DIR / "vital_extraction_success.txt"
LOCK_FILE = RESULTS_DIR / "vital_extraction.lock"
PERIODIC_MAPPING = {"heartrate": "Heart_Rate", "respiration": "Respiratory_Rate", "temperature": "Temperature", "sao2": "SpO2"}
APERIODIC_MAPPING = {"noninvasivesystolic": "SBP", "noninvasivediastolic": "DBP", "noninvasivemean": "MAP"}
SCREENING_RANGES = {"Heart_Rate": (20, 300), "Respiratory_Rate": (1, 100), "Temperature": (25, 45), "SpO2": (20, 100), "SBP": (30, 300), "DBP": (10, 200), "MAP": (15, 250)}
FINAL_OUTPUTS = [PERIODIC_OUTPUT, APERIODIC_OUTPUT, REPORT_FILE, SUCCESS_FILE]
DATA_OUTPUTS = [PERIODIC_OUTPUT, APERIODIC_OUTPUT, REPORT_FILE]
TEMPORARY_FILES = {path: path.with_name(path.name + ".tmp") for path in FINAL_OUTPUTS}
BACKUP_FILES = {path: path.with_name(path.name + ".rollback") for path in FINAL_OUTPUTS}
LEGACY_TEMPORARY_FILES = [PERIODIC_OUTPUT.with_suffix(".tmp.parquet"), APERIODIC_OUTPUT.with_suffix(".tmp.parquet"), REPORT_FILE.with_suffix(".tmp.json"), SUCCESS_FILE.with_suffix(".tmp")]
class RecordIDTracker:
    def __init__(self, max_bytes=MAX_BITMAP_BYTES):
        self.blocks = {}
        self.max_bytes = max_bytes
        self.count = 0
        self.minimum = None
        self.maximum = None
    def update(self, identifiers):
        values = np.asarray(identifiers, dtype=np.int64)
        if len(values) == 0:
            return
        if (values < 0).any():
            raise RuntimeError("Negative source record identifier")
        unique = np.unique(values)
        if len(unique) != len(values):
            raise RuntimeError("Duplicate record identifiers within chunk")
        block_ids = unique // BITMAP_BLOCK_IDS
        boundaries = np.flatnonzero(np.diff(block_ids)) + 1
        for group in np.split(unique, boundaries):
            block_id = int(group[0] // BITMAP_BLOCK_IDS)
            if block_id not in self.blocks:
                projected = (len(self.blocks) + 1) * (BITMAP_BLOCK_IDS // 8)
                if projected > self.max_bytes:
                    raise RuntimeError(f"Record identifier bitmap memory limit exceeded: {projected} bytes required")
                self.blocks[block_id] = np.zeros(BITMAP_BLOCK_IDS // 8, dtype=np.uint8)
            bitmap = self.blocks[block_id]
            local_ids = group % BITMAP_BLOCK_IDS
            byte_indices = local_ids // 8
            bit_masks = np.left_shift(np.uint8(1), (local_ids % 8).astype(np.uint8))
            if np.any(np.bitwise_and(bitmap[byte_indices], bit_masks)):
                raise RuntimeError(f"Duplicate record identifiers across chunks: block {block_id}")
            starts = np.r_[0, np.flatnonzero(np.diff(byte_indices)) + 1]
            combined_masks = np.bitwise_or.reduceat(bit_masks, starts)
            bitmap[byte_indices[starts]] |= combined_masks
        minimum = int(unique[0])
        maximum = int(unique[-1])
        self.minimum = minimum if self.minimum is None else min(self.minimum, minimum)
        self.maximum = maximum if self.maximum is None else max(self.maximum, maximum)
        self.count += len(values)
    def summary(self):
        return {"unique_record_ids": self.count, "duplicate_record_ids": 0, "minimum_record_id": self.minimum, "maximum_record_id": self.maximum, "bitmap_bytes": len(self.blocks) * (BITMAP_BLOCK_IDS // 8), "uniqueness_verified": True}
class ContentFingerprint:
    def __init__(self, signals):
        self.signals = list(signals)
        self.columns = ["record_id", "patientunitstayid", "observationoffset"] + self.signals
        self.dtype = np.dtype([("record_id", "<i8"), ("patientunitstayid", "<i8"), ("observationoffset", "<i8")] + [(signal, "<u8") for signal in self.signals], align=False)
        self.digest = hashlib.sha256()
        self.digest.update(json.dumps({"version": 1, "columns": self.columns, "encoding": "little-endian-int64-and-float64-bits"}, separators=(",", ":")).encode("utf-8"))
        self.rows = 0
    def update(self, frame):
        records = np.empty(len(frame), dtype=self.dtype)
        for column in self.columns[:3]:
            records[column] = frame[column].to_numpy(dtype=np.int64)
        for signal in self.signals:
            values = np.array(frame[signal].to_numpy(dtype=np.float64), dtype="<f8", copy=True)
            bits = values.view("<u8")
            bits[np.isnan(values)] = np.uint64(0x7ff8000000000000)
            records[signal] = bits
        self.digest.update(records.tobytes(order="C"))
        self.rows += len(frame)
    def summary(self):
        return {"algorithm": "sha256", "encoding_version": 1, "rows": self.rows, "sha256": self.digest.hexdigest()}
def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
def file_identity(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns, "inode": stat.st_ino, "device": stat.st_dev}
def fsync_file(path):
    with path.open("rb") as file:
        os.fsync(file.fileno())
def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
def official_checksum(path):
    matches = []
    for line in CHECKSUM_FILE.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        filename = parts[1].lstrip("*").strip().split("/")[-1]
        if filename == path.name:
            matches.append(parts[0].lower())
    if len(matches) != 1 or len(matches[0]) != 64 or any(character not in "0123456789abcdef" for character in matches[0]):
        raise RuntimeError(f"Invalid official checksum entry: {path.name}")
    return matches[0]
def verify_raw_file(path):
    before = file_identity(path)
    expected = official_checksum(path)
    actual = sha256_file(path)
    if actual != expected or file_identity(path) != before:
        raise RuntimeError(f"Raw source verification failed: {path.name}")
    print(f"Official checksum verified: {path.name}")
    return {"sha256": actual, "identity": before}
def manifest_key(path, base_directory=None):
    return path.name if base_directory is None else path.resolve().relative_to(base_directory.resolve()).as_posix()
def verify_manifest(manifest_path, paths, base_directory=None):
    entries = [line.rsplit(maxsplit=1) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(entries) != len(paths) or any(len(entry) != 2 for entry in entries):
        raise RuntimeError(f"Invalid success manifest: {manifest_path.name}")
    manifest = dict(entries)
    expected_paths = {manifest_key(path, base_directory): path for path in paths}
    if len(manifest) != len(entries) or len(expected_paths) != len(paths) or set(manifest) != set(expected_paths):
        raise RuntimeError(f"Unexpected success manifest entries: {manifest_path.name}")
    for name, path in expected_paths.items():
        expected = manifest[name]
        if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
            raise RuntimeError(f"Invalid checksum: {name}")
        if sha256_file(path) != expected:
            raise RuntimeError(f"Checksum mismatch: {name}")
        print(f"Checksum verified: {name}")
    return manifest
def verify_dependencies():
    cohort = verify_manifest(RESULTS_DIR / "cohort_success.txt", [COHORT_STATIC_FILE, COHORT_LABELS_FILE])
    static = verify_manifest(RESULTS_DIR / "static_harmonization_success.txt", [STATIC_FILE, ELIGIBILITY_FILE, STATIC_REPORT])
    return {"cohort": cohort, "static": static}
def check_disk_space():
    available = min(shutil.disk_usage(VITALS_DIR).free, shutil.disk_usage(RESULTS_DIR).free)
    if available < MIN_FREE_BYTES:
        raise RuntimeError(f"Insufficient disk space: {available / 1024**3:.2f} GiB available")
    return available
def prepare_output_paths():
    paths = {}
    for path in FINAL_OUTPUTS:
        relative = manifest_key(path, EXTERNAL_DIR)
        if "\n" in relative or "\r" in relative:
            raise RuntimeError(f"Invalid output path: {relative}")
        paths[path] = relative
    if len(set(paths.values())) != len(FINAL_OUTPUTS):
        raise RuntimeError("Duplicate output paths")
    unresolved = [str(path) for path in BACKUP_FILES.values() if path.exists()]
    if unresolved:
        raise RuntimeError(f"Unresolved publication backups: {unresolved}. Do not delete or blindly restore them. Verify the current and backup manifests before manual recovery.")
    return paths
def inspect_previous_outputs():
    if not SUCCESS_FILE.exists():
        if any(path.exists() for path in DATA_OUTPUTS):
            print("WARNING: Previous outputs have no success manifest and will be replaced only after successful extraction")
        return False
    try:
        verify_manifest(SUCCESS_FILE, DATA_OUTPUTS, EXTERNAL_DIR)
        print("Previous verified extraction will be preserved until publication")
        return True
    except (OSError, RuntimeError, ValueError) as error:
        print(f"WARNING: Previous extraction is unverified: {error}")
        print("Previous outputs will be replaced only after successful extraction")
        return False
def cleanup_temporary_files():
    for path in set(TEMPORARY_FILES.values()) | set(LEGACY_TEMPORARY_FILES):
        if path.exists():
            print(f"Removing known temporary file: {path}")
            path.unlink()
def load_cohort():
    eligibility = pd.read_parquet(ELIGIBILITY_FILE, columns=["patientunitstayid", "static_eligible"])
    timing = pd.read_parquet(COHORT_LABELS_FILE, columns=["patientunitstayid", "unitdischargeoffset"])
    static_ids = pd.read_parquet(STATIC_FILE, columns=["patientunitstayid"])
    for name, frame in [("eligibility", eligibility), ("timing", timing), ("static", static_ids)]:
        if frame["patientunitstayid"].isna().any() or frame["patientunitstayid"].duplicated().any() or not pd.api.types.is_integer_dtype(frame["patientunitstayid"]):
            raise RuntimeError(f"Invalid stay identifiers: {name}")
    if len(eligibility) != EXPECTED_COHORT_ROWS or len(timing) != EXPECTED_COHORT_ROWS:
        raise RuntimeError("Unexpected cohort size")
    if eligibility["static_eligible"].isna().any() or not pd.api.types.is_bool_dtype(eligibility["static_eligible"]):
        raise RuntimeError("Invalid static eligibility flags")
    if set(eligibility["patientunitstayid"]) != set(timing["patientunitstayid"]):
        raise RuntimeError("Eligibility and timing stay identifiers differ")
    eligible_ids = eligibility.loc[eligibility["static_eligible"], "patientunitstayid"]
    if len(eligible_ids) != EXPECTED_ELIGIBLE_ROWS or len(static_ids) != EXPECTED_ELIGIBLE_ROWS:
        raise RuntimeError("Unexpected static eligible cohort size")
    if set(eligible_ids) != set(static_ids["patientunitstayid"]):
        raise RuntimeError("Static feature and eligibility stay identifiers differ")
    timing["unitdischargeoffset"] = pd.to_numeric(timing["unitdischargeoffset"], errors="raise")
    discharge = timing.set_index("patientunitstayid")["unitdischargeoffset"]
    offsets = discharge.reindex(eligible_ids.to_numpy()).to_numpy(dtype=np.float64, na_value=np.nan)
    valid = np.isfinite(offsets) & (offsets > 0)
    statistics = {"valid": int(valid.sum()), "invalid": int((~valid).sum()), "zero": int((offsets == 0).sum()), "negative": int((np.isfinite(offsets) & (offsets < 0)).sum()), "missing": int(np.isnan(offsets).sum()), "infinite": int(np.isinf(offsets).sum())}
    expected = {"valid": EXPECTED_VALID_DISCHARGE, "invalid": EXPECTED_INVALID_DISCHARGE, "zero": EXPECTED_ZERO_DISCHARGE, "negative": EXPECTED_NEGATIVE_DISCHARGE, "missing": EXPECTED_MISSING_DISCHARGE, "infinite": EXPECTED_INFINITE_DISCHARGE}
    if statistics != expected:
        raise RuntimeError(f"Unexpected discharge eligibility counts: {statistics}")
    statistics["minimum_valid_offset"] = float(offsets[valid].min())
    statistics["maximum_valid_offset"] = float(offsets[valid].max())
    statistics["median_valid_offset"] = float(np.median(offsets[valid]))
    statistics["mean_valid_offset"] = float(offsets[valid].mean())
    statistics["valid_offsets_above_30_days"] = int((offsets[valid] > 30 * 1440).sum())
    statistics["valid_offsets_above_90_days"] = int((offsets[valid] > 90 * 1440).sum())
    print(f"Source cohort: {len(eligibility)}")
    print(f"Static eligible stays: {len(eligible_ids)}")
    print(f"Eligible stays with valid discharge offset: {statistics['valid']}")
    print(f"Eligible stays with invalid discharge offset: {statistics['invalid']}")
    print("Exact discharge eligibility verification: PASS")
    return pd.Index(eligibility["patientunitstayid"]), pd.Index(eligible_ids), discharge, statistics
def initialize_counts():
    return {"raw_rows": 0, "outside_cohort": 0, "static_ineligible": 0, "invalid_discharge_offset": 0, "missing_observationoffset": 0, "pre_admission": 0, "at_discharge": 0, "post_discharge": 0, "all_signals_missing": 0, "retained_rows": 0}
def filter_chunk(chunk, record_column, mapping, cohort_ids, eligible_ids, discharge, counts):
    counts["raw_rows"] += len(chunk)
    if chunk[record_column].isna().any() or chunk["patientunitstayid"].isna().any():
        raise RuntimeError("Missing source identifiers")
    for column in mapping:
        if np.isinf(chunk[column].to_numpy(dtype=np.float64)).any():
            raise RuntimeError(f"Infinite raw physiological measurement: {column}")
    in_cohort = chunk["patientunitstayid"].isin(cohort_ids)
    counts["outside_cohort"] += int((~in_cohort).sum())
    chunk = chunk.loc[in_cohort].copy()
    is_eligible = chunk["patientunitstayid"].isin(eligible_ids)
    counts["static_ineligible"] += int((~is_eligible).sum())
    chunk = chunk.loc[is_eligible].copy()
    end_offset = chunk["patientunitstayid"].map(discharge)
    end_values = end_offset.to_numpy(dtype=np.float64, na_value=np.nan)
    valid_end = np.isfinite(end_values) & (end_values > 0)
    counts["invalid_discharge_offset"] += int((~valid_end).sum())
    chunk = chunk.loc[valid_end].copy()
    end_offset = end_offset.loc[valid_end]
    valid_offset = chunk["observationoffset"].notna()
    counts["missing_observationoffset"] += int((~valid_offset).sum())
    chunk = chunk.loc[valid_offset].copy()
    end_offset = end_offset.loc[valid_offset]
    offset = chunk["observationoffset"].to_numpy(dtype=np.int64)
    end_values = end_offset.to_numpy(dtype=np.float64)
    pre_admission = offset < 0
    at_discharge = offset == end_values
    post_discharge = offset > end_values
    within_stay = (offset >= 0) & (offset < end_values)
    if not np.all(pre_admission.astype(np.int8) + at_discharge.astype(np.int8) + post_discharge.astype(np.int8) + within_stay.astype(np.int8) == 1):
        raise RuntimeError("Temporal exclusion masks are not mutually exclusive")
    counts["pre_admission"] += int(pre_admission.sum())
    counts["at_discharge"] += int(at_discharge.sum())
    counts["post_discharge"] += int(post_discharge.sum())
    chunk = chunk.loc[within_stay].copy()
    has_signal = chunk[list(mapping)].notna().any(axis=1)
    counts["all_signals_missing"] += int((~has_signal).sum())
    chunk = chunk.loc[has_signal].rename(columns={record_column: "record_id", **mapping})
    output_columns = ["record_id", "patientunitstayid", "observationoffset"] + list(mapping.values())
    chunk = chunk[output_columns]
    counts["retained_rows"] += len(chunk)
    return chunk
def initialize_signal_statistics(mapping):
    return {signal: {"nonmissing": 0, "missing": 0, "minimum": None, "maximum": None, "below_screening_range": 0, "above_screening_range": 0, "zero_count": 0, "negative_count": 0, "mean": 0.0, "m2": 0.0, **({"below_50_count": 0, "below_70_count": 0} if signal == "SpO2" else {})} for signal in mapping.values()}
def initialize_temperature_statistics():
    return {"histogram": np.zeros(len(TEMPERATURE_BINS) - 1, dtype=np.int64), "below_histogram": 0, "above_histogram": 0, "celsius_scale_count": 0, "fahrenheit_scale_count": 0, "nonmissing": 0}
def update_temperature_statistics(values, statistics):
    present = values[~np.isnan(values)]
    if len(present) == 0:
        return
    statistics["histogram"] += np.histogram(present, bins=TEMPERATURE_BINS)[0]
    statistics["below_histogram"] += int((present < TEMPERATURE_BINS[0]).sum())
    statistics["above_histogram"] += int((present > TEMPERATURE_BINS[-1]).sum())
    statistics["celsius_scale_count"] += int(((present >= 25) & (present <= 45)).sum())
    statistics["fahrenheit_scale_count"] += int(((present >= 77) & (present <= 113)).sum())
    statistics["nonmissing"] += len(present)
def update_signal_statistics(frame, statistics, temperature_statistics=None):
    for signal, stats in statistics.items():
        values = frame[signal].to_numpy(dtype=np.float64)
        if np.isinf(values).any():
            raise RuntimeError(f"Infinite physiological measurement: {signal}")
        present = values[~np.isnan(values)]
        previous_count = stats["nonmissing"]
        count = len(present)
        stats["nonmissing"] += count
        stats["missing"] += len(values) - count
        if count == 0:
            continue
        minimum = float(present.min())
        maximum = float(present.max())
        lower, upper = SCREENING_RANGES[signal]
        stats["minimum"] = minimum if stats["minimum"] is None else min(stats["minimum"], minimum)
        stats["maximum"] = maximum if stats["maximum"] is None else max(stats["maximum"], maximum)
        stats["below_screening_range"] += int((present < lower).sum())
        stats["above_screening_range"] += int((present > upper).sum())
        stats["zero_count"] += int((present == 0).sum())
        stats["negative_count"] += int((present < 0).sum())
        if signal == "SpO2":
            stats["below_50_count"] += int((present < 50).sum())
            stats["below_70_count"] += int((present < 70).sum())
        batch_mean = float(present.mean(dtype=np.float64))
        batch_m2 = float(np.square(present - batch_mean).sum(dtype=np.float64))
        total_count = previous_count + count
        delta = batch_mean - stats["mean"]
        stats["mean"] += delta * count / total_count
        stats["m2"] += batch_m2 + delta**2 * previous_count * count / total_count
        if not np.isfinite(stats["mean"]) or not np.isfinite(stats["m2"]):
            raise RuntimeError(f"Nonfinite accumulated statistics: {signal}")
        if signal == "Temperature" and temperature_statistics is not None:
            update_temperature_statistics(values, temperature_statistics)
def finalize_temperature_statistics(statistics):
    count = statistics["nonmissing"]
    histogram = statistics["histogram"]
    if count == 0:
        raise RuntimeError("No temperature measurements retained")
    if int(histogram.sum()) + statistics["below_histogram"] + statistics["above_histogram"] != count:
        raise RuntimeError("Temperature histogram accounting mismatch")
    cumulative = np.cumsum(histogram) + statistics["below_histogram"]
    quantiles = {}
    for quantile in [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]:
        rank = max(1, int(np.ceil(quantile * count)))
        if rank <= statistics["below_histogram"] or rank > int(cumulative[-1]):
            quantiles[str(quantile)] = None
        else:
            index = int(np.searchsorted(cumulative, rank, side="left"))
            quantiles[str(quantile)] = float((TEMPERATURE_BINS[index] + TEMPERATURE_BINS[index + 1]) / 2)
    return {"nonmissing": count, "histogram_bin_width": 0.1, "histogram_edges": TEMPERATURE_BINS.tolist(), "histogram_counts": histogram.tolist(), "below_histogram": statistics["below_histogram"], "above_histogram": statistics["above_histogram"], "approximate_quantiles": quantiles, "celsius_scale_count": statistics["celsius_scale_count"], "celsius_scale_percentage": statistics["celsius_scale_count"] * 100.0 / count, "fahrenheit_scale_count": statistics["fahrenheit_scale_count"], "fahrenheit_scale_percentage": statistics["fahrenheit_scale_count"] * 100.0 / count, "quantile_method": "Histogram-based approximate empirical quantiles using bin midpoints"}
def finalize_signal_statistics(statistics, signal_stays, retained_rows, eligible_count, valid_discharge_count):
    warnings = []
    for signal, stats in statistics.items():
        if stats["nonmissing"] + stats["missing"] != retained_rows:
            raise RuntimeError(f"Signal accounting mismatch: {signal}")
        if stats["nonmissing"] == 0:
            raise RuntimeError(f"No retained measurements: {signal}")
        count = stats["nonmissing"]
        stats["population_standard_deviation"] = float(np.sqrt(max(0.0, stats["m2"] / count)))
        stats["missing_percentage"] = stats["missing"] * 100.0 / retained_rows
        stats["outside_screening_range_percentage"] = (stats["below_screening_range"] + stats["above_screening_range"]) * 100.0 / count
        stats["observed_stays"] = len(signal_stays[signal])
        stats["eligible_stay_coverage_percentage"] = len(signal_stays[signal]) * 100.0 / eligible_count
        stats["valid_discharge_stay_coverage_percentage"] = len(signal_stays[signal]) * 100.0 / valid_discharge_count
        if signal == "SpO2":
            stats["below_50_percentage"] = stats["below_50_count"] * 100.0 / count
            stats["below_70_percentage"] = stats["below_70_count"] * 100.0 / count
        if stats["outside_screening_range_percentage"] >= SCREENING_WARNING_PERCENTAGE:
            warning = f"High outside-screening-range representation: {signal}: {stats['outside_screening_range_percentage']:.6f}%"
            warnings.append(warning)
            print(f"WARNING: {warning}")
    return warnings
def temperature_review_reasons(temperature_report, signal_statistics):
    reasons = []
    median = temperature_report["approximate_quantiles"]["0.5"]
    if median is None or not 25 <= median <= 45:
        reasons.append(f"Temperature median inconsistent with expected Celsius scale: {median}")
    if temperature_report["fahrenheit_scale_percentage"] >= FAHRENHEIT_WARNING_PERCENTAGE:
        reasons.append(f"Potential Fahrenheit-scale representation: {temperature_report['fahrenheit_scale_percentage']:.6f}%")
    if signal_statistics["outside_screening_range_percentage"] >= SCREENING_WARNING_PERCENTAGE:
        reasons.append(f"Temperature outside screening range: {signal_statistics['outside_screening_range_percentage']:.6f}%")
    return reasons
def output_schema(mapping):
    return pa.schema([pa.field("record_id", pa.int64(), nullable=False), pa.field("patientunitstayid", pa.int64(), nullable=False), pa.field("observationoffset", pa.int64(), nullable=False)] + [pa.field(signal, pa.float64()) for signal in mapping.values()])
def extract_source(path, record_column, mapping, output_path, cohort_ids, eligible_ids, discharge, source_identity, valid_discharge_count):
    start_time = time.monotonic()
    temporary = TEMPORARY_FILES[output_path]
    input_columns = [record_column, "patientunitstayid", "observationoffset"] + list(mapping)
    dtypes = {record_column: "Int64", "patientunitstayid": "Int64", "observationoffset": "Int64", **{column: "float64" for column in mapping}}
    schema = output_schema(mapping)
    counts = initialize_counts()
    statistics = initialize_signal_statistics(mapping)
    temperature_statistics = initialize_temperature_statistics() if "Temperature" in mapping.values() else None
    record_tracker = RecordIDTracker()
    fingerprint = ContentFingerprint(mapping.values())
    observed_stays = set()
    signal_stays = {signal: set() for signal in mapping.values()}
    chunks = 0
    if file_identity(path) != source_identity:
        raise RuntimeError(f"Raw source changed before extraction: {path.name}")
    print(f"Extracting: {path.name}")
    with pq.ParquetWriter(temporary, schema, compression="snappy", use_dictionary=True, write_statistics=True) as writer:
        with pd.read_csv(path, usecols=input_columns, dtype=dtypes, chunksize=CHUNK_SIZE, compression="gzip", on_bad_lines="error", float_precision="round_trip") as reader:
            for chunk in reader:
                chunks += 1
                if chunk[record_column].isna().any():
                    raise RuntimeError(f"Missing record identifier: {path.name}, chunk {chunks}")
                record_tracker.update(chunk[record_column].to_numpy(dtype=np.int64))
                chunk = filter_chunk(chunk, record_column, mapping, cohort_ids, eligible_ids, discharge, counts)
                if len(chunk):
                    update_signal_statistics(chunk, statistics, temperature_statistics)
                    fingerprint.update(chunk)
                    observed_stays.update(chunk["patientunitstayid"].unique().tolist())
                    for signal in mapping.values():
                        signal_stays[signal].update(chunk.loc[chunk[signal].notna(), "patientunitstayid"].unique().tolist())
                    table = pa.Table.from_pandas(chunk, schema=schema, preserve_index=False, safe=True)
                    check_disk_space()
                    writer.write_table(table, row_group_size=CHUNK_SIZE)
                if chunks % 10 == 0:
                    available = check_disk_space()
                    print(f"{path.name}: chunks={chunks}, raw_rows={counts['raw_rows']:,}, retained_rows={counts['retained_rows']:,}, bitmap_mib={record_tracker.summary()['bitmap_bytes'] / 1024**2:.2f}, free_disk={available / 1024**3:.2f} GiB, elapsed={(time.monotonic() - start_time) / 60:.2f} min")
    fsync_file(temporary)
    check_disk_space()
    if file_identity(path) != source_identity:
        raise RuntimeError(f"Raw source changed during extraction: {path.name}")
    if sum(value for key, value in counts.items() if key != "raw_rows") != counts["raw_rows"]:
        raise RuntimeError(f"Source row accounting mismatch: {path.name}")
    if record_tracker.count != counts["raw_rows"]:
        raise RuntimeError(f"Source identifier accounting mismatch: {path.name}")
    if counts["retained_rows"] == 0 or fingerprint.rows != counts["retained_rows"]:
        raise RuntimeError(f"Invalid retained observation count: {path.name}")
    identifier_statistics = record_tracker.summary()
    del record_tracker
    warnings = finalize_signal_statistics(statistics, signal_stays, counts["retained_rows"], len(eligible_ids), valid_discharge_count)
    temperature_report = finalize_temperature_statistics(temperature_statistics) if temperature_statistics is not None else None
    review_reasons = temperature_review_reasons(temperature_report, statistics["Temperature"]) if temperature_report is not None else []
    for reason in review_reasons:
        print(f"WARNING: {reason}")
    warnings.extend(reason for reason in review_reasons if reason not in warnings)
    parquet = pq.ParquetFile(temporary)
    try:
        if parquet.metadata.num_rows != counts["retained_rows"] or not parquet.schema_arrow.equals(schema, check_metadata=False):
            raise RuntimeError(f"Parquet metadata verification failed: {path.name}")
        row_groups = parquet.metadata.num_row_groups
    finally:
        parquet.close()
    print(f"Global raw record identifier uniqueness: PASS: {path.name}")
    print(f"Extraction row accounting: PASS: {path.name}")
    report = {"source": str(path), "chunks": chunks, "counts": counts, "record_identifier_statistics": identifier_statistics, "content_fingerprint": fingerprint.summary(), "observed_stays": len(observed_stays), "eligible_stay_coverage_percentage": len(observed_stays) * 100.0 / len(eligible_ids), "valid_discharge_stay_coverage_percentage": len(observed_stays) * 100.0 / valid_discharge_count, "signal_statistics": statistics, "temperature_distribution": temperature_report, "temperature_review_reasons": review_reasons, "warnings": warnings, "parquet_row_groups": row_groups, "output_size_bytes": temporary.stat().st_size, "elapsed_seconds": time.monotonic() - start_time}
    return temporary, report, observed_stays, signal_stays
def verify_parquet(path, report, mapping, eligible_ids, discharge, expected_signal_stays):
    statistics = initialize_signal_statistics(mapping)
    temperature_statistics = initialize_temperature_statistics() if "Temperature" in mapping.values() else None
    record_tracker = RecordIDTracker()
    fingerprint = ContentFingerprint(mapping.values())
    observed_stays = set()
    signal_stays = {signal: set() for signal in mapping.values()}
    rows = 0
    parquet = pq.ParquetFile(path)
    try:
        if not parquet.schema_arrow.equals(output_schema(mapping), check_metadata=False):
            raise RuntimeError(f"Output schema mismatch: {path.name}")
        for batch in parquet.iter_batches(batch_size=CHUNK_SIZE):
            frame = batch.to_pandas()
            rows += len(frame)
            if frame[["record_id", "patientunitstayid", "observationoffset"]].isna().any().any():
                raise RuntimeError(f"Null output identifiers: {path.name}")
            record_tracker.update(frame["record_id"].to_numpy(dtype=np.int64))
            fingerprint.update(frame)
            if not frame["patientunitstayid"].isin(eligible_ids).all():
                raise RuntimeError(f"Ineligible output stay: {path.name}")
            end = frame["patientunitstayid"].map(discharge).to_numpy(dtype=np.float64, na_value=np.nan)
            offset = frame["observationoffset"].to_numpy(dtype=np.int64)
            if not np.all(np.isfinite(end) & (end > 0) & (offset >= 0) & (offset < end)):
                raise RuntimeError(f"Invalid output temporal boundary: {path.name}")
            if not frame[list(mapping.values())].notna().any(axis=1).all():
                raise RuntimeError(f"Entirely missing output signal row: {path.name}")
            update_signal_statistics(frame, statistics, temperature_statistics)
            observed_stays.update(frame["patientunitstayid"].unique().tolist())
            for signal in mapping.values():
                signal_stays[signal].update(frame.loc[frame[signal].notna(), "patientunitstayid"].unique().tolist())
    finally:
        parquet.close()
    if rows != report["counts"]["retained_rows"] or len(observed_stays) != report["observed_stays"]:
        raise RuntimeError(f"Parquet row or stay verification failed: {path.name}")
    if record_tracker.count != rows:
        raise RuntimeError(f"Output identifier accounting mismatch: {path.name}")
    if fingerprint.summary() != report["content_fingerprint"]:
        raise RuntimeError(f"Exact content fingerprint mismatch: {path.name}")
    for signal, stats in statistics.items():
        for key, value in stats.items():
            expected = report["signal_statistics"][signal][key]
            if key in {"mean", "m2"}:
                if not np.isclose(value, expected, rtol=1e-9, atol=1e-6):
                    raise RuntimeError(f"Parquet numerical statistics mismatch: {signal}, {key}")
            elif value != expected:
                raise RuntimeError(f"Parquet signal verification failed: {signal}, {key}")
        if signal_stays[signal] != expected_signal_stays[signal]:
            raise RuntimeError(f"Parquet signal stay set mismatch: {signal}")
    if temperature_statistics is not None:
        if finalize_temperature_statistics(temperature_statistics) != report["temperature_distribution"]:
            raise RuntimeError("Temperature distribution round-trip verification failed")
    print(f"Global output record identifier uniqueness: PASS: {path.name}")
    print(f"Exact record-level content fingerprint: PASS: {path.name}")
    print(f"Full parquet content verification: PASS: {path.name}")
    return observed_stays
def write_staged_text(path, content):
    with path.open("w", encoding="utf-8") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
def publish_outputs(output_paths, expected_checksums):
    original_exists = {path: path.exists() for path in FINAL_OUTPUTS}
    try:
        for path in [SUCCESS_FILE] + DATA_OUTPUTS:
            if original_exists[path]:
                path.replace(BACKUP_FILES[path])
                fsync_directory(path.parent)
        for path in DATA_OUTPUTS:
            TEMPORARY_FILES[path].replace(path)
            fsync_directory(path.parent)
        for path in DATA_OUTPUTS:
            if sha256_file(path) != expected_checksums[output_paths[path]]:
                raise RuntimeError(f"Published artifact checksum mismatch: {path.name}")
        TEMPORARY_FILES[SUCCESS_FILE].replace(SUCCESS_FILE)
        fsync_directory(SUCCESS_FILE.parent)
        if verify_manifest(SUCCESS_FILE, DATA_OUTPUTS, EXTERNAL_DIR) != expected_checksums:
            raise RuntimeError("Published success manifest mismatch")
    except BaseException:
        try:
            if BACKUP_FILES[SUCCESS_FILE].exists() or not original_exists[SUCCESS_FILE]:
                SUCCESS_FILE.unlink(missing_ok=True)
            for path in DATA_OUTPUTS + [SUCCESS_FILE]:
                backup = BACKUP_FILES[path]
                if backup.exists():
                    backup.replace(path)
                    fsync_directory(path.parent)
                elif not original_exists[path]:
                    path.unlink(missing_ok=True)
                    fsync_directory(path.parent)
            print("Previous output state restored")
        except BaseException as recovery_error:
            print(f"CRITICAL: Publication rollback incomplete: {recovery_error}")
            print("Preserve all rollback files and verify artifact checksums before recovery")
            raise
        raise
    for path in FINAL_OUTPUTS:
        try:
            BACKUP_FILES[path].unlink(missing_ok=True)
            fsync_directory(path.parent)
        except OSError as error:
            print(f"WARNING: Unable to remove publication backup: {BACKUP_FILES[path]}: {error}")
    print("Published output checksum verification: PASS")
def run_extraction():
    start_time = time.monotonic()
    script_path = Path(__file__).resolve()
    config_path = Path(config.__file__).resolve()
    script_hash = sha256_file(script_path)
    config_hash = sha256_file(config_path)
    script_identity = file_identity(script_path)
    config_identity = file_identity(config_path)
    output_paths = prepare_output_paths()
    cleanup_temporary_files()
    try:
        previous_verified = inspect_previous_outputs()
        print(f"Initial free disk: {check_disk_space() / 1024**3:.2f} GiB")
        print(f"Extraction script SHA256: {script_hash}")
        print(f"Configuration SHA256: {config_hash}")
        dependencies = verify_dependencies()
        checksum_manifest_hash = sha256_file(CHECKSUM_FILE)
        raw_sources = {path.name: verify_raw_file(path) for path in [VITAL_PERIODIC_FILE, VITAL_APERIODIC_FILE]}
        cohort_ids, eligible_ids, discharge, discharge_statistics = load_cohort()
        valid_discharge_count = discharge_statistics["valid"]
        periodic_temp, periodic_report, periodic_stays, periodic_signal_stays = extract_source(VITAL_PERIODIC_FILE, "vitalperiodicid", PERIODIC_MAPPING, PERIODIC_OUTPUT, cohort_ids, eligible_ids, discharge, raw_sources[VITAL_PERIODIC_FILE.name]["identity"], valid_discharge_count)
        aperiodic_temp, aperiodic_report, aperiodic_stays, aperiodic_signal_stays = extract_source(VITAL_APERIODIC_FILE, "vitalaperiodicid", APERIODIC_MAPPING, APERIODIC_OUTPUT, cohort_ids, eligible_ids, discharge, raw_sources[VITAL_APERIODIC_FILE.name]["identity"], valid_discharge_count)
        if verify_parquet(periodic_temp, periodic_report, PERIODIC_MAPPING, eligible_ids, discharge, periodic_signal_stays) != periodic_stays:
            raise RuntimeError("Periodic output stay set mismatch")
        if verify_parquet(aperiodic_temp, aperiodic_report, APERIODIC_MAPPING, eligible_ids, discharge, aperiodic_signal_stays) != aperiodic_stays:
            raise RuntimeError("Aperiodic output stay set mismatch")
        if verify_dependencies() != dependencies:
            raise RuntimeError("Source dependencies changed during extraction")
        for path in [VITAL_PERIODIC_FILE, VITAL_APERIODIC_FILE]:
            if verify_raw_file(path) != raw_sources[path.name]:
                raise RuntimeError(f"Raw source changed during extraction: {path.name}")
        if sha256_file(CHECKSUM_FILE) != checksum_manifest_hash:
            raise RuntimeError("Official checksum manifest changed during extraction")
        print("Final source artifact verification: PASS")
        combined_stays = periodic_stays | aperiodic_stays
        if len(combined_stays) > valid_discharge_count:
            raise RuntimeError("Physiological observation coverage exceeds temporal eligibility")
        temperature_report = periodic_report["temperature_distribution"]
        review_reasons = periodic_report["temperature_review_reasons"]
        temperature_review_required = bool(review_reasons)
        if sha256_file(script_path) != script_hash or file_identity(script_path) != script_identity:
            raise RuntimeError("Extraction script changed during execution")
        if sha256_file(config_path) != config_hash or file_identity(config_path) != config_identity:
            raise RuntimeError("Configuration changed during execution")
        print("Script and configuration integrity verification: PASS")
        report = {"source_cohort_rows": len(cohort_ids), "static_eligible_stays": len(eligible_ids), "eligible_stays_with_valid_discharge": valid_discharge_count, "eligible_stays_with_invalid_discharge": discharge_statistics["invalid"], "discharge_statistics": discharge_statistics, "periodic_observed_stays": len(periodic_stays), "aperiodic_observed_stays": len(aperiodic_stays), "both_sources_observed_stays": len(periodic_stays & aperiodic_stays), "any_physiological_signal_stays": len(combined_stays), "no_physiological_signal_stays": len(eligible_ids) - len(combined_stays), "valid_discharge_stays_without_physiological_signals": valid_discharge_count - len(combined_stays), "combined_static_eligible_coverage_percentage": len(combined_stays) * 100.0 / len(eligible_ids), "combined_valid_discharge_coverage_percentage": len(combined_stays) * 100.0 / valid_discharge_count, "temporal_rule": "0 <= observationoffset < unitdischargeoffset", "temperature_unit_assumption": "Celsius, supported by preliminary distribution inspection", "temperature_authoritative_unit_confirmed": False, "temperature_review_required": temperature_review_required, "temperature_review_reasons": review_reasons, "downstream_scientific_review_required": True, "downstream_review_status": "pending", "outlier_clipping_applied": False, "imputation_applied": False, "deduplication_applied": False, "global_record_identifier_uniqueness_verified": True, "exact_retained_content_fingerprint_verified": True, "repeated_stay_offset_audit": "Deferred to global window aggregation", "outcome_columns_read": [], "cohort_timing_columns_read": ["patientunitstayid", "unitdischargeoffset"], "discharge_offset_used_as_predictive_feature": False, "invasive_blood_pressure_used": False, "previous_extraction_verified": previous_verified, "chunk_size": CHUNK_SIZE, "maximum_bitmap_bytes": MAX_BITMAP_BYTES, "measurement_dtype": "float64", "statistics_method": "Parallel streaming mean and centered second moment", "screening_ranges": SCREENING_RANGES, "screening_ranges_used_for_exclusion": False, "screening_warning_percentage": SCREENING_WARNING_PERCENTAGE, "fahrenheit_warning_percentage": FAHRENHEIT_WARNING_PERCENTAGE, "periodic_mapping": PERIODIC_MAPPING, "aperiodic_mapping": APERIODIC_MAPPING, "dependencies": dependencies, "official_checksum_manifest_sha256": checksum_manifest_hash, "raw_sources": raw_sources, "periodic": periodic_report, "aperiodic": aperiodic_report, "software_versions": {"numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pa.__version__}, "script_sha256": script_hash, "config_sha256": config_hash, "script_path": str(script_path), "config_path": str(config_path), "script_identity": script_identity, "config_identity": config_identity}
        output_checksums = {output_paths[PERIODIC_OUTPUT]: sha256_file(periodic_temp), output_paths[APERIODIC_OUTPUT]: sha256_file(aperiodic_temp)}
        report["output_checksums"] = output_checksums
        report["elapsed_seconds_before_publication"] = time.monotonic() - start_time
        write_staged_text(TEMPORARY_FILES[REPORT_FILE], json.dumps(report, indent=2, allow_nan=False))
        success_entries = {**output_checksums, output_paths[REPORT_FILE]: sha256_file(TEMPORARY_FILES[REPORT_FILE])}
        write_staged_text(TEMPORARY_FILES[SUCCESS_FILE], "\n".join(f"{name} {digest}" for name, digest in success_entries.items()) + "\n")
        if sha256_file(script_path) != script_hash or file_identity(script_path) != script_identity:
            raise RuntimeError("Extraction script changed before publication")
        if sha256_file(config_path) != config_hash or file_identity(config_path) != config_identity:
            raise RuntimeError("Configuration changed before publication")
        publish_outputs(output_paths, success_entries)
        print("Periodic extraction counts:")
        print(json.dumps(periodic_report["counts"], indent=2))
        print("Aperiodic extraction counts:")
        print(json.dumps(aperiodic_report["counts"], indent=2))
        print("Periodic record identifier statistics:")
        print(json.dumps(periodic_report["record_identifier_statistics"], indent=2))
        print("Aperiodic record identifier statistics:")
        print(json.dumps(aperiodic_report["record_identifier_statistics"], indent=2))
        print("Periodic signal statistics:")
        print(json.dumps(periodic_report["signal_statistics"], indent=2))
        print("Aperiodic signal statistics:")
        print(json.dumps(aperiodic_report["signal_statistics"], indent=2))
        print("Temperature approximate quantiles:")
        print(json.dumps(temperature_report["approximate_quantiles"], indent=2))
        print(f"Temperature Celsius-scale percentage: {temperature_report['celsius_scale_percentage']:.6f}%")
        print(f"Temperature Fahrenheit-scale percentage: {temperature_report['fahrenheit_scale_percentage']:.6f}%")
        print(f"Temperature review required: {temperature_review_required}")
        print(f"Temperature review reasons: {review_reasons}")
        print(f"Stays with any physiological signal: {len(combined_stays)}")
        print(f"Eligible stays without physiological signals: {len(eligible_ids) - len(combined_stays)}")
        print(f"Valid discharge stays without physiological signals: {valid_discharge_count - len(combined_stays)}")
        print(f"Periodic output size: {PERIODIC_OUTPUT.stat().st_size / 1024**3:.4f} GiB")
        print(f"Aperiodic output size: {APERIODIC_OUTPUT.stat().st_size / 1024**3:.4f} GiB")
        print(f"Remaining disk space: {shutil.disk_usage(VITALS_DIR).free / 1024**3:.2f} GiB")
        print(f"Total elapsed time: {(time.monotonic() - start_time) / 60:.2f} minutes")
        print(f"Report saved: {REPORT_FILE}")
        print(f"Success manifest saved: {SUCCESS_FILE}")
        print("Physiological signal extraction completed")
        print("Downstream scientific review status: PENDING")
    finally:
        for path in TEMPORARY_FILES.values():
            path.unlink(missing_ok=True)
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    VITALS_DIR.mkdir(parents=True, exist_ok=True)
    with LOCK_FILE.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another vital extraction process is already running")
        try:
            run_extraction()
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
if __name__ == "__main__":
    main()