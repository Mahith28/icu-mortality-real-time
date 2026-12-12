import importlib
import hashlib
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

features = importlib.import_module("10_feature_engineering")
ROOT = Path(__file__).resolve().parent
WINDOW_FILE = ROOT / "intermediate/windows/five_minute_windows.parquet"
STATIC_FILE = ROOT / "results/harmonized_static_features.parquet"
COHORT_FILE = ROOT / "results/cohort_labels_eligibility.parquet"
PARTITION_COUNT = 32
EXPECTED_WINDOWS = 144614025
EXPECTED_STAYS = 193716
EXPECTED_STATIC_STAYS = 199013
EXPECTED_COHORT_ROWS = 199108
EXPECTED_PARTITION_ROWS = (4460563, 4394665, 4524020, 4684989, 4445213, 4358705, 4589226, 4574494, 4736800, 4600791, 4519146, 4590281, 4515236, 4436269, 4438006, 4347592, 4384513, 4383620, 4422556, 4604432, 4371200, 4478482, 4550842, 4410679, 4711323, 4501186, 4586353, 4627798, 4763823, 4551207, 4666493, 4383522)

EXPECTED_INPUT_HASHES = {
    WINDOW_FILE: "5e5d6d6daf2dcc55490d9f7731526ef776c7e253aed9e704ea5605043a89ded1",
    STATIC_FILE: "74bd133151a3b2e63113cc57fb4e3240e586b308aa2586655b74604e8e0df605",
    COHORT_FILE: "ebbee8e7369aa6b75af0a23ceba2045b7c834353bd6366c4bccb90c1337171e1"
}

def verify_input_integrity():
    for path, expected in EXPECTED_INPUT_HASHES.items():
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise RuntimeError(f"Input checksum mismatch: {path}")

def validate_window_schema(schema):
    if tuple(schema.names) != features.WINDOW_COLUMNS:
        raise ValueError("Unexpected window column names or ordering")
    expected_types = [pa.int64()] * 2 + [pa.float64()] * 40 + [pa.int64()] * 20
    for field, expected in zip(schema, expected_types):
        if field.type != expected:
            raise ValueError(f"Invalid window column type: {field.name}: {field.type}, expected {expected}")

def build_partition_index(parquet, partition_count=PARTITION_COUNT):
    if not isinstance(partition_count, int) or partition_count <= 0:
        raise ValueError("Invalid partition count")
    groups = [[] for _ in range(partition_count)]
    counts = np.zeros(partition_count, dtype=np.int64)
    stay_counts = {}
    for group in range(parquet.num_row_groups):
        table = parquet.read_row_group(group, columns=["stay_id"])
        column = table["stay_id"].combine_chunks()
        if column.null_count or column.type != pa.int64():
            raise ValueError("Invalid stay identifier column")
        stays = column.to_numpy()
        if np.any(stays <= 0):
            raise ValueError("Invalid stay identifiers")
        partitions = stays % partition_count
        group_counts = np.bincount(partitions, minlength=partition_count)
        counts += group_counts
        for partition in np.flatnonzero(group_counts):
            groups[int(partition)].append((group, int(group_counts[partition]), len(stays)))
        unique_stays, frequencies = np.unique(stays, return_counts=True)
        for stay, frequency in zip(unique_stays, frequencies):
            stay = int(stay)
            stay_counts[stay] = stay_counts.get(stay, 0) + int(frequency)
    if counts.sum() != parquet.metadata.num_rows or sum(stay_counts.values()) != parquet.metadata.num_rows:
        raise RuntimeError("Partition index row conservation failed")
    return groups, counts, stay_counts

def load_static_features(path=STATIC_FILE, expected_rows=EXPECTED_STATIC_STAYS):
    table = pq.read_table(path)
    if table.column_names != ["patientunitstayid", "static"] or table.num_rows != expected_rows:
        raise ValueError("Invalid static feature table")
    ids = table["patientunitstayid"].combine_chunks()
    vectors = table["static"].combine_chunks()
    if ids.type != pa.int64() or ids.null_count or vectors.null_count or not pa.types.is_list(vectors.type):
        raise ValueError("Invalid static feature schema")
    ids = ids.to_numpy()
    if np.any(ids <= 0) or len(np.unique(ids)) != len(ids):
        raise ValueError("Invalid or duplicate static stay identifiers")
    offsets = vectors.offsets.to_numpy()
    if np.any(np.diff(offsets) != features.STATIC_COUNT):
        raise ValueError("Invalid static vector length")
    values = vectors.values.slice(int(offsets[0]), int(offsets[-1] - offsets[0]))
    if values.null_count or values.type != pa.float32():
        raise ValueError("Invalid static vector values")
    matrix = values.to_numpy().reshape(-1, features.STATIC_COUNT)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite static features")
    matrix.setflags(write=False)
    return {int(stay): matrix[index] for index, stay in enumerate(ids)}

def load_cohort_labels(path=COHORT_FILE, expected_rows=EXPECTED_COHORT_ROWS):
    columns = ["patientunitstayid", "uniquepid", "hospitalid", "hospital_mortality_label", "unitdischargeoffset", "age_missing_flag", "age_invalid_flag", "unit_los_invalid_flag"]
    table = pq.read_table(path, columns=columns)
    if table.num_rows != expected_rows or any(table[name].null_count for name in columns):
        raise ValueError("Invalid cohort label table")
    data = table.to_pydict()
    result = {}
    for index, stay in enumerate(data["patientunitstayid"]):
        if stay <= 0 or stay in result:
            raise ValueError("Invalid or duplicate cohort stay identifier")
        label = data["hospital_mortality_label"][index]
        if label not in (0, 1):
            raise ValueError("Invalid mortality label")
        discharge = data["unitdischargeoffset"][index]
        eligible = discharge > 0 and all(data[name][index] == 0 for name in ("age_missing_flag", "age_invalid_flag", "unit_los_invalid_flag"))
        result[stay] = {"uniquepid": data["uniquepid"][index], "hospitalid": data["hospitalid"][index], "label": label, "discharge_offset": discharge, "eligible": eligible}
    return result

def read_partition(parquet, partition, groups, expected_rows, partition_count=PARTITION_COUNT):
    if not isinstance(partition, int) or not 0 <= partition < partition_count:
        raise ValueError("Invalid partition identifier")
    tables = []
    for group, expected_count, group_size in groups[partition]:
        table = parquet.read_row_group(group, columns=list(features.WINDOW_COLUMNS), use_threads=True)
        if table.num_rows != group_size:
            raise RuntimeError("Row group size mismatch")
        stays = table["stay_id"].combine_chunks().to_numpy()
        selected = stays % partition_count == partition
        if np.count_nonzero(selected) != expected_count:
            raise RuntimeError("Partition row group count mismatch")
        if expected_count != group_size:
            table = table.filter(pa.array(selected))
        tables.append(table)
    if not tables:
        raise ValueError("Empty partition")
    table = pa.concat_tables(tables)
    if table.num_rows != expected_rows:
        raise RuntimeError("Partition row count mismatch")
    validate_window_schema(table.schema)
    return table

def prepare_partition_arrays(table):
    """Sort partition keys and convert physiological columns once, preserving Arrow nulls as NaN."""
    validate_window_schema(table.schema)
    keys = table.select(["stay_id", "window_id"])
    if any(keys[name].null_count for name in keys.column_names):
        raise ValueError("Invalid partition keys")
    order = pc.sort_indices(keys, sort_keys=[("stay_id", "ascending"), ("window_id", "ascending")]).to_numpy()
    stays = keys["stay_id"].combine_chunks().to_numpy()[order]
    windows = keys["window_id"].combine_chunks().to_numpy()[order]
    count = len(stays)
    if count == 0:
        raise ValueError("Empty partition")
    if np.any(stays <= 0) or np.any(windows < 0):
        raise ValueError("Invalid partition key values")
    same_stay = stays[1:] == stays[:-1]
    if np.any(same_stay & (windows[1:] <= windows[:-1])):
        raise ValueError("Duplicate or nonchronological window keys")
    aggregates = np.empty((count, 10, 4), dtype=np.float64)
    measurement = np.empty((count, 10), dtype=np.float64)
    availability = np.empty((count, 10), dtype=np.float64)
    for vital_index, vital in enumerate(features.VITALS):
        for stat_index, stat in enumerate(features.STATISTICS):
            values = table[f"{vital}_{stat}"].combine_chunks().to_numpy(zero_copy_only=False)
            aggregates[:, vital_index, stat_index] = values[order]
        values = table[f"{vital}_last_measurement_offset"].combine_chunks().to_numpy(zero_copy_only=False)
        measurement[:, vital_index] = values[order]
        values = table[f"{vital}_last_availability_offset"].combine_chunks().to_numpy(zero_copy_only=False)
        availability[:, vital_index] = values[order]
    return stays, windows, aggregates, measurement, availability

def iter_partition_stays(arrays, static_features, cohort_labels, stay_counts):
    """Yield complete chronological stay histories from prepared partition arrays."""
    stays, windows, aggregates, measurement, availability = arrays
    same_stay = stays[1:] == stays[:-1]
    boundaries = np.concatenate(([0], np.flatnonzero(~same_stay) + 1, [len(stays)]))
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        stay = int(stays[left])
        count = int(right - left)
        if stay_counts.get(stay) != count:
            raise RuntimeError(f"Incomplete stay history: {stay}")
        if stay not in static_features or stay not in cohort_labels:
            raise RuntimeError(f"Missing static or cohort record: {stay}")
        cohort = cohort_labels[stay]
        if not cohort["eligible"]:
            raise RuntimeError(f"Ineligible stay in window dataset: {stay}")
        window_ids = windows[left:right]
        if (int(window_ids[-1]) + 1) * features.WINDOW_MINUTES >= cohort["discharge_offset"]:
            raise RuntimeError(f"Window reaches or exceeds discharge: {stay}")
        temporal = features.build_temporal_features(window_ids, aggregates[left:right], measurement[left:right], availability[left:right])
        yield stay, window_ids.copy(), temporal, static_features[stay], cohort.copy()

def load_partition_arrays(parquet, partition, groups, expected_rows, partition_count=PARTITION_COUNT):
    """Release the Arrow partition before returning its prepared NumPy arrays."""
    table = read_partition(parquet, partition, groups, expected_rows, partition_count)
    arrays = prepare_partition_arrays(table)
    del table
    return arrays

def open_dataset():
    verify_input_integrity()
    parquet = pq.ParquetFile(WINDOW_FILE)
    validate_window_schema(parquet.schema_arrow)
    if parquet.metadata.num_rows != EXPECTED_WINDOWS:
        raise RuntimeError("Unexpected verified window dataset")
    groups, counts, stay_counts = build_partition_index(parquet)
    if tuple(counts.tolist()) != EXPECTED_PARTITION_ROWS or len(stay_counts) != EXPECTED_STAYS:
        raise RuntimeError("Unexpected partition inventory")
    static = load_static_features()
    cohort = load_cohort_labels()
    if set(stay_counts) - static.keys() or set(stay_counts) - cohort.keys():
        raise RuntimeError("Incomplete static or cohort coverage")
    if any(not cohort[stay]["eligible"] for stay in stay_counts):
        raise RuntimeError("Ineligible stay detected")
    return parquet, groups, counts, stay_counts, static, cohort
