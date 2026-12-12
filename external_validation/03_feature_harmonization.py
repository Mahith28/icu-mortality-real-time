import json
import hashlib
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from config import COHORT_STATIC_FILE, COHORT_LABELS_FILE, RESULTS_DIR, ENCODER_PIPELINE_DIR, REALTIME_FEATURE_NAMES_FILE, EXPECTED_TEMPORAL, EXPECTED_STATIC, EXPECTED_FEATURES
OUTPUT_FILE = RESULTS_DIR / "harmonized_static_features.parquet"
ELIGIBILITY_FILE = RESULTS_DIR / "static_feature_eligibility.parquet"
REPORT_FILE = RESULTS_DIR / "static_harmonization_report.json"
SUCCESS_FILE = RESULTS_DIR / "static_harmonization_success.txt"
EXPECTED_ROWS = 199108
EXPECTED_ELIGIBLE_ROWS = 199013
EXPECTED_MASKED_AGES = 6987
EXPECTED_MISSING_AGES = 95
EXPECTED_INVALID_AGES = 0
EXPECTED_BELOW_18 = 523
UNKNOWN = "__EICU_UNMAPPED__"
EXPECTED_ALWAYS_UNKNOWN = {"insurance", "admission_type"}
UNKNOWN_WARNING_THRESHOLD = 25.0
GENDER_MAP = {"Male": "M", "Female": "F"}
RACE_MAP = {"Caucasian": "WHITE", "African American": "BLACK/AFRICAN AMERICAN", "Hispanic": "HISPANIC OR LATINO", "Asian": "ASIAN", "Native American": "AMERICAN INDIAN/ALASKA NATIVE"}
ADMISSION_LOCATION_MAP = {"Emergency Department": "EMERGENCY ROOM", "Other Hospital": "TRANSFER FROM HOSPITAL", "PACU": "PACU", "Operating Room": "PROCEDURE SITE"}
CAREUNIT_MAP = {"Med-Surg ICU": "Medical/Surgical Intensive Care Unit (MICU/SICU)", "MICU": "Medical Intensive Care Unit (MICU)", "SICU": "Surgical Intensive Care Unit (SICU)"}
CATEGORICAL_COLUMNS = ["gender", "race", "insurance", "admission_type", "admission_location", "first_careunit"]
EXPECTED_DIMENSIONS = [3, 33, 6, 10, 12, 18]
AGE_FLAGS = ["age_masked_flag", "age_missing_flag", "age_invalid_flag"]
MAPPINGS = {"gender": GENDER_MAP, "race": RACE_MAP, "admission_location": ADMISSION_LOCATION_MAP, "first_careunit": CAREUNIT_MAP}
TEMPORARY_FILES = [OUTPUT_FILE.with_suffix(".tmp.parquet"), ELIGIBILITY_FILE.with_suffix(".tmp.parquet"), REPORT_FILE.with_suffix(".tmp"), SUCCESS_FILE.with_suffix(".tmp")]
def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
def hash_directory(path):
    if not path.is_dir():
        raise FileNotFoundError(f"Encoder directory missing: {path}")
    files = sorted(file for file in path.rglob("*") if file.is_file())
    if not files:
        raise RuntimeError("Encoder directory is empty")
    hashes = {file.relative_to(path).as_posix(): sha256_file(file) for file in files}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {"sha256": digest, "file_count": len(files), "files": hashes}
def verify_cohort():
    manifest_path = RESULTS_DIR / "cohort_success.txt"
    if not manifest_path.is_file():
        raise FileNotFoundError("Cohort success manifest missing")
    entries = [line.split() for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(entries) != 2 or any(len(entry) != 2 for entry in entries):
        raise RuntimeError("Invalid cohort manifest")
    manifest = dict(entries)
    if set(manifest) != {COHORT_STATIC_FILE.name, COHORT_LABELS_FILE.name}:
        raise RuntimeError("Unexpected cohort manifest entries")
    for path in [COHORT_STATIC_FILE, COHORT_LABELS_FILE]:
        if sha256_file(path) != manifest[path.name]:
            raise RuntimeError(f"Cohort checksum mismatch: {path.name}")
        print(f"Checksum verified: {path.name}")
    return manifest
def map_category(series, mapping):
    normalized = series.astype("string").str.strip()
    return normalized.map(mapping).fillna(UNKNOWN).astype(str)
def unmapped_distribution(series, mapping):
    normalized = series.astype("string").str.strip()
    missing_count = int(normalized.isna().sum())
    unmapped = normalized[normalized.notna() & ~normalized.isin(mapping.keys())]
    return {"missing_count": missing_count, "unmapped_nonmissing_count": len(unmapped), "unmapped_values": {str(value): int(count) for value, count in unmapped.value_counts().items()}}
def load_feature_names():
    artifact = json.loads(REALTIME_FEATURE_NAMES_FILE.read_text(encoding="utf-8"))
    if isinstance(artifact, list):
        names = artifact
    elif isinstance(artifact, dict):
        candidates = [artifact[key] for key in ["feature_names", "features", "all_feature_names"] if key in artifact and isinstance(artifact[key], list)]
        if len(candidates) == 1:
            names = candidates[0]
        elif "temporal_feature_names" in artifact and "static_feature_names" in artifact:
            names = artifact["temporal_feature_names"] + artifact["static_feature_names"]
        elif "temporal_features" in artifact and "static_features" in artifact:
            names = artifact["temporal_features"] + artifact["static_features"]
        else:
            raise RuntimeError(f"Unsupported feature manifest structure: {list(artifact.keys())}")
    else:
        raise RuntimeError("Invalid feature manifest")
    if len(names) != EXPECTED_FEATURES or not all(isinstance(name, str) for name in names) or len(set(names)) != EXPECTED_FEATURES:
        raise RuntimeError("Invalid feature manifest names")
    return names
def validate_age_flags(source):
    for column in AGE_FLAGS:
        if source[column].isna().any():
            raise RuntimeError(f"Null values in age flag: {column}")
        if not (pd.api.types.is_bool_dtype(source[column]) or pd.api.types.is_integer_dtype(source[column])):
            raise RuntimeError(f"Invalid age flag dtype: {column}: {source[column].dtype}")
        if not source[column].isin([0, 1]).all():
            raise RuntimeError(f"Non-binary values in age flag: {column}")
    masked = source["age_masked_flag"].to_numpy(dtype=bool)
    missing = source["age_missing_flag"].to_numpy(dtype=bool)
    invalid = source["age_invalid_flag"].to_numpy(dtype=bool)
    if ((masked & missing) | (masked & invalid) | (missing & invalid)).any():
        raise RuntimeError("Overlapping age quality flags")
    raw = source["age_raw"].astype("string").str.strip()
    detected_masked = raw.str.fullmatch(r">\s*89", na=False).to_numpy(dtype=bool)
    if not np.array_equal(masked, detected_masked):
        raise RuntimeError("Masked age flag disagrees with raw age")
    detected_missing = (raw.isna() | raw.eq("").fillna(False)).to_numpy(dtype=bool)
    if not np.array_equal(missing, detected_missing):
        raise RuntimeError("Missing age flag disagrees with raw age")
    age = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    age[masked] = 91.0
    valid = np.isfinite(age) & (age >= 0) & (age <= 91)
    if not np.array_equal(~valid, missing | invalid):
        raise RuntimeError("Derived age eligibility disagrees with cohort flags")
    if int(masked.sum()) != EXPECTED_MASKED_AGES or int(missing.sum()) != EXPECTED_MISSING_AGES or int(invalid.sum()) != EXPECTED_INVALID_AGES:
        raise RuntimeError("Unexpected age quality flag counts")
    return age, valid, masked, missing, invalid
def stage_static_parquet(data, matrix, path):
    temporary = path.with_suffix(".tmp.parquet")
    data.to_parquet(temporary, index=False, engine="pyarrow")
    restored = pd.read_parquet(temporary)
    if list(restored.columns) != ["patientunitstayid", "static"]:
        raise RuntimeError("Unexpected static parquet columns")
    if not np.array_equal(data["patientunitstayid"].to_numpy(), restored["patientunitstayid"].to_numpy()):
        raise RuntimeError("Static parquet stay identifiers changed")
    restored_matrix = np.stack(restored["static"].to_numpy())
    if restored_matrix.dtype != np.float32 or restored_matrix.shape != matrix.shape or not np.array_equal(matrix, restored_matrix):
        raise RuntimeError("Static parquet matrix round-trip failed")
    return temporary
def stage_eligibility_parquet(data, path):
    temporary = path.with_suffix(".tmp.parquet")
    data.to_parquet(temporary, index=False, engine="pyarrow")
    restored = pd.read_parquet(temporary)
    pd.testing.assert_frame_equal(data, restored, check_dtype=True)
    return temporary
def write_json_atomic(data, path):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    spark = None
    try:
        SUCCESS_FILE.unlink(missing_ok=True)
        REPORT_FILE.unlink(missing_ok=True)
        for path in TEMPORARY_FILES:
            path.unlink(missing_ok=True)
        cohort_manifest = verify_cohort()
        encoder_manifest = hash_directory(ENCODER_PIPELINE_DIR)
        feature_manifest_hash = sha256_file(REALTIME_FEATURE_NAMES_FILE)
        realtime_names = load_feature_names()
        source = pd.read_parquet(COHORT_STATIC_FILE)
        if len(source) != EXPECTED_ROWS or source["patientunitstayid"].isna().any() or source["patientunitstayid"].duplicated().any():
            raise RuntimeError("Invalid source cohort")
        if not pd.api.types.is_integer_dtype(source["patientunitstayid"]):
            raise RuntimeError("Invalid stay identifier dtype")
        age, valid_age, masked, missing, invalid = validate_age_flags(source)
        mapped = pd.DataFrame()
        mapped["patientunitstayid"] = source["patientunitstayid"].astype(np.int64)
        mapped["anchor_age"] = age
        mapped["gender"] = map_category(source["gender"], GENDER_MAP)
        mapped["race"] = map_category(source["ethnicity"], RACE_MAP)
        mapped["insurance"] = UNKNOWN
        mapped["admission_type"] = UNKNOWN
        mapped["admission_location"] = map_category(source["hospitaladmitsource"], ADMISSION_LOCATION_MAP)
        mapped["first_careunit"] = map_category(source["unittype"], CAREUNIT_MAP)
        eligibility = pd.DataFrame({"patientunitstayid": mapped["patientunitstayid"], "static_eligible": valid_age, "age_masked_flag": masked, "age_missing_flag": missing, "age_invalid_flag": invalid, "age_below_18_flag": valid_age & (age < 18)})
        eligible = mapped.loc[valid_age].copy()
        if len(eligible) != EXPECTED_ELIGIBLE_ROWS:
            raise RuntimeError(f"Unexpected eligible cohort size: {len(eligible)}")
        if int(eligibility["age_below_18_flag"].sum()) != EXPECTED_BELOW_18:
            raise RuntimeError("Unexpected below-18 cohort size")
        unmapped_values = {"gender": unmapped_distribution(source["gender"], GENDER_MAP), "race": unmapped_distribution(source["ethnicity"], RACE_MAP), "admission_location": unmapped_distribution(source["hospitaladmitsource"], ADMISSION_LOCATION_MAP), "first_careunit": unmapped_distribution(source["unittype"], CAREUNIT_MAP), "insurance": {"compatible_source_available": False}, "admission_type": {"compatible_source_available": False}}
        print(f"Source cohort: {len(source)}")
        print(f"Static eligible stays: {len(eligible)}")
        print(f"Static ineligible stays: {len(source) - len(eligible)}")
        print(f"Encoder SHA256: {encoder_manifest['sha256']}")
        print(f"Encoder files: {encoder_manifest['file_count']}")
        spark = SparkSession.builder.master("local[4]").appName("ExternalStaticHarmonization").config("spark.driver.memory", "4g").config("spark.sql.shuffle.partitions", "16").getOrCreate()
        spark.sparkContext.setLogLevel("ERROR")
        pipeline = PipelineModel.load(ENCODER_PIPELINE_DIR.as_uri())
        if len(pipeline.stages) != 8:
            raise RuntimeError("Unexpected frozen pipeline stage count")
        indexers = pipeline.stages[:6]
        encoder = pipeline.stages[6]
        assembler = pipeline.stages[7]
        if [stage.getInputCol() for stage in indexers] != CATEGORICAL_COLUMNS:
            raise RuntimeError("Unexpected categorical feature order")
        if list(encoder.categorySizes) != EXPECTED_DIMENSIONS:
            raise RuntimeError("Unexpected encoder category dimensions")
        if not encoder.getDropLast() or encoder.getHandleInvalid() != "keep":
            raise RuntimeError("Unexpected encoder configuration")
        if [stage.getOutputCol() for stage in indexers] != list(encoder.getInputCols()):
            raise RuntimeError("Indexer and encoder column order mismatch")
        feature_names = ["anchor_age"]
        fitted_categories = {}
        for stage, dimension, encoded_column in zip(indexers, EXPECTED_DIMENSIONS, encoder.getOutputCols()):
            column = stage.getInputCol()
            labels = list(stage.labelsArray[0])
            if len(labels) + 1 != dimension:
                raise RuntimeError(f"Unexpected categorical dimension: {column}")
            if stage.getHandleInvalid() != "keep":
                raise RuntimeError(f"Unknown category handling disabled: {column}")
            if UNKNOWN in labels:
                raise RuntimeError(f"Unknown sentinel conflicts with fitted category: {column}")
            mapped_values = set(mapped[column].unique()) - {UNKNOWN}
            if not mapped_values.issubset(set(labels)):
                raise RuntimeError(f"Unrecognized mapped categories: {column}: {mapped_values - set(labels)}")
            fitted_categories[column] = labels
            feature_names.extend([f"{encoded_column}_{label}" for label in labels])
            feature_names.append(f"{encoded_column}___unknown")
        if len(feature_names) != EXPECTED_STATIC:
            raise RuntimeError("Unexpected static feature name count")
        assembler_inputs = list(assembler.getInputCols())
        if assembler_inputs[:EXPECTED_TEMPORAL] != realtime_names[:EXPECTED_TEMPORAL]:
            raise RuntimeError("Temporal feature order differs from real-time manifest")
        if assembler_inputs[EXPECTED_TEMPORAL:] != ["anchor_age"] + list(encoder.getOutputCols()):
            raise RuntimeError("Frozen assembler static feature order mismatch")
        if feature_names != realtime_names[EXPECTED_TEMPORAL:]:
            mismatches = [{"index": index + EXPECTED_TEMPORAL, "encoder": actual, "manifest": expected} for index, (actual, expected) in enumerate(zip(feature_names, realtime_names[EXPECTED_TEMPORAL:])) if actual != expected]
            raise RuntimeError(f"Static feature manifest mismatch: {mismatches[:10]}")
        print("Exact 137-feature order verification: PASS")
        data = spark.createDataFrame(eligible)
        for stage in indexers:
            data = stage.transform(data)
        data = encoder.transform(data)
        output_columns = list(encoder.getOutputCols())
        for column in output_columns:
            data = data.withColumn(column, vector_to_array(F.col(column), "float32"))
        static_array = F.concat(F.array(F.col("anchor_age").cast("float")), *[F.col(column) for column in output_columns])
        output = data.select("patientunitstayid", static_array.alias("static")).toPandas()
        output = output.sort_values("patientunitstayid").reset_index(drop=True)
        eligibility = eligibility.sort_values("patientunitstayid").reset_index(drop=True)
        eligible_sorted = eligible.sort_values("patientunitstayid").reset_index(drop=True)
        if len(output) != len(eligible_sorted) or output["patientunitstayid"].duplicated().any():
            raise RuntimeError("Output stay count or uniqueness mismatch")
        if not np.array_equal(output["patientunitstayid"].to_numpy(), eligible_sorted["patientunitstayid"].to_numpy()):
            raise RuntimeError("Output stay identifiers differ")
        matrix = np.stack(output["static"].to_numpy()).astype(np.float32)
        if matrix.shape != (EXPECTED_ELIGIBLE_ROWS, EXPECTED_STATIC) or not np.isfinite(matrix).all():
            raise RuntimeError("Invalid static feature matrix")
        if not np.array_equal(matrix[:, 0], eligible_sorted["anchor_age"].to_numpy(dtype=np.float32)):
            raise RuntimeError("Encoded age values differ from mapped ages")
        start = 1
        unknown_counts = {}
        for column, dimension in zip(CATEGORICAL_COLUMNS, EXPECTED_DIMENSIONS):
            block = matrix[:, start:start + dimension]
            if not np.isin(block, [0.0, 1.0]).all() or not np.all(block.sum(axis=1) == 1.0):
                raise RuntimeError(f"Invalid encoded block: {column}")
            expected_unknown = (eligible_sorted[column] == UNKNOWN).to_numpy(dtype=bool)
            actual_unknown = block[:, -1] == 1.0
            if not np.array_equal(expected_unknown, actual_unknown):
                raise RuntimeError(f"Row-level unknown category mismatch: {column}")
            label_indices = {label: index for index, label in enumerate(fitted_categories[column])}
            label_indices[UNKNOWN] = dimension - 1
            expected_indices = eligible_sorted[column].map(label_indices)
            if expected_indices.isna().any():
                raise RuntimeError(f"Unexpected unmapped category during row-level validation: {column}")
            if not np.array_equal(block.argmax(axis=1), expected_indices.to_numpy(dtype=np.int64)):
                raise RuntimeError(f"Row-level categorical encoding mismatch: {column}")
            unknown_counts[column] = int(actual_unknown.sum())
            start += dimension
        if start != EXPECTED_STATIC:
            raise RuntimeError("Static feature block boundaries differ")
        unknown_percentages = {column: count * 100.0 / len(output) for column, count in unknown_counts.items()}
        warnings = []
        for column, percentage in unknown_percentages.items():
            if column in EXPECTED_ALWAYS_UNKNOWN:
                if unknown_counts[column] != len(output):
                    raise RuntimeError(f"Expected complete unknown-category representation: {column}")
                print(f"Expected unavailable feature: {column}: {percentage:.4f}%")
            elif percentage >= UNKNOWN_WARNING_THRESHOLD:
                warning = f"High unknown-category representation: {column}: {percentage:.4f}%"
                warnings.append(warning)
                print(f"WARNING: {warning}")
        output["static"] = list(matrix)
        report = {"source_rows": len(source), "eligible_rows": len(output), "ineligible_rows": len(source) - len(output), "static_dimension": EXPECTED_STATIC, "static_dtype": str(matrix.dtype), "masked_age_count": int(masked.sum()), "masked_age_value": 91, "missing_age_count": int(missing.sum()), "invalid_age_count": int(invalid.sum()), "below_18_count": int(eligibility["age_below_18_flag"].sum()), "adult_only_filter_applied": False, "age_statistics": {"minimum": float(matrix[:, 0].min()), "maximum": float(matrix[:, 0].max()), "mean": float(matrix[:, 0].mean())}, "unknown_counts": unknown_counts, "unknown_percentages": unknown_percentages, "expected_always_unknown": sorted(EXPECTED_ALWAYS_UNKNOWN), "unmapped_raw_categories": unmapped_values, "warnings": warnings, "unknown_warning_threshold_percentage": UNKNOWN_WARNING_THRESHOLD, "encoder_path": str(ENCODER_PIPELINE_DIR), "encoder_manifest": encoder_manifest, "encoder_refitted": False, "feature_manifest_sha256": feature_manifest_hash, "feature_order_verified": True, "static_feature_names": feature_names, "fitted_categories": fitted_categories, "mappings": MAPPINGS, "cohort_checksums": cohort_manifest}
        static_temporary = stage_static_parquet(output, matrix, OUTPUT_FILE)
        eligibility_temporary = stage_eligibility_parquet(eligibility, ELIGIBILITY_FILE)
        print("Static parquet round-trip verification: PASS")
        print("Eligibility parquet round-trip verification: PASS")
        spark.stop()
        spark = None
        if verify_cohort() != cohort_manifest:
            raise RuntimeError("Source cohort changed during harmonization")
        if hash_directory(ENCODER_PIPELINE_DIR) != encoder_manifest:
            raise RuntimeError("Frozen encoder changed during harmonization")
        if sha256_file(REALTIME_FEATURE_NAMES_FILE) != feature_manifest_hash:
            raise RuntimeError("Feature manifest changed during harmonization")
        print("Final source artifact verification: PASS")
        report["output_checksums"] = {OUTPUT_FILE.name: sha256_file(static_temporary), ELIGIBILITY_FILE.name: sha256_file(eligibility_temporary)}
        static_temporary.replace(OUTPUT_FILE)
        eligibility_temporary.replace(ELIGIBILITY_FILE)
        if sha256_file(OUTPUT_FILE) != report["output_checksums"][OUTPUT_FILE.name] or sha256_file(ELIGIBILITY_FILE) != report["output_checksums"][ELIGIBILITY_FILE.name]:
            raise RuntimeError("Published output checksum mismatch")
        print("Published output checksum verification: PASS")
        write_json_atomic(report, REPORT_FILE)
        success_checksums = {**report["output_checksums"], REPORT_FILE.name: sha256_file(REPORT_FILE)}
        temporary_success = SUCCESS_FILE.with_suffix(".tmp")
        temporary_success.write_text("\n".join(f"{name} {digest}" for name, digest in success_checksums.items()) + "\n", encoding="utf-8")
        temporary_success.replace(SUCCESS_FILE)
        print(f"Static matrix shape: {matrix.shape}")
        print(f"Static matrix dtype: {matrix.dtype}")
        print(f"Static age minimum: {matrix[:, 0].min()}")
        print(f"Static age maximum: {matrix[:, 0].max()}")
        print(f"Static age mean: {matrix[:, 0].mean()}")
        print("Unknown category counts:")
        print(json.dumps(unknown_counts, indent=2))
        print("Unknown category percentages:")
        print(json.dumps(unknown_percentages, indent=2))
        print(f"Static features saved: {OUTPUT_FILE}")
        print(f"Eligibility saved: {ELIGIBILITY_FILE}")
        print(f"Report saved: {REPORT_FILE}")
        print(f"Success manifest saved: {SUCCESS_FILE}")
        print("Static feature harmonization completed")
    except (Exception, KeyboardInterrupt):
        SUCCESS_FILE.unlink(missing_ok=True)
        REPORT_FILE.unlink(missing_ok=True)
        OUTPUT_FILE.unlink(missing_ok=True)
        ELIGIBILITY_FILE.unlink(missing_ok=True)
        raise
    finally:
        for path in TEMPORARY_FILES:
            path.unlink(missing_ok=True)
        if spark is not None:
            spark.stop()
if __name__ == "__main__":
    main()