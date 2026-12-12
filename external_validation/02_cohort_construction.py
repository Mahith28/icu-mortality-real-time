import os
import sys
import hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pyarrow
from config import PATIENT_FILE, RESULTS_DIR, COHORT_REPORT, COHORT_STATIC_FILE, COHORT_LABELS_FILE, LABEL_COLUMN, STAY_COLUMN, CLUSTER_COLUMN, HOSPITAL_COLUMN, VALID_OUTCOMES, OUTCOME_MAPPING, EXPECTED_RAW_PATIENT_ROWS, EXPECTED_RAW_UNIQUE_PATIENTS, EXPECTED_RAW_HOSPITALS, EXPECTED_RAW_MISSING_OUTCOMES, expected_sha256
KEY_COLUMNS = [STAY_COLUMN, CLUSTER_COLUMN, HOSPITAL_COLUMN, "patienthealthsystemstayid"]
STATIC_COLUMNS = ["gender", "age", "ethnicity", "hospitaladmitsource", "unittype", "unitvisitnumber", "unitadmitsource", "unitstaytype"]
ELIGIBILITY_COLUMNS = ["wardid", "hospitaladmitoffset", "hospitaldischargeoffset", "hospitaldischargestatus", "hospitaldischargelocation", "unitadmittime24", "unitdischargeoffset", "unitdischargestatus"]
REQUIRED_COLUMNS = KEY_COLUMNS + STATIC_COLUMNS + ELIGIBILITY_COLUMNS
AGE_FLAGS = ["age_masked_flag", "age_missing_flag", "age_invalid_flag"]
TEMPORAL_FLAGS = ["offset_inversion_flag", "hospital_admit_offset_positive_flag", "unit_los_invalid_flag", "hospital_discharge_offset_invalid_flag", "hospital_admit_offset_missing_flag"]
QUALITY_FLAGS = ["unit_expired_hospital_alive_flag", "unit_outcome_missing_flag", "unit_outcome_invalid_flag", "mixed_hospital_outcome_flag", "any_temporal_anomaly_flag"]
CHUNK_SIZE = 8 * 1024 * 1024
SUCCESS_FILE = RESULTS_DIR / "cohort_success.txt"
FAILURE_REPORT = RESULTS_DIR / "cohort_failed.txt"
def calculate_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            chunk = file.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()
def file_identity(path):
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, stat.st_dev)
def validate(condition, message):
    if not condition:
        raise RuntimeError(message)
def log_distribution(patient, columns, log):
    for column in columns:
        log(f"\n{column}")
        counts = patient[column].value_counts(dropna=False)
        for value, count in counts.items():
            log(f"{value}: {count:,}")
def write_cohort_files(static, labels):
    static_temp = COHORT_STATIC_FILE.with_suffix(".tmp.parquet")
    labels_temp = COHORT_LABELS_FILE.with_suffix(".tmp.parquet")
    try:
        static.to_parquet(static_temp, index=False, compression="snappy", engine="pyarrow")
        labels.to_parquet(labels_temp, index=False, compression="snappy", engine="pyarrow")
        saved_static = pd.read_parquet(static_temp, engine="pyarrow")
        saved_labels = pd.read_parquet(labels_temp, engine="pyarrow")
        pd.testing.assert_frame_equal(static, saved_static, check_dtype=True)
        pd.testing.assert_frame_equal(labels, saved_labels, check_dtype=True)
        validate(saved_static[STAY_COLUMN].equals(saved_labels[STAY_COLUMN]), "Saved cohort identifiers are not aligned")
        validate(saved_static[STAY_COLUMN].is_unique, "Duplicate identifiers in saved static inputs")
        validate(saved_labels[STAY_COLUMN].is_unique, "Duplicate identifiers in saved labels")
        os.replace(static_temp, COHORT_STATIC_FILE)
        os.replace(labels_temp, COHORT_LABELS_FILE)
    finally:
        static_temp.unlink(missing_ok=True)
        labels_temp.unlink(missing_ok=True)
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SUCCESS_FILE.unlink(missing_ok=True)
    report = []
    report_temp = COHORT_REPORT.with_suffix(".tmp")
    success_temp = SUCCESS_FILE.with_suffix(".tmp")
    def log(message):
        message = str(message)
        print(message)
        report.append(message)
    try:
        log("eICU External Validation Cohort Construction")
        log(f"Execution time UTC: {datetime.now(timezone.utc).isoformat()}")
        log(f"Python version: {sys.version}")
        log(f"Script SHA256: {calculate_sha256(Path(__file__).resolve())}")
        log("\nInput Provenance")
        validate(PATIENT_FILE.is_file(), f"Patient file not found: {PATIENT_FILE}")
        initial_identity = file_identity(PATIENT_FILE)
        expected_hash = expected_sha256(PATIENT_FILE)
        actual_hash = calculate_sha256(PATIENT_FILE)
        log(f"Patient file: {PATIENT_FILE.resolve()}")
        log(f"Compressed file size: {initial_identity[0]:,} bytes")
        log(f"Expected SHA256: {expected_hash}")
        log(f"Actual SHA256: {actual_hash}")
        validate(actual_hash == expected_hash, "Patient file SHA256 verification failed")
        validate(file_identity(PATIENT_FILE) == initial_identity, "Patient file changed during checksum verification")
        log("Patient file integrity: PASS")
        log(f"Pandas version: {pd.__version__}")
        log(f"NumPy version: {np.__version__}")
        log(f"PyArrow version: {pyarrow.__version__}")
        available_columns = pd.read_csv(PATIENT_FILE, nrows=0).columns.tolist()
        missing_columns = sorted(set(REQUIRED_COLUMNS) - set(available_columns))
        validate(not missing_columns, f"Missing required columns: {missing_columns}")
        patient = pd.read_csv(PATIENT_FILE, usecols=REQUIRED_COLUMNS, dtype={"age": "string", CLUSTER_COLUMN: "string"}, low_memory=False)
        validate(file_identity(PATIENT_FILE) == initial_identity, "Patient file changed during cohort loading")
        initial_rows = len(patient)
        initial_patients = patient[CLUSTER_COLUMN].nunique()
        initial_hospitals = patient[HOSPITAL_COLUMN].nunique()
        log("\nRaw Patient Table")
        log(f"ICU stays: {initial_rows:,}")
        log(f"Unique patients: {initial_patients:,}")
        log(f"Unique hospitals: {initial_hospitals:,}")
        log(f"Unique hospitalizations: {patient['patienthealthsystemstayid'].nunique():,}")
        validate(initial_rows == EXPECTED_RAW_PATIENT_ROWS, "Unexpected raw patient row count")
        validate(initial_patients == EXPECTED_RAW_UNIQUE_PATIENTS, "Unexpected raw unique patient count")
        validate(initial_hospitals == EXPECTED_RAW_HOSPITALS, "Unexpected raw hospital count")
        log("\nIdentifier Validation")
        for column in KEY_COLUMNS:
            missing = patient[column].isna().sum()
            log(f"Missing {column}: {missing:,}")
            validate(missing == 0, f"Missing identifiers in {column}")
        blank_patient_ids = patient[CLUSTER_COLUMN].str.strip().eq("").sum()
        validate(blank_patient_ids == 0, "Blank patient identifiers detected")
        duplicate_stays = patient[STAY_COLUMN].duplicated().sum()
        log(f"Duplicate ICU stay IDs: {duplicate_stays:,}")
        validate(duplicate_stays == 0, "Duplicate ICU stay identifiers detected")
        hospitalization_patient_counts = patient.groupby("patienthealthsystemstayid")[CLUSTER_COLUMN].nunique()
        validate(hospitalization_patient_counts.le(1).all(), "Hospitalization linked to multiple patient identifiers")
        hospitalization_hospital_counts = patient.groupby("patienthealthsystemstayid")[HOSPITAL_COLUMN].nunique()
        validate(hospitalization_hospital_counts.le(1).all(), "Hospitalization linked to multiple hospitals")
        log("Identifier validation: PASS")
        log("\nRaw Static Variable Distributions")
        log_distribution(patient, STATIC_COLUMNS, log)
        log("\nHospital Outcome Validation")
        hospital_status = patient["hospitaldischargestatus"].astype("string").str.strip().replace("", pd.NA)
        unit_status = patient["unitdischargestatus"].astype("string").str.strip().replace("", pd.NA)
        patient["hospitaldischargestatus"] = hospital_status
        patient["unitdischargestatus"] = unit_status
        missing_outcome = hospital_status.isna()
        known_outcome = hospital_status.isin(VALID_OUTCOMES)
        invalid_outcome = hospital_status.notna() & ~known_outcome
        missing_outcome_count = int(missing_outcome.sum())
        invalid_outcome_count = int(invalid_outcome.sum())
        log(f"Missing hospital outcomes: {missing_outcome_count:,}")
        log(f"Invalid hospital outcomes: {invalid_outcome_count:,}")
        log(f"Known hospital outcomes: {known_outcome.sum():,}")
        validate(missing_outcome_count == EXPECTED_RAW_MISSING_OUTCOMES, "Unexpected missing hospital outcome count")
        known_by_hospitalization = known_outcome.groupby(patient["patienthealthsystemstayid"]).any()
        missing_by_hospitalization = missing_outcome.groupby(patient["patienthealthsystemstayid"]).any()
        mixed_hospitalizations = known_by_hospitalization & missing_by_hospitalization
        mixed_ids = mixed_hospitalizations[mixed_hospitalizations].index
        patient["mixed_hospital_outcome_flag"] = patient["patienthealthsystemstayid"].isin(mixed_ids).astype("int8")
        log(f"Hospitalizations with mixed known and missing outcomes: {len(mixed_ids):,}")
        log(f"ICU stays in mixed-outcome hospitalizations: {patient['mixed_hospital_outcome_flag'].sum():,}")
        contradiction = unit_status.eq("Expired").fillna(False) & hospital_status.eq("Alive").fillna(False)
        patient["unit_expired_hospital_alive_flag"] = contradiction.astype("int8")
        patient["unit_outcome_missing_flag"] = unit_status.isna().astype("int8")
        patient["unit_outcome_invalid_flag"] = (unit_status.notna() & ~unit_status.isin(VALID_OUTCOMES)).astype("int8")
        log(f"ICU expired but hospital alive: {patient['unit_expired_hospital_alive_flag'].sum():,}")
        log(f"Missing ICU outcomes: {patient['unit_outcome_missing_flag'].sum():,}")
        log(f"Invalid ICU outcomes: {patient['unit_outcome_invalid_flag'].sum():,}")
        patient = patient.loc[known_outcome].copy()
        status_counts = patient.groupby("patienthealthsystemstayid")["hospitaldischargestatus"].nunique()
        inconsistent_ids = status_counts[status_counts > 1].index
        inconsistent_mask = patient["patienthealthsystemstayid"].isin(inconsistent_ids)
        inconsistent_count = int(inconsistent_mask.sum())
        log(f"Hospitalizations with conflicting known outcomes: {len(inconsistent_ids):,}")
        log(f"ICU stays excluded for conflicting known outcomes: {inconsistent_count:,}")
        patient = patient.loc[~inconsistent_mask].copy()
        patient[LABEL_COLUMN] = patient["hospitaldischargestatus"].map(OUTCOME_MAPPING).astype("int8")
        log("\nAge Quality Audit")
        age_text = patient["age"].astype("string").str.strip().replace("", pd.NA)
        masked_age = age_text.str.fullmatch(r">\s*89", na=False)
        missing_age = age_text.isna()
        parsed_age = pd.to_numeric(age_text, errors="coerce").astype("float64")
        invalid_age = age_text.notna() & ~masked_age & (parsed_age.isna() | ~np.isfinite(parsed_age) | parsed_age.lt(0))
        patient["age_raw"] = age_text
        patient["age_masked_flag"] = masked_age.astype("int8")
        patient["age_missing_flag"] = missing_age.astype("int8")
        patient["age_invalid_flag"] = invalid_age.astype("int8")
        log(f"Masked ages: {masked_age.sum():,}")
        log(f"Missing ages: {missing_age.sum():,}")
        log(f"Invalid ages: {invalid_age.sum():,}")
        log(f"Numeric ages below 18: {((parsed_age >= 0) & (parsed_age < 18)).sum():,}")
        log("Raw ages retained without numeric substitution")
        log("Age harmonization deferred to feature preparation")
        log("\nTemporal Quality Audit")
        offset_columns = ["hospitaladmitoffset", "hospitaldischargeoffset", "unitdischargeoffset"]
        for column in offset_columns:
            raw_offset = patient[column]
            numeric_offset = pd.to_numeric(raw_offset, errors="coerce")
            invalid_offset = raw_offset.notna() & (numeric_offset.isna() | ~np.isfinite(numeric_offset))
            log(f"Invalid numeric values in {column}: {invalid_offset.sum():,}")
            patient[column] = numeric_offset.where(np.isfinite(numeric_offset), np.nan)
        patient["offset_inversion_flag"] = (patient["hospitaldischargeoffset"] < patient["unitdischargeoffset"]).astype("int8")
        patient["hospital_admit_offset_positive_flag"] = patient["hospitaladmitoffset"].gt(0).astype("int8")
        patient["unit_los_invalid_flag"] = (patient["unitdischargeoffset"].isna() | patient["unitdischargeoffset"].le(0)).astype("int8")
        patient["hospital_discharge_offset_invalid_flag"] = (patient["hospitaldischargeoffset"].isna() | patient["hospitaldischargeoffset"].le(0)).astype("int8")
        patient["hospital_admit_offset_missing_flag"] = patient["hospitaladmitoffset"].isna().astype("int8")
        patient["any_temporal_anomaly_flag"] = patient[TEMPORAL_FLAGS].any(axis=1).astype("int8")
        for column in TEMPORAL_FLAGS + QUALITY_FLAGS:
            log(f"{column}: {patient[column].sum():,}")
        log("Temporal anomalies retained for subsequent eligibility review")
        log("No outcome-stratified anomaly analysis used for eligibility")
        log("No minimum ICU length-of-stay restriction applied")
        log("No adult-only restriction applied")
        log("No first-stay-only restriction applied")
        log("\nOutcome-Eligible Static Variable Distributions")
        log_distribution(patient, STATIC_COLUMNS, log)
        log("\nOutcome-Eligible Cohort Summary")
        final_rows = len(patient)
        expected_rows = initial_rows - missing_outcome_count - invalid_outcome_count - inconsistent_count
        validate(final_rows > 0, "No outcome-eligible ICU stays remain")
        validate(final_rows == expected_rows, "Cohort row conservation failed")
        deaths = int(patient[LABEL_COLUMN].sum())
        survivors = final_rows - deaths
        log(f"Initial ICU stays: {initial_rows:,}")
        log(f"Excluded missing outcomes: {missing_outcome_count:,}")
        log(f"Excluded invalid outcomes: {invalid_outcome_count:,}")
        log(f"Excluded conflicting outcomes: {inconsistent_count:,}")
        log(f"Outcome-eligible ICU stays: {final_rows:,}")
        log(f"Unique patients: {patient[CLUSTER_COLUMN].nunique():,}")
        log(f"Unique hospitalizations: {patient['patienthealthsystemstayid'].nunique():,}")
        log(f"Unique hospitals: {patient[HOSPITAL_COLUMN].nunique():,}")
        log(f"Alive: {survivors:,}")
        log(f"Expired: {deaths:,}")
        log(f"Hospital mortality prevalence: {deaths / final_rows:.6f}")
        stays_per_patient = patient.groupby(CLUSTER_COLUMN)[STAY_COLUMN].nunique()
        stays_per_hospitalization = patient.groupby("patienthealthsystemstayid")[STAY_COLUMN].nunique()
        log(f"Patients with multiple ICU stays: {(stays_per_patient > 1).sum():,}")
        log(f"Hospitalizations with multiple ICU stays: {(stays_per_hospitalization > 1).sum():,}")
        log("\nPredictor and Outcome Separation")
        static_output_columns = [STAY_COLUMN, "gender", "age_raw", "ethnicity", "hospitaladmitsource", "unittype", "unitvisitnumber", "unitadmitsource", "unitstaytype"] + AGE_FLAGS
        labels_output_columns = KEY_COLUMNS + ELIGIBILITY_COLUMNS + [LABEL_COLUMN] + TEMPORAL_FLAGS + QUALITY_FLAGS + AGE_FLAGS
        patient = patient.sort_values(STAY_COLUMN).reset_index(drop=True)
        identity_data = patient[[STAY_COLUMN, LABEL_COLUMN]].to_csv(index=False, lineterminator="\n").encode("utf-8")
        identity_hash = hashlib.sha256(identity_data).hexdigest()
        log(f"Sorted stay identifiers and labels SHA256: {identity_hash}")
        static = patient[static_output_columns].copy()
        labels = patient[labels_output_columns].copy()
        forbidden_predictors = set(labels_output_columns) - {STAY_COLUMN, *AGE_FLAGS}
        validate(not set(static.columns).intersection(forbidden_predictors), "Restricted eligibility or outcome columns found in static inputs")
        validate("age_numeric" not in static.columns, "Unverified numeric age substitution detected")
        validate(LABEL_COLUMN not in static.columns, "Outcome leakage detected")
        log(f"Static input columns: {len(static.columns)}")
        log(f"Label and eligibility columns: {len(labels.columns)}")
        log("Admission-time auxiliary fields retained for harmonization")
        log("Auxiliary fields and quality flags are not additional model predictors")
        log("\nMissing Data Audit")
        for column in static.columns:
            log(f"Static input missing {column}: {static[column].isna().sum():,}")
        for column in labels.columns:
            log(f"Eligibility data missing {column}: {labels[column].isna().sum():,}")
        log("Unresolved raw predictor values retained for frozen preprocessing")
        log("No external-cohort imputation statistics calculated")
        log("No missing hospital outcomes retained")
        log("Static inputs are not inference-ready")
        log("\nFinal Cohort Validation")
        checks = {
            "Row conservation": final_rows == expected_rows,
            "Static row count": len(static) == final_rows,
            "Label row count": len(labels) == final_rows,
            "Static unique stay identifiers": static[STAY_COLUMN].is_unique,
            "Label unique stay identifiers": labels[STAY_COLUMN].is_unique,
            "Static and label alignment": static[STAY_COLUMN].equals(labels[STAY_COLUMN]),
            "Complete identifiers": labels[KEY_COLUMNS].notna().all().all(),
            "Complete mortality labels": labels[LABEL_COLUMN].notna().all(),
            "Binary mortality labels": labels[LABEL_COLUMN].isin([0, 1]).all(),
            "Hospitalization outcome consistency": labels.groupby("patienthealthsystemstayid")[LABEL_COLUMN].nunique().le(1).all(),
            "No restricted predictors": not set(static.columns).intersection(forbidden_predictors),
            "No numeric age substitution": "age_numeric" not in static.columns,
            "Unique static column names": static.columns.is_unique,
            "Unique eligibility column names": labels.columns.is_unique
        }
        for name, passed in checks.items():
            log(f"{name}: {'PASS' if passed else 'FAIL'}")
        validate(all(checks.values()), "Cohort validation failed")
        log("\nSaving Cohort Files")
        write_cohort_files(static, labels)
        static_hash = calculate_sha256(COHORT_STATIC_FILE)
        labels_hash = calculate_sha256(COHORT_LABELS_FILE)
        log(f"Static inputs file: {COHORT_STATIC_FILE}")
        log(f"Static inputs SHA256: {static_hash}")
        log(f"Labels and eligibility file: {COHORT_LABELS_FILE}")
        log(f"Labels and eligibility SHA256: {labels_hash}")
        log("Parquet round-trip validation: PASS")
        log("FINAL RESULT: OUTCOME-ELIGIBLE COHORT VALIDATION PASSED")
        log("Final model eligibility and feature harmonization pending")
        report_temp.write_text("\n".join(report) + "\n", encoding="utf-8")
        success_temp.write_text(f"{COHORT_STATIC_FILE.name} {static_hash}\n{COHORT_LABELS_FILE.name} {labels_hash}\n", encoding="utf-8")
        FAILURE_REPORT.unlink(missing_ok=True)
        os.replace(report_temp, COHORT_REPORT)
        os.replace(success_temp, SUCCESS_FILE)
    except Exception as error:
        SUCCESS_FILE.unlink(missing_ok=True)
        log(f"\nCOHORT CONSTRUCTION FAILED: {type(error).__name__}: {error}")
        FAILURE_REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
        raise
    finally:
        report_temp.unlink(missing_ok=True)
        success_temp.unlink(missing_ok=True)
if __name__ == "__main__":
    main()