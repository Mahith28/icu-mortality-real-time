import os
import json
from pathlib import Path
EXTERNAL_DIR = Path(__file__).resolve().parent
MODEL_DIR = EXTERNAL_DIR.parent
PROJECT_ROOT = MODEL_DIR.parent
EICU_DIR = Path(os.environ.get("EICU_DIR", str(Path.home() / "Datasets/eICU/physionet.org/files/eicu-crd/2.0"))).expanduser().resolve()
RESULTS_DIR = EXTERNAL_DIR / "results"
BACKUP_DIR = EXTERNAL_DIR / "backups"
INTERMEDIATE_DIR = EXTERNAL_DIR / "intermediate"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = RESULTS_DIR / "figures"
PATIENT_FILE = EICU_DIR / "patient.csv.gz"
VITAL_PERIODIC_FILE = EICU_DIR / "vitalPeriodic.csv.gz"
VITAL_APERIODIC_FILE = EICU_DIR / "vitalAperiodic.csv.gz"
CHECKSUM_FILE = EICU_DIR / "SHA256SUMS.txt"
_NURSE_CHARTING_PATH = EICU_DIR / "nurseCharting.csv.gz"
NURSE_VERIFICATION_RECORD = RESULTS_DIR / "nursecharting_verified.json"
COHORT_REPORT = RESULTS_DIR / "cohort.txt"
COHORT_STATIC_FILE = RESULTS_DIR / "cohort_static_inputs.parquet"
COHORT_LABELS_FILE = RESULTS_DIR / "cohort_labels_eligibility.parquet"
VITALS_DIR = INTERMEDIATE_DIR / "vitals"
GCS_DIR = INTERMEDIATE_DIR / "gcs"
WINDOWS_DIR = INTERMEDIATE_DIR / "windows"
FEATURES_DIR = INTERMEDIATE_DIR / "features"
XGB_DIR = MODEL_DIR / "xgb_clean"
LSTM_DIR = MODEL_DIR / "lstm_clean"
ENSEMBLE_DIR = MODEL_DIR / "ensemble"
REALTIME_DIR = MODEL_DIR / "real_time"
XGB_MODEL_FILE = XGB_DIR / "checkpoints/icu_mortality_xgboost_clean.json"
LSTM_MODEL_FILE = LSTM_DIR / "checkpoints/lstm_adaptive_best.pt"
LSTM_IMPUTATION_FILE = LSTM_DIR / "results/lstm_imputation_values.json"
LSTM_NORMALIZATION_FILE = LSTM_DIR / "results/lstm_normalization_stats.json"
CALIBRATION_FILE = ENSEMBLE_DIR / "results/calibration_models.json"
ENSEMBLE_WEIGHT_FILE = ENSEMBLE_DIR / "results/selected_ensemble_weight.txt"
ENSEMBLE_THRESHOLD_FILE = ENSEMBLE_DIR / "results/locked_ensemble_threshold.json"
REALTIME_FEATURE_NAMES_FILE = REALTIME_DIR / "artifacts/feature_names.json"
ENCODER_PIPELINE_DIR = PROJECT_ROOT / "Preprocessing/checkpoints/preprocessing_model_subject_safe"
EXPECTED_WINDOW_MINUTES = 5
EXPECTED_SEQ_LEN = 120
EXPECTED_FEATURES = 137
EXPECTED_TEMPORAL = 54
EXPECTED_STATIC = 83
BOOTSTRAP_SEED = 42
LABEL_COLUMN = "hospital_mortality_label"
CLUSTER_COLUMN = "uniquepid"
STAY_COLUMN = "patientunitstayid"
HOSPITAL_COLUMN = "hospitalid"
VALID_OUTCOMES = ("Alive", "Expired")
OUTCOME_MAPPING = {"Alive": 0, "Expired": 1}
EXPECTED_RAW_PATIENT_ROWS = 200859
EXPECTED_RAW_UNIQUE_PATIENTS = 139367
EXPECTED_RAW_HOSPITALS = 208
EXPECTED_RAW_MISSING_OUTCOMES = 1751
def normalize_hash(value):
    return str(value or "").strip().lower()
def expected_sha256(file_path):
    if not CHECKSUM_FILE.is_file():
        raise FileNotFoundError(CHECKSUM_FILE)
    matches = []
    for line in CHECKSUM_FILE.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2 and Path(parts[1].lstrip("*")).name == file_path.name:
            matches.append(normalize_hash(parts[0]))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one checksum for {file_path.name}")
    checksum = matches[0]
    if len(checksum) != 64 or any(character not in "0123456789abcdef" for character in checksum):
        raise RuntimeError(f"Invalid SHA256 entry for {file_path.name}")
    return checksum
def nurse_charting_file():
    if not _NURSE_CHARTING_PATH.is_file():
        raise FileNotFoundError(_NURSE_CHARTING_PATH)
    if not NURSE_VERIFICATION_RECORD.is_file():
        raise PermissionError("Nursing file has not passed integrity verification")
    try:
        with NURSE_VERIFICATION_RECORD.open("r", encoding="utf-8") as file:
            record = json.load(file)
    except (OSError, ValueError) as error:
        raise PermissionError(f"Unreadable nursing verification record: {error}") from error
    if not isinstance(record, dict):
        raise PermissionError("Invalid nursing verification record")
    if record.get("gzip_passed") is not True or record.get("sha256_passed") is not True:
        raise PermissionError("Nursing file integrity verification has not passed")
    if normalize_hash(record.get("sha256")) != expected_sha256(_NURSE_CHARTING_PATH):
        raise PermissionError("Nursing file checksum does not match the official checksum")
    if record.get("path") != str(_NURSE_CHARTING_PATH.resolve()):
        raise PermissionError("Nursing file path differs from the verified path")
    stat = _NURSE_CHARTING_PATH.stat()
    recorded_identity = (record.get("size_bytes"), record.get("mtime_ns"), record.get("ctime_ns"), record.get("inode"), record.get("device"))
    current_identity = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, stat.st_dev)
    if recorded_identity != current_identity:
        raise PermissionError("Nursing file has changed or been replaced since verification")
    return _NURSE_CHARTING_PATH