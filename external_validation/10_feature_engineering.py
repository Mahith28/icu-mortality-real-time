import numpy as np
VITALS = ("Heart_Rate", "SBP", "DBP", "MAP", "Respiratory_Rate", "Temp", "SpO2", "GCS_Eye", "GCS_Verbal", "GCS_Motor")
# Map the external temperature prefix to the original trained feature name.
MODEL_VITALS = tuple("Temperature" if vital == "Temp" else vital for vital in VITALS)
STATISTICS = ("mean", "min", "max", "last")
TEMPORAL_COUNT = 54
STATIC_COUNT = 83
FEATURE_COUNT = 137
MAX_SEQ_LEN = 120
WINDOW_MINUTES = 5
HR_INDEX = VITALS.index("Heart_Rate")
MAP_INDEX = VITALS.index("MAP")
RR_INDEX = VITALS.index("Respiratory_Rate")
GCS_INDICES = tuple(VITALS.index(vital) for vital in ("GCS_Eye", "GCS_Verbal", "GCS_Motor"))
MEAN_INDEX = STATISTICS.index("mean")
LAST_INDEX = STATISTICS.index("last")
TEMPORAL_NAMES = tuple(f"{vital}_{stat}" for vital in MODEL_VITALS for stat in STATISTICS) + tuple(f"{vital}_missing" for vital in MODEL_VITALS) + ("HR_trend", "MAP_trend", "RR_trend", "GCS_Total_last")
WINDOW_COLUMNS = ("stay_id", "window_id") + tuple(f"{vital}_{stat}" for vital in VITALS for stat in STATISTICS) + tuple(f"{vital}_{offset}" for vital in VITALS for offset in ("last_measurement_offset", "last_availability_offset"))
assert len(TEMPORAL_NAMES) == TEMPORAL_COUNT
assert len(set(TEMPORAL_NAMES)) == TEMPORAL_COUNT
assert TEMPORAL_COUNT + STATIC_COUNT == FEATURE_COUNT
assert len(WINDOW_COLUMNS) == 62
def build_temporal_features(window_ids, aggregates, measurement_offsets, availability_offsets):
    """Construct features for one chronological stay while preserving current observations and preventing older delayed measurements from replacing newer carry-forward states."""
    window_ids = np.asarray(window_ids)
    aggregates = np.asarray(aggregates, dtype=np.float64)
    measurement_offsets = np.asarray(measurement_offsets, dtype=np.float64)
    availability_offsets = np.asarray(availability_offsets, dtype=np.float64)
    if window_ids.ndim != 1 or window_ids.size == 0 or not np.issubdtype(window_ids.dtype, np.integer):
        raise ValueError("Invalid window identifiers")
    n = len(window_ids)
    if np.any(window_ids < 0) or np.any(window_ids[1:] <= window_ids[:-1]):
        raise ValueError("Windows must be strictly chronological and unique")
    if aggregates.shape != (n, 10, 4) or measurement_offsets.shape != (n, 10) or availability_offsets.shape != (n, 10):
        raise ValueError("Invalid physiological input dimensions")
    if np.isinf(aggregates).any() or np.isinf(measurement_offsets).any() or np.isinf(availability_offsets).any():
        raise ValueError("Infinite physiological inputs")
    observed = np.isfinite(aggregates[:, :, LAST_INDEX])
    if not np.array_equal(np.isfinite(aggregates), np.broadcast_to(observed[:, :, None], aggregates.shape)):
        raise ValueError("Inconsistent aggregate missingness")
    if not np.array_equal(np.isfinite(measurement_offsets), observed) or not np.array_equal(np.isfinite(availability_offsets), observed):
        raise ValueError("Inconsistent availability metadata")
    if np.any(~observed.any(axis=1)):
        raise ValueError("Empty observed window")
    invalid_offsets = observed & ((measurement_offsets < 0) | (availability_offsets < measurement_offsets) | (measurement_offsets != np.floor(measurement_offsets)) | (availability_offsets != np.floor(availability_offsets)) | (np.floor(availability_offsets / WINDOW_MINUTES) != window_ids[:, None]))
    if np.any(invalid_offsets):
        raise ValueError("Invalid measurement or availability offsets")
    filled = aggregates.copy()
    rows = np.arange(n, dtype=np.int64)
    for vital in range(10):
        present = observed[:, vital]
        measurements = np.where(present, measurement_offsets[:, vital], -1)
        latest_measurements = np.maximum.accumulate(measurements)
        updates = present & (measurements == latest_measurements)
        state_indices = np.maximum.accumulate(np.where(updates, rows, -1))
        carry = (~present) & (state_indices >= 0)
        filled[carry, vital, :] = aggregates[state_indices[carry], vital, :]
    temporal = np.empty((n, TEMPORAL_COUNT), dtype=np.float64)
    temporal[:, :40] = filled.reshape(n, 40)
    temporal[:, 40:50] = (~observed).astype(np.float64)
    temporal[:, 50] = filled[:, HR_INDEX, LAST_INDEX] - filled[:, HR_INDEX, MEAN_INDEX]
    temporal[:, 51] = filled[:, MAP_INDEX, LAST_INDEX] - filled[:, MAP_INDEX, MEAN_INDEX]
    temporal[:, 52] = filled[:, RR_INDEX, LAST_INDEX] - filled[:, RR_INDEX, MEAN_INDEX]
    temporal[:, 53] = np.nansum(filled[:, GCS_INDICES, LAST_INDEX], axis=1)
    if np.isinf(temporal).any() or np.any(np.abs(temporal) > np.finfo(np.float32).max):
        raise ValueError("Temporal features exceed float32 numerical limits")
    return temporal.astype(np.float32)
def build_xgb_features(temporal, static):
    """Combine temporal and frozen static features while preserving temporal NaN values."""
    temporal = np.asarray(temporal, dtype=np.float32)
    static = np.asarray(static, dtype=np.float32)
    if temporal.ndim != 2 or temporal.shape[1] != TEMPORAL_COUNT:
        raise ValueError("Invalid temporal feature dimensions")
    if static.shape != (STATIC_COUNT,) or not np.isfinite(static).all():
        raise ValueError("Invalid static feature vector")
    if np.isinf(temporal).any():
        raise ValueError("Infinite temporal features")
    features = np.empty((len(temporal), FEATURE_COUNT), dtype=np.float32)
    features[:, :TEMPORAL_COUNT] = temporal
    features[:, TEMPORAL_COUNT:] = static
    return features
def load_frozen_artifacts(model_dir):
    import hashlib
    import json
    from pathlib import Path
    model_dir = Path(model_dir)
    paths = {"features": model_dir / "real_time/artifacts/feature_names.json", "imputation": model_dir / "lstm_clean/results/lstm_imputation_values.json", "normalization": model_dir / "lstm_clean/results/lstm_normalization_stats.json"}
    expected_hashes = {"features": "4367e5957bc3a5839abd9be36ba701feaa6e4f9354de1bc923e0b6a461cc4636", "imputation": "ea9f511c23c25ab74c84849fd0e79c0917cab4d8621658371412667bb744c412", "normalization": "bb91ae61bb86111d74387d4d8caac378c8bd18aa263a211a5de6fd01df50d0fd"}
    artifacts = {}
    for name, path in paths.items():
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected_hashes[name]:
            raise RuntimeError(f"Frozen artifact checksum mismatch: {name}")
        artifacts[name] = json.loads(content)
    names = artifacts["features"]
    feature_names = tuple(names["feature_names"])
    if len(feature_names) != FEATURE_COUNT or len(set(feature_names)) != FEATURE_COUNT or feature_names[:TEMPORAL_COUNT] != TEMPORAL_NAMES or tuple(names["temporal_feature_names"]) != TEMPORAL_NAMES:
        raise ValueError("Frozen feature ordering mismatch")
    imputation = artifacts["imputation"]
    if set(imputation) != {str(i) for i in range(TEMPORAL_COUNT)}:
        raise ValueError("Invalid frozen imputation indices")
    normalization = artifacts["normalization"]
    expected_metadata = {"method": "train_only_standardization", "temporal_features": 54, "missing_mask_features": 54, "lstm_input_features": 108, "static_features": 83, "max_sequence_length": 120, "training_rows_used": 841619}
    for name, expected in expected_metadata.items():
        if normalization.get(name) != expected:
            raise ValueError(f"Invalid normalization metadata: {name}")
    result = {"feature_names": feature_names, "imputation": np.asarray([imputation[str(i)] for i in range(TEMPORAL_COUNT)], dtype=np.float32)}
    for name, count in (("temporal_mean", TEMPORAL_COUNT), ("temporal_std", TEMPORAL_COUNT), ("static_mean", STATIC_COUNT), ("static_std", STATIC_COUNT)):
        values = np.asarray(normalization[name], dtype=np.float32)
        if values.shape != (count,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid normalization values: {name}")
        if name.endswith("_std") and np.any(values <= 0):
            raise ValueError(f"Nonpositive normalization standard deviation: {name}")
        result[name] = values
    if result["imputation"].shape != (TEMPORAL_COUNT,) or not np.isfinite(result["imputation"]).all():
        raise ValueError("Invalid frozen imputation values")
    for value in result.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return result
def prepare_lstm_features(temporal, static, artifacts):
    """Apply frozen imputation and normalization while preserving original missingness mask semantics."""
    temporal = np.asarray(temporal, dtype=np.float32)
    static = np.asarray(static, dtype=np.float32)
    if temporal.ndim != 2 or temporal.shape[1] != TEMPORAL_COUNT or len(temporal) == 0:
        raise ValueError("Invalid LSTM temporal dimensions")
    if static.shape != (STATIC_COUNT,) or not np.isfinite(static).all():
        raise ValueError("Invalid LSTM static vector")
    if np.isinf(temporal).any():
        raise ValueError("Infinite LSTM temporal inputs")
    missing = np.isnan(temporal)
    imputed = np.where(missing, artifacts["imputation"], temporal).astype(np.float32, copy=False)
    normalized = ((imputed - artifacts["temporal_mean"]) / artifacts["temporal_std"]).astype(np.float32, copy=False)
    normalized_static = ((static - artifacts["static_mean"]) / artifacts["static_std"]).astype(np.float32, copy=False)
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
    normalized_static = np.nan_to_num(normalized_static, nan=0.0, posinf=0.0, neginf=0.0)
    combined = np.concatenate((normalized, missing.astype(np.float32)), axis=1)
    return combined, normalized_static
def build_lstm_batch(combined, normalized_static, terminal_indices, artifacts):
    """Construct independent chronological rolling sequences with original right-padding semantics."""
    combined = np.asarray(combined, dtype=np.float32)
    normalized_static = np.asarray(normalized_static, dtype=np.float32)
    terminal_indices = np.asarray(terminal_indices)
    if combined.ndim != 2 or combined.shape[1] != 2 * TEMPORAL_COUNT or len(combined) == 0:
        raise ValueError("Invalid combined LSTM feature dimensions")
    if normalized_static.shape != (STATIC_COUNT,) or not np.isfinite(normalized_static).all():
        raise ValueError("Invalid normalized static vector")
    if terminal_indices.ndim != 1 or terminal_indices.size == 0 or not np.issubdtype(terminal_indices.dtype, np.integer):
        raise ValueError("Invalid terminal indices")
    if np.any(terminal_indices < 0) or np.any(terminal_indices >= len(combined)):
        raise ValueError("Terminal index outside stay history")
    if np.any(terminal_indices[1:] <= terminal_indices[:-1]):
        raise ValueError("Terminal indices must be unique and chronological")
    terminal_indices = terminal_indices.astype(np.int64, copy=False)
    lengths = np.minimum(terminal_indices + 1, MAX_SEQ_LEN)
    starts = terminal_indices - lengths + 1
    positions = np.arange(MAX_SEQ_LEN, dtype=np.int64)[None, :]
    valid = positions < lengths[:, None]
    indices = starts[:, None] + positions
    safe_indices = np.where(valid, indices, 0)
    sequences = combined[safe_indices]
    if not np.isfinite(sequences).all():
        raise ValueError("Nonfinite LSTM sequence inputs")
    masks = sequences[:, :, TEMPORAL_COUNT:]
    if np.any((masks != 0) & (masks != 1)):
        raise ValueError("Invalid LSTM missingness mask")
    padding_temporal = (np.zeros(TEMPORAL_COUNT, dtype=np.float32) - artifacts["temporal_mean"]) / artifacts["temporal_std"]
    padding_temporal = np.nan_to_num(padding_temporal, nan=0.0, posinf=0.0, neginf=0.0)
    padding_values = np.concatenate((padding_temporal, np.zeros(TEMPORAL_COUNT, dtype=np.float32)))
    sequences[~valid] = padding_values
    padding_mask = (~valid).astype(np.int64)
    static_batch = np.broadcast_to(normalized_static, (len(terminal_indices), STATIC_COUNT)).copy()
    return sequences, padding_mask, static_batch, lengths