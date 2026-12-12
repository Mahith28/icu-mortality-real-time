import hashlib
import io
import importlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import xgboost as xgb

features = importlib.import_module("10_feature_engineering")
MODEL_DIR = Path(__file__).resolve().parent.parent
XGB_PATH = MODEL_DIR / "xgb_clean/checkpoints/icu_mortality_xgboost_clean.json"
LSTM_PATH = MODEL_DIR / "lstm_clean/checkpoints/lstm_adaptive_best.pt"
CALIBRATION_PATH = MODEL_DIR / "ensemble/results/calibration_models.json"
WEIGHT_PATH = MODEL_DIR / "ensemble/results/selected_ensemble_weight.txt"
THRESHOLD_PATH = MODEL_DIR / "ensemble/results/locked_ensemble_threshold.json"
EXPECTED_HASHES = {
    XGB_PATH: "595febde96d74eaaab13ef0533f70de82c05df112abd8a5a8a56c8938400923f",
    LSTM_PATH: "2e7134a5e9a658cef3d474030f8c4d2a4539a7f247d1bf69287f8f0d4301d56b",
    CALIBRATION_PATH: "a79fea6330d17ae1920e7272dc09dd5bd15d9fd42bc4e0d5c7884cb6a79b2ce7",
    WEIGHT_PATH: "908396211d5369cea130f98b6240260edc65a2ea25f53e22c3ed40a4411e4faa",
    THRESHOLD_PATH: "a34d3062f8be2795d62715647bfc54cab36ec6de02b207d66990de7c584bf61f"
}
MAX_SEQ_LEN = features.MAX_SEQ_LEN
TEMPORAL_COUNT = features.TEMPORAL_COUNT
STATIC_COUNT = features.STATIC_COUNT
FEATURE_COUNT = features.FEATURE_COUNT
LSTM_INPUT_SIZE = TEMPORAL_COUNT * 2
DEFAULT_LSTM_BATCH_SIZE = 1024
BEST_ITERATION = 243
XGB_WEIGHT = 0.48
LSTM_WEIGHT = 0.52
THRESHOLD = 0.108

class ICU_LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=LSTM_INPUT_SIZE, hidden_size=128, num_layers=2, batch_first=True, dropout=0.3)
        self.static_network = nn.Sequential(nn.Linear(STATIC_COUNT, 64), nn.ReLU(), nn.Dropout(0.3))
        self.fusion = nn.Sequential(nn.Linear(192, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, temporal, padding_mask, static):
        lengths = torch.clamp((padding_mask == 0).sum(dim=1).long(), min=1, max=MAX_SEQ_LEN)
        packed = nn.utils.rnn.pack_padded_sequence(temporal, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        temporal_output = hidden[-1]
        static_output = self.static_network(static)
        return self.fusion(torch.cat([temporal_output, static_output], dim=1)).squeeze(1)

    def forward_dense(self, temporal, lengths, static):
        output, _ = self.lstm(temporal)
        temporal_output = output[torch.arange(len(output), device=output.device), lengths - 1]
        static_output = self.static_network(static)
        return self.fusion(torch.cat([temporal_output, static_output], dim=1)).squeeze(1)

def read_verified_artifact(path):
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != EXPECTED_HASHES[path]:
        raise RuntimeError(f"Frozen artifact checksum mismatch: {path}")
    return data

def verify_artifacts():
    return {path: read_verified_artifact(path) for path in EXPECTED_HASHES}

def load_models(device="cuda"):
    verified = verify_artifacts()
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    booster = xgb.Booster()
    booster.load_model(bytearray(verified[XGB_PATH]))
    booster.set_param({"device": "cpu", "nthread": 4})
    best_iteration = getattr(booster, "best_iteration", None)
    if booster.num_features() != FEATURE_COUNT or best_iteration != BEST_ITERATION or booster.num_boosted_rounds() != 274:
        raise RuntimeError("Unexpected XGBoost model configuration")
    checkpoint = torch.load(io.BytesIO(verified[LSTM_PATH]), map_location="cpu", weights_only=True)
    model = ICU_LSTM()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    calibration = json.loads(verified[CALIBRATION_PATH])
    threshold = json.loads(verified[THRESHOLD_PATH])
    weights = dict(line.split(":", 1) for line in verified[WEIGHT_PATH].decode("utf-8").splitlines() if line.strip())
    if float(weights["XGB weight"]) != XGB_WEIGHT or float(weights["LSTM weight"]) != LSTM_WEIGHT:
        raise RuntimeError("Unexpected ensemble weights")
    if threshold["threshold"] != THRESHOLD or threshold["xgb_weight"] != XGB_WEIGHT or threshold["lstm_weight"] != LSTM_WEIGHT:
        raise RuntimeError("Unexpected locked threshold configuration")
    expected_calibration = {"xgb_intercept": -1.6827572668493167, "xgb_coefficient": 1.2964222172584006, "lstm_intercept": -1.4879018224914522, "lstm_coefficient": 0.6916860069585927}
    if any(calibration[key] != value for key, value in expected_calibration.items()):
        raise RuntimeError("Unexpected calibration coefficients")
    artifacts = features.load_frozen_artifacts(MODEL_DIR)
    return booster, model, calibration, artifacts

def validate_probabilities(probabilities):
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 1 or not len(probabilities) or not np.isfinite(probabilities).all() or np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Invalid probability vector")
    return probabilities

def predict_xgb(booster, matrix, inplace=False):
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_COUNT or not len(matrix) or np.isinf(matrix).any():
        raise ValueError("Invalid XGBoost feature matrix")
    if inplace:
        probabilities = booster.inplace_predict(matrix, iteration_range=(0, BEST_ITERATION + 1), missing=np.nan)
    else:
        probabilities = booster.predict(xgb.DMatrix(matrix, missing=np.nan), iteration_range=(0, BEST_ITERATION + 1))
    return validate_probabilities(probabilities)

@torch.inference_mode()
def predict_lstm(model, sequences, padding_mask, static_batch, dense=False, batch_size=DEFAULT_LSTM_BATCH_SIZE):
    if model.training:
        raise RuntimeError("LSTM must be in evaluation mode")
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("Invalid LSTM batch size")
    sequences = np.asarray(sequences, dtype=np.float32)
    padding_mask = np.asarray(padding_mask)
    static_batch = np.asarray(static_batch, dtype=np.float32)
    if sequences.ndim != 3 or sequences.shape[1:] != (MAX_SEQ_LEN, LSTM_INPUT_SIZE) or not len(sequences):
        raise ValueError("Invalid LSTM sequence shape")
    count = len(sequences)
    if padding_mask.shape != (count, MAX_SEQ_LEN) or static_batch.shape != (count, STATIC_COUNT):
        raise ValueError("Invalid LSTM mask or static shape")
    device = next(model.parameters()).device
    probabilities = np.empty(count, dtype=np.float32)
    positions = np.arange(MAX_SEQ_LEN)[None, :]
    for start in range(0, count, batch_size):
        end = min(start + batch_size, count)
        sequence_chunk = sequences[start:end]
        mask_chunk = padding_mask[start:end]
        static_chunk = static_batch[start:end]
        if not np.isfinite(sequence_chunk).all() or not np.isfinite(static_chunk).all():
            raise ValueError("Nonfinite LSTM inputs")
        if not np.all((mask_chunk == 0) | (mask_chunk == 1)):
            raise ValueError("Invalid padding mask")
        lengths = (mask_chunk == 0).sum(axis=1)
        if np.any(lengths == 0) or not np.array_equal(mask_chunk == 0, positions < lengths[:, None]):
            raise ValueError("Invalid right padding")
        temporal = torch.from_numpy(sequence_chunk).to(device)
        static = torch.from_numpy(static_chunk).to(device)
        if dense:
            logits = model.forward_dense(temporal, torch.from_numpy(lengths).to(device), static)
        else:
            logits = model(temporal, torch.from_numpy(mask_chunk.astype(np.int64, copy=False)), static)
        probabilities[start:end] = validate_probabilities(torch.sigmoid(logits).cpu().numpy())
        del temporal, static, logits
    return validate_probabilities(probabilities)

def calibrate(probabilities, intercept, coefficient):
    probabilities = validate_probabilities(probabilities).astype(np.float64)
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped))
    return validate_probabilities(1.0 / (1.0 + np.exp(-(intercept + coefficient * logits))))

def ensemble_predictions(xgb_raw, lstm_raw, calibration):
    xgb_raw = validate_probabilities(xgb_raw)
    lstm_raw = validate_probabilities(lstm_raw)
    if xgb_raw.shape != lstm_raw.shape:
        raise ValueError("Prediction alignment mismatch")
    xgb_calibrated = calibrate(xgb_raw, calibration["xgb_intercept"], calibration["xgb_coefficient"])
    lstm_calibrated = calibrate(lstm_raw, calibration["lstm_intercept"], calibration["lstm_coefficient"])
    ensemble = validate_probabilities(XGB_WEIGHT * xgb_calibrated + LSTM_WEIGHT * lstm_calibrated)
    prediction = (ensemble >= THRESHOLD).astype(np.int8)
    return xgb_calibrated, lstm_calibrated, ensemble, prediction
