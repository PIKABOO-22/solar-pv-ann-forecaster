"""
Model Training Pipeline for SMJE 3203 AI Mini Project (Group 4).

Trains our single verified PyTorch neural network (`SolarBrain`: 5 -> 16 -> 16 -> 1,
385 trainable parameters) and benchmarks it against two classical baselines:
  1. Persistence Baseline: P_hat(t) = P(t - 1)
  2. Linear Regression Baseline (scikit-learn OLS)
  3. SolarBrain PyTorch ANN (5 -> 16 -> 16 -> 1, cyclical hour_sin / hour_cos)

Enforces strict zero-leakage scaling (StandardScaler fit on Train ONLY),
early stopping with best-validation-loss checkpointing, and a physics-based
inference guard (clamp >= 0.0 and AC_POWER = 0.0 when IRRADIATION <= 1e-4).
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.model.predict import (
    DEFAULT_IRRAD_THRESHOLD,
    FEATURE_COLS,
    SolarBrain,
    SolarPowerPredictor,
    TARGET_COL,
    apply_physics_guard,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

# Reproducibility & training hyperparameters
SEED = 42
HIDDEN_DIM = 16
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS = 300
EARLY_STOP_PATIENCE = 40


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return MAE (kW), RMSE (kW), and R^2 score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae_kw": round(mae, 4),
        "rmse_kw": round(rmse, 4),
        "r2": round(r2, 6),
    }


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_solar_brain(
    X_train_s: np.ndarray,
    y_train_s: np.ndarray,
    X_val_s: np.ndarray,
    y_val_s: np.ndarray,
    seed: int = SEED,
) -> tuple[SolarBrain, dict]:
    """
    Train the SolarBrain MLP (5 -> 16 -> 16 -> 1) with Adam and MSE loss.

    Tracks validation MSE every epoch, stops early if validation loss does not
    improve for `EARLY_STOP_PATIENCE` consecutive epochs, and restores the exact
    weights from the lowest validation-loss epoch.
    """
    set_seed(seed)
    device = torch.device("cpu")

    model = SolarBrain(input_dim=len(FEATURE_COLS), hidden_dim=HIDDEN_DIM).to(device)

    train_ds = TensorDataset(
        torch.tensor(X_train_s, dtype=torch.float32),
        torch.tensor(y_train_s, dtype=torch.float32),
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=gen
    )

    X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val_s, dtype=torch.float32, device=device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    train_losses: list[float] = []
    val_losses: list[float] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        # 1. Training pass over mini-batches
        model.train()
        running_loss = 0.0
        n_samples = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

            batch_n = xb.size(0)
            running_loss += loss.item() * batch_n
            n_samples += batch_n

        epoch_train_loss = running_loss / n_samples

        # 2. Validation pass (no gradient updates)
        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t)
            epoch_val_loss = float(criterion(val_preds, y_val_t).item())

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        # 3. Best-validation checkpointing & early stopping
        if epoch_val_loss < best_val_loss - 1e-7:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOP_PATIENCE:
            break

    # Restore exact weights from lowest validation-loss epoch
    model.load_state_dict(best_state)
    model.eval()

    history = {
        "name": "SolarBrain",
        "input_dim": len(FEATURE_COLS),
        "hidden_dims": [HIDDEN_DIM, HIDDEN_DIM],
        "dropout": 0.0,
        "trainable_params": count_parameters(model),
        "epochs_ran": len(train_losses),
        "best_epoch": best_epoch,
        "best_val_mse_scaled": round(best_val_loss, 8),
        "train_mse_at_best_epoch": round(train_losses[best_epoch - 1], 8),
        "train_losses": [round(x, 8) for x in train_losses],
        "val_losses": [round(x, 8) for x in val_losses],
    }
    return model, history


def predict_with_model(
    model: SolarBrain,
    X_raw: np.ndarray,
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    apply_guard: bool = True,
) -> np.ndarray:
    """Predict plant AC_POWER (kW) with optional physics-based nighttime guard."""
    model.eval()
    X_s = x_scaler.transform(X_raw)
    with torch.no_grad():
        pred_s = model(torch.tensor(X_s, dtype=torch.float32)).cpu().numpy()
    pred_kw = y_scaler.inverse_transform(pred_s).reshape(-1)
    if apply_guard:
        pred_kw = apply_physics_guard(
            pred_kw, X_raw[:, 0], irrad_threshold=DEFAULT_IRRAD_THRESHOLD
        )
    return pred_kw


def main() -> None:
    set_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("SolarBrain Single-Model Training & Baseline Benchmark Pipeline")
    print("=" * 72)

    # 1. Load chronological zero-leakage splits
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test_unseen.csv")

    X_train = train_df[FEATURE_COLS].to_numpy(dtype=np.float64)
    y_train = train_df[TARGET_COL].to_numpy(dtype=np.float64)

    X_val = val_df[FEATURE_COLS].to_numpy(dtype=np.float64)
    y_val = val_df[TARGET_COL].to_numpy(dtype=np.float64)

    X_test = test_df[FEATURE_COLS].to_numpy(dtype=np.float64)
    y_test = test_df[TARGET_COL].to_numpy(dtype=np.float64)

    # 2. Fit StandardScalers strictly on Train split ONLY (Zero Data Leakage)
    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))

    joblib.dump(x_scaler, MODELS_DIR / "x_scaler.joblib")
    joblib.dump(y_scaler, MODELS_DIR / "y_scaler.joblib")
    print(f"[Zero-Leakage] Fit x_scaler and y_scaler on Train split ONLY (n={len(train_df):,}).")

    X_train_s = x_scaler.transform(X_train)
    y_train_s = y_scaler.transform(y_train.reshape(-1, 1))
    X_val_s = x_scaler.transform(X_val)
    y_val_s = y_scaler.transform(y_val.reshape(-1, 1))
    X_test_s = x_scaler.transform(X_test)

    # 3. Evaluate Classical Baselines on Held-Out Test Set
    # Persistence: P_hat(t) = P(t - 1), seeded at t=0 by last validation timestamp
    y_test_persist = np.concatenate([[val_df[TARGET_COL].iloc[-1]], y_test[:-1]])
    persist_test_metrics = compute_metrics(y_test, y_test_persist)

    # Linear Regression (OLS)
    lin_reg = LinearRegression().fit(X_train_s, y_train)
    joblib.dump(lin_reg, MODELS_DIR / "linear_baseline.joblib")
    y_val_lin = lin_reg.predict(X_val_s)
    y_test_lin = lin_reg.predict(X_test_s)
    lin_val_metrics = compute_metrics(y_val, y_val_lin)
    lin_test_metrics = compute_metrics(y_test, y_test_lin)

    print("\n--- Held-Out Test Baselines (Full-Day) ---")
    print(
        f"  Persistence (P(t-1)) | MAE: {persist_test_metrics['mae_kw']:>8.2f} kW "
        f"| RMSE: {persist_test_metrics['rmse_kw']:>8.2f} kW "
        f"| R2: {persist_test_metrics['r2']:.4f}"
    )
    print(
        f"  Linear Regression    | MAE: {lin_test_metrics['mae_kw']:>8.2f} kW "
        f"| RMSE: {lin_test_metrics['rmse_kw']:>8.2f} kW "
        f"| R2: {lin_test_metrics['r2']:.4f}"
    )

    # 4. Train Single Verified SolarBrain Model (5 -> 16 -> 16 -> 1, 385 params)
    print("\n--- SolarBrain PyTorch ANN Training ---")
    model, history = train_solar_brain(
        X_train_s=X_train_s,
        y_train_s=y_train_s,
        X_val_s=X_val_s,
        y_val_s=y_val_s,
        seed=SEED,
    )

    best_model_path = MODELS_DIR / "solar_ann_best.pt"
    torch.save(model.state_dict(), best_model_path)

    # Evaluate Validation & Test metrics (with physics guard + raw nighttime check)
    val_pred_guarded = predict_with_model(model, X_val, x_scaler, y_scaler, apply_guard=True)
    test_pred_guarded = predict_with_model(model, X_test, x_scaler, y_scaler, apply_guard=True)
    test_pred_raw = predict_with_model(model, X_test, x_scaler, y_scaler, apply_guard=False)

    night_mask_test = X_test[:, 0] <= DEFAULT_IRRAD_THRESHOLD
    raw_night_max_abs = float(np.max(np.abs(test_pred_raw[night_mask_test])))
    guarded_night_max_abs = float(np.max(np.abs(test_pred_guarded[night_mask_test])))

    val_metrics = compute_metrics(y_val, val_pred_guarded)
    test_metrics = compute_metrics(y_test, test_pred_guarded)

    day_mask_test = X_test[:, 0] > 0.0
    test_daytime_metrics = compute_metrics(y_test[day_mask_test], test_pred_guarded[day_mask_test])

    print(
        f"  SolarBrain (5->16->16->1) | Params: {history['trainable_params']} "
        f"| Best Epoch: {history['best_epoch']}/{history['epochs_ran']} "
        f"| Val RMSE: {val_metrics['rmse_kw']:.2f} kW "
        f"| Test MAE: {test_metrics['mae_kw']:.2f} kW "
        f"| Test RMSE: {test_metrics['rmse_kw']:.2f} kW "
        f"| Test R2: {test_metrics['r2']:.4f}"
    )
    print(
        f"  Daytime-Only Test (n={int(day_mask_test.sum())}) | "
        f"MAE: {test_daytime_metrics['mae_kw']:.2f} kW "
        f"| RMSE: {test_daytime_metrics['rmse_kw']:.2f} kW "
        f"| R2: {test_daytime_metrics['r2']:.4f}"
    )
    print(f"\n[Saved] {best_model_path.relative_to(ROOT_DIR)} + train-only scalers.")

    # 5. Save Clean Single-Model Config & Training History
    model_summary = {
        "name": "SolarBrain",
        "architecture": f"{len(FEATURE_COLS)} -> {HIDDEN_DIM} -> {HIDDEN_DIM} -> 1",
        "input_dim": len(FEATURE_COLS),
        "hidden_dims": [HIDDEN_DIM, HIDDEN_DIM],
        "dropout": 0.0,
        "trainable_params": history["trainable_params"],
        "checkpoint_file": "solar_ann_best.pt",
        "epochs_ran": history["epochs_ran"],
        "best_epoch": history["best_epoch"],
        "best_val_mse_scaled": history["best_val_mse_scaled"],
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_daytime_metrics": test_daytime_metrics,
        "nighttime_max_abs_raw_kw": round(raw_night_max_abs, 4),
        "nighttime_max_abs_guarded_kw": round(guarded_night_max_abs, 4),
    }

    model_config = {
        "project": "SMJE 3203 AI Mini Project — SolarBrain ANN (Group 4)",
        "seed": SEED,
        "feature_columns": FEATURE_COLS,
        "target_column": TARGET_COL,
        "hyperparameters": {
            "optimizer": "Adam",
            "loss_function": "MSELoss (on StandardScaler-normalized target)",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": EARLY_STOP_PATIENCE,
        },
        "physics_guard": {
            "clamp_min_kw": 0.0,
            "irradiation_zero_threshold": DEFAULT_IRRAD_THRESHOLD,
        },
        "scalers": {
            "x_scaler_file": "x_scaler.joblib",
            "y_scaler_file": "y_scaler.joblib",
            "fit_split": "train_only",
            "train_rows": int(len(train_df)),
            "x_mean": [round(float(v), 6) for v in x_scaler.mean_],
            "x_scale": [round(float(v), 6) for v in x_scaler.scale_],
            "y_mean_kw": round(float(y_scaler.mean_[0]), 6),
            "y_scale_kw": round(float(y_scaler.scale_[0]), 6),
        },
        "selection_criterion": "Best-validation-MSE checkpointing with early stopping",
        "winning_model_name": "SolarBrain",
        "winning_architecture": model_summary,
        "baselines_test_full_day": {
            "Persistence": persist_test_metrics,
            "LinearRegression": lin_test_metrics,
        },
        "baselines_val_full_day": {
            "LinearRegression": lin_val_metrics,
        },
    }

    (MODELS_DIR / "model_config.json").write_text(
        json.dumps(model_config, indent=2), encoding="utf-8"
    )
    (MODELS_DIR / "training_history.json").write_text(
        json.dumps({"SolarBrain": history}, indent=2), encoding="utf-8"
    )

    # 6. Smoke-Test Reusable Inference Helper (src/model/predict.py)
    predictor = SolarPowerPredictor()
    verified_preds = predictor.predict_dataframe(test_df)
    max_diff = float(np.max(np.abs(verified_preds - test_pred_guarded)))
    assert max_diff < 1e-5, f"Predictor verification mismatch: {max_diff}"

    night_pred = predictor.predict_single(
        irradiation=0.0,
        ambient_temperature=24.5,
        module_temperature=23.8,
        fractional_hour=2.25,
    )
    assert night_pred == 0.0, f"Nighttime physics guard failed: {night_pred}"

    print(
        f"[Inference Helper Verified] SolarPowerPredictor exact match "
        f"(max diff = {max_diff:.2e} kW, nighttime guard = {night_pred:.1f} kW)."
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
