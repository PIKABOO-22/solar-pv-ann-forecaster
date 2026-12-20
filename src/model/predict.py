"""
Reusable Inference Helper & PyTorch Architecture Definitions for SolarBrain ANN.

Designed to be imported directly by:
  - src/model/train.py
  - src/model/evaluate.py
  - src/app/ (Week 12 Vibe-Coded Dashboard)
  - src/mcp_server/ (Week 13 Agentic AI MCP Server)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"

FEATURE_COLS = [
    "IRRADIATION",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "hour_sin",
    "hour_cos",
]
TARGET_COL = "AC_POWER"
DEFAULT_IRRAD_THRESHOLD = 1e-4


class SolarMLP(nn.Module):
    """Configurable Multi-Layer Perceptron for solar PV AC power forecasting."""

    def __init__(
        self,
        input_dim: int = 5,
        hidden_dims: Sequence[int] = (64, 32, 16),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        in_features = self.input_dim
        for idx, h_dim in enumerate(self.hidden_dims):
            layers.append(nn.Linear(in_features, h_dim))
            layers.append(nn.ReLU())
            # Apply light dropout on wider hidden layers, keeping final bottleneck clean
            if self.dropout > 0.0 and idx < len(self.hidden_dims) - 1:
                layers.append(nn.Dropout(p=self.dropout))
            in_features = h_dim

        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def apply_physics_guard(
    predictions_kw: np.ndarray,
    irradiation: np.ndarray,
    irrad_threshold: float = DEFAULT_IRRAD_THRESHOLD,
) -> np.ndarray:
    """
    Enforce solar PV physical constraints at inference time:
      1. Clamp predicted AC_POWER >= 0.0 kW (inverters do not generate negative power).
      2. Force predicted AC_POWER = 0.0 kW when IRRADIATION <= irrad_threshold (nighttime).
    """
    preds = np.asarray(predictions_kw, dtype=np.float64).reshape(-1)
    irrad = np.asarray(irradiation, dtype=np.float64).reshape(-1)
    if preds.shape[0] != irrad.shape[0]:
        raise ValueError(
            f"Length mismatch between predictions ({preds.shape[0]}) "
            f"and irradiation ({irrad.shape[0]})."
        )
    preds = np.maximum(preds, 0.0)
    preds = np.where(irrad <= irrad_threshold, 0.0, preds)
    return preds


def compute_cyclical_time(fractional_hour: float | np.ndarray | pd.Series) -> tuple:
    """Compute (hour_sin, hour_cos) from fractional hour in [0, 24)."""
    angle = 2.0 * np.pi * np.asarray(fractional_hour, dtype=np.float64) / 24.0
    return np.sin(angle), np.cos(angle)


def estimate_module_temperature(
    ambient_temperature_c: float | np.ndarray,
    irradiation_kw_m2: float | np.ndarray,
    noct_c: float = 45.0,
) -> float | np.ndarray:
    """
    Estimate PV module temperature using the NOCT bridge formula:
      T_mod = T_amb + ((NOCT - 20) / 800) * G_W_m2
    where G_W_m2 = 1000 * irradiation_kw_m2 (since dataset IRRADIATION is in kW/m^2).
    """
    g_w_m2 = np.asarray(irradiation_kw_m2, dtype=np.float64) * 1000.0
    t_mod = np.asarray(ambient_temperature_c, dtype=np.float64) + (
        (noct_c - 20.0) / 800.0
    ) * g_w_m2
    if np.ndim(ambient_temperature_c) == 0 and np.ndim(irradiation_kw_m2) == 0:
        return float(t_mod)
    return t_mod


class SolarPowerPredictor:
    """
    Production inference wrapper that loads saved scalers, model config, and
    PyTorch weights to produce zero-leakage, physics-guarded AC_POWER predictions.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        config_path: Path | None = None,
        x_scaler_path: Path | None = None,
        y_scaler_path: Path | None = None,
        device: str = "cpu",
    ) -> None:
        self.config_path = config_path or (MODELS_DIR / "model_config.json")
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))

        self.model_path = model_path or (MODELS_DIR / "solar_ann_best.pt")
        self.x_scaler_path = x_scaler_path or (MODELS_DIR / "x_scaler.joblib")
        self.y_scaler_path = y_scaler_path or (MODELS_DIR / "y_scaler.joblib")

        self.device = torch.device(device)
        self.feature_cols: list[str] = self.config.get("feature_columns", FEATURE_COLS)
        self.irrad_threshold: float = float(
            self.config.get("physics_guard", {}).get(
                "irradiation_zero_threshold", DEFAULT_IRRAD_THRESHOLD
            )
        )

        self.x_scaler = joblib.load(self.x_scaler_path)
        self.y_scaler = joblib.load(self.y_scaler_path)

        arch = self.config["winning_architecture"]
        self.model = SolarMLP(
            input_dim=int(arch["input_dim"]),
            hidden_dims=arch["hidden_dims"],
            dropout=float(arch.get("dropout", 0.0)),
        ).to(self.device)

        state_dict = torch.load(
            self.model_path, map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def predict_array(
        self, X: np.ndarray, apply_guard: bool = True
    ) -> np.ndarray:
        """
        Run batch inference on a 2D numpy array ordered as FEATURE_COLS:
        [IRRADIATION, AMBIENT_TEMPERATURE, MODULE_TEMPERATURE, hour_sin, hour_cos].
        """
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if X_arr.shape[1] != len(self.feature_cols):
            raise ValueError(
                f"Expected {len(self.feature_cols)} features {self.feature_cols}, "
                f"got shape {X_arr.shape}."
            )

        X_scaled = self.x_scaler.transform(X_arr)
        with torch.no_grad():
            tensor_in = torch.tensor(X_scaled, dtype=torch.float32, device=self.device)
            pred_scaled = self.model(tensor_in).cpu().numpy()

        pred_kw = self.y_scaler.inverse_transform(pred_scaled).reshape(-1)
        if apply_guard:
            pred_kw = apply_physics_guard(
                pred_kw, X_arr[:, 0], irrad_threshold=self.irrad_threshold
            )
        return pred_kw

    def predict_dataframe(
        self, df: pd.DataFrame, apply_guard: bool = True
    ) -> np.ndarray:
        """
        Run inference on a pandas DataFrame. Automatically computes hour_sin and
        hour_cos from DATE_TIME if cyclical columns are not yet present.
        """
        work_df = df.copy()
        if ("hour_sin" not in work_df.columns or "hour_cos" not in work_df.columns):
            if "DATE_TIME" not in work_df.columns:
                raise ValueError(
                    "DataFrame must contain either ('hour_sin', 'hour_cos') or 'DATE_TIME'."
                )
            dt = pd.to_datetime(work_df["DATE_TIME"])
            frac_hour = dt.dt.hour + dt.dt.minute / 60.0
            h_sin, h_cos = compute_cyclical_time(frac_hour)
            work_df["hour_sin"] = h_sin
            work_df["hour_cos"] = h_cos

        if "MODULE_TEMPERATURE" not in work_df.columns:
            work_df["MODULE_TEMPERATURE"] = estimate_module_temperature(
                work_df["AMBIENT_TEMPERATURE"].to_numpy(),
                work_df["IRRADIATION"].to_numpy(),
            )

        X = work_df[self.feature_cols].to_numpy(dtype=np.float64)
        return self.predict_array(X, apply_guard=apply_guard)

    def predict_single(
        self,
        irradiation: float,
        ambient_temperature: float,
        module_temperature: float | None = None,
        fractional_hour: float | None = None,
        timestamp: str | pd.Timestamp | None = None,
        hour_sin: float | None = None,
        hour_cos: float | None = None,
        apply_guard: bool = True,
    ) -> float:
        """
        Predict plant AC_POWER (kW) for a single weather observation.
        Supports direct cyclical inputs, fractional hour (e.g., 13.5 for 13:30),
        or a timestamp string, and estimates MODULE_TEMPERATURE via NOCT if omitted.
        """
        if module_temperature is None:
            module_temperature = float(
                estimate_module_temperature(ambient_temperature, irradiation)
            )

        if hour_sin is None or hour_cos is None:
            if fractional_hour is None:
                if timestamp is None:
                    raise ValueError(
                        "Provide either (hour_sin, hour_cos), fractional_hour, or timestamp."
                    )
                dt = pd.to_datetime(timestamp)
                fractional_hour = float(dt.hour + dt.minute / 60.0)
            h_sin, h_cos = compute_cyclical_time(float(fractional_hour))
            hour_sin = float(h_sin)
            hour_cos = float(h_cos)

        X = np.array(
            [[
                float(irradiation),
                float(ambient_temperature),
                float(module_temperature),
                float(hour_sin),
                float(hour_cos),
            ]],
            dtype=np.float64,
        )
        return float(self.predict_array(X, apply_guard=apply_guard)[0])


def load_predictor(models_dir: Path | None = None) -> SolarPowerPredictor:
    """Convenience loader for the winning SolarBrain model and scalers."""
    base = models_dir or MODELS_DIR
    return SolarPowerPredictor(
        model_path=base / "solar_ann_best.pt",
        config_path=base / "model_config.json",
        x_scaler_path=base / "x_scaler.joblib",
        y_scaler_path=base / "y_scaler.joblib",
    )
