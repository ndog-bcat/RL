"""Forward dynamics models: Ridge baseline, History-Conditioned Residual MLP, and Ensemble."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn


@dataclass
class StandardScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "StandardScaler":
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> "StandardScaler":
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
        )


class RidgeDynamicsModel:
    """Linear residual baseline: s_{t+1} = s_t + dt * (W x + b)."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.scaler: StandardScaler | None = None
        self.weights: np.ndarray | None = None

    def fit(self, x: np.ndarray, state: np.ndarray, next_state: np.ndarray, dt: np.ndarray,
            scaler: StandardScaler | None = None) -> "RidgeDynamicsModel":
        self.scaler = scaler if scaler is not None else StandardScaler.fit(x)
        xn = self.scaler.transform(x)
        target_rate = (next_state - state) / np.maximum(dt[:, None], 1e-3)
        design = np.column_stack([xn, np.ones(len(xn), dtype=np.float32)])
        reg = np.eye(design.shape[1], dtype=np.float32) * self.alpha
        reg[-1, -1] = 0.0
        self.weights = np.linalg.solve(design.T @ design + reg, design.T @ target_rate)
        return self

    def predict_next(self, x: np.ndarray, state: np.ndarray, dt: np.ndarray) -> np.ndarray:
        xn = self.scaler.transform(x)
        design = np.column_stack([xn, np.ones(len(xn), dtype=np.float32)])
        rate = design @ self.weights
        return state + dt[:, None] * rate


class ResidualMLP(nn.Module):
    """Residual MLP predicting state derivative ds/dt."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, depth: int = 2, dropout: float = 0.05):
        super().__init__()
        layers: list[nn.Module] = []
        dim = in_dim
        for _ in range(depth):
            layers.extend([
                nn.Linear(dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            ])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            dim = hidden_dim
        layers.append(nn.Linear(dim, 4))
        self.net = nn.Sequential(*layers)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        return self.net(x_norm)


class ResidualMLPDynamics:
    """Wrapper handling scaling, single or ensemble ResidualMLP inference."""

    def __init__(self, models: list[ResidualMLP], scaler: StandardScaler, target_scale: np.ndarray, device: torch.device):
        self.models = [m.to(device).eval() for m in models]
        self.scaler = scaler
        self.target_scale = target_scale.astype(np.float32)
        self.device = device

    @torch.no_grad()
    def predict_next(self, x: np.ndarray, state: np.ndarray, dt: np.ndarray) -> np.ndarray:
        xn = torch.from_numpy(self.scaler.transform(x)).to(self.device)
        preds = [m(xn).cpu().numpy() * self.target_scale for m in self.models]
        mean_rate = np.mean(preds, axis=0)
        return state + dt[:, None] * mean_rate
