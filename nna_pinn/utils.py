# utils.py
"""
General utilities for PINN projects:
- Device and seed helpers
- Checkpoint save/load
- Sampling (uniform, Latin Hypercube, Sobol)
- Autograd derivative helpers (u_x, u_t, u_xx, Laplacian, etc.)
- Simple scalers (Standard, MinMax)
- Early stopping
- Misc helpers (ensure_dir, to_device, to_numpy, grad norm/clip)
"""

from __future__ import annotations
import os
import json
import math
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


# -------------------------
# Device, seeding, basic I/O
# -------------------------
def get_device(prefer_cuda: bool = True) -> str:
    """Return 'cuda' if available (and preferred), else 'cpu'."""
    return "cuda" if prefer_cuda and torch.cuda.is_available() else "cpu"


def set_seed(seed: int = 0, deterministic: bool = False) -> None:
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import random
        random.seed(seed)
    except Exception:
        pass
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> str:
    """Create directory if it doesn't exist and return the path."""
    os.makedirs(path, exist_ok=True)
    return path


def save_json(obj: Dict[str, Any], path: str, indent: int = 2) -> None:
    """Save a dictionary as JSON to path; creates parent dir if needed."""
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent)


# -------------------------
# Checkpoints
# -------------------------
def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    path: str = "checkpoints/model.pt",
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save model and optimizer state_dicts plus optional extras."""
    ensure_dir(os.path.dirname(path) or ".")
    ckpt = {
        "state_dict": model.state_dict(),
        "extra": extra or {},
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    torch.save(ckpt, path)


def load_checkpoint(
    model: nn.Module,
    path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Optional[str] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load checkpoint into model (and optimizer). Returns 'extra' dict."""
    ckpt = torch.load(path, map_location=map_location or get_device())
    model.load_state_dict(ckpt["state_dict"], strict=strict)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt.get("extra", {})


# -------------------------
# Context helpers
# -------------------------
@contextmanager
def timer(name: str = ""):
    """Context manager to time code blocks."""
    t0 = time.time()
    yield
    dt = time.time() - t0
    tag = f"[{name}] " if name else ""
    print(f"{tag}Elapsed: {dt:.3f}s")


# -------------------------
# Tensor helpers
# -------------------------
def to_device(device: Optional[str], *tensors: Optional[torch.Tensor]) -> List[Optional[torch.Tensor]]:
    """Move tensors to device (skips None)."""
    dev = device or get_device()
    out = []
    for t in tensors:
        if t is None:
            out.append(None)
        else:
            out.append(t.to(dev))
    return out


def to_numpy(t: torch.Tensor):
    """Detach a tensor and move to CPU numpy."""
    return t.detach().cpu().numpy()


def make_requires_grad(x: torch.Tensor) -> torch.Tensor:
    """Ensure tensor requires grad (safe clone)."""
    return x if x.requires_grad else x.clone().detach().requires_grad_(True)


# -------------------------
# Sampling utilities
# -------------------------
def uniform_linspace(rng: Tuple[float, float], n: int, device: Optional[str] = None) -> torch.Tensor:
    """Uniform linspace in [min, max], shape (n, 1)."""
    dev = device or get_device()
    return torch.linspace(rng[0], rng[1], n, device=dev).unsqueeze(1)


def meshgrid_flat_2d(
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    n_points_per_axis: int,
    device: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create flat (X, Y) tensors from a 2D grid."""
    dev = device or get_device()
    x = torch.linspace(x_range[0], x_range[1], n_points_per_axis, device=dev)
    y = torch.linspace(y_range[0], y_range[1], n_points_per_axis, device=dev)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    return X.reshape(-1, 1), Y.reshape(-1, 1)


def latin_hypercube(n: int, ranges: Sequence[Tuple[float, float]], device: Optional[str] = None) -> torch.Tensor:
    """
    Latin Hypercube Sampling in D dimensions.
    ranges: list/tuple of (min, max) per dimension. Returns (n, D) tensor.
    """
    dev = device or get_device()
    D = len(ranges)
    cut = torch.linspace(0, 1, n + 1, device=dev)
    u = torch.rand(n, D, device=dev)
    a = cut[:-1]
    b = cut[1:]
    rdpoints = a.unsqueeze(1) + (b - a).unsqueeze(1) * u
    # permute each column
    for j in range(D):
        rdpoints[:, j] = rdpoints[torch.randperm(n, device=dev), j]
    # scale to ranges
    rd_scaled = torch.empty_like(rdpoints)
    for j, (lo, hi) in enumerate(ranges):
        rd_scaled[:, j] = lo + (hi - lo) * rdpoints[:, j]
    return rd_scaled


def sobol_samples(n: int, ranges: Sequence[Tuple[float, float]], device: Optional[str] = None, scramble: bool = True) -> torch.Tensor:
    """
    Sobol quasi-random samples in D dimensions using torch.quasirandom.
    ranges: list/tuple of (min, max) per dimension. Returns (n, D).
    """
    from torch.quasirandom import SobolEngine
    dev = device or get_device()
    D = len(ranges)
    eng = SobolEngine(dimension=D, scramble=scramble)
    base = eng.draw(n)  # in [0,1)
    out = torch.empty_like(base)
    for j, (lo, hi) in enumerate(ranges):
        out[:, j] = lo + (hi - lo) * base[:, j]
    return out.to(dev)


# -------------------------
# Autograd derivative helpers (PINN-friendly)
# -------------------------
def gradients(y: torch.Tensor, x: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
    """dy/dx for vector y against vector x; y and x must be same batch size."""
    ones = torch.ones_like(y)
    return torch.autograd.grad(y, x, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]


def second_derivative(y: torch.Tensor, x: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
    """d^2 y / dx^2 for 1D inputs."""
    dy_dx = gradients(y, x, create_graph=create_graph)
    ones = torch.ones_like(dy_dx)
    d2y_dx2 = torch.autograd.grad(dy_dx, x, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
    return d2y_dx2


def compute_derivatives_1d(model: nn.Module, x: torch.Tensor, t: torch.Tensor, create_graph: bool = True):
    """
    Compute u, u_x, u_t, u_xx for 1D PINN with inputs (x, t).
    Returns a dict with tensors of shape like x.
    """
    x = make_requires_grad(x)
    t = make_requires_grad(t)
    u = model(x, t)
    u_x = gradients(u, x, create_graph=create_graph)
    u_t = gradients(u, t, create_graph=create_graph)
    u_xx = second_derivative(u, x, create_graph=create_graph)
    return {"u": u, "u_x": u_x, "u_t": u_t, "u_xx": u_xx}


def laplacian_2d_from_model(model: nn.Module, x: torch.Tensor, y: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
    """
    Compute Laplacian u_xx + u_yy for a model taking (x, y) in the (x, t) slots.
    """
    x = make_requires_grad(x)
    y = make_requires_grad(y)
    u = model(x, y)
    u_x = gradients(u, x, create_graph=create_graph)
    u_y = gradients(u, y, create_graph=create_graph)
    u_xx = second_derivative(u, x, create_graph=create_graph)
    u_yy = second_derivative(u, y, create_graph=create_graph)
    return u_xx + u_yy


# -------------------------
# Scaling utilities
# -------------------------
class StandardScaler:
    """Standard score: z = (x - mean) / std, with numerical safety."""

    def __init__(self, eps: float = 1e-8):
        self.mean: Optional[torch.Tensor] = None
        self.std: Optional[torch.Tensor] = None
        self.eps = eps

    def fit(self, x: torch.Tensor):
        self.mean = x.mean(dim=0, keepdim=True)
        self.std = x.std(dim=0, unbiased=False, keepdim=True).clamp_min(self.eps)
        return self

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        assert self.mean is not None and self.std is not None, "Call fit() first."
        return (x - self.mean) / self.std

    def inverse_transform(self, z: torch.Tensor) -> torch.Tensor:
        assert self.mean is not None and self.std is not None, "Call fit() first."
        return z * self.std + self.mean


class MinMaxScaler:
    """Min-max scaling to a given feature range."""

    def __init__(self, feature_range: Tuple[float, float] = (0.0, 1.0), eps: float = 1e-12):
        self.data_min: Optional[torch.Tensor] = None
        self.data_max: Optional[torch.Tensor] = None
        self.fr_min, self.fr_max = feature_range
        self.eps = eps

    def fit(self, x: torch.Tensor):
        self.data_min = x.min(dim=0, keepdim=True).values
        self.data_max = x.max(dim=0, keepdim=True).values
        return self

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        assert self.data_min is not None and self.data_max is not None, "Call fit() first."
        scale = (self.data_max - self.data_min).clamp_min(self.eps)
        return (x - self.data_min) / scale * (self.fr_max - self.fr_min) + self.fr_min

    def inverse_transform(self, z: torch.Tensor) -> torch.Tensor:
        assert self.data_min is not None and self.data_max is not None, "Call fit() first."
        scale = (self.data_max - self.data_min).clamp_min(self.eps)
        return (z - self.fr_min) / (self.fr_max - self.fr_min) * scale + self.data_min


# -------------------------
# Early stopping
# -------------------------
class EarlyStopping:
    """
    Simple early stopping utility.
    mode: 'min' (loss) or 'max' (score). Patience: epochs to wait for improvement.
    """

    def __init__(self, patience: int = 200, min_delta: float = 0.0, mode: str = "min"):
        assert mode in {"min", "max"}
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best: Optional[float] = None
        self.num_bad = 0

    def step(self, value: float) -> bool:
        """
        Update with the latest metric value.
        Returns True if training should stop.
        """
        if self.best is None:
            self.best = value
            self.num_bad = 0
            return False

        improved = (value < self.best - self.min_delta) if self.mode == "min" else (value > self.best + self.min_delta)
        if improved:
            self.best = value
            self.num_bad = 0
        else:
            self.num_bad += 1
        return self.num_bad >= self.patience


# -------------------------
# Grad utilities
# -------------------------
def grad_global_norm(parameters: Iterable[torch.nn.Parameter]) -> float:
    """Compute global L2 norm of gradients."""
    total = 0.0
    for p in parameters:
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total += param_norm.item() ** 2
    return math.sqrt(total)


def clip_grad_norm_(model: nn.Module, max_norm: float = 1.0) -> float:
    """Clip gradients and return the global norm before clipping."""
    gnorm = grad_global_norm(model.parameters())
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    return gnorm


# -------------------------
# Self-test
# -------------------------
if __name__ == "__main__":
    set_seed(0)
    device = get_device()
    print("Device:", device)

    # Sampling demos
    x = uniform_linspace((-1.0, 1.0), 5, device=device)
    print("linspace:", x.squeeze().tolist())

    lhs = latin_hypercube(8, [(-1, 1), (0, 2)], device=device)
    print("LHS shape:", lhs.shape)

    sob = sobol_samples(8, [(-1, 1), (0, 2)], device=device)
    print("Sobol shape:", sob.shape)

    # Derivative demo with a tiny MLP
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))
        def forward(self, x, t):  # mimic PINN signature
            return self.net(torch.cat([x, t], dim=1))

    model = Tiny().to(device)
    x = torch.linspace(-1, 1, 10, device=device).unsqueeze(1).requires_grad_(True)
    t = torch.zeros_like(x).requires_grad_(True)
    der = compute_derivatives_1d(model, x, t)
    print("Derivatives keys:", list(der.keys()))