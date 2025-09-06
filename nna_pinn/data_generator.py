"""
data_generator.py

Data generation utilities for Physics-Informed Neural Networks (PINNs)
Supports various 1D and 2D functions for training and testing
"""

import torch
import numpy as np
from typing import Tuple, Optional, Callable, Dict


def make_supervised_dataset(
    x_start=-5.0, x_end=5.0, n_train=200, n_val=200, device=None, dtype=torch.float32
):
    x_train_np = np.linspace(x_start, x_end, n_train).astype(np.float32)
    y_train_np = x_train_np**2

    step = (x_end - x_start) / n_val
    x_val_np = (np.linspace(x_start, x_end - step, n_val).astype(np.float32) + 0.5 * step)
    y_val_np = x_val_np**2

    x_train = torch.from_numpy(x_train_np).view(-1, 1).to(device=device, dtype=dtype)
    y_train = torch.from_numpy(y_train_np).view(-1, 1).to(device=device, dtype=dtype)
    x_val = torch.from_numpy(x_val_np).view(-1, 1).to(device=device, dtype=dtype)
    y_val = torch.from_numpy(y_val_np).view(-1, 1).to(device=device, dtype=dtype)
    return (x_train, y_train), (x_val, y_val)

def make_plot_grid(x_start=-5.0, x_end=5.0, num_points=1000):
    x_plot = np.linspace(x_start, x_end, num_points).astype(np.float32)
    y_true = x_plot**2
    return x_plot, y_true
