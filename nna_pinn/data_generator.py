# src_pinn/data_generator.py

import torch
import numpy as np

def generate_collocation_points(t_start, t_end, N_c):
    """Generate collocation points for the time domain."""
    t_col = torch.linspace(t_start, t_end, N_c).reshape(-1, 1).requires_grad_(True)
    return t_col

def generate_plot_points(t_start, t_end, num_points):
    """Generate points for plotting."""
    t_plot = np.linspace(t_start, t_end, num_points)
    t_tensor = torch.tensor(t_plot, dtype=torch.float32).reshape(-1, 1)
    return t_plot, t_tensor