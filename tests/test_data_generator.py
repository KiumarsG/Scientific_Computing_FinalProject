# tests_pinn/test_data_generator.py

import torch
from src.nn_approximator import create_collocation_points

def test_create_collocation_points():
    """
    Tests the create_collocation_points function.
    """
    # 1. Define test parameters
    t_start, t_end = 0.0, 1.0
    n_points = 100

    # 2. Call the function to be tested
    t_col = create_collocation_points(t_start, t_end, n_points)

    # 3. Assert expected outcomes
    assert isinstance(t_col, torch.Tensor), "Output should be a torch.Tensor"
    assert t_col.shape == (n_points, 1), f"Tensor shape should be ({n_points}, 1)"
    assert t_col.dtype == torch.float32, "Default dtype should be float32"
    assert t_col.requires_grad, "Gradient tracking should be enabled"
    assert torch.min(t_col) >= t_start, "Minimum value should be at or after t_start"
    assert torch.max(t_col) <= t_end, "Maximum value should be at or before t_end"