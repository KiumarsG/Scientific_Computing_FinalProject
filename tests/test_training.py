import torch
from src.models import PINN
from src.data_generator import generate_collocation_points
from src.training import train_pinn

def test_training_runs():
    model = PINN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    t_col = generate_collocation_points(-1.0, 1.0, 100)
    u0, du0 = 1.0, 0.0
    # Run a short training to check for errors
    loss_history = train_pinn(model, optimizer, t_col, u0, du0, num_epochs=5, print_every=1)
    assert len(loss_history) == 5, "Loss history should have one entry per epoch"
    assert all(isinstance(l, float) for l in loss_history), "Loss values should be floats"