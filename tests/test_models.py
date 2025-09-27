import torch
from src.models import PINN

def test_pinn_forward_shape():
    model = PINN()
    t = torch.randn(10, 1)
    output = model(t)
    assert output.shape == (10, 1), "Output shape should be (batch_size, 1)"

def test_pinn_forward_grad():
    model = PINN()
    t = torch.randn(5, 1, requires_grad=True)
    output = model(t)
    grad = torch.autograd.grad(output, t, grad_outputs=torch.ones_like(output), create_graph=True)[0]
    assert grad.shape == (5, 1), "Gradient shape should match input shape"