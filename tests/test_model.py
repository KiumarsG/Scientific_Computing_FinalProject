import torch
from nna.model import NeuralNetworkApproximator

def test_forward_pass():
    """
    Test whether the neural network produces outputs of the correct shape.
    """
    model = NeuralNetworkApproximator(input_dim=1, hidden_layers=[8, 8])
    x = torch.randn(10, 1)
    y = model.predict(x)
    assert y.shape == (10, 1), "Output shape mismatch"

def test_training_decreases_loss():
    """
    Test if training the neural network decreases the MSE loss.
    """
    import torch.nn as nn
    x = torch.linspace(0, 1, 100).reshape(-1, 1)
    y = torch.sin(2 * torch.pi * x)
    model = NeuralNetworkApproximator(input_dim=1, hidden_layers=[16])
    model.train(x, y, epochs=10)
    y_pred = model.predict(x)
    loss = nn.MSELoss()(y_pred, y)
    assert loss.item() < 0.5, "Model failed to approximate sine function"
