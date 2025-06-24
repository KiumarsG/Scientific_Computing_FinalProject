from nna.evaluate import evaluate_model
from nna.utils import to_tensor
from nna.model import NeuralNet
import torch

def test_evaluate_model():
    x = to_tensor([[1.0], [2.0]])
    y = to_tensor([[0.84], [0.91]])
    model = NeuralNet()
    loss = evaluate_model(model, x, y)
    assert isinstance(loss, float)