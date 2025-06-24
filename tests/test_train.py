import torch
from nna.model import NeuralNet
from nna.train import train_model
from nna.utils import to_tensor
from nna.data_loader import generate_data

def test_training():
    x, y = generate_data(100)
    x, y = to_tensor(x), to_tensor(y)
    model = NeuralNet()
    trained = train_model(model, x, y, epochs=1)
    assert trained is not None