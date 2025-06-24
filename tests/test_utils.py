from nna.utils import to_tensor
import numpy as np
import torch

def test_tensor_conversion():
    arr = np.array([[1], [2]])
    tensor = to_tensor(arr)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (2, 1)