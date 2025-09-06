import numpy as np
import torch

def set_seed(seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")