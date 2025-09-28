
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Reproducibility
torch.manual_seed(0)
np.random.seed(0)

# Optional: use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ReLUNetwork(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64, output_dim=1):
        super(ReLUNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


class PINN(nn.Module):
    """
    Solves f'' - 2 = 0 with f(0)=0, f'(0)=0 so that f(x)=x^2
    """
    def __init__(self, num_variables):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(num_variables, 50),
            nn.Tanh(),
            nn.Linear(50, 50),
            nn.Tanh(),
            nn.Linear(50, 1),
        )

    def forward(self, x):
        return self.layers(x)