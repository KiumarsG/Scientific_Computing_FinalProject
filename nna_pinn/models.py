import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# -----------------------------
# 1) ReLU MLP for x^3 + x + 0.5
# -----------------------------
class ReLUNetwork(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=128, output_dim=1):
        super(ReLUNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    def forward(self, x):
        return self.network(x)

# -----------------------------
# 2) PINN for u'' - 6x = 0 with u(0)=0.5, u'(0)=1
# -----------------------------
class PINN(nn.Module):
    def __init__(self, hidden_dim=128):
        super(PINN, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.layers(x)