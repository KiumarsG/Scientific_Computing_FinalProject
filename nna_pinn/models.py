# src_pinn/models.py PINN architecture or model 

import torch

class PINN(torch.nn.Module):
    def __init__(self, input_dim=1, hidden_dim=50, num_hidden=2, output_dim=1):
        super(PINN, self).__init__()
        layers = [torch.nn.Linear(input_dim, hidden_dim), torch.nn.Tanh()]
        for _ in range(num_hidden - 1):
            layers += [torch.nn.Linear(hidden_dim, hidden_dim), torch.nn.Tanh()]
        layers += [torch.nn.Linear(hidden_dim, output_dim)]
        self.layers = torch.nn.Sequential(*layers)
    
    def forward(self, t):
        return self.layers(t)