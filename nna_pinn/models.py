# model.py
"""
PINN model definition

- Flexible MLP that matches the original PINN skeleton (default: tanh, 2 inputs -> 1 output)
- Forward supports either:
  - two separate tensors (x, t) to mimic PINN inputs, or
  - a single tensor with shape (N, in_dim) for generic 2D inputs (e.g., (x, y))
- Includes weight initialization and utility helpers
"""

from typing import Optional
import torch
import torch.nn as nn


def get_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name in ("silu", "swish"):
        return nn.SiLU()
    if name == "elu":
        return nn.ELU()
    if name == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"Unsupported activation: {name}")


class PINN(nn.Module):
    """
    Physics-Informed Neural Network (MLP)
    Default setup mirrors the user's skeleton: 2 inputs -> hidden tanh layers -> 1 output
    """

    def __init__(
        self,
        in_dim: int = 2,
        out_dim: int = 1,
        num_hidden_layers: int = 4,
        hidden_dim: int = 20,
        activation: str = "tanh",
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        self.num_hidden_layers = num_hidden_layers
        self.activation_name = activation

        act = get_activation(activation)
        layers = [nn.Linear(in_dim, hidden_dim), act]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), get_activation(activation)]
        layers += [nn.Linear(hidden_dim, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        - If t is provided, concatenates [x, t] along dim=1 (compatible with PINN usage)
        - If t is None, expects x to already have 'in_dim' features (e.g., [x, y] for 2D)
        """
        if t is not None:
            z = torch.cat([x, t], dim=1)
        else:
            if x.ndim == 1:
                x = x.unsqueeze(1)
            if x.shape[-1] != self.in_dim:
                raise ValueError(f"Expected input with {self.in_dim} features, got {x.shape[-1]}")
            z = x
        return self.net(z)


# -------------------------
# Initialization and utils
# -------------------------
def initialize_weights(model: nn.Module, method: str = "xavier_normal", activation: str = "tanh") -> None:
    """
    Initialize Linear layers with Xavier initialization suited for the chosen activation
    """
    gain = nn.init.calculate_gain(activation if activation in {"tanh", "relu", "leaky_relu", "sigmoid"} else "relu")

    for m in model.modules():
        if isinstance(m, nn.Linear):
            if method == "xavier_normal":
                nn.init.xavier_normal_(m.weight, gain=gain)
            elif method == "xavier_uniform":
                nn.init.xavier_uniform_(m.weight, gain=gain)
            else:
                raise ValueError(f"Unknown init method: {method}")
            nn.init.zeros_(m.bias)


# Backward-compatible single-module init (matches prior usage: model.apply(init_weights))
def init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight, gain=nn.init.calculate_gain("tanh"))
        nn.init.zeros_(m.bias)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_model(
    in_dim: int = 2,
    out_dim: int = 1,
    num_hidden_layers: int = 4,
    hidden_dim: int = 20,
    activation: str = "tanh",
    init: str = "xavier_normal",
    device: Optional[str] = None,
) -> PINN:
    """
    Convenience factory that builds the model, moves it to device, and initializes weights.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = PINN(
        in_dim=in_dim,
        out_dim=out_dim,
        num_hidden_layers=num_hidden_layers,
        hidden_dim=hidden_dim,
        activation=activation,
    ).to(device)
    initialize_weights(model, method=init, activation=activation)
    return model


if __name__ == "__main__":
    # Quick self-test
    model = create_model()
    print(model)
    print(f"Trainable params: {count_parameters(model):,}")

    # Test forward with (x, t)
    x = torch.rand(5, 1)
    t = torch.zeros(5, 1)
    y = model(x, t)
    print("Output shape (with t):", y.shape)

    # Test forward with a 2D input tensor (e.g., [x, y])
    xy = torch.rand(5, 2)
    y2 = model(xy)  # t=None path
    print("Output shape (2D tensor):", y2.shape)