# training.py
"""
Training script for PINN-based function approximation.

Usage examples:
- 1D sin(x) on [-pi, pi]:
    python training.py --task 1d --func sin --x-min -3.1415926535 --x-max 3.1415926535

- 1D log(x) on [0.1, 3]:
    python training.py --task 1d --func log --x-min 0.1 --x-max 3.0 --epochs 4000

- 2D f(x,y) = x^2 + y^2 on [-1,1]^2:
    python training.py --task 2d --func2d x2_plus_y2 --epochs 2500

Outputs:
- Saves loss curves, approximation plots, and absolute error figures to --outdir
- Optionally saves model checkpoint (state_dict)

Requires:
- model.py (with create_model/init_weights)
- data_generator.py (with DataGenerator)
"""

import os
import json
import math
import argparse
from typing import Tuple, Optional

import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")  # headless/CI-safe
import matplotlib.pyplot as plt

from model import create_model, count_parameters  # from your model.py
from data_generator import DataGenerator  # from your data_generator.py


# -------------------------
# Plot helpers (save-only; no blocking .show())
# -------------------------
def plot_training_losses(total_loss_history, ic_loss_history, out_path: str) -> None:
    plt.figure(figsize=(6, 4))
    plt.plot(total_loss_history, label="Total loss")
    plt.plot(ic_loss_history, "--", label="Initial condition loss")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Losses")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_function_fit_1d(model, func, x_range: Tuple[float, float], out_path: str, device: Optional[str] = None) -> None:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        x_plot = torch.linspace(x_range[0], x_range[1], 1000, device=device).unsqueeze(1)
        t_plot = torch.zeros_like(x_plot)
        y_true = func(x_plot).cpu()
        y_pred = model(x_plot, t_plot).cpu()

    plt.figure(figsize=(6, 4))
    plt.plot(x_plot.cpu(), y_true, label="target", lw=2)
    plt.plot(x_plot.cpu(), y_pred, "--", label="PINN approx", lw=2)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("1D Approximation")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_absolute_error_1d(model, func, x_range: Tuple[float, float], out_path: str, device: Optional[str] = None) -> None:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        x_plot = torch.linspace(x_range[0], x_range[1], 1000, device=device).unsqueeze(1)
        t_plot = torch.zeros_like(x_plot)
        y_true = func(x_plot)
        y_pred = model(x_plot, t_plot)
        abs_err = (y_pred - y_true).abs().cpu()

    plt.figure(figsize=(6, 4))
    plt.plot(x_plot.cpu(), abs_err, label="|Prediction - Target|")
    plt.xlabel("x")
    plt.ylabel("Absolute error")
    plt.title("Absolute Error (1D)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_approximation_2d(model, func2d, x_range, y_range, out_path_prefix: str, resolution: int = 200, device: Optional[str] = None) -> None:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        x = torch.linspace(x_range[0], x_range[1], resolution, device=device)
        y = torch.linspace(y_range[0], y_range[1], resolution, device=device)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        Xf = X.reshape(-1, 1)
        Yf = Y.reshape(-1, 1)

        Z_true = func2d(Xf, Yf).reshape(resolution, resolution)
        Z_pred = model(Xf, Yf).reshape(resolution, resolution)
        abs_err = (Z_pred - Z_true).abs()

    Xn, Yn = X.detach().cpu().numpy(), Y.detach().cpu().numpy()
    Zt, Zp, En = Z_true.cpu().numpy(), Z_pred.cpu().numpy(), abs_err.cpu().numpy()
    vmin, vmax = min(Zt.min(), Zp.min()), max(Zt.max(), Zp.max())

    # True vs Predicted
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    im0 = axs[0].pcolormesh(Xn, Yn, Zt, shading='auto', cmap='viridis', vmin=vmin, vmax=vmax)
    axs[0].set_title('Ground Truth'); axs[0].set_xlabel('x'); axs[0].set_ylabel('y')
    plt.colorbar(im0, ax=axs[0])

    im1 = axs[1].pcolormesh(Xn, Yn, Zp, shading='auto', cmap='viridis', vmin=vmin, vmax=vmax)
    axs[1].set_title('PINN Approximation'); axs[1].set_xlabel('x'); axs[1].set_ylabel('y')
    plt.colorbar(im1, ax=axs[1])

    fig.suptitle("2D Approximation")
    fig.savefig(f"{out_path_prefix}_approx.png", dpi=150)
    plt.close(fig)

    # Absolute error
    plt.figure(figsize=(6, 5))
    pcm = plt.pcolormesh(Xn, Yn, En, shading='auto', cmap='magma')
    plt.colorbar(pcm, label='|Prediction - Target|')
    plt.xlabel('x'); plt.ylabel('y'); plt.title('Absolute Error (2D)')
    plt.tight_layout()
    plt.savefig(f"{out_path_prefix}_abs_error.png", dpi=150)
    plt.close()


# -------------------------
# Training loops
# -------------------------
def train_1d(
    model: torch.nn.Module,
    x: torch.Tensor,
    t: torch.Tensor,
    y: torch.Tensor,
    num_epochs: int = 3000,
    lr: float = 1e-3,
    log_interval: int = 500,
):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    ic_loss_history, total_loss_history = [], []

    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        y_pred = model(x, t)
        loss_i = criterion(y_pred, y)  # Data-fitting loss (IC loss)
        total_loss = loss_i            # No physics/BC -> total == IC

        total_loss.backward()
        optimizer.step()

        ic_loss_history.append(loss_i.item())
        total_loss_history.append(total_loss.item())

        if (epoch + 1) % log_interval == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - IC: {loss_i.item():.6e} | Total: {total_loss.item():.6e}")

    return total_loss_history, ic_loss_history


def train_2d(
    model: torch.nn.Module,
    Xf: torch.Tensor,
    Yf: torch.Tensor,
    Z: torch.Tensor,
    num_epochs: int = 2500,
    lr: float = 1e-3,
    log_interval: int = 500,
):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    ic_loss_history, total_loss_history = [], []

    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        Z_pred = model(Xf, Yf)  # Treat second input as 't' slot
        loss_i = criterion(Z_pred, Z)
        total_loss = loss_i

        total_loss.backward()
        optimizer.step()

        ic_loss_history.append(loss_i.item())
        total_loss_history.append(total_loss.item())

        if (epoch + 1) % log_interval == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - IC: {loss_i.item():.6e} | Total: {total_loss.item():.6e}")

    return total_loss_history, ic_loss_history


# -------------------------
# Main
# -------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Train PINN for function approximation")
    parser.add_argument("--task", choices=["1d", "2d"], default="1d", help="Task type")
    parser.add_argument("--func", type=str, default="sin", help="1D function name (see data_generator.get_common_functions())")
    parser.add_argument("--func2d", type=str, default="x2_plus_y2", help="2D function name (see data_generator.get_common_functions())")
    parser.add_argument("--x-min", type=float, default=-math.pi, help="Min x")
    parser.add_argument("--x-max", type=float, default=math.pi, help="Max x")
    parser.add_argument("--y-min", type=float, default=-1.0, help="Min y (2D)")
    parser.add_argument("--y-max", type=float, default=1.0, help="Max y (2D)")
    parser.add_argument("--n-points", type=int, default=256, help="Number of 1D points")
    parser.add_argument("--n-points-per-axis", type=int, default=64, help="Points per axis for 2D")
    parser.add_argument("--epochs", type=int, default=3000, help="Training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--hidden-dim", type=int, default=20, help="Hidden layer width")
    parser.add_argument("--num-layers", type=int, default=4, help="Number of hidden layers")
    parser.add_argument("--activation", type=str, default="tanh", help="Activation function (tanh, relu, gelu, silu, ...)")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu). Default: auto")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--outdir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--save-model", action="store_true", help="Save model checkpoint")
    parser.add_argument("--log-interval", type=int, default=500, help="Print every N epochs")
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    os.makedirs(args.outdir, exist_ok=True)

    # Save config
    config_path = os.path.join(args.outdir, "config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"Config saved to {config_path}")

    # Build model
    model = create_model(
        in_dim=2, out_dim=1,
        num_hidden_layers=args.num_layers,
        hidden_dim=args.hidden_dim,
        activation=args.activation,
        device=device
    )
    print(model)
    print(f"Trainable parameters: {count_parameters(model):,}")

    gen = DataGenerator(device=device)
    func_map = gen.get_common_functions()

    if args.task == "1d":
        if args.func not in func_map:
            raise ValueError(f"Unknown 1D function '{args.func}'. Available: {sorted(func_map.keys())}")
        func = func_map[args.func]
        x, t, y = gen.generate_function_data(func=func, x_range=(args.x_min, args.x_max), n_points=args.n_points)

        # Train
        total_hist, ic_hist = train_1d(model, x, t, y, num_epochs=args.epochs, lr=args.lr, log_interval=args.log_interval)

        # Save plots
        plot_training_losses(total_hist, ic_hist, os.path.join(args.outdir, "losses.png"))
        plot_function_fit_1d(model, func, (args.x_min, args.x_max), os.path.join(args.outdir, "approx_1d.png"), device=device)
        plot_absolute_error_1d(model, func, (args.x_min, args.x_max), os.path.join(args.outdir, "abs_error_1d.png"), device=device)

    else:  # 2d
        if args.func2d not in func_map:
            raise ValueError(f"Unknown 2D function '{args.func2d}'. Available: {sorted(func_map.keys())}")
        func2d = func_map[args.func2d]
        Xf, Yf, Z = gen.generate_2d_function_data(
            func=func2d,
            x_range=(args.x_min, args.x_max),
            y_range=(args.y_min, args.y_max),
            n_points_per_axis=args.n_points_per_axis
        )

        # Train
        total_hist, ic_hist = train_2d(model, Xf, Yf, Z, num_epochs=args.epochs, lr=args.lr, log_interval=args.log_interval)

        # Save plots
        plot_training_losses(total_hist, ic_hist, os.path.join(args.outdir, "losses.png"))
        plot_approximation_2d(model, func2d, (args.x_min, args.x_max), (args.y_min, args.y_max),
                              out_path_prefix=os.path.join(args.outdir, "2d"), resolution=200, device=device)

    # Save model checkpoint if requested
    if args.save_model:
        ckpt_path = os.path.join(args.outdir, "model.pt")
        torch.save({"state_dict": model.state_dict(), "config": vars(args)}, ckpt_path)
        print(f"Model checkpoint saved to {ckpt_path}")

    print("Done.")


if __name__ == "__main__":
    main()