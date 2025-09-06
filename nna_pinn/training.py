import time
import numpy as np
import torch
import torch.nn as nn

from models import ReLUNetwork, PINN
from utils import set_seed, get_device
from data_generator import make_supervised_dataset, make_plot_grid
from visualisation import (
    plot_comparison, plot_loss_history, plot_absolute_error, plot_loss_vs_time
)

def train_relu_network(
    model,
    x_train,
    y_train,
    num_epochs=3000,
    learning_rate=0.01,
    print_every=500,
    device="cpu",
    x_val=None,
    y_val=None,
    return_times=True
):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()

    train_loss_history = []
    val_loss_history = [] if x_val is not None else None
    time_history = [] if return_times else None

    start = time.perf_counter()
    for epoch in range(num_epochs):
        outputs = model(x_train)
        loss = criterion(outputs, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss_history.append(loss.item())

        if x_val is not None:
            model.eval()
            with torch.no_grad():
                val_pred = model(x_val)
                val_loss = criterion(val_pred, y_val).item()
            model.train()
            val_loss_history.append(val_loss)

        if return_times:
            if (isinstance(device, torch.device) and device.type == "cuda") or (isinstance(device, str) and device == "cuda"):
                torch.cuda.synchronize()
            time_history.append(time.perf_counter() - start)

        if (epoch + 1) % print_every == 0:
            if x_val is not None:
                print(f"ReLU Epoch [{epoch+1}/{num_epochs}] Train: {loss.item():.6e} | Val: {val_loss:.6e}")
            else:
                print(f"ReLU Epoch [{epoch+1}/{num_epochs}] Train: {loss.item():.6e}")

    if return_times:
        return model, train_loss_history, time_history, val_loss_history
    return model, train_loss_history, val_loss_history

def train_pinn(
    model,
    x_start=-5.0,
    x_end=5.0,
    N_c=1000,
    num_epochs=10000,
    learning_rate=1e-3,
    print_every=1000,
    device="cpu",
    x_val=None,
    y_val=None,
    return_times=True
):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()

    x_col = torch.linspace(x_start, x_end, N_c, dtype=torch.float32, device=device).view(-1, 1)
    x_col.requires_grad_(True)

    train_loss_history = []
    val_loss_history = [] if x_val is not None else None
    time_history = [] if return_times else None

    start = time.perf_counter()
    for epoch in range(num_epochs):
        optimizer.zero_grad()

        # Physics residual: u'' - 2 = 0
        u = model(x_col)
        u_x = torch.autograd.grad(u, x_col, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x_col, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
        residual = u_xx - 2.0
        loss_physics = torch.mean(residual**2)

        # Initial conditions at x=0: u(0)=0, u'(0)=0
        x0 = torch.tensor([[0.0]], dtype=torch.float32, device=device, requires_grad=True)
        u0_pred = model(x0)
        u0_x = torch.autograd.grad(u0_pred, x0, grad_outputs=torch.ones_like(u0_pred), create_graph=True)[0]
        loss_ic = torch.mean((u0_pred - 0.0)**2)
        loss_ic_deriv = torch.mean((u0_x - 0.0)**2)

        loss = loss_physics + loss_ic + loss_ic_deriv
        loss.backward()
        optimizer.step()

        train_loss_history.append(loss.item())

        if x_val is not None:
            model.eval()
            with torch.no_grad():
                y_val_pred = model(x_val)
                val_loss = torch.mean((y_val_pred - y_val) ** 2).item()
            model.train()
            val_loss_history.append(val_loss)

        if return_times:
            if (isinstance(device, torch.device) and device.type == "cuda") or (isinstance(device, str) and device == "cuda"):
                torch.cuda.synchronize()
            time_history.append(time.perf_counter() - start)

        if (epoch + 1) % print_every == 0:
            if x_val is not None:
                print(f"PINN Epoch [{epoch+1}/{num_epochs}] "
                      f"Train: {loss.item():.6e} | phys {loss_physics.item():.6e} | "
                      f"IC {loss_ic.item():.6e} | IC' {loss_ic_deriv.item():.6e} | Val: {val_loss:.6e}")
            else:
                print(f"PINN Epoch [{epoch+1}/{num_epochs}] "
                      f"Train: {loss.item():.6e} | phys {loss_physics.item():.6e} | "
                      f"IC {loss_ic.item():.6e} | IC' {loss_ic_deriv.item():.6e}")

    if return_times:
        return model, train_loss_history, time_history, val_loss_history
    return model, train_loss_history, val_loss_history

def run():
    # Reproducibility and device
    set_seed(0)
    device = get_device()
    print(f"Using device: {device}")

    # Domain and plotting grid
    x_start, x_end = -5.0, 5.0
    x_plot, y_true = make_plot_grid(x_start, x_end)

    # ---- Train ReLU model on x^2 data ----
    relu_model = ReLUNetwork().to(device)
    (x_train, y_train), (x_val, y_val) = make_supervised_dataset(
        x_start=x_start, x_end=x_end, n_train=200, n_val=200, device=device
    )

    relu_model, relu_train_loss, relu_time, relu_val_loss = train_relu_network(
        relu_model,
        x_train=x_train,
        y_train=y_train,
        num_epochs=5000,
        learning_rate=1e-3,
        print_every=500,
        device=device,
        x_val=x_val,
        y_val=y_val,
        return_times=True
    )

    # ---- Train PINN ----
    pinn_model = PINN().to(device)
    pinn_model, pinn_train_loss, pinn_time, pinn_val_loss = train_pinn(
        pinn_model,
        x_start=x_start,
        x_end=x_end,
        N_c=1000,
        num_epochs=5000,
        learning_rate=1e-3,
        print_every=1000,
        device=device,
        x_val=x_val,
        y_val=y_val,
        return_times=True
    )

    # ---- Evaluate both models on the same grid ----
    with torch.no_grad():
        x_plot_tensor = torch.from_numpy(x_plot).view(-1, 1).to(device)
        y_relu_pred = relu_model(x_plot_tensor).cpu().numpy().squeeze()
        pinn_model.eval()
        y_pinn_pred = pinn_model(x_plot_tensor).cpu().numpy().squeeze()

    # ---- Plots ----
    plot_comparison(x_plot, y_true, y_relu_pred, y_pinn_pred,
                    title="$f(x)=x^2$ on [-5, 5]: PINN vs ReLU vs Analytical")
    plot_loss_history(relu_train_loss, pinn_train_loss, relu_val_loss, pinn_val_loss)
    plot_absolute_error(x_plot, y_true, y_relu_pred, y_pinn_pred)
    plot_loss_vs_time(relu_time, relu_train_loss, pinn_time, pinn_train_loss, which="Training")
    if relu_val_loss is not None and pinn_val_loss is not None:
        plot_loss_vs_time(relu_time, relu_val_loss, pinn_time, pinn_val_loss, which="Validation")

if __name__ == "__main__":
    run()