import numpy as np
import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt 


def plot_comparison(x, y_true, y_relu, y_pinn, title="PINN vs ReLU vs Analytical on [-5, 5]"):
    x = np.asarray(x).reshape(-1)
    y_true = np.asarray(y_true).reshape(-1)
    y_relu = np.asarray(y_relu).reshape(-1)
    y_pinn = np.asarray(y_pinn).reshape(-1)

    rmse_relu = float(np.sqrt(np.mean((y_relu - y_true) ** 2)))
    rmse_pinn = float(np.sqrt(np.mean((y_pinn - y_true) ** 2)))

    plt.figure(figsize=(10, 6))
    plt.plot(x, y_true, 'k-', lw=2, label='Analytical: $x^2$')
    plt.plot(x, y_pinn, '--', lw=2, color='#ff7f0e', label=f'PINN (RMSE={rmse_pinn:.4f})')
    plt.plot(x, y_relu, '--', lw=2, color='#2ca02c', label=f'ReLU (RMSE={rmse_relu:.4f})')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.title(title)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig('pinn_relu_x_squared_comparison.png', dpi=150)
    plt.show()

def plot_loss_history(relu_train, pinn_train, relu_val=None, pinn_val=None):
    plt.figure(figsize=(10, 6))
    plt.plot(relu_train, color='#2ca02c', label='ReLU Train')
    plt.plot(pinn_train, color='#ff7f0e', label='PINN Train')
    plt.yscale('log')
    plt.title('Training Loss vs Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Log Scale)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()

    if relu_val is not None and pinn_val is not None:
        plt.figure(figsize=(10, 6))
        plt.plot(relu_val, '--', color='#2ca02c', label='ReLU Val')
        plt.plot(pinn_val, '--', color='#ff7f0e', label='PINN Val')
        plt.yscale('log')
        plt.title('Validation Loss vs Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('Val Loss (Log Scale)')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.show()

def plot_absolute_error(x, y_true, y_relu, y_pinn):
    epsilon = 1e-12
    error_relu = np.abs(y_true - y_relu) + epsilon
    error_pinn = np.abs(y_true - y_pinn) + epsilon

    plt.figure(figsize=(10, 6))
    plt.plot(x, error_pinn, lw=2, color='#ff7f0e', alpha=0.8, label='PINN Absolute Error')
    plt.plot(x, error_relu, lw=2, color='#2ca02c', alpha=0.8, label='ReLU Absolute Error')
    plt.yscale('log')
    plt.title('Absolute Error vs x')
    plt.xlabel('x')
    plt.ylabel('Absolute Error (Log Scale)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_loss_vs_time(relu_times, relu_loss, pinn_times, pinn_loss, which="Training"):
    plt.figure(figsize=(10, 6))
    if relu_times is not None and relu_loss is not None:
        plt.plot(relu_times, relu_loss, color='#2ca02c', label=f'ReLU {which} Loss vs Time')
    if pinn_times is not None and pinn_loss is not None:
        plt.plot(pinn_times, pinn_loss, color='#ff7f0e', label=f'PINN {which} Loss vs Time')
    plt.yscale('log')
    plt.xlabel('Wall-clock Time (s)')
    plt.ylabel('Loss (Log Scale)')
    plt.title(f'{which} Loss vs Time')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()
