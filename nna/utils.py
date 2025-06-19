import numpy as np
import matplotlib.pyplot as plt
import torch

def generate_data(f, n_samples=100, input_dim=1):
    """
    Generate synthetic training data for function approximation.

    Parameters
    ----------
    f : callable
        Target function to approximate.
    n_samples : int
        Number of training samples to generate.
    input_dim : int
        Input dimensionality (1 or 2).

    Returns
    -------
    tuple of torch.Tensor
        A tuple (x, y) of input and output tensors.
    """
    if input_dim == 1:
        x = np.linspace(0, 1, n_samples).reshape(-1, 1)
    elif input_dim == 2:
        grid_size = int(np.sqrt(n_samples))
        x1 = np.linspace(0, 1, grid_size)
        x2 = np.linspace(0, 1, grid_size)
        x = np.array(np.meshgrid(x1, x2)).T.reshape(-1, 2)
    else:
        raise ValueError("Only input_dim=1 or 2 supported.")
    y = f(x)
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32).reshape(-1, 1)

def plot_approximation(model, x, y_true, title="Function Approximation"):
    """
    Plot the predicted approximation vs. the true function values.

    Parameters
    ----------
    model : NeuralNetworkApproximator
        Trained model for approximation.
    x : torch.Tensor
        Input data.
    y_true : torch.Tensor
        Ground truth outputs.
    title : str
        Title of the plot.
    """
    y_pred = model.predict(x).numpy()
    plt.figure(figsize=(8, 4))
    plt.plot(x.numpy(), y_true.numpy(), label='True Function')
    plt.plot(x.numpy(), y_pred, label='NN Approximation', linestyle='--')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
