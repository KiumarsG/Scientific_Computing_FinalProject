import numpy as np

def generate_data(n_samples=1000):
    """Generate synthetic data for training: y = sin(x)"""
    x = np.linspace(-10, 10, n_samples).reshape(-1, 1)
    y = np.sin(x)
    return x, y