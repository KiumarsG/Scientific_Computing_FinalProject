# src_pinn/utils.py

import numpy as np
import matplotlib.pyplot as plt

def analytical_solution(t):
    """Analytical solution for d²y/dt² = -y, y(0)=1, y'(0)=0 is cos(t)."""
    return np.cos(t)

def plot_results(t_plot, u_pinn, u_analytical, filename='pinn_cos_solution_plot.png'):
    plt.figure(figsize=(8, 6))
    plt.plot(t_plot, u_analytical, label='Analytical Solution (cos(t))', color='#1f77b4', linewidth=2)
    plt.plot(t_plot, u_pinn, label='PINN Solution', color='#ff7f0e', linestyle='--', linewidth=2)
    plt.xlabel('Time (t)')
    plt.ylabel('y(t)')
    plt.title('PINN vs Analytical Solution for d²y/dt² = -y, y(0)=1, y\'(0)=0')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()