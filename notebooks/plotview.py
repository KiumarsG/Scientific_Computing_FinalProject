import numpy as np
from nna_pinn.utils import analytical_solution, plot_results

# Example data
t_plot = np.linspace(0, 2 * np.pi, 100)
u_analytical = analytical_solution(t_plot)
# Simulate a PINN solution (for demonstration, add small noise to analytical)
u_pinn = u_analytical + 0.05 * np.random.randn(len(t_plot))

# Plot and view
plot_results(t_plot, u_pinn, u_analytical)