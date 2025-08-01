
#  Physics Informed Neural Network (PINN)

## Overview

This project demonstrates the use of **Physics Informed Neural Networks (PINNs)** for function approximation, specifically for solving ordinary differential equations (ODEs) of the form:

$$
\frac{d^2y}{dt^2} + y = 0, \quad y(0) = 1, \quad y'(0) = 0
$$

PINNs leverage both data and the underlying physical laws (expressed as differential equations) to train neural networks that approximate solutions to such problems. This approach is powerful for scientific computing, where analytical solutions may be difficult or impossible to obtain.

---

## Project Structure

```
src_pinn/
│   __init__.py
│   data_generator.py   # Functions for generating collocation and plot points
│   models.py           # PINN neural network architecture
│   training.py         # Training loop and loss computation
│   utils.py            # Analytical solution and plotting utilities
notebooks/
│   PINN_experiments.ipynb  # Jupyter notebook for experiments and analysis
tests/
│   test_models.py      # Unit tests for model and training
docs/
│   report.pdf          # Project report and documentation
README.md
requirements.txt
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- [PyTorch](https://pytorch.org/)
- NumPy
- Matplotlib
- Jupyter Notebook (for running experiments)

Install dependencies with:

```bash
pip install -r requirements.txt
```

### Running the Project

1. **Train the PINN model:**
   - Run the main script or the Jupyter notebook in `notebooks/` to train the model and visualize results.

2. **View Results:**
   - The script will plot the PINN solution against the analytical solution (`cos(t)`) and save the figure as `pinn_cos_solution_plot.png`.

---

## Key Features

- **Modular Codebase:** Clean separation of data generation, model definition, training logic, and utilities.
- **Physics-Informed Loss:** The neural network is trained to satisfy both the ODE and initial conditions.
- **Reproducible Experiments:** All code and results are tracked via version control.
- **Extensible:** Easily adapt the code to other ODEs or PDEs by modifying the loss function and data generator.

---

## Example Results

![PINN vs Analytical Solution](pinn_cos_solution_plot.png)

---

## References

- Bo Liu, Yi Liang (2021). Optimal function approximation with ReLU neural networks, Neurocomputing, Volume 435.
- Fokina, Daria and Oseledets, Ivan. (2023). Growing axons: greedy learning of neural networks with application to function approximation.
- [PINN Paper (Raissi et al., 2019)](https://www.sciencedirect.com/science/article/pii/S0021999118307125)

---
