"""
data_generator.py

Data generation utilities for Physics-Informed Neural Networks (PINNs)
Supports various 1D and 2D functions for training and testing
"""

import torch
import numpy as np
from typing import Tuple, Optional, Callable, Dict


class DataGenerator:
    """Generate training data for PINN models"""
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialize data generator
        
        Args:
            device: Device to place tensors on ('cuda' or 'cpu')
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    def generate_function_data(self,
                             func: Callable,
                             x_range: Tuple[float, float],
                             n_points: int = 256,
                             t_value: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate data for 1D function approximation
        
        Args:
            func: Target function to approximate
            x_range: Domain range (x_min, x_max)
            n_points: Number of training points
            t_value: Fixed t value (default 0.0 for function approximation)
            
        Returns:
            x, t, y tensors on specified device
        """
        x = torch.linspace(x_range[0], x_range[1], n_points, device=self.device).unsqueeze(1)
        t = torch.full_like(x, t_value)
        y = func(x)
        
        return x, t, y
    
    def generate_2d_function_data(self,
                                func: Callable,
                                x_range: Tuple[float, float],
                                y_range: Tuple[float, float],
                                n_points_per_axis: int = 64) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate data for 2D function approximation f(x,y)
        
        Args:
            func: Target function f(x,y)
            x_range: X domain range
            y_range: Y domain range  
            n_points_per_axis: Points per axis
            
        Returns:
            X_flat, Y_flat, Z_flat tensors
        """
        x = torch.linspace(x_range[0], x_range[1], n_points_per_axis, device=self.device)
        y = torch.linspace(y_range[0], y_range[1], n_points_per_axis, device=self.device)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        
        X_flat = X.reshape(-1, 1)
        Y_flat = Y.reshape(-1, 1)
        Z_flat = func(X_flat, Y_flat)
        
        return X_flat, Y_flat, Z_flat
    
    def get_common_functions(self) -> Dict[str, Callable]:
        """
        Get dictionary of common test functions
        
        Returns:
            Dictionary mapping function names to callables
        """
        return {
            # Basic functions
            'sin': lambda x: torch.sin(x),
            'cos': lambda x: torch.cos(x),
            'exp': lambda x: torch.exp(x),
            'tanh': lambda x: torch.tanh(x),
            
            # Polynomial functions
            'x': lambda x: x,
            'x2': lambda x: x**2,
            'x3': lambda x: x**3,
            
            # Special functions
            'abs': lambda x: torch.abs(x),
            'sqrt': lambda x: torch.sqrt(torch.clamp(x, min=0)),
            'log': lambda x: torch.log(torch.clamp(x, min=0.01)),
            'floor': lambda x: torch.floor(x),
            
            # Composite functions
            'sin_x2': lambda x: torch.sin(x**2),
            'exp_neg_x2': lambda x: torch.exp(-x**2),
            'sin_inv_x': lambda x: torch.sin(1.0 / torch.clamp(torch.abs(x), min=0.1)),
            
            # 2D functions
            'x2_plus_y2': lambda x, y: x**2 + y**2,
            'sin_x_cos_y': lambda x, y: torch.sin(x) * torch.cos(y),
            'sqrt_x2_plus_y2': lambda x, y: torch.sqrt(x**2 + y**2 + 1e-12),
        }
    
    def generate_pde_data(self,
                         pde_type: str,
                         x_range: Tuple[float, float],
                         t_range: Tuple[float, float],
                         n_initial: int = 256,
                         n_boundary: int = 100,
                         n_collocation: int = 10000) -> Dict[str, Tuple]:
        """
        Generate data for PDE problems
        
        Args:
            pde_type: Type of PDE ('burgers', 'heat', 'wave')
            x_range: Spatial domain
            t_range: Time domain
            n_initial: Number of initial condition points
            n_boundary: Number of boundary condition points
            n_collocation: Number of collocation points
            
        Returns:
            Dictionary with 'initial', 'boundary', and 'collocation' data
        """
        if pde_type == 'burgers':
            return self._generate_burgers_data(x_range, t_range, n_initial, n_boundary, n_collocation)
        elif pde_type == 'heat':
            return self._generate_heat_data(x_range, t_range, n_initial, n_boundary, n_collocation)
        elif pde_type == 'wave':
            return self._generate_wave_data(x_range, t_range, n_initial, n_boundary, n_collocation)
        else:
            raise ValueError(f"Unknown PDE type: {pde_type}")
    
    def _generate_burgers_data(self, x_range, t_range, n_initial, n_boundary, n_collocation):
        """Generate data for Burgers' equation"""
        # Initial condition: u(x,0) = -sin(pi*x)
        x_i = torch.linspace(x_range[0], x_range[1], n_initial, device=self.device).unsqueeze(1)
        t_i = torch.zeros_like(x_i)
        u_i = -torch.sin(np.pi * x_i)
        
        # Boundary conditions
        t_b = torch.linspace(t_range[0], t_range[1], n_boundary, device=self.device).unsqueeze(1)
        x_b_left = torch.full_like(t_b, x_range[0])
        x_b_right = torch.full_like(t_b, x_range[1])
        x_b = torch.cat([x_b_left, x_b_right], dim=0)
        t_b = torch.cat([t_b, t_b], dim=0)
        u_b = torch.zeros_like(x_b)
        
        # Collocation points
        x_c = (torch.rand(n_collocation, 1, device=self.device) * 
               (x_range[1] - x_range[0]) + x_range[0])
        t_c = (torch.rand(n_collocation, 1, device=self.device) * 
               (t_range[1] - t_range[0]) + t_range[0])
        x_c.requires_grad_(True)
        t_c.requires_grad_(True)
        
        return {
            'initial': (x_i, t_i, u_i),
            'boundary': (x_b, t_b, u_b),
            'collocation': (x_c, t_c)
        }
    
    def _generate_heat_data(self, x_range, t_range, n_initial, n_boundary, n_collocation):
        """Generate data for heat equation"""
        # Initial condition: u(x,0) = sin(pi*x)
        x_i = torch.linspace(x_range[0], x_range[1], n_initial, device=self.device).unsqueeze(1)
        t_i = torch.zeros_like(x_i)
        u_i = torch.sin(np.pi * x_i)
        
        # Boundary conditions: u(0,t) = u(1,t) = 0
        t_b = torch.linspace(t_range[0], t_range[1], n_boundary, device=self.device).unsqueeze(1)
        x_b_left = torch.zeros_like(t_b)
        x_b_right = torch.ones_like(t_b)
        x_b = torch.cat([x_b_left, x_b_right], dim=0)
        t_b = torch.cat([t_b, t_b], dim=0)
        u_b = torch.zeros_like(x_b)
        
        # Collocation points
        x_c = (torch.rand(n_collocation, 1, device=self.device) * 
               (x_range[1] - x_range[0]) + x_range[0])
        t_c = (torch.rand(n_collocation, 1, device=self.device) * 
               (t_range[1] - t_range[0]) + t_range[0])
        x_c.requires_grad_(True)
        t_c.requires_grad_(True)
        
        return {
            'initial': (x_i, t_i, u_i),
            'boundary': (x_b, t_b, u_b),
            'collocation': (x_c, t_c)
        }
    
    def _generate_wave_data(self, x_range, t_range, n_initial, n_boundary, n_collocation):
        """Generate data for wave equation"""
        # Initial conditions
        x_i = torch.linspace(x_range[0], x_range[1], n_initial, device=self.device).unsqueeze(1)
        t_i = torch.zeros_like(x_i)
        u_i = torch.sin(2 * np.pi * x_i)  # u(x,0)
        u_t_i = torch.zeros_like(x_i)     # u_t(x,0) = 0
        
        # Boundary conditions
        t_b = torch.linspace(t_range[0], t_range[1], n_boundary, device=self.device).unsqueeze(1)
        x_b_left = torch.zeros_like(t_b)
        x_b_right = torch.ones_like(t_b)
        x_b = torch.cat([x_b_left, x_b_right], dim=0)
        t_b = torch.cat([t_b, t_b], dim=0)
        u_b = torch.zeros_like(x_b)
        
        # Collocation points
        x_c = (torch.rand(n_collocation, 1, device=self.device) * 
               (x_range[1] - x_range[0]) + x_range[0])
        t_c = (torch.rand(n_collocation, 1, device=self.device) * 
               (t_range[1] - t_range[0]) + t_range[0])
        x_c.requires_grad_(True)
        t_c.requires_grad_(True)
        
        return {
            'initial': (x_i, t_i, u_i, u_t_i),
            'boundary': (x_b, t_b, u_b),
            'collocation': (x_c, t_c)
        }


# Example usage
if __name__ == "__main__":
    # Create data generator
    gen = DataGenerator()
    
    # Example 1: Generate data for sin(x)
    print("Generating data for sin(x)...")
    x, t, y = gen.generate_function_data(
        func=torch.sin,
        x_range=(-np.pi, np.pi),
        n_points=256
    )
    print(f"Data shapes: x={x.shape}, t={t.shape}, y={y.shape}")
    
    # Example 2: Generate data for x^2
    print("\nGenerating data for x^2...")
    x2, t2, y2 = gen.generate_function_data(
        func=lambda x: x**2,
        x_range=(-1, 1),
        n_points=128
    )
    print(f"Data shapes: x={x2.shape}, t={t2.shape}, y={y2.shape}")
    
    # Example 3: Generate 2D function data
    print("\nGenerating data for f(x,y) = x^2 + y^2...")
    X, Y, Z = gen.generate_2d_function_data(
        func=lambda x, y: x**2 + y**2,
        x_range=(-1, 1),
        y_range=(-1, 1),
        n_points_per_axis=32
    )
    print(f"Data shapes: X={X.shape}, Y={Y.shape}, Z={Z.shape}")
    
    # Example 4: Generate PDE data
    print("\nGenerating data for Burgers' equation...")
    burgers_data = gen.generate_pde_data(
        pde_type='burgers',
        x_range=(-1, 1),
        t_range=(0, 1),
        n_initial=256,
        n_boundary=100,
        n_collocation=1000
    )
    print(f"Initial data shape: {burgers_data['initial'][0].shape}")
    print(f"Boundary data shape: {burgers_data['boundary'][0].shape}")
    print(f"Collocation data shape: {burgers_data['collocation'][0].shape}")


