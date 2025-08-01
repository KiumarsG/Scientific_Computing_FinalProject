# src_pinn/training.py

import torch

def train_pinn(model, optimizer, t_col, u0, du0, num_epochs=10000, print_every=1000):
    """Train the PINN model."""
    loss_history = []
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        
        # Physics loss: d²u/dt² + u = 0
        u = model(t_col)
        u_t = torch.autograd.grad(u, t_col, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        u_tt = torch.autograd.grad(u_t, t_col, grad_outputs=torch.ones_like(u_t), create_graph=True)[0]
        residual = u_tt + u
        loss_physics = torch.mean(residual**2)
        
        # Initial condition: u(0) = u0, u'(0) = du0
        t0 = torch.tensor([[0.0]], requires_grad=True)
        u0_pred = model(t0)
        u0_t = torch.autograd.grad(u0_pred, t0, grad_outputs=torch.ones_like(u0_pred), create_graph=True)[0]
        
        loss_ic = (u0_pred - u0)**2
        loss_ic_deriv = (u0_t - du0)**2

        # Total loss
        loss = loss_physics + loss_ic + loss_ic_deriv
        
        # Backpropagation
        loss.backward()
        optimizer.step()
        
        loss_history.append(loss.item())
        if (epoch + 1) % print_every == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.6f}')
    return loss_history