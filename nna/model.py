import torch
import torch.nn as nn
import torch.optim as optim

class ReLUApproximator(nn.Module):
    """
    A simple feedforward neural network with ReLU activations.

    Parameters
    ----------
    input_dim : int
        Dimension of the input space.
    hidden_layers : list of int
        A list specifying the number of units in each hidden layer.
    """
    def __init__(self, input_dim, hidden_layers):
        super().__init__()
        layers = []
        dim = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(dim, h))
            layers.append(nn.ReLU())
            dim = h
        layers.append(nn.Linear(dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass through the neural network.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, input_dim).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, 1).
        """
        return self.net(x)

class NeuralNetworkApproximator:
    """
    Wrapper class for training and using a ReLU neural network for function approximation.

    Attributes
    ----------
    model : ReLUApproximator
        The underlying PyTorch model.
    loss_fn : nn.Module
        Loss function used for training.
    optimizer : torch.optim.Optimizer
        Optimizer for updating model weights.
    """
    def __init__(self, input_dim=1, hidden_layers=[32, 32], lr=1e-3):
        self.model = ReLUApproximator(input_dim, hidden_layers)
        self.loss_fn = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

    def train(self, x_train, y_train, epochs=1000):
        """
        Train the neural network on provided data.

        Parameters
        ----------
        x_train : torch.Tensor
            Input training data.
        y_train : torch.Tensor
            Ground truth outputs.
        epochs : int, optional
            Number of training epochs (default is 1000).
        """
        for epoch in range(epochs):
            self.model.train()
            pred = self.model(x_train)
            loss = self.loss_fn(pred, y_train)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

    def predict(self, x):
        """
        Evaluate the trained model on new data.

        Parameters
        ----------
        x : torch.Tensor
            Input data for prediction.

        Returns
        -------
        torch.Tensor
            Model predictions.
        """
        self.model.eval()
        with torch.no_grad():
            return self.model(x)
