# Project II - Neural Network Approximation

## TEU Branch Overview

This branch contains the implementation of a neural network approximation pipeline, including:

1. **Training and Evaluation Classes (`TrainEval`)**
    - `train_general(num_epochs)`: Trains a neural network on provided data using a standard loss function (e.g., MSELoss).
    - `train_pinn(num_epochs, init_condition, init_condition_derivative)`: Trains a physics-informed neural network (PINN) with derivatives incorporated into the loss function for modeling differential equations.
    - `evaluate()`: Evaluates a trained model on test data, returning predictions, targets, and RMSE loss.

2. **Plotting Class (`Plotting`)**
    - `plot_loss()`: Plots the training loss curve.
    - `plot_graphs()`: Compares original function vs. approximated function.
    - `show()`: Displays the plots. Updated to use `plt.show()` instead of `fig.show(block=True)` to maintain compatibility.

3. **Testing with `unittest`**
    - Tests for:
        - Correct output shape of the model.
        - Loss decrease after training.
        - Functionality of plotting class.
        - Evaluate function returns correct keys and data types.
    - Uses a `DummyNN` model for lightweight testing.