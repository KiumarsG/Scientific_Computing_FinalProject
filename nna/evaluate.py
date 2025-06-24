import torch

def evaluate_model(model, x_test, y_test):
    model.eval()
    with torch.no_grad():
        predictions = model(x_test)
        mse = torch.mean((predictions - y_test) ** 2).item()
    return mse