import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

def generate_data(num_train, num_test, function, batch_size, plot_size=100):
  '''
  Generates data for training and testing using function.
  We use the functions x^2, sin(x) as 1D functions on [0,1] and
  sin(x)cos(y) as a function on [0,1]x[0,1].
  Available options are x^2, sin(x) and sin(x)cos(x) (type sc).
  '''
  x_train = np.linspace(0, 1, num_train)
  x_train_2d, y_train_2d = np.meshgrid(x_train, x_train)
  x_plot = np.sort(np.random.rand(plot_size))
  x_test = np.random.rand(num_test)
  x_test_2d, y_test_2d = np.meshgrid(x_test, x_test)

  if function == 'x^2':
    y_train = x_train**2
    y_test = x_test**2
    y_train = torch.tensor(y_train)
    y_plot = x_plot**2
    y_test = torch.tensor(y_test)

    x_train_2d = x_train.reshape(-1, 1)
    x_test_2d = x_test.reshape(-1, 1)
    x_plot_2d = x_plot.reshape(-1, 1)
    y_train_2d = y_train.reshape(-1, 1)
    y_test_2d = y_test.reshape(-1, 1)
    y_plot_2d = y_plot.reshape(-1, 1)

    train_combined = np.concatenate(
        (x_train_2d, y_train_2d),
        axis=1
    )
    test_combined = np.concatenate(
        (x_test_2d, y_test_2d),
        axis=1
    )
    plot_combined = np.concatenate(
        (x_plot_2d, y_plot_2d),
        axis=1
    )

    train_loader = DataLoader(
        torch.tensor(train_combined, dtype=torch.float32),
        batch_size=batch_size,
        shuffle=True
    )
    test_loader = DataLoader(
        torch.tensor(test_combined, dtype=torch.float32)
    )

    return train_loader, test_loader, torch.tensor(plot_combined, dtype=torch.float32)

  elif function == 'sin(x)':
    y_train = np.sin(x_train)
    y_test = np.sin(x_test)
    y_train = torch.tensor(y_train)
    y_plot = np.sin(x_plot)
    y_test = torch.tensor(y_test)

    x_train_2d = x_train.reshape(-1, 1)
    x_test_2d = x_test.reshape(-1, 1)
    x_plot_2d = x_plot.reshape(-1, 1)
    y_train_2d = y_train.reshape(-1, 1)
    y_test_2d = y_test.reshape(-1, 1)
    y_plot_2d = y_plot.reshape(-1, 1)

    train_combined = np.concatenate(
        (x_train_2d, y_train_2d),
        axis=1
    )
    test_combined = np.concatenate(
        (x_test_2d, y_test_2d),
        axis=1
    )
    plot_combined = np.concatenate(
        (x_plot_2d, y_plot_2d),
        axis=1
    )

    train_loader = DataLoader(
        torch.tensor(train_combined, dtype=torch.float32),
        batch_size=batch_size,
        shuffle=True
    )
    test_loader = DataLoader(
        torch.tensor(test_combined, dtype=torch.float32)
    )

    return train_loader, test_loader, torch.tensor(plot_combined, dtype=torch.float32)

    return torch.tensor(x_train), y_train, torch.tensor(x_test), y_test

  elif function == 'sc':
    y_train = np.sin(x_train_2d)*np.cos(y_train_2d)
    y_test = np.sin(x_test_2d)*np.cos(y_test_2d)

    train_features_2d = np.stack((x_train_2d, y_train_2d), axis=-1)
    test_features_2d = np.stack((x_test_2d, y_test_2d), axis=-1)

    train_features_flat = train_features_2d.reshape(-1, 2)
    test_features_flat = test_features_2d.reshape(-1, 2)

    train_targets_flat = y_train.reshape(-1, 1)
    test_targets_flat = y_test.reshape(-1, 1)

    train_combined = np.concatenate(
        (train_features_flat, train_targets_flat),
        axis=1
    )
    test_combined = np.concatenate(
        (test_features_flat, test_targets_flat),
        axis=1
    )

    train_loader = DataLoader(
        torch.tensor(train_combined, dtype=torch.float32),
        batch_size=batch_size,
        shuffle=True
    )
    test_loader = DataLoader(
        torch.tensor(test_combined, dtype=torch.float32)
    )    

    return train_loader, test_loader

  else:
    print('wrong function')