# test_data_generator.py
"""
Unit tests for data_generator.py using pytest.

Covers:
- 1D function data (shapes, device, correctness for sin)
- 2D function data (shapes, correctness for x^2 + y^2)
- PDE data generation (Burgers/Heat/Wave): shapes, ranges, requires_grad, initial/boundary validity
- Common function registry presence and basic evaluation
- Error on unknown PDE type
"""

import math
import pytest
import torch

from data_generator import DataGenerator


@pytest.fixture(scope="module")
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_generate_function_data_shapes_and_values_sin(device):
    gen = DataGenerator(device=device)
    x_min, x_max, n = -math.pi, math.pi, 257  # odd number includes 0
    x, t, y = gen.generate_function_data(func=torch.sin, x_range=(x_min, x_max), n_points=n, t_value=0.0)

    # Shapes
    assert x.shape == (n, 1)
    assert t.shape == (n, 1)
    assert y.shape == (n, 1)

    # Device
    assert x.device.type == ("cuda" if device == "cuda" else "cpu")
    assert t.device.type == x.device.type
    assert y.device.type == x.device.type

    # Values
    y_ref = torch.sin(x)
    assert torch.allclose(y, y_ref, atol=1e-7, rtol=1e-7)


def test_generate_2d_function_data_shapes_and_values(device):
    gen = DataGenerator(device=device)
    n_axis = 17
    Xf, Yf, Zf = gen.generate_2d_function_data(
        func=lambda X, Y: X**2 + Y**2,
        x_range=(-1.5, 2.0),
        y_range=(-2.5, 1.5),
        n_points_per_axis=n_axis,
    )

    # Shapes
    assert Xf.shape == (n_axis * n_axis, 1)
    assert Yf.shape == (n_axis * n_axis, 1)
    assert Zf.shape == (n_axis * n_axis, 1)

    # Device
    assert Xf.device.type == ("cuda" if device == "cuda" else "cpu")
    assert Yf.device.type == Xf.device.type
    assert Zf.device.type == Xf.device.type

    # Values
    Z_ref = Xf**2 + Yf**2
    assert torch.allclose(Zf, Z_ref, atol=1e-7, rtol=1e-7)


def _assert_in_range(t: torch.Tensor, lo: float, hi: float):
    # Allow tiny numerical slack
    assert float(t.min()) >= lo - 1e-6
    assert float(t.max()) <= hi + 1e-6


def test_generate_pde_burgers_data(device):
    gen = DataGenerator(device=device)
    x_range = (-1.0, 1.0)
    t_range = (0.0, 1.0)
    n_initial, n_boundary, n_collocation = 64, 20, 500

    data = gen.generate_pde_data(
        pde_type="burgers",
        x_range=x_range,
        t_range=t_range,
        n_initial=n_initial,
        n_boundary=n_boundary,
        n_collocation=n_collocation,
    )

    (x_i, t_i, u_i) = data["initial"]
    (x_b, t_b, u_b) = data["boundary"]
    (x_c, t_c) = data["collocation"]

    # Shapes
    assert x_i.shape == (n_initial, 1)
    assert t_i.shape == (n_initial, 1)
    assert u_i.shape == (n_initial, 1)

    assert x_b.shape == (2 * n_boundary, 1)
    assert t_b.shape == (2 * n_boundary, 1)
    assert u_b.shape == (2 * n_boundary, 1)

    assert x_c.shape == (n_collocation, 1)
    assert t_c.shape == (n_collocation, 1)

    # Requires grad on collocation
    assert x_c.requires_grad is True
    assert t_c.requires_grad is True

    # Ranges
    _assert_in_range(x_i, *x_range)
    _assert_in_range(x_b, *x_range)
    _assert_in_range(t_b, *t_range)
    _assert_in_range(x_c, *x_range)
    _assert_in_range(t_c, *t_range)

    # Initial and boundary values
    u_i_ref = -torch.sin(math.pi * x_i)
    assert torch.allclose(u_i, u_i_ref, atol=1e-6, rtol=1e-6)
    assert torch.all(u_b == 0.0)


def test_generate_pde_heat_data(device):
    gen = DataGenerator(device=device)
    x_range = (0.0, 1.0)
    t_range = (0.0, 1.0)
    n_initial, n_boundary, n_collocation = 32, 10, 200

    data = gen.generate_pde_data(
        pde_type="heat",
        x_range=x_range,
        t_range=t_range,
        n_initial=n_initial,
        n_boundary=n_boundary,
        n_collocation=n_collocation,
    )

    (x_i, t_i, u_i) = data["initial"]
    (x_b, t_b, u_b) = data["boundary"]
    (x_c, t_c) = data["collocation"]

    # Shapes
    assert x_i.shape == (n_initial, 1)
    assert t_i.shape == (n_initial, 1)
    assert u_i.shape == (n_initial, 1)

    assert x_b.shape == (2 * n_boundary, 1)
    assert t_b.shape == (2 * n_boundary, 1)
    assert u_b.shape == (2 * n_boundary, 1)

    assert x_c.shape == (n_collocation, 1)
    assert t_c.shape == (n_collocation, 1)

    # Requires grad on collocation
    assert x_c.requires_grad and t_c.requires_grad

    # Ranges
    _assert_in_range(x_i, *x_range)
    _assert_in_range(x_b, *x_range)
    _assert_in_range(t_b, *t_range)
    _assert_in_range(x_c, *x_range)
    _assert_in_range(t_c, *t_range)

    # Initial and boundary values
    u_i_ref = torch.sin(math.pi * x_i)
    assert torch.allclose(u_i, u_i_ref, atol=1e-6, rtol=1e-6)
    assert torch.all(u_b == 0.0)


def test_generate_pde_wave_data(device):
    gen = DataGenerator(device=device)
    x_range = (0.0, 1.0)
    t_range = (0.0, 1.0)
    n_initial, n_boundary, n_collocation = 48, 12, 300

    data = gen.generate_pde_data(
        pde_type="wave",
        x_range=x_range,
        t_range=t_range,
        n_initial=n_initial,
        n_boundary=n_boundary,
        n_collocation=n_collocation,
    )

    # Wave returns u(x,0) and u_t(x,0)
    (x_i, t_i, u_i, u_t_i) = data["initial"]
    (x_b, t_b, u_b) = data["boundary"]
    (x_c, t_c) = data["collocation"]

    # Shapes
    assert x_i.shape == (n_initial, 1)
    assert t_i.shape == (n_initial, 1)
    assert u_i.shape == (n_initial, 1)
    assert u_t_i.shape == (n_initial, 1)

    assert x_b.shape == (2 * n_boundary, 1)
    assert t_b.shape == (2 * n_boundary, 1)
    assert u_b.shape == (2 * n_boundary, 1)

    assert x_c.shape == (n_collocation, 1)
    assert t_c.shape == (n_collocation, 1)

    # Requires grad on collocation
    assert x_c.requires_grad and t_c.requires_grad

    # Ranges
    _assert_in_range(x_i, *x_range)
    _assert_in_range(x_b, *x_range)
    _assert_in_range(t_b, *t_range)
    _assert_in_range(x_c, *x_range)
    _assert_in_range(t_c, *t_range)

    # Initial/boundary correctness
    u_i_ref = torch.sin(2 * math.pi * x_i)  # per data_generator.py
    assert torch.allclose(u_i, u_i_ref, atol=1e-6, rtol=1e-6)
    assert torch.all(u_t_i == 0.0)
    assert torch.all(u_b == 0.0)


def test_common_functions_registry(device):
    gen = DataGenerator(device=device)
    funcs = gen.get_common_functions()

    # Presence
    for k in ["sin", "x2", "exp_neg_x2", "x2_plus_y2", "sqrt_x2_plus_y2"]:
        assert k in funcs

    # Evaluate a couple
    x = torch.tensor([[0.0], [1.0], [math.pi]], device=device)
    assert torch.allclose(funcs["sin"](x), torch.sin(x))

    X = torch.tensor([[1.0], [2.0]], device=device)
    Y = torch.tensor([[3.0], [4.0]], device=device)
    z = funcs["x2_plus_y2"](X, Y)
    assert torch.allclose(z, X**2 + Y**2)


def test_generate_pde_unknown_type_raises(device):
    gen = DataGenerator(device=device)
    with pytest.raises(ValueError):
        _ = gen.generate_pde_data(
            pde_type="unknown_pde",
            x_range=(-1, 1),
            t_range=(0, 1),
            n_initial=10,
            n_boundary=10,
            n_collocation=10,
        )