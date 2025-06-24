from nna.data_loader import generate_data

def test_generate_data_shape():
    x, y = generate_data(500)
    assert x.shape == (500, 1)
    assert y.shape == (500, 1)