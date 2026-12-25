import numpy as np

from photo_rules import dark_mask


def test_dark_mask():
    img = np.array([[[46, 59, 52], [169, 155, 129], [80, 80, 80]]], dtype=np.uint8)
    mask = dark_mask(img, limit=80)
    assert mask.shape == (1, 3)
    assert mask[0, 0] == True
    assert not mask[0, 1] == True
    assert mask[0, 2] == False