"""Renderer contract checks without a GPU or medical data."""
import numpy as np
import pytest

from glioma_twin.render import timeline, validate_frame


def test_timeline_uses_stage_units():
    assert timeline([0, 7, 14, 28, 56], 7) == [(0, 0.), (7, 1.), (14, 2.), (28, 4.), (56, 8.)]
    assert timeline([0, 4], 2) == [(0, 0.), (4, 2.)]
    for days in ([0, 7, 7], [0, 10, 5], [0.5], []):
        with pytest.raises(ValueError):
            timeline(days, 7)


def test_refuse_empty_or_incomplete_capture():
    pixels = np.zeros((1080, 1920, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    with pytest.raises(ValueError):
        validate_frame(pixels)
    pixels[:, :960, :3] = 200
    assert validate_frame(pixels).shape == (1080, 1920, 3)
    with pytest.raises(ValueError):
        validate_frame(pixels[::2])
