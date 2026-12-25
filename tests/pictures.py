"""Pictures for tests."""

import numpy as np

from PIL import Image as Pillow


def texture(seed, side=128):
    """An image with its own structure at several scales, like tissue."""
    rng = np.random.default_rng(seed)
    layers = [
        np.asarray(Pillow.fromarray(rng.random((n, n), np.float32)).resize((side, side), Pillow.Resampling.BICUBIC)) for n in (5, 11, 23)
    ]
    image = sum(layers)
    return ((image - image.min()) / np.ptp(image) * 1500).astype(np.int16)
