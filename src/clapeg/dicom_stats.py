"""Simple numbers about the pixels of an image."""

from typing import Any

import numpy as np


def extract_image_statistics(image: np.ndarray) -> dict[str, Any]:
    """Smallest, largest and mean value, and standard deviation."""
    return {
        "img_min": np.min(image).item(),
        "img_max": np.max(image).item(),
        "img_mean": float(np.mean(image, dtype=np.float64)),
        "img_std": float(np.std(image, dtype=np.float64)),
    }
