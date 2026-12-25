"""Read files. Importing this package sets up the libraries it uses."""

import logging

from PIL import Image as Pillow
from pydicom import config as pydicom_config

pydicom_config.settings.reading_validation_mode = pydicom_config.IGNORE
logging.getLogger("pydicom").setLevel(logging.ERROR)
logging.getLogger("exifread").setLevel(logging.CRITICAL)
Pillow.MAX_IMAGE_PIXELS = None  # only headers are read; large scans are not an attack

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # HEIC photos are then listed as unreadable, with the reason
    pass
