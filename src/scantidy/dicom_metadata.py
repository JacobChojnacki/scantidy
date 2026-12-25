"""Functions for scripts and notebooks. The names are those of version 0.1; the results are now correct."""

from __future__ import annotations

import logging

from pathlib import Path
from typing import Any

import pydicom

from scantidy.config import KEYS
from scantidy.read.header import text
from scantidy.read.pixels import extract_image_statistics

logger = logging.getLogger(__name__)


def extract_metadata(image_data: pydicom.Dataset) -> dict[str, Any]:
    """The fields listed in `config.KEYS`; "Unknown" when a field is missing or empty."""
    return {name: image_data.get(keyword) if text(image_data, keyword) else "Unknown" for name, keyword in KEYS.items()}


def pixel_statistics(filename: str) -> dict[str, Any]:
    """Statistics of the stored pixel values, or {} when the pixels cannot be decoded."""
    try:
        return extract_image_statistics(pydicom.dcmread(filename, force=True).pixel_array)
    except Exception as error:
        logger.warning("Pixels cannot be read in %s: %s", filename, error)
        return {}


def extract_dicom_meta_data(filename: str) -> dict[str, Any] | None:
    """Metadata and pixel statistics of one file. Files without readable pixels still give their metadata."""
    try:
        image_data = pydicom.dcmread(filename)
        metadata = extract_metadata(image_data)
    except (OSError, pydicom.errors.InvalidDicomError) as error:
        logger.error("%s: %s", filename, error)
        return None
    if "Rows" in image_data:
        metadata |= pixel_statistics(filename)
    return metadata


def categorize_dicom_by_modality_and_patient(source_folder: str, output_folder: str) -> Path:
    """Sort all DICOM files into type / patient / study / series. Returns the new folder inside output_folder."""
    from scantidy.save.sorted import save_sorted
    from scantidy.scan import scan

    Path(output_folder).mkdir(parents=True, exist_ok=True)
    library = scan(source_folder)
    return save_sorted(library, library.series, [], output_folder).folder


def generate_report_for_folders(folder: str) -> Path:
    """Write series.csv into the folder: one row per series, with its problems. Returns its path."""
    from scantidy.save.tables import save_series_table
    from scantidy.scan import scan

    path = Path(folder) / "series.csv"
    save_series_table(scan(folder).series, path)
    return path
