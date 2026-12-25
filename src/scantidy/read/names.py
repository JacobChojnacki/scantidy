"""Read the patient and the kind of image from file names, but only where they are certain."""

from __future__ import annotations

import os
import re

from pathlib import Path

CONTRASTS = r"t1|t1w|t1c|t1ce|t1gd|t1n|t2|t2w|t2f|flair|adc|dwi|swi|asl|pd|bold|seg|mask|label|labels|ct|pet"


def stem(path: str) -> str:
    return re.sub(r"(?i)(\.nii)?(\.[a-z0-9]+)?$", "", os.path.basename(path)) if "." in os.path.basename(path) else os.path.basename(path)


def patient_from_path(path: str) -> str:
    """The patient, if a folder or file name states it clearly. A guess is worse than nothing, so only sure patterns count."""
    parts = Path(path).parts
    name = stem(path)
    for text in (name, *reversed(parts[:-1])):
        for pattern in (
            r"(?<![A-Za-z0-9])P-[A-Z2-7]{8}(?![A-Za-z0-9])",  # the codes scantidy gives
            r"(?<![A-Za-z0-9])sub-[A-Za-z0-9]+",  # BIDS
            r"TCGA[-_][A-Z0-9]{2}[-_][A-Z0-9]{4}(?![A-Za-z0-9])",
            r"(?<![A-Za-z0-9])CPTAC[-_][A-Za-z0-9]+|(?<![A-Za-z0-9])C3[LN][-_]\d{5}",
            r"(?i)(?<![A-Za-z])(?:patient|subject|case|pat|subj)[-_ ]?\d+",
            r"BraTS[A-Za-z0-9]*[-_](?:[A-Za-z]+[-_])*\d{3,}(?:-\d{3})?",
        ):
            if found := re.search(pattern, text):
                return found[0].replace("_", "-").upper() if found[0].startswith("TCGA") else found[0]
    parent = parts[-2] if len(parts) > 1 else ""
    if len(parent) >= 3 and any(c.isdigit() for c in parent) and name.casefold().startswith(parent.casefold()):
        return parent
    return ""


def series_name(path: str, patient: str) -> str:
    name = stem(path)
    if patient and name.casefold().startswith(patient.casefold()):
        name = name[len(patient) :].strip("-_ .") or name
    return name
