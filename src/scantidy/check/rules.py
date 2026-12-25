"""Words and lists that the checks share."""

from __future__ import annotations

import re

from scantidy.model import Image

VOLUMES = {"CT", "MR", "PT"}

SCREENSHOTS = "1.2.840.10008.5.1.4.1.1.7"  # secondary capture: pictures made by a program, not by the scanner

# Modalities where the patient's name is commonly drawn into the picture itself.
OFTEN_BURNED_IN = {
    "US": "Ultrasound", "SC": "A secondary capture", "OT": "This image type", "ES": "Endoscopy",
    "XC": "A camera photo", "IVUS": "Ultrasound", "ECG": "An ECG", "GM": "Microscopy", "DOC": "A document",
}  # fmt: skip

REGIONS = {
    "head": "HEAD BRAIN SKULL NEURO CRANIUM".split(),
    "chest": "CHEST THORAX LUNG LUNGS".split(),
    "abdomen": "ABDOMEN LIVER KIDNEY PANCREAS".split(),
    "pelvis": "PELVIS PROSTATE".split(),
    "breast": "BREAST MAMMO MAMMOGRAPHY".split(),
    "spine": "SPINE CSPINE TSPINE LSPINE LUMBAR".split(),
    "leg": "KNEE ANKLE FOOT FEMUR LEG".split(),
    "arm": "HAND WRIST ELBOW SHOULDER ARM".split(),
}


def regions_in(text: str) -> set[str]:
    words = set(re.split(r"[^A-Z]+", text.upper()))
    return {name for name, terms in REGIONS.items() if words & set(terms)}


def multiframe(image: Image) -> bool:
    return (image.get("NumberOfFrames") or "1") not in ("0", "1")


def rounded(value: str) -> tuple[float, ...]:
    try:
        return tuple(round(float(v), 2) + 0.0 for v in value.split("\\")) if value else ()
    except ValueError:
        return ()


def burned_in(images: list[Image]) -> str:
    """Reason to believe that patient details are visible in the picture; "" when there is none."""
    for image in images:
        if not image.get("Rows"):
            continue
        flag = image.get("BurnedInAnnotation").upper()
        if flag == "YES":
            return "The file says patient details are drawn into the image."
        if flag == "NO":
            continue
        if kind := OFTEN_BURNED_IN.get(image.get("Modality").upper()):
            return f"{kind} often has patient details drawn into the image."
        kinds = image.get("ImageType").upper().split("\\")
        if "SCREEN SAVE" in kinds or ("SECONDARY" in kinds and image.get("SOPClassUID").startswith(SCREENSHOTS)):
            return "Screenshots often have patient details drawn into the image."
    return ""
