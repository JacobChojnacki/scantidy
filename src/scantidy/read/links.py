"""Which scan a segmentation was drawn on."""

from __future__ import annotations

import os
import re

from collections import defaultdict

from scantidy.model import Series
from scantidy.read.names import CONTRASTS, stem


def link_masks(all_series: list[Series]) -> None:
    """Fill `masks` of every scan and `scan` of every segmentation."""
    by_uid: dict[str, list[Series]] = defaultdict(list)
    by_frame: dict[tuple[str, str], list[Series]] = defaultdict(list)
    by_folder: dict[str, list[Series]] = defaultdict(list)
    by_name: dict[str, list[Series]] = defaultdict(list)
    by_patient: dict[str, list[Series]] = defaultdict(list)
    for s in all_series:
        s.masks, s.scan = [], None
        if s.is_mask or not s.get("Rows"):
            continue
        if s.is_volume:
            by_folder[os.path.dirname(s.first.path)].append(s)
            by_name[case_name(s.first.path)].append(s)
            if s.patient:
                by_patient[s.patient].append(s)
        elif s.offsets or s.first.position:
            by_uid[s.uid].append(s)
            if frame := s.get("FrameOfReferenceUID"):
                by_frame[s.patient, frame].append(s)
    for mask in all_series:
        if not mask.is_mask:
            continue
        if mask.is_volume:
            grid = mask.get("Grid")
            named = by_name[case_name(mask.first.path)]
            neighbours = by_folder[os.path.dirname(mask.first.path)]
            for near in (named, neighbours, by_patient.get(mask.patient, [])):
                if fitting := [s for s in near if s.get("Grid") == grid]:
                    mask.scan = fitting[0]
                    break
            else:  # the name says they belong together, but they do not fit on each other: `check_masks` reports it
                mask.scan = named[0] if len(named) == 1 else None
            others = [s for s in neighbours if s.get("Grid") == grid and s.patient == mask.patient]
        else:
            others = by_frame.get((mask.patient, mask.get("FrameOfReferenceUID")), [])
            same = [s for s in by_uid.get(mask.get("DrawnOn"), []) if s.patient == mask.patient] or by_uid.get(mask.get("DrawnOn"), [])
            usual = [s for s in others if s.modality in ("CT", "MR", "PT")]
            mask.scan = next(iter([*same, *usual, *others]), None)
        for s in {id(s): s for s in (mask.scan, *others) if s}.values():
            s.masks.append(mask)


def case_name(path: str, as_written: bool = False) -> str:
    """nnU-Net and others keep scans and labels in two folders: imagesTr/hip_001_0000.nii.gz, labelsTr/hip_001.nii.gz."""
    name = re.sub(r"_\d{4}$|(?<=mask)_\d+$", "", stem(path).removesuffix(".seg").removesuffix("-label"))
    name = name if as_written else name.casefold()
    words = rf"(?:{CONTRASTS}|image|img|scan|volume|dseg|segmentation|gt|labelmap|roi)"
    return re.sub(rf"(?i:[-_. ]{words})+$", "", name)
