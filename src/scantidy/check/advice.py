"""For every kind of finding: what harm it does, and what to do about it. The most harmful first; the window lists them in this order."""

from __future__ import annotations

ADVICE: dict[str, tuple[str, str]] = {
    # whose images are these? Mistakes here spoil every result that follows
    "same-other-patient": (
        "The same images are stored under two patients. A model can be tested on an image it was trained on.",
        "Find out whose they are, and skip the other one.",
    ),
    "two-ids": (
        "One person seems to have two patient IDs, and would count as two patients.",
        "Compare name and birth date. If it is one person, note that both belong together.",
    ),
    "patient-mix": (
        "One patient ID is used for people with different names, birth dates or sexes.",
        "Look at the names. If they are two people, skip the wrong one.",
    ),
    "swapped": (
        "Two sequences of this patient seem to have each other's name. A model would learn the wrong contrast.",
        "Look at both images. If they are swapped, skip the patient or rename the files.",
    ),
    "mirrored": (
        "What is marked fits better on the other side of the body.",
        "Look at the outline. If left and right are swapped, skip the patient.",
    ),
    "off-scan": ("What is marked lies outside the scan, so it marks nothing.", "Skip it, or draw the segmentation again."),
    "mark-outside": (
        "A part of what is marked lies where there is no body at all.",
        "Look at the outline. The segmentation may be moved, turned or belong to somebody else.",
    ),
    "empty": ("Nothing is marked. A model would learn that there is nothing to find.", "Keep it only if there really is nothing."),
    "odd-label": ("A label that hardly any other segmentation uses. Often a slip of the hand.", "Look at what is marked with it."),
    "no-scan": ("The scan that this segmentation was drawn on is not here.", "Add the scan to the folder, or skip the segmentation."),
    # is the scan complete?
    "gap": (
        "Slices are missing. A volume made of the rest is squeezed at the gap, and every measurement there is wrong.",
        "Copy the missing files again from the source, or skip the scan.",
    ),
    "incomplete": ("Some positions have fewer images than others, so one volume is incomplete.", "Copy the files again from the source."),
    "file-missing": (
        "Most patients have this image, but here it is missing.",
        "Copy it again if it exists. A model that needs all images cannot use this patient.",
    ),
    "damaged": ("Some files cannot be read completely.", "Copy them again from the source."),
    "ends": ("The scan is shorter than the others. The first or last slices may be missing.", "Look at both ends of the scan."),
    "unlike": (
        "The image looks different from the same kind of image of all other patients.",
        "Look whether it is cut off, turned or damaged.",
    ),
    # do the parts fit together?
    "clash": ("Different images share one image ID. Other programs will keep only one of them.", "A sorted copy keeps both files. The ID in the files stays."),
    "shared-series": ("Series of different patients share one series ID. Other programs will mix them.", "A sorted copy puts them into separate folders. The ID in the files stays."),
    "mixed-size": ("Images of different size are in one series.", "They cannot become one volume. Look which ones belong together."),
    "mixed-spacing": ("Images with different pixel sizes are in one series.", "They cannot become one volume. Look which ones belong together."),
    "mixed-direction": ("Slices in different directions are in one series, as in an overview scan.", "Fine for looking. It cannot become one volume."),
    "other-grid": (
        "This volume does not lie on the others of the same patient, though it should.",
        "Bring them onto the same grid before you train on them together.",
    ),
    "uneven": ("The slices are not equally far apart.", "Fine for looking. Measurements and volumes need even distances."),
    "same-images": ("The same images are here twice, as two series.", "One of them is enough."),
    "body-part": ("Body part and name of the series contradict each other.", "Look at the image and believe the image."),
    "no-hu": ("The scale that turns pixel values into Hounsfield units is missing.", "Do not compare its values with other CT scans."),
    "no-geometry": ("The position of the slices is not stored.", "It can be looked at, but not measured in 3D."),
    "no-direction": ("The file does not say which side is left and which is right.", "Do not use it where the side matters."),
    "no-scale": ("The size of a pixel is not stored.", "It can be looked at, but nothing can be measured."),
    "no-patient": (
        "Nothing says which patient this is. In a split, one person could land in training and in test.",
        "Find out who it is. For NIfTI files, write the patient ID into the file or folder name.",
    ),
    "empty-part": ("Some structures have a name but nothing is marked in them.", "Usually fine: a template with more names than were needed."),
    # privacy, and things to know
    "burned-in": ("Names or dates may be written into the image itself.", "Look before you share it. A copy without patient details covers them or holds the image back."),
    "slide-label": ("The slide file contains a photo of its paper label, often with a name.", "A copy without patient details removes it."),
    "location": ("The photo stores the place where it was taken.", "A copy without patient details removes it."),
    "copy": ("An exact copy of another file.", "Copies are left out when you save."),
    "copies": ("Some files are here twice.", "Copies are left out when you save."),
    "wrong-date": ("The date is unlikely. The clock of the camera was probably not set.", "Do not rely on it."),
    "no-date": ("The camera stored no date.", "Usually fine."),
}  # fmt: skip

UNREADABLE = "These files could not be opened. Nothing in this window includes them.", "Copy them again from the source, or unpack them."
ORDER = {code: n for n, code in enumerate(ADVICE)}


def advice(code: str) -> tuple[str, str]:
    return ADVICE.get(code, ("", ""))
