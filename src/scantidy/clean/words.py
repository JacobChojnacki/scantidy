"""Which words may stay in a description, and how the patient's own words are found."""

from __future__ import annotations

import re

from pydicom.dataset import Dataset

# Only these words survive in a description. The standard recommends keeping what is known to be
# safe over deleting what is known to be unsafe: nobody can list every surname.
SAFE_WORDS = frozenset(
    """
    t1 t1w t2 t2w t2star pd pdw flair stir spair dixon dwi dti adc swi swan gre tse fse se ir epi asl dsc dce perf perfusion
    diffusion trace fa rcbv rcbf cbv cbf mtt tmax tof mra mrv mrcp mrs cine truefisp fiesta vibe lava thrive mprage mpr mip
    minip spgr bravo space cube vista fast turbo spin echo gradient recovery inversion weighted map 2d 3d 4d fs fatsat fat
    sat water opp phase in out ax axial tra transverse sag sagittal cor coronal obl oblique pre post contrast gad gd c plus
    minus with without w wo t1ce t1gd t1c t1n t2f
     native plain enhanced dynamic delayed delay early late arterial venous portal nephrographic
    ct mr mri pet pt spect cbct cta dx cr mg xa rf nm us angio angiography topogram scout localizer localiser survey head brain
    skull neck chest thorax lung lungs mediastinum heart cardiac coronary aorta abdomen liver kidney kidneys pancreas spleen
    pelvis prostate bladder uterus breast spine cervical thoracic lumbar sacrum cspine tspine lspine knee ankle foot hip
    femur leg hand wrist elbow shoulder arm extremity whole body orbit orbits sinus sinuses temporal iac tmj bone soft tissue
    window kernel sharp smooth standard std recon reconstruction reformat thin thick slice slices iso isotropic mm sms ap pa
    lat lateral left right l r supine prone inspiration expiration breath hold breathhold free breathing ac nac attn corrected
    uncorrected fdg psma tracer dose low high res resolution routine protocol screening followup baseline and of the
    ptv ctv gtv itv oar core edema oedema enhancing necrosis necrotic background label roi contour external margin ring boost
    lens eye eyes optic nerve nerves chiasm parotid submandibular gland larynx pharynx trachea esophagus oesophagus rectum bowel
    colon stomach duodenum gallbladder adrenal vertebra vertebrae disc disk cord spinal canal brainstem stem cerebellum
    ventricle ventricles hippocampus thyroid ribs rib muscle artery vein aortic valve atrium atria ventral dorsal ureter urethra
    seminal vesicles testis ovary lymph node nodes gray grey matter white csf cortex thalamus putamen caudate lobe upper lower
    target superior inferior anterior posterior medial edge isocenter reference structure nodule cyst plaque
    tumor tumour glioma stroke trauma metastasis metastases lesion seg segmentation mask
    """.split()
)

SAFE_PATTERN = re.compile(
    r"b\d{1,4}|\d{1,2}|\d(\.\d{1,2})|\d{1,2}(\.\d{1,2})?mm|t[12]w?|te\d{1,3}|\d{1,3}x\d{1,3}|\d{2,3}kv|i\d{2}f?|b\d{2}[fs]|dir\d{1,3}|\d{1,3}dir"
)

# Written where a name was removed before. They point to nobody, and "patient" also stands in our own notes.
PLACEHOLDERS = frozenset(
    "patient patients subject anonymous anonymized anonymised anon anonym anonymus removed deleted unknown none null name noname "
    "test phantom example sample case study demo dicom deidentified hidden xxx xxxx empty default volunteer control".split()
)

TITLES = {"dr", "mr", "mrs", "ms", "miss", "prof", "professor", "sir", "pan", "pani", "sig", "for", "by", "patient", "pat", "name"}


def safe_description(value: str) -> str:
    """'AX T1 POST Kowalski 1980' -> 'AX T1 POST'."""
    kept, skip = [], False
    for word in re.split(r"[^\w.]+|_", value):
        plain = word.casefold().strip(".")
        if plain in TITLES:
            skip = True  # 'Dr. Hand' is a person, 'hand' is not
            continue
        if not skip and (plain in SAFE_WORDS or SAFE_PATTERN.fullmatch(plain)):
            kept.append(word.strip("."))
        skip = False
    # Lone numbers can be pieces of a date ('12.03.80'); at most one may stay.
    if sum(k.replace(".", "").isdigit() for k in kept) > 1:
        kept = [k for k in kept if not k.replace(".", "").isdigit()]
    return " ".join(kept)[:64]


def identifiers(dataset: Dataset) -> list[str]:
    """Words that identify this patient: parts of every name, IDs, accession number, birth date."""
    found: set[str] = set()

    def visit(level: Dataset) -> None:
        for tag in level.keys():  # noqa: SIM118  (a dataset yields elements, not tags)
            try:
                element = level[tag]
            except Exception:
                continue
            if element.VR == "SQ":
                for item in element.value or []:
                    visit(item)
            elif element.VR == "PN":
                parts = [w for w in re.split(r"[\W\d_]+", str(element.value or "")) if w]
                found.update(w for w in parts if len(w) >= 3)
                if len(parts) > 1:  # "Li" alone is too short to search for, "Li Wu" is not
                    found.update({" ".join(parts), " ".join(reversed(parts))})
            elif element.keyword in ("PatientID", "AccessionNumber", "PatientBirthDate", "OtherPatientIDs", "StudyID", "AdmissionID"):
                found.update(v.strip() for v in str(element.value or "").split("\\") if len(v.strip()) >= 4)

    visit(dataset)
    return sorted(k for k in found if not set(k.casefold().split()) <= PLACEHOLDERS)


def contains_known(value: str, known: list[str]) -> bool:
    return any(re.search(rf"(?<![^\W_]){loose(k)}(?![^\W_])", value, re.I) for k in known)


def loose(word: str) -> str:
    """Pattern for a word or name, whatever stands between its parts: 'Li Wu', 'Li^Wu', 'LI, WU'."""
    return r"[\W_]+".join(re.escape(part) for part in word.split())
