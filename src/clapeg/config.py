"""Fixed lists: which DICOM fields are read, and which files are ignored."""

# Column name -> DICOM keyword. These are the fields every table and report contains.
KEYS = {
    "Patient": "PatientID",
    "BodyPartExamined": "BodyPartExamined",
    "ImagePositionPatient": "ImagePositionPatient",
    "ImageOrientationPatient": "ImageOrientationPatient",
    "PhotometricInterpretation": "PhotometricInterpretation",
    "Rows": "Rows",
    "Columns": "Columns",
    "PixelSpacing": "PixelSpacing",
    "WindowCenter": "WindowCenter",
    "WindowWidth": "WindowWidth",
    "Modality": "Modality",
    "StudyInstanceUID": "StudyInstanceUID",
    "SeriesInstanceUID": "SeriesInstanceUID",
    "StudyID": "StudyID",
    "SamplesPerPixel": "SamplesPerPixel",
    "BitsAllocated": "BitsAllocated",
    "BitsStored": "BitsStored",
    "HighBit": "HighBit",
    "PixelRepresentation": "PixelRepresentation",
    "RescaleIntercept": "RescaleIntercept",
    "RescaleSlope": "RescaleSlope",
}

# Computed from the pixels, not read from the header.
STATISTICS = ("img_min", "img_max", "img_mean", "img_std")

# Fields that change from slice to slice. They are stored per file; the rest is shared by a series.
PER_SLICE = ("SOPInstanceUID", "InstanceNumber", "ImagePositionPatient")

# Everything the scanner reads. Kept short on purpose: the full header is opened only on request.
SCAN_KEYWORDS = tuple(
    dict.fromkeys(
        [
            *KEYS.values(),
            *PER_SLICE,
            "SOPClassUID",
            "PatientName",
            "PatientBirthDate",
            "PatientSex",
            "PatientAge",
            "StudyDate",
            "StudyDescription",
            "SeriesNumber",
            "SeriesDescription",
            "ProtocolName",
            "Manufacturer",
            "ManufacturerModelName",
            "MagneticFieldStrength",
            "RepetitionTime",
            "EchoTime",
            "InversionTime",
            "KVP",
            "ConvolutionKernel",
            "SliceThickness",
            "ContrastBolusAgent",
            "ImageType",
            "NumberOfFrames",
            "BurnedInAnnotation",
            "PatientIdentityRemoved",
            "FrameOfReferenceUID",
            "ImagesInAcquisition",
            "AcquisitionNumber",
        ]
    )
)

IGNORED_FOLDERS = {
    "$RECYCLE.BIN", "System Volume Information", ".Trashes", ".Trash", ".Spotlight-V100",
    ".fseventsd", ".TemporaryItems", ".git", "__pycache__", "@eaDir",
}  # fmt: skip
IGNORED_FILES = {".DS_Store", "Thumbs.db", "desktop.ini", "ehthumbs.db"}

ARCHIVES = (".zip", ".7z", ".rar", ".tar", ".tar.gz", ".tgz")
RAW_EXTENSIONS = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".orf", ".rw2", ".raf", ".pef", ".srw"}

# What the abbreviations of DICOM mean, for people who do not work with it every day.
KINDS = {
    "PT": "PET", "US": "Ultrasound", "CR": "X-ray", "DX": "X-ray", "MG": "Mammography", "XA": "Angiography", "RF": "Fluoroscopy",
    "NM": "Nuclear medicine", "ES": "Endoscopy", "XC": "Camera photo", "OT": "Other", "SC": "Screenshot", "SM": "Slide",
    "SEG": "Segmentation", "RTSTRUCT": "Contours", "RTDOSE": "Radiation dose", "RTPLAN": "Treatment plan", "RTIMAGE": "Treatment X-ray",
    "RTRECORD": "Treatment record", "REG": "Alignment", "SR": "Report", "DOC": "Document", "PR": "Display settings", "KO": "Selected images",
}  # fmt: skip
