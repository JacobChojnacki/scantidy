# clapeg

Drop in a folder, a CD or a USB stick. clapeg finds medical scans (DICOM, NIfTI) and photos in it, shows what is there and
what is wrong, and saves a clean copy. The original is only ever read. Everything runs on your computer.

![A brain scan with missing slices](docs/scans.png)

The picture shows a real, public scan ([studyforrest](https://github.com/datalad/example-dicom-structural), public domain; its face
had been removed by the authors). Slices were taken out of a copy to show how clapeg marks them.

## Start

Needs Python 3.11 or newer. Tested on Linux, macOS and Windows.

```
python -m pip install -e .
clapeg
```

## What it does

**Finds files by content**, not by name or extension, and **puts slices in order** by their position in the body.

**Says what is wrong**, in one sentence each:

- missing slices, also inside multi-frame files; missing ends, if the numbering or a sister series gives them away
- damaged and cut-off files
- the same images under another patient, one patient with two IDs, one ID for two patients
- a body part field that contradicts the description; missing geometry or Hounsfield scale
- NIfTI: a volume that does not fit the others of the patient, a contrast that is missing, no orientation
- photos: wrong or missing date, exact copies, stored location

**Searches everything**: `MR brain 2024`, `canon may 2024`.

**Saves** a sorted copy (each file compared with the original), a copy without patient details, a table, or a split for machine
learning.

## Copy without patient details

![The save dialog](docs/save.png)

| What | How | Tested on |
| --- | --- | --- |
| Header | DICOM Basic Profile (PS3.15, table 2026c), all private fields, and a search for the patient's own name and IDs in what is left | every text field of the standard, filled with a marker |
| Writing in the image | found by a small text model and blacked out in ultrasound, secondary captures and the like. In other scans it is not touched: the series is held back for you to look at | 5 real ultrasound images |
| Face in head scans | the average head is laid over the scan and the face region emptied. If it does not fit well, the series is held back | 12 real head scans: T1, T2, PD, DTI, fMRI, CT |
| Faces in photos | covered with a black box | 64 real photos |
| Brains without skull (BraTS) | recognised and left alone | limits set on 243 BraTS patients |

*Keep what research needs* keeps sex, age (90 at most), size, weight, known-safe words of the series names, and dates moved by a
secret number of days. b-values hidden in private fields move to the standard fields. The list that links codes to patients stays on
your computer.

**Look through the images before you share them.** No program finds every name and every face: faces in profile or in the
background of photos are missed, and other body parts can identify a person too. Whether the result may be shared is for your ethics
board or data protection officer to decide. clapeg is not a medical device.

## Split for machine learning

Everything that belongs together stays in one part: same patient, same study, and the same image, also if it was recompressed, resized,
turned, mirrored or cropped. Labels (folder names), manufacturers and sexes are spread evenly.

| File | Content |
| --- | --- |
| `split.csv`, `files.csv` | the part of every series and file. `split.csv` contains patient IDs |
| `equal images.csv` | pairs that show the same |
| `labels to check.csv` | labels that do not fit the image, worst first. Suspicions, not verdicts |
| `dataset card.md` | size, composition, traps, and questions only you can answer. No names or IDs |

How well it works, measured:

- **Same image**: 99.6% or more found after turning, mirroring, cropping to 75%, resizing to 50% (250 of 3,264 public brain MRI slices).
- **Different people mixed up**: none, among 10,469 candidate pairs from 243 BraTS patients.
- **Wrong labels**: with 5% of the labels swapped, 73% were found, and 63% of what was reported was wrong.

**The patient on a JPEG or PNG** is read from sure names only (`sub-01`, `TCGA-CS-4941`, `patient 12`, `BraTS2021_00100`) or from a table:
`--patients who.csv` with the columns `file` and `patient`. It cannot be recognised from the image: in a test on 243 patients, different
slices of one person still ended up in training and test 71 to 100% of the time.

`--keep files.csv` leaves everyone in the part they had when data is added. Split before you remove patient details.

## Command line

```
clapeg check  FOLDER                  list all problems; exit code 1 if there are any
clapeg table  FOLDER OUT.csv          one row per series (--images, --photos, --statistics)
clapeg copy   FOLDER TO               sorted copy
clapeg share  FOLDER TO               copy without patient details (--research, --keep-faces)
clapeg split  FOLDER TO               leak-free split (--shares 70 15 15, --seed, --keep, --patients, --photos)
clapeg forget FOLDER                  delete what clapeg remembers about a folder
```

`--find "mr brain"` limits the first five.

## In Python

```python
from clapeg.scan import scan

for series in scan("scans").series:
    print(series.patient, series.name, len(series.images), [f.text for f in series.findings])
```

`series.paths` is in anatomical order.

## Where data is kept

To open a folder again quickly, clapeg remembers its headers, which include patient names, in your private application folder.
*Forget these folders* on the start page deletes this. `CLAPEG_HOME` sets another place.

## Limits

- Missing ends are noticed only if numbers or a sister series show them.
- Head scans in multi-frame files, and those without slice positions, are held back: their face cannot be removed.
- Defacing takes a few seconds per head. The search for altered copies takes about 2 minutes for 3,000 images on two cores, and is left
  out above 20,000 images.
- For evidence, use a hardware write blocker.

The models are listed with their licences in `src/clapeg/models/README.md`.

## Development

```
python -m pip install -e ".[dev]"
python -m pytest
ruff check .
```
