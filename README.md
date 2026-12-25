# clapeg

Open a folder, a CD or a USB stick. clapeg finds the scans, segmentations, microscope slides and photos in it, shows what is there and
what is wrong, and saves a clean copy. The original is only ever read. Everything runs on your computer.

![A head scan with its contour. Left: what to look at. Middle: all scans. Right: the picture](docs/scans.png)

All pictures here are of real, public data: a radiotherapy phantom ([SlicerRtData](https://github.com/SlicerRt/SlicerRtData)) and a
skin slide ([OpenSlide CMU-1](https://openslide.cs.cmu.edu/download/openslide-testdata/), CC0).

## Start

With [uv](https://docs.astral.sh/uv/), on macOS 14 or newer, Windows or Linux:

```
git clone https://github.com/JacobChojnacki/clapeg
cd clapeg
uv run clapeg
```

uv brings the right Python and everything else. Apps for Mac (Apple silicon) and Windows that need no uv are under
[Releases](https://github.com/JacobChojnacki/clapeg/releases). They are not signed, so the system warns when they are first opened.

## What it opens

| | |
| --- | --- |
| Scans | DICOM, also without file extension, compressed or multi-frame; NIfTI, NRRD, MetaImage |
| Segmentations | DICOM SEG, radiotherapy contours (RTSTRUCT), label volumes, nnU-Net and BraTS folders. Drawn on their scan, with volumes in ml |
| Slides | Aperio SVS and other tiled TIFF. Only the visible part is read, so gigabytes open at once |
| Photos | JPEG, PNG, TIFF, HEIC, camera raw |

![A skin slide, zoomed in](docs/slide.jpg)

## What it finds

One click on the left shows only the scans with that problem.

**Patients scanned in a certain way.** The buttons above the list choose by manufacturer, scanner, tube voltage, kernel, field strength
and slice thickness. “SIEMENS” and “Siemens Healthineers” are one manufacturer, 2.89 T and 3.0 are one field strength. *Everything of
these patients* adds their other scans, slides and segmentations. What the list shows can then be saved or split.

Problems it knows:

- **Slices**: missing, uneven, repeated, damaged, cut off
- **Patients**: the same images under two patients, one patient with two IDs, one ID for two patients
- **Segmentations**: without their scan, outside it, on another grid, empty, or with a label that hardly any other case has
- **Geometry**: no position, orientation or Hounsfield scale; volumes of one patient that do not fit on each other
- **Privacy**: names in the image, a photo of the slide's label, the place where a photo was taken

## What it saves

![The save dialog](docs/save.png)

**Copy without patient details.** The DICOM Basic Profile (PS3.15, table 2026c), all private fields, and a search for the patient's own
name and IDs in what is left. Writing in ultrasound and screenshots is blacked out; other scans with writing are held back. The face is
removed from head scans, and the skin contour that would show it is held back. Slides lose label, dates and serial numbers, while the
tissue stays bit for bit. Whatever cannot be cleaned reliably is held back, with the reason. *Look through the copy* opens the result.

**Volumes for research.** Each scan as one NIfTI file, its segmentations on the same grid with a `labels` JSON, one table of all
volumes and one of all structures. Scans with missing or uneven slices are refused, because a NIfTI file would hide the gap.

**Split.** One patient, one study and the same image, also turned, mirrored, cropped or saved again, always stay in one part. Patients
who have several kinds of images, such as MR and slides, are spread evenly over the parts. `patients.csv` has one row per patient and one
column per kind of image, `labels to check.csv` lists labels that do not fit their image, and a dataset card says what the data holds.

When scans and slides come from two archives, one person often has two numbers. If a CSV table in the folder has both numbers in one
row, they are joined without asking for anything, and the result names the table. A table that leaves doubt joins nobody. Patients on
JPEG files are read from names like `sub-01`, or from `--patients who.csv` (columns `file` and `patient`). `--keep files.csv` leaves
everyone where they were when data is added.

## How well it works

Measured on public collections with `benchmarks/measure.py`. Details, and where it fails, are in [docs/results.md](docs/results.md).

| | |
| --- | --- |
| DICOM to NIfTI | 168 volumes identical to dcm2niix, 9 differ only in scale, none lies elsewhere |
| Contour volumes | median difference of 0.07 % to the planning system, 46 structures |
| Header | no trace left of a patient written into 1,078 real files |
| Writing in images | 93 % of 1,770 names covered completely, 1 % missed |
| Faces in head scans | 22 recognised before; afterwards none, 7 of them held back |
| Altered copies | 1,993 of 2,000 found |
| Speed | 82,000 images read in under a minute on two cores |

**Look through the images before you share them.** No program finds every name and every face. Whether the result may be shared is for
your ethics board or data protection officer to decide. clapeg is not a medical device and must not be used for diagnosis.

## Command line

```
clapeg check   FOLDER                 list all problems; exit code 1 if there are any
clapeg table   FOLDER OUT.csv         one row per series (--patients, --structures, --images, --photos, --statistics)
clapeg copy    FOLDER TO              sorted copy
clapeg share   FOLDER TO              copy without patient details (--research, --keep-faces)
clapeg volumes FOLDER TO              NIfTI volumes with segmentations (--keep-faces)
clapeg split   FOLDER TO              leak-free split (--shares 70 15 15, --seed, --keep, --patients, --photos)
clapeg forget  FOLDER                 delete what clapeg remembers about a folder
```

Every command except `forget` can be limited: `--find "mr brain"` by words, `--with voltage=120 --with kernel=B30` by how the scan was made
(`manufacturer`, `scanner`, `voltage`, `kernel`, `field`, `thickness`). `--whole-patients` adds everything else of the patients found.

```
clapeg table FOLDER patients.csv --patients --with manufacturer=siemens --with voltage=120
clapeg split FOLDER TO --with kernel=B30 --whole-patients
```

## In Python

```python
from clapeg.read.build import build
from clapeg.scan import scan

for series in scan("scans").series:
    print(series.patient, series.kind, series.name, [f.text for f in series.findings], [m.name for m in series.masks])

volume = build(series)[0]  # .voxels and .affine, as nibabel has them
```

## Limits

- Diffusion directions are not written to NIfTI. For diffusion, use dcm2niix.
- Of Hamamatsu, Leica and Ventana slides, no clean copy can be made yet. MIRAX slides cannot be opened.
- Head scans in multi-frame DICOM files are held back when faces are to be hidden. *Volumes for research* can do it.
- The search for altered copies takes about 2 minutes for 3,000 images on two cores and is left out above 20,000.
- clapeg remembers the headers of opened folders, with patient names, unencrypted in your private application folder.
  *Forget these folders* deletes them. `CLAPEG_HOME` sets another place.
- For evidence, use a hardware write blocker.

## Development

```
uv run pytest
uv run ruff check .
uv run mypy
uv run --group app pyinstaller packaging/clapeg.spec
```

The code follows the way of a file: `read` it, `check` it, `clean` it, `save` it, `learn` from it. `gui` only shows.
Models and their licences: [src/clapeg/models](src/clapeg/models/README.md). The HEIC library in the app contains x265 (GPL).
