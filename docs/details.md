# scantidy in detail

What the [README](../README.md) leaves out.

## What it opens

| | |
| --- | --- |
| Scans | DICOM, also without file extension, compressed or multi-frame; NIfTI, NRRD, MetaImage |
| Segmentations | DICOM SEG, radiotherapy contours (RTSTRUCT), label volumes, nnU-Net and BraTS folders. Drawn on their scan, with volumes in ml |
| Slides | Aperio SVS and other tiled TIFF. Only the visible part is read, so gigabytes open at once |
| Photos | JPEG, PNG, TIFF, HEIC, camera raw |

## Problems it finds

In the window, each of them comes with a sentence on what harm it does and one on what to do. A triangle marks a problem, a dot something to
know. The numbers on the left are patients, or scans in a folder without patients in common.

- **Slices**: missing, uneven, repeated, damaged, cut off
- **Patients**: the same images under two patients, one patient with two IDs, one ID for two patients
- **Segmentations**: without their scan, outside it, on another grid, empty, or with a label that hardly any other case has
- **Geometry**: no position, orientation or Hounsfield scale; volumes of one patient that do not fit on each other
- **Privacy**: names in the image, a photo of the slide's label, the place where a photo was taken

**Look at the images too** compares the images themselves, about 100 scans in a second. It needs at least 20 patients with the same kinds
of images, because only then is it clear what is usual. It finds

- two sequences of one patient with swapped names, for example a T1 that is called T1ce
- images that are cut off, turned or damaged

- segmentations of volumes that mark the empty background, or fit better on the other side of the body. The second needs 20 patients in whom
  the marked place is usually brighter or darker than its mirror image, as tumours are

It is a hint, not a proof: look at the image before you change anything. Noise is not noticed. [How well it works](results.md)

## Keep or skip

`K` keeps and `X` skips the patient in the picture, and goes on with the next one. The same can be done with the buttons beside the picture,
where you can also write why. The same button again takes it back, and *Undo* or `Ctrl+Z` goes back step by step. If several rows are selected, it counts for all of them. In the list of
*Scans*, it is about this one scan, and a segmentation goes with its scan.

- Whoever is skipped is left out of copies, volumes, splits, tables and nnU-Net folders. The files themselves are not touched.
- Whoever is decided about disappears from *What to look at*, so the list on the left shows what is still to do.
- `skipped.csv` lies in every split and nnU-Net folder and says who was skipped, why and when. Copies without patient details and volumes do
  not have it, because it names patients.
- Recipes contain the decisions, so somebody else gets the same patients.
- Decisions are kept in your private application folder, also after an update. *Forget these folders* deletes them, after asking.

On the command line: `scantidy skip FOLDER PATIENT --because "T1 and T2 swapped"`, `--undo` to take it back, and `--all` with any other
command to use everybody once.

**Pictures** shows the middle of every scan, one kind of image at a time. For segmentations it shows the middle of what is marked, with its
outline.

## What a model could cheat with

A model that is to recognise a mutation may learn to recognise the hospital instead, if nearly everyone with the mutation comes from there. It
then looks good in every test on the same data. So for each main column of a table, scantidy counts how often the scanner, the voltage, the
size of the images, the hospital in the patient ID (TCGA-**DU**-6399) or a column such as *Site* alone gives the right answer. It warns if this
is much better than guessing and hardly chance (below 1 in 100, over all comparisons for a column). The warning stands in the window before the
split, in the result and in the dataset card. `scantidy shortcuts FOLDER --fact IDH` lists them all.

“Right in 89 of 100” counts every group the same, so that a rare group matters as much as a common one. A warning does not mean that the data is
useless. It means that a good result has to be confirmed on hospitals the model has not seen.

## Finding patients by how they were scanned

*Filter* chooses by manufacturer, scanner, tube voltage, kernel, field strength and slice thickness. “SIEMENS” and “Siemens
Healthineers” are one manufacturer, 2.89 T and 3.0 are one field strength. *Any other field* lists every other field in the files, with
examples. Numbers, ages and dates can also be chosen by a range. Several values of one field mean “or”, several fields mean “and”.

Fields outside the short list that is read when a folder is opened are read when you ask for them: from the first, middle and last file
of a series, and from all of them if these three differ, as the tube current does. Fields inside sequences are found as well, except in
sequences about other images. A segmentation has the settings of its scan. NIfTI files do not store any of this.

**Tables next to the images.** NIfTI files hold only the image. What is known about the patients is then often in a CSV table, and if one
lies in the folder, its columns can be chosen like DICOM fields. Two shapes are understood: one row per patient with a column for each
fact, and one row per fact with the columns patient, name and value. The table is found by the patient IDs in it. Facts that divide most
patients into a few groups, such as IDH status, are in the menu; all others are under *Any other field*. *Any value* finds everyone
for whom something is stored, for example every patient with any mutation of a gene. Columns with file names or notes are left out.

*Everything of these patients* adds their other scans, slides and segmentations.

**Must have** leaves only patients who have all the kinds of images you tick, or a value in a table. A kind is the name of a sequence if many
patients have one of that name (flair, t1ce), and otherwise CT, MR, Slide and so on.

**A recipe** saves the words, fields and ranges you chose as a small JSON file. Opened in the same folder, it finds the same patients; in
another folder, it says what is different. Every split of the whole folder or of what the list shows also writes a `recipe.json`, with its
shares and its seed. With it, and the same images, the split comes out the same. Rows selected by hand, or by a kind of problem on the left,
are not in a recipe.

## Copies

**Copy without patient details.** The DICOM Basic Profile (PS3.15, table 2026c), all private fields, and a search for the patient's own
name and IDs in what is left. Writing in ultrasound and screenshots is blacked out; other scans with writing are held back. The face is
removed from head scans, and the skin contour that would show it is held back. Slides lose label, dates and serial numbers, while the
tissue stays bit for bit. Whatever cannot be cleaned reliably is held back, with the reason. *Look through the copy* opens the result.

**Volumes for research.** Each scan as one file, its segmentations on the same grid with a `labels` JSON, one table of all volumes and one
of all structures. Scans with missing or uneven slices are refused, because one file would hide the gap.

| `--format` | For |
| --- | --- |
| `nii.gz` (default), `nii` | nnU-Net, MONAI and most research tools |
| `nrrd` | 3D Slicer. Segmentations are `.seg.nrrd`, with the names of the structures inside |
| `mha` | ITK, SimpleITK, elastix |
| `npz` | your own Python code: `voxels` (x, y, z), `affine` (as in nibabel) and `spacing` |

Values and place are the same in all of them. NRRD and MetaImage cannot store slices of a tilted CT gantry, so these are held back with the
reason. NIfTI can, but ITK does not open such a file. Time points are the fourth axis.

*Orientation* is optional. Without it, the axes stay as scanned, so a sagittal scan has another order than an axial one; the file always says
how the patient lay. With *RAS* or *LPS*, or `--orientation RAS`, every scan and its segmentations have the same order. The axes are only
exchanged and reversed: no value changes, and a slanted scan stays slanted. `volumes.csv` names the order of each file.

**Split.** One patient, one study and the same image, also turned, mirrored, cropped or saved again, always stay in one part. Patients
who have several kinds of images, such as MR and slides, are spread evenly over the parts. `patients.csv` has one row per patient and one
column per kind of image, `labels to check.csv` lists labels that do not fit their image, and a dataset card says what the data holds.

*Test on* says who the test is. Under it, the window shows how many patients go where, before anything is saved.

| In the window | Command line | What happens |
| --- | --- | --- |
| anyone, by chance | `--shares 70 15 15` | Labels, kinds of images, manufacturer and sex are spread evenly |
| whole groups | `--groups hospital` | Everybody with the same value stays in one part. Shows how a model does in a hospital it has never seen |
| those I choose | `--test manufacturer=GE` | These are the test, the rest is divided by chance. Also a range: `--test SliceThickness=0..2` |
| the newest or highest | `--last StudyDate` | Training has only what comes before the test |
| each group in turn | `--each manufacturer` | One round for each value. Groups with fewer than 5 patients are tested together |

A name can be a column of a table, a setting (`manufacturer`, `scanner`, `voltage`, `kernel`, `field`, `thickness`), `sex`, `age`, `date`,
`hospital`, `Folder`, `"Part 2 of the patient ID"` (the hospital in TCGA-DU-6399), or any DICOM field. If a value is not stored for some
patients, or a patient has several, the result says so.

*Spread evenly*, or `--even IDH --even age`, does this for as many things as you like. Numbers become four groups of about the same size.
Of words with more than 12 values, the 11 most common ones count and the rest is “others”.

`--folds 5`, or *in rounds* in the window, is for cross-validation: five equal parts, and each of them is the test once. `--hold 15` keeps
15 % of the patients out of all rounds, as a final test. With a small
dataset, a single test set is a matter of luck. If the folder has label volumes, `splits_final.json` holds the same rounds for nnU-Net: copy
it into the folder of the dataset in `nnUNet_raw` before planning, or in `nnUNet_preprocessed` afterwards. Cases are called like their
label file without the ending: `Hip_001`, `BraTS2021_00100`.

**Folder for nnU-Net.** Writes `Dataset100_…` (or the next free number) with `imagesTr`, `labelsTr`, `dataset.json` and `splits_final.json`.
Save it into your `nnUNet_raw`. Planning takes the rounds along (seen in nnU-Net 2.9). With an older version, copy `splits_final.json` into
the folder of the dataset in `nnUNet_preprocessed` afterwards.

- Used are the images on the same grid as the segmentation that at least 80 % of the cases have, or those you tick. Cases without one of them
  are held back, and so are scans with missing or uneven slices.
- nnU-Net wants labels without gaps, so the labels 1, 2, 4 become 1, 2, 3. The result and `dataset.json` say what is what.
- One voxel can have only one label. Where structures overlap, as contours do, the smaller one counts.
- A structure that is not marked in a case is background for nnU-Net. The result names the structures that are not marked everywhere.
- It can be divided in the same ways. Patients kept apart as a test go to `imagesTs` and `labelsTs`, where nnU-Net does not train on them.
- It is for this computer, not for sharing: faces and the names of volume files stay.

When scans and slides come from two archives, one person often has two numbers. If a CSV table in the folder has both numbers in one
row, they are joined without asking for anything, and the result names the table. In cleaned copies and volumes, such a person has one code. A table that leaves doubt joins nobody. Patients on
JPEG files are read from names like `sub-01`, or from `--patients who.csv` (columns `file` and `patient`). `--keep files.csv` leaves
everyone where they were when data is added.

**Tables go along.** Copies and volumes give patients new codes, so a table with the old numbers no longer fits. With *Add from tables*, or
`--add IDH`, the chosen columns are written to `patients.csv` under the new codes. Nothing is added unless you ask for it. Columns with
dates, names, IDs or a different word for nearly everybody are not offered, and an age above 89 becomes “90 or older”.

## Comparing two folders

*Compare* finds the patients and images of one folder that are also in another one: by patient ID, by name and birth date, by study, and by
the image itself, also if it was saved again, resized, turned or cropped. If a table in one of the folders connects two kinds of numbers,
they are joined first. A different slice of the same person, without an ID, cannot be recognised. Of chest X-rays (400 and 320 files, 20 in
both), all 20 were found, and four more that carry another file name.

## Command line

Every command except `forget` can be limited: `--find "mr brain"` by words, `--with` by how the scan was made, `--needs flair --needs Slide`
by what a patient has, and `--recipe recipe.json` by an earlier choice.

```
scantidy check   FOLDER                 list all problems (--images: look at the images too); exit code 1 if there are any
scantidy fields  FOLDER                 list the DICOM fields and columns of tables, with examples
scantidy table   FOLDER OUT.csv         one row per series (--patients, --structures, --images, --photos, --statistics)
scantidy copy    FOLDER TO              sorted copy
scantidy share   FOLDER TO              copy without patient details (--research, --keep-faces, --add COLUMN)
scantidy volumes FOLDER TO              one file per scan, with segmentations (--format nii.gz, nii, nrrd, mha or npz, --orientation RAS, --keep-faces, --add COLUMN)
scantidy split   FOLDER TO              leak-free split (--groups, --test, --last, --each, --shares, --folds, --hold, --even, --seed, --keep, --patients, --photos)
scantidy shortcuts FOLDER               what tells the answer without the images (--fact); exit code 1 if anything does
scantidy skip    FOLDER PATIENT ...     leave patients out from now on (--because, --undo)
scantidy nnunet  FOLDER TO              folder for nnU-Net (--image, --even, --seed)
scantidy compare FOLDER OTHER           patients and images in both folders (--save OUT.CSV); exit code 1 if there are any
scantidy forget  FOLDER                 delete what scantidy remembers about a folder
```

| Example | Finds |
| --- | --- |
| `--with manufacturer=siemens --with voltage=120` | both have to be true |
| `--with kernel=B30` | B30f, B30s and so on |
| `--with thickness=..1.5` | up to 1.5 mm |
| `--with EchoTime=80..120` | any DICOM field, by a range |
| `--with PatientAge=65..` | 65 years or older |
| `--with StudyDate=2024..` | since 2024 |
| `--with ContrastBolusAgent=any` | something stored in this field; `none` finds the others |
| `--with IDH=mutant` | a column of a table in the folder |
| `--with 0019,100C=1000` | a private field, by its number |

`--whole-patients` adds everything else of the patients found.

## In Python

```python
from scantidy.read.build import build
from scantidy.scan import scan

for series in scan("scans").series:
    print(series.patient, series.kind, series.name, [f.text for f in series.findings], [m.name for m in series.masks])

volume = build(series)[0]  # .voxels and .affine, as nibabel has them
```

## Limits

- Diffusion directions are not written to NIfTI. For diffusion, use dcm2niix.
- Of Hamamatsu, Leica and Ventana slides, no clean copy can be made yet. MIRAX slides cannot be opened.
- Head scans in multi-frame DICOM files are held back when faces are to be hidden. *Volumes for research* can do it.
- The search for altered copies takes about 2 minutes for 3,000 images on two cores and is left out above 20,000.
- scantidy remembers the headers of opened folders, with patient names, unencrypted in your private application folder.
  *Forget these folders* deletes them. `SCANTIDY_HOME` sets another place.
- For evidence, use a hardware write blocker.

## Development

```
uv run pytest
uv run ruff check .
uv run mypy
uv run --group app pyinstaller packaging/scantidy.spec
```

The code follows the way of a file: `read` it, `check` it, `clean` it, `save` it, `learn` from it. `gui` only shows.
Models and their licences: [src/scantidy/models](../src/scantidy/models/README.md). The HEIC library in the app contains x265 (GPL), so
the finished app may be passed on only under the terms of the GPL. The code itself is Apache 2.0.
