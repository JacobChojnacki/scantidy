<img src="src/scantidy/gui/logo.png" width="150" align="right" alt="A folder with scans and a green tick">

# scantidy

**Tidy up a folder of medical scans.** Drop it in, see what is there and what is wrong, and save a clean copy.

![The first page: what is wrong, why it matters, and what is in the folder](docs/overview.png)

Your files are never changed, and nothing leaves your computer.

## Start

If there is an app for Mac or Windows under [Releases](https://github.com/JacobChojnacki/scantidy/releases), download it and open it. Otherwise,
and on Linux, install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```
git clone https://github.com/JacobChojnacki/scantidy
cd scantidy
uv run scantidy
```

The first start takes a little longer, because uv fetches everything that is needed. It works on Mac, Windows and Linux.

## What you can do

**1. Know at once if a folder is in order.** The first page says what is wrong, what harm it does and how many patients it concerns, the most
harmful first. Beside it stands what the folder holds, and who has everything.

**2. Look at each problem.** One click shows the patients with it, what exactly was found and what you can do about it. It finds missing slices,
the same images under two patients, one patient number used for two people, masks without a scan, and more. *Look at the images too* finds
sequences with swapped names, heads that are cut off, and tumours marked on the wrong side.

![A problem explained, the patients who have it, and the scan with its outlines](docs/problem.png)

**3. Decide.** Press `X` to skip a patient, or `K` to keep it, and go on with the next one. `Ctrl+Z` takes it back. Whoever
is skipped is left out of everything you save, and a list says who and why. That is the table a paper needs. Your files stay where they are.

**4. See all patients at once.** *Pictures* shows one small picture per patient. The odd one catches the eye. CT, MR, PET,
ultrasound, X-ray, microscope slides and photos all open, and outlines are drawn on the scan with their volume in ml.

![Small pictures of all patients with their contours; one is skipped](docs/pictures.png)

**5. Find the patients you need.** *Filter* chooses by manufacturer, tube voltage, kernel, or any other DICOM field, such as an echo time from 80 to 120.
If a CSV table with patient data lies in the folder, its columns work too: IDH status, age, diagnosis.

**6. See who has everything.** One row per patient, one column per kind of image. *Must have* leaves only the patients who have, for
example, a CT and a radiation dose. A *recipe* keeps your choice as a small file, so that you can make the same one again.

![Only patients who have a CT and a dose, and one that is skipped with the reason beside it](docs/filter.png)

**7. Save what you need.** The whole folder, or only what the list shows.

| Save a copy | |
| --- | --- |
| **Sorted copy** | Folders by patient and study |
| **Copy without patient details** | Names, dates, writing in images and faces are removed |
| **Table** | Patients, scans and structures as CSV |

| Prepare for training | |
| --- | --- |
| **Split** | Training, validation and test. A patient is never in two parts, also when scans and slides use different numbers. By chance, by hospital, by scanner, by date or by any DICOM field, once or in rounds. You see the numbers before you save |
| **Volumes for research** | One file per scan (NIfTI, NRRD, MetaImage or NumPy), masks on the same grid, and age or diagnosis from your table if you want |
| **Folder for nnU-Net** | Images, segmentations, `dataset.json` and 5 rounds, ready to plan and train |

![The split: test on two manufacturers, train on the rest, with the numbers of patients](docs/split.png)

**8. Know what a model could cheat with.** If nearly all patients with a mutation come from one hospital, a model learns the hospital and not
the disease. scantidy counts that and warns you before the split.

**9. Compare two folders.** Are patients of your training set also in the test set? Also when the same image has another name, size or
patient number.

## Good to know

- **Look through a copy before you share it.** In tests, 93 % of the names written into images were covered completely and 1 % was missed.
  The rest was covered in part. [All results](docs/results.md)
- scantidy is not a medical device. Do not use it for diagnosis.
- It remembers the folders you open, with patient names, on your computer only. *Forget these folders* deletes that.

## More

- [In detail](docs/details.md): file types, command line, Python, limits, development
- [How well it works](docs/results.md), and where it fails

## Licence

Copyright 2024-2026 Jakub Chojnacki. [Apache 2.0](LICENSE): you may use, change and share scantidy, also at work, as long as you keep the name of the
author. The libraries and models it uses have [licences of their own](docs/details.md#development).

The pictures show real, public data: radiotherapy test scans from [SlicerRtData](https://github.com/SlicerRt/SlicerRtData).
