# scantidy

**Tidy up a folder of medical scans.** Drop it in, see what is there and what is wrong, and save a clean copy.

![The window: problems on the left, all scans in the middle, the picture on the right](docs/scans.png)

Your files are never changed, and nothing leaves your computer.

## Start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```
git clone https://github.com/JacobChojnacki/scantidy
cd scantidy
uv run scantidy
```

The first start takes a little longer, because uv fetches everything that is needed. It works on Mac, Windows and Linux.

## What you can do

**1. Look through everything in one window.** CT, MR, PET, ultrasound, X-ray, segmentations, radiotherapy contours, microscope slides and
photos. Turn the mouse wheel to move through the slices. Marked structures are drawn on the scan, with their volume in ml.

**2. See what is wrong.** One click shows all scans with missing slices, masks without a scan, the same images twice, or one patient
number used for two people.

**3. Find the patients you need.** By manufacturer, tube voltage, kernel, or any other DICOM field, such as an echo time from 80 to 120.
If a CSV table with patient data lies in the folder, its columns work too: IDH status, age, diagnosis.

![Buttons for manufacturer, scanner, tube voltage and kernel above the list](docs/filter.png)

**4. Save what you need.** The whole folder, or only what the list shows:

| | |
| --- | --- |
| **Sorted copy** | Folders by patient and study |
| **Copy without patient details** | Names, dates, writing in images and faces are removed |
| **Volumes for research** | One NIfTI file per scan, masks on the same grid, and age or diagnosis from your table if you want |
| **Split** | Training, validation and test. A patient is never in two parts, also when scans and slides use different numbers. Diagnosis or IDH status can be spread evenly. Also in 5 rounds, for cross-validation |
| **Table** | Patients, scans and structures as CSV |

**5. Compare two folders.** Are patients of your training set also in the test set? Also when the same image has another name, size or
patient number.

## Good to know

- **Look through a copy before you share it.** In tests, 93 % of the names written into images were covered completely and 1 % was missed.
  The rest was covered in part. [All results](docs/results.md)
- scantidy is not a medical device. Do not use it for diagnosis.
- It remembers the folders you open, with patient names, on your computer only. *Forget these folders* deletes that.

## More

- [In detail](docs/details.md): file types, command line, Python, limits, development
- [How well it works](docs/results.md), and where it fails

The pictures show real, public data: radiotherapy test scans from [SlicerRtData](https://github.com/SlicerRt/SlicerRtData).
