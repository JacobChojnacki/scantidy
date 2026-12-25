# How well clapeg works

Measured on 25 December 2026 with version 2.0.0, on public data. To repeat it:

```
benchmarks/fetch.sh DATA
uv run python benchmarks/measure.py DATA
```

Nobody outside the project has checked these numbers yet, and most collections were made to test software. Real archives will hold
surprises that are not in here.

## Reading

27 collections with about 23,000 scans and photos from Siemens, GE, Philips, Canon, United Imaging, Varian, Elekta and others, and MedNIST
with 58,955 small images: 82,000 images in under a minute on two processor cores.

## DICOM to NIfTI

Compared voxel by voxel, in patient space, with the reference files of dcm2niix in its 13 test collections.

| | Volumes |
| --- | --- |
| Same place, same values | 168 |
| Same place, values differ by a constant factor (Philips stores two scales) | 9 |
| No reference file to compare with | 4 |
| Different place or different values | 0 |

11 series were refused with a reason, mostly because slice positions are not stored in the standard place.

## Volumes of contours

46 structures of 5 ml or more from radiotherapy plans, compared with the volume that the planning system had stored itself: the median
difference is 0.07 %. 31 are within 1 %, 41 within 5 %. The rest are small structures or lie on uneven slices, where systems count the
first and last slice differently.

## Removing patient details

**Headers.** An invented patient was written into 1,078 real DICOM files: name, ID, address, phone, doctors, hospital, free text, nested and
private fields. 2,152 cleaned copies (with and without *Keep what research needs*) were searched for 11 traces of her. None was found, and
no pixel had changed. The search covers what was planted, not every way in which a hospital may hide a name.

**Writing in images.** Names, IDs and dates were drawn on 885 real images, twice each, in different sizes, colours and places, also on bright
background where they can hardly be read.

| 1,770 texts | |
| --- | --- |
| Completely covered | 93.0 % |
| At least half covered | 98.2 % |
| Missed | 1.0 % |

So of 100 such texts, 7 leave something behind. That is why every image has to be looked at before it is shared. In 319 scan series without
known patient names, about ten were held back for writing; most of them do show some.

**Faces in head scans.** 35 volumes from 9 sources, seen from the front as a surface, before and after. A face finder that clapeg does not
use (YuNet) judged them; 0.7 and more counts as a face.

| | |
| --- | --- |
| Face seen before | 22 |
| Removed, and no longer seen | 15 |
| Held back, because the head could not be placed reliably (skull phantoms, partial heads) | 7 |
| Still seen after removal | 0 |

Six more heads, where the finder had seen no face, were cleaned as well. All results were also looked at: eyes, nose and mouth are gone in all
of them. That a face finder sees nothing does not prove that nobody could recognise the person: ears and the shape of the head remain. The
face region keeps clear of the brain of the ICBM 152 average; in one unusual head it could still touch it.

## Finding the same image again

| Copies found, of 250 each | Brain MRI | Chest X-ray |
| --- | --- | --- |
| Turned by 12 degrees | 250 | 250 |
| Mirrored | 250 | 250 |
| Cropped to 75 % | 249 | 244 |
| Half the size | 250 | 250 |

Between different people: no false match in 243 brain tumour patients. In the public COVID-19 chest X-ray collection (929 images, 472
patient IDs), clapeg found 25 pairs with the same image. 20 of them carry two different patient IDs. Looked at one by one, they do show the
same X-ray. Whoever splits that collection by patient ID alone tests on images the model has already seen.

What does not work: recognising that two *different* slices come from the same person. That needs a patient ID or a table.

## Wrong labels

With 5 % of the labels of 3,264 brain images swapped, 73 % of them were found, and 63 % of what was reported was wrong indeed (version 1.2).
