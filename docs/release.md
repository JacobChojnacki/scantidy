Open a folder with scans, segmentations, microscope slides and photos. See what is there and what is wrong, and save a clean copy.
Everything runs on your computer, and the original is only ever read.

**Download**
- `scantidy-mac.zip`: Mac with Apple silicon, macOS 14 or newer
- `scantidy-windows.zip`: Windows. Unpack it and start `scantidy.exe`

The apps are not signed, so macOS and Windows warn when they are opened for the first time. Allow it once:
- Mac: try to open it, then go to *System Settings*, *Privacy & Security*, and click *Open Anyway*
- Windows: click *More info*, then *Run anyway*

**New in 2.2.1**
- A new icon

**New in 2.2**
- Scans and segmentations can be saved as NIfTI, NRRD (for 3D Slicer, with the names of the structures), MetaImage (for ITK) or NumPy
- If you want, all with the same order of axes (RAS or LPS)

**New in 2.1**
- Divide by any DICOM field, column of a table, folder or hospital in the patient ID: keep whole groups together, choose who is the test, test on the newest, or test each group in turn
- Spread several things evenly at once, also numbers such as age
- Your own shares and number of rounds, and a final test that is in no round
- The numbers are shown before anything is saved
- All of this also for nnU-Net; the test goes to `imagesTs`
- A logo

**New in 2.0**
- Segmentations (DICOM SEG, radiotherapy contours, label volumes), drawn on their scan and measured in ml
- Microscope slides (SVS, tiled TIFF), NRRD and MetaImage
- NIfTI volumes with segmentations on the same grid
- Find patients by manufacturer, scanner, tube voltage, kernel, or any other DICOM field, also by a range
- Use what CSV tables in the folder say about the patients: find them by it, or spread it evenly in a split
- A split that keeps all kinds of images of a patient together, also when scans and slides use different numbers, and 5 rounds for cross-validation with a file for nnU-Net
- A table of patients: who has which images, and who has all of them
- Folders that nnU-Net can plan and train on right away
- Recipes: make the same choice and the same split again
- Keep or skip patients with one key; who was skipped, and why, is written beside every split
- Small pictures of all patients at once
- A warning if the scanner or the hospital alone tells the answer a model should learn
- Hints about images with swapped names, and images that are cut off, turned or damaged, and segmentations in the wrong place
- Compare two folders: which patients and images are in both
- A new window: it starts with what is wrong and why it matters, explains every problem, works with the keyboard, and has a large view with zoom, a ruler and CT windows

How well it works, and where it fails: `docs/results.md`. Look through the images before you share them. scantidy is not a medical device.

The code is under the Apache License 2.0. The finished apps also contain other libraries, among them Qt (LGPL) and x265 (GPL); their licences and
the places of their source code are in the folder `licenses` inside the app.
