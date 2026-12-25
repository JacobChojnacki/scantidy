"""Segmentations: which pixels they mark, how much that is, and whether they belong to a scan."""

import csv
import json

import numpy as np
import pytest

from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from scantidy.clean.header import Options
from scantidy.learn.split import save_split
from scantidy.read.labels import looks_like_mask, structures_of
from scantidy.read.masks import CONTOURS, SEGMENTATION, ContourMask, fill, load_mask, volume_of
from scantidy.read.nifti import make_nifti
from scantidy.read.pixels import frames_of
from scantidy.read.planes import Plane, plane_of
from scantidy.save.private import save_without_details
from scantidy.save.tables import save_structure_table
from scantidy.save.volumes import save_volumes
from scantidy.scan import scan


def square(x, y, size, z=0.0):
    return np.array([[x, y, z], [x + size, y, z], [x + size, y + size, z], [x, y + size, z]], float)


def new_file(path, kind, **fields):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID, meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = ExplicitVRLittleEndian, kind, generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID, ds.PatientID, ds.PatientName = kind, meta.MediaStorageSOPInstanceUID, "P1", "Kowalska^Anna"
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.SeriesNumber = "1.2", generate_uid(), 9
    for name, value in fields.items():
        setattr(ds, name, value)
    path.parent.mkdir(parents=True, exist_ok=True)
    return ds


@pytest.fixture
def contours(tmp_path):
    def make(structures, of="1.2.3", frame="5.5"):
        path = tmp_path / "in/plan/rs.dcm"
        ds = new_file(path, CONTOURS, Modality="RTSTRUCT", StructureSetLabel="Kowalska plan")
        reference, study, series = Dataset(), Dataset(), Dataset()
        series.SeriesInstanceUID, study.RTReferencedSeriesSequence = of, Sequence([series])
        reference.FrameOfReferenceUID, reference.RTReferencedStudySequence = frame, Sequence([study])
        ds.ReferencedFrameOfReferenceSequence = Sequence([reference])
        ds.StructureSetROISequence, ds.ROIContourSequence = Sequence(), Sequence()
        for number, (name, curves) in enumerate(structures.items(), 1):
            roi, drawn = Dataset(), Dataset()
            roi.ROINumber, roi.ROIName, roi.ReferencedFrameOfReferenceUID = number, name, frame
            drawn.ReferencedROINumber, drawn.ROIDisplayColor, drawn.ContourSequence = number, [255, 0, number], Sequence()
            for curve in curves:
                item = Dataset()
                item.ContourGeometricType, item.NumberOfContourPoints = "CLOSED_PLANAR", len(curve)
                item.ContourData = [f"{v:g}" for v in np.ravel(curve)]
                drawn.ContourSequence.append(item)
            ds.StructureSetROISequence.append(roi)
            ds.ROIContourSequence.append(drawn)
        ds.save_as(path)
        return path

    return make


@pytest.fixture
def slices(make_scan):
    for z in range(5):
        make_scan(f"ct/{z}", z=2.0 * z, number=z + 1, PixelSpacing=[1, 1], FrameOfReferenceUID="5.5")
    return make_scan.folder


PLANE = Plane(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), (40, 50))


def test_a_square_covers_the_pixels_whose_centre_is_inside():
    area = fill([square(9.5, 4.5, 10)[:, :2]], (40, 50))
    assert area.sum() == 100 and area[5:15, 10:20].all()


def test_a_curve_in_a_curve_is_a_hole():
    area = fill([square(9.5, 4.5, 20)[:, :2], square(14.5, 9.5, 5)[:, :2]], (40, 50))
    assert area.sum() == 400 - 25


def test_volume_with_hole_and_two_parts():
    ring = [c for z in (0, 2, 4) for c in (square(0, 0, 20, z), square(5, 5, 10, z))]
    assert volume_of(ring) == pytest.approx((400 - 100) * 6 / 1000)
    assert volume_of([square(0, 0, 10, z) for z in (0, 2)] + [square(30, 0, 10, z) for z in (0, 2)]) == pytest.approx(0.8)
    assert volume_of([]) == 0


def test_uneven_planes_count_with_their_own_thickness():
    assert volume_of([square(0, 0, 10, z) for z in (0, 1, 2, 4, 6)]) == pytest.approx(100 * (1 + 1 + 1.5 + 2 + 2) / 1000)


def test_contours_are_used_only_near_their_plane():
    mask = ContourMask({1: [square(0, 0, 10, z) for z in (0.0, 2.0, 4.0)]})
    at = lambda z: Plane(np.array([0, 0, z]), PLANE.right, PLANE.down, PLANE.shape)  # noqa: E731
    assert mask.on(at(0.9)) and mask.on(at(4.9)) and not mask.on(at(6.0))
    sagittal = Plane(np.zeros(3), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), (40, 50))
    assert not mask.on(sagittal)


def test_contours_lie_on_their_scan(slices, contours):
    path = contours(
        {"GTV": [square(9.5, 19.5, 10, z) for z in (2, 4)], "Kowalska node": [], "BODY": [square(0, 0, 100, z) for z in (0, 2, 4)]}
    )
    library = scan(slices)
    mask = next(s for s in library.series if s.is_mask)
    ct = next(s for s in library.series if s.modality == "CT")
    assert mask.scan is ct and ct.masks == [mask]
    gtv, _, body = structures_of(mask.first)
    assert (gtv.name, gtv.ml, gtv.colour) == ("GTV", 0.4, (255, 0, 1)) and body.ml == 60
    found = load_mask(str(path)).on(plane_of(*frames_of(ct.images)[1]))
    assert found[1].sum() == 100 and found[1][20:30, 10:20].all()
    assert [f.code for f in mask.findings] == ["empty-part"]


def test_a_repeated_curve_is_not_its_own_hole(slices, contours):
    twice = [square(10, 10, 20, z) for z in (2, 4) for _ in range(2)]
    path = contours({"GTV": twice})
    (gtv,) = structures_of(next(s for s in scan(slices).series if s.is_mask).first)
    assert gtv.ml == pytest.approx(1.6) and load_mask(str(path)).curves[1].__len__() == 2


def test_segmentation_outside_or_without_its_scan(slices, contours):
    contours({"GTV": [square(9000, 0, 10, z) for z in (2, 4)]})
    assert "off-scan" in [f.code for s in scan(slices).series for f in s.findings]
    contours({"GTV": [square(0, 0, 10)]}, of="9.9.9", frame="8.8")
    assert "no-scan" in [f.code for s in scan(slices).series for f in s.findings]


@pytest.fixture
def segmentation(tmp_path):
    def make(areas, places):
        """areas: number -> bool array (slices, rows, columns)"""
        path = tmp_path / "in/seg/seg.dcm"
        ds = new_file(path, SEGMENTATION, Modality="SEG", SegmentationType="BINARY", SeriesDescription="Segmentation")
        any_area = next(iter(areas.values()))
        ds.Rows, ds.Columns = any_area.shape[1:]
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 1
        ds.HighBit = ds.PixelRepresentation = 0
        source = Dataset()
        source.SeriesInstanceUID = "1.2.3"
        ds.ReferencedSeriesSequence, ds.SegmentSequence = Sequence([source]), Sequence()
        shared, orientation, measures = Dataset(), Dataset(), Dataset()
        orientation.ImageOrientationPatient, measures.PixelSpacing, measures.SliceThickness = [1, 0, 0, 0, 1, 0], [1, 1], 2
        shared.PlaneOrientationSequence, shared.PixelMeasuresSequence = Sequence([orientation]), Sequence([measures])
        ds.SharedFunctionalGroupsSequence, ds.PerFrameFunctionalGroupsSequence = Sequence([shared]), Sequence()
        frames = []
        for number, area in areas.items():
            segment = Dataset()
            segment.SegmentNumber, segment.SegmentLabel = number, {1: "Liver", 2: "Tumour Kowalska"}[number]
            ds.SegmentSequence.append(segment)
            for z, picture in zip(places, area):
                frame, position, which = Dataset(), Dataset(), Dataset()
                position.ImagePositionPatient, which.ReferencedSegmentNumber = [0, 0, z], number
                frame.PlanePositionSequence, frame.SegmentIdentificationSequence = Sequence([position]), Sequence([which])
                ds.PerFrameFunctionalGroupsSequence.append(frame)
                frames.append(picture)
        ds.NumberOfFrames = len(frames)
        ds.PixelData = np.packbits(np.array(frames).ravel(), bitorder="little").tobytes()
        ds.save_as(path)
        return path

    return make


def test_overlapping_segments_are_both_kept(slices, segmentation, tmp_path):
    liver, tumour = np.zeros((2, 128, 128), bool), np.zeros((2, 128, 128), bool)
    liver[:, 10:50, 10:50], tumour[:, 40:60, 40:60] = True, True
    path = segmentation({1: liver, 2: tumour}, (2.0, 4.0))
    library = scan(slices)
    ct = next(s for s in library.series if s.modality == "CT")
    found = load_mask(str(path)).on(plane_of(*frames_of(ct.images)[1]))
    assert (found[1] == liver[0]).all() and (found[2] == tumour[0]).all()
    assert [(v.name, v.ml) for v in structures_of(ct.masks[0].first)] == [("Liver", 6.4), ("Tumour Kowalska", 1.6)]

    table = tmp_path / "s.csv"
    save_structure_table(library.series, table)
    assert "Liver,6.400" in table.read_text("utf-8-sig")

    (tmp_path / "out").mkdir()
    result = save_volumes(library, library.series, [], tmp_path / "out", Options(research=True))
    assert result.saved == 3 and not result.held_back and not result.failed  # the scan, and two layers
    labels = [json.loads(p.read_text())["labels"] for p in sorted(result.folder.rglob("*.json"))]
    assert labels == [{"background": 0, "Liver": 1}, {"background": 0, "Tumour": 2}]
    copy = scan(result.folder)
    saved = next(s for s in copy.series if not s.is_mask)
    assert len(saved.masks) == 2 and sorted(v.ml for m in saved.masks for v in structures_of(m.first)) == [1.6, 6.4]


def test_cleaned_segmentations_still_fit_and_hold_no_name(slices, segmentation, contours, tmp_path):
    area = np.zeros((2, 128, 128), bool)
    area[:, 10:50, 10:50] = True
    segmentation({1: area, 2: area}, (2.0, 4.0))
    contours({"GTV Kowalska": [square(9.5, 19.5, 10, z) for z in (2, 4)]})
    (tmp_path / "out").mkdir()
    library = scan(slices)
    result = save_without_details(library, library.series, [], tmp_path / "out")
    assert not result.held_back and not result.failed
    assert not any(b"owalska" in p.read_bytes() for p in result.folder.rglob("*.dcm"))
    copy = scan(result.folder)
    ct = next(s for s in copy.series if s.modality == "CT")
    names = {v.name: v.ml for m in ct.masks for v in structures_of(m.first)}
    assert names == {"Liver": 6.4, "Tumour": 6.4, "GTV": 0.4}


def test_split_keeps_segmentation_and_scan_together(slices, contours, make_scan, tmp_path):
    contours({"GTV": [square(9.5, 19.5, 10, z) for z in (2, 4)]})
    for n in range(12):
        make_scan(f"more/{n}", series=f"7.{n}", StudyInstanceUID=f"7.{n}", PatientID=f"Q{n}", PatientName=f"Q{n}")
    (tmp_path / "out").mkdir()
    library = scan(slices)
    result = save_split(library, library.series, [], tmp_path / "out")
    rows = list(csv.DictReader((result.folder / "files.csv").read_text("utf-8-sig").splitlines()))
    parts = [{r["part"] for r in rows if folder in r["file"].replace("\\", "/")} for folder in ("plan/", "ct/")]
    assert len(parts[0]) == 1 and parts[0] == parts[1]


# ---- label volumes


@pytest.fixture
def dataset(tmp_path):
    def make(patients=25, odd=None, folders=("{p}/{p}_flair.nii", "{p}/{p}_seg.nii")):
        random = np.random.default_rng(0)
        for number in range(patients):
            name = f"BraTS20_{number:03d}"
            image = random.integers(0, 900, (20, 24, 12)).astype(np.int16)
            label = np.zeros((20, 24, 12), np.uint8)
            label[4:9, 5:10, 3:7], label[5:7, 6:8, 4:6] = 1, 2
            if number == odd:
                label[5:7, 6:8, 4:6] = 7
            for place, voxels in zip(folders, (image, label)):
                path = tmp_path / "in" / place.format(p=name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(make_nifti(voxels, np.diag([1, 1, 2, 1.0])))
        return tmp_path / "in"

    return make


def test_labels_are_measured_and_linked(dataset):
    library = scan(dataset(3))
    masks = [s for s in library.series if s.is_mask]
    assert len(masks) == 3 and all(m.scan.name == "flair" and m.kind == "NIfTI mask" for m in masks)
    assert [(v.number, v.ml) for v in structures_of(masks[0].first)] == [(1, 0.184), (2, 0.016)]


def test_two_folders_as_in_nnunet(dataset):
    library = scan(dataset(3, folders=("imagesTr/{p}_0000.nii", "labelsTr/{p}.nii")))
    assert all(s.scan.first.path.endswith(f"{s.name}_0000.nii") for s in library.series if s.is_mask)
    assert {len(s.masks) for s in library.series if not s.is_mask} == {1}


def test_a_label_nobody_else_uses_is_reported(dataset):
    library = scan(dataset(60, odd=7))
    odd = [s.patient for s in library.series for f in s.findings if f.code == "odd-label"]
    assert odd == ["BraTS20_007"]


def test_an_empty_mask_is_reported(dataset, tmp_path):
    folder = dataset(2)
    (folder / "BraTS20_000/BraTS20_000_seg.nii").write_bytes(make_nifti(np.zeros((20, 24, 12), np.uint8), np.diag([1, 1, 2, 1.0])))
    assert [s.patient for s in scan(folder).series for f in s.findings if f.code == "empty"] == ["BraTS20_000"]


@pytest.mark.parametrize(
    "path, expected",
    [("a/T1_seg.nii.gz", True), ("a/sub-1_T1w_brainmask.nii.gz", True), ("labelsTr/hip_1.nii.gz", True), ("a/x.seg.nrrd", True),
     ("a/T1_unmask.nii.gz", False), ("a/T1_masked.nii.gz", False), ("a/segmented_brain.nii.gz", False), ("a/flair.nii", False)],
)  # fmt: skip
def test_masks_are_known_by_name(path, expected):
    assert looks_like_mask(path) is expected
