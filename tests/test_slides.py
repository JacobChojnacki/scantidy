"""Microscope slides: opened in part, and cleaned without touching the tissue."""

import numpy as np
import pytest
import tifffile

from scantidy.clean.slides import clean_slide, kept_text
from scantidy.read.pixels import load_slice
from scantidy.read.slides import is_slide, open_slide, read_slide
from scantidy.save.private import save_without_details
from scantidy.scan import scan

TEXT = (
    "Aperio Image Library v10.2.41\r\n6000x5000 [0,100 6000x5000] (256x256) J2K/YUV16 Q=70|AppMag = 40|ScanScope ID = SS1302"
    "|Filename = Kowalska 27064|Date = 08/12/11|Time = 16:14:05|User = jan.nowak|MPP = 0.2520|OriginalWidth = 6000"
)


@pytest.fixture
def slide(tmp_path):
    path = tmp_path / "in" / "Kowalska_1980.svs"
    path.parent.mkdir()
    rows, columns = np.mgrid[0:5000, 0:6000]
    tissue = np.stack([rows // 20, columns // 24, (rows + columns) // 50], axis=-1).astype(np.uint8)
    label = np.random.default_rng(0).integers(0, 255, (300, 200, 3), np.uint8)
    with tifffile.TiffWriter(path) as file:
        file.write(tissue, tile=(256, 256), compression="zlib", photometric="rgb", description=TEXT, metadata=None)
        file.write(tissue[::8, ::8], photometric="rgb", description=TEXT.replace("(256x256)", "-> 750x625"), metadata=None, datetime=True)
        file.write(tissue[::4, ::4], tile=(256, 256), compression="zlib", photometric="rgb", description=TEXT.split("|")[0], metadata=None)
        file.write(label, photometric="rgb", description="Aperio Image Library\r\nlabel 200x300", metadata=None, subfiletype=1)
        file.write(label, photometric="rgb", description="Aperio Image Library\r\nmacro 200x300", metadata=None, subfiletype=9)
    return path, tissue, label


def test_what_the_header_says(slide):
    image = read_slide(str(slide[0]))
    assert image.get("Modality") == "Slide" and (image.get("Columns"), image.get("Rows")) == ("6000", "5000")
    assert image.get("Magnification") == "40" and image.get("PixelSpacing") == "0.000252\\0.000252" and image.get("StudyDate") == "20110812"
    assert image.get("SlideLabel") == "YES"


def test_any_part_in_any_size(slide):
    path, tissue, _ = slide
    opened = open_slide(str(path))
    part = opened.region(1000, 2000, 512, 300, 512)
    assert np.array_equal(part, tissue[2000:2300, 1000:1512])
    small = opened.region(0, 0, 6000, 5000, 600)
    assert small.shape == (500, 600, 3) and np.abs(small.astype(int) - tissue[5::10, 5::10]).mean() < 4
    corner = opened.region(5900, 4900, 400, 400, 400)  # reaches over the edge
    assert corner.shape == (100, 100, 3)
    whole = load_slice(str(path))
    assert whole.whole == (6000, 5000) and whole.mm == pytest.approx(0.000252)


def test_cleaning_removes_label_and_texts_and_keeps_the_tissue(slide, tmp_path):
    path, tissue, label = slide
    out = tmp_path / "out"
    out.mkdir()
    library = scan(path.parent)
    assert "slide-label" in [f.code for f in library.series[0].findings]
    result = save_without_details(library, library.series, [], out)
    assert not result.failed, result.failed
    (copy,) = result.folder.rglob("*.svs")
    assert result.saved == 1 and "photo of the label was removed from 1 slide" in " ".join(result.changed)
    data = copy.read_bytes()
    for secret in (b"owalska", b"nowak", b"08/12/11", b"SS1302", b"16:14", label.tobytes()[:64], label.tobytes()[-64:]):
        assert secret not in data
    assert "owalska" not in str(copy.relative_to(out))
    with tifffile.TiffFile(copy) as file:
        assert len(file.pages) == 3 and np.array_equal(file.pages[0].asarray(), tissue)
        assert "MPP = 0.2520" in file.pages[0].description and "AppMag = 40" in file.pages[0].description
    again = scan(result.folder).series[0]
    assert again.get("Magnification") == "40" and not again.get("SlideLabel") and not again.get("StudyDate")


def test_the_original_is_not_touched_and_a_failed_copy_leaves_nothing(slide, tmp_path, monkeypatch):
    path = slide[0]
    before = path.read_bytes()
    monkeypatch.setattr("scantidy.clean.slides._changes", lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        clean_slide(str(path), tmp_path / "x.svs")
    assert path.read_bytes() == before and not (tmp_path / "x.svs").exists()


def test_other_slides_are_held_back(slide, tmp_path):
    path = slide[0].rename(slide[0].with_suffix(".scn"))
    (tmp_path / "out").mkdir()
    library = scan(path.parent)
    result = save_without_details(library, library.series, [], tmp_path / "out")
    assert result.saved == 0 and "cannot be cleaned yet" in result.held_back[0][1]


def test_a_photo_is_no_slide(tmp_path):
    tifffile.imwrite(tmp_path / "photo.tif", np.zeros((400, 600, 3), np.uint8), photometric="rgb")
    assert not is_slide(str(tmp_path / "photo.tif"))
    assert kept_text("Made by Dr. Kowalska") == b""


def test_a_slide_that_was_cut_short_is_reported(slide):
    path = slide[0]
    path.write_bytes(path.read_bytes()[: int(path.stat().st_size * 0.4)])
    library = scan(path.parent)
    codes = [f.code for s in library.series for f in s.findings] + [r for _, r in library.unreadable]
    assert "damaged" in codes or any("Damaged" in c for c in codes)


def test_packed_folders_are_named(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "in/scans.zip").write_bytes(b"PK\x03\x04")
    assert "Unpack it first" in scan(tmp_path / "in").unreadable[0][1]
