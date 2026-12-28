"""The window, used the way a person uses it."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QSettings, Qt, QTimer
from PySide6.QtWidgets import QApplication

from scantidy.gui import theme
from scantidy.gui.app import Window, recent_folders
from scantidy.gui.save import NNUNET, PRIVATE, SORTED, SPLIT, TABLE, TRAINING, SaveDialog
from scantidy.learn.divide import Plan


def to_list(window):
    """Past the overview, to the list of everything."""
    for name in ("All patients", "All scans", "All photos"):
        if window.found.sidebar.row_of(name) >= 0:
            window.found.sidebar.choose(name)
            return


def wait(until=lambda: False, limit=15000):
    """Run the event loop. (QTest.qWait holds Python's lock, so background threads would starve.)"""
    loop, timer = QEventLoop(), QTimer(interval=10)
    timer.timeout.connect(lambda: until() and loop.quit())
    timer.start()
    QTimer.singleShot(limit, loop.quit)
    loop.exec()
    assert until()


@pytest.fixture
def window(tmp_path):
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("scantidy-test"), app.setOrganizationName("scantidy-test")
    for format in (QSettings.Format.NativeFormat, QSettings.Format.IniFormat):
        QSettings.setPath(format, QSettings.Scope.UserScope, str(tmp_path / "settings"))
    QSettings().clear()
    theme.apply(app)
    window = Window()
    window.show()
    yield window
    window.close()


@pytest.fixture
def opened(window, make_scan, make_photo):
    for z in (0, 1, 2, 3, 6, 7, 8):
        make_scan(f"scan/{z}", z=z)
    make_scan("us/1", series="9.9", Modality="US", SeriesDescription="Liver", BodyPartExamined="ABDOMEN")
    make_photo("trip/a.jpg")
    make_photo("trip/b.jpg", model="iPhone 15", taken="2023:01:02 10:00:00", color="green", gps=False)
    window.open_folder(str(make_scan.folder))
    wait(lambda: window.pages.currentWidget() is window.found)
    to_list(window)
    return window


def test_open_shows_everything_and_the_first_image(opened):
    found = opened.found
    assert [found.sidebar.item(i).text() for i in range(4)] == ["Overview", "All scans", "All photos", "What to look at"]
    wait(lambda: found.details.picture.image is not None)
    assert "2 slices missing in 1 place." in [f.text for f in found.details.item.findings]


def test_slices_can_be_scrolled_and_the_image_follows(opened):
    details = opened.found.details
    wait(lambda: details.picture.corner == "4 of 7")
    details.strip.go(6)
    wait(lambda: details.picture.corner == "7 of 7")


def test_search_type_and_problem_filter(opened):
    found = opened.found
    found.search.setText("liver us")
    wait(lambda: len(found.shown) == 1)
    found.search.setText("nothing like this")
    wait(lambda: found.lists.currentWidget() is found.nothing)
    assert found.clear_all.isVisible() and not found.details.isVisible()
    found.search.setText("")
    wait(lambda: len(found.shown) == 2)
    found.sidebar.choose("Ultrasound")
    assert [s.modality for s in found.shown] == ["US"]
    found.sidebar.choose("Slices missing")
    assert [s.modality for s in found.shown] == ["CT"]
    found.sidebar.choose("All photos")
    found.search.setText("iphone 2023")
    wait(lambda: len(found.photos.rows.rows) == 1)


@pytest.mark.parametrize("kind, saved", [(SORTED, 10), (PRIVATE, 10), (TABLE, 3)])
def test_saving(opened, tmp_path, kind, saved):
    out = tmp_path / "out"
    out.mkdir()
    dialog = SaveDialog(opened.found.library, opened.found.scopes(), opened)
    dialog.show()
    dialog.kinds.button(kind).setChecked(True)
    dialog.save_to(str(out))
    wait(lambda: dialog.pages.currentIndex() == 2)
    assert dialog.outcome.saved == saved and dialog.outcome.folder.is_dir()
    assert not dialog.outcome.failed and not dialog.outcome.held_back


def test_split_shows_the_parts(opened, make_scan, tmp_path):
    for i in range(4):
        make_scan(f"more/{i}", series=f"7.{i}", StudyInstanceUID=f"7.{i}", PatientID=f"Q{i}", PatientName=f"Q{i}")
    opened.open_folder(str(make_scan.folder))
    wait(lambda: opened.pages.currentWidget() is opened.found and len(opened.found.library.series) == 6)
    to_list(opened)
    (tmp_path / "out").mkdir()
    dialog = SaveDialog(opened.found.library, opened.found.scopes(), opened, offered=TRAINING)
    dialog.show()
    dialog.kinds.button(SPLIT).setChecked(True)
    assert not dialog.go.isEnabled()  # until it is known what comes out
    wait(lambda: dialog.go.isEnabled())
    assert "1 test" in dialog.ways[SPLIT].result.text()
    dialog.save_to(str(tmp_path / "out"))
    wait(lambda: dialog.pages.currentIndex() == 2)
    said = [dialog.parts.itemAt(i).widget().toolTip() for i in range(dialog.parts.count())]
    assert "Test: 1 patient, 1 scan" in said and dialog.outcome.counts["test"][0] == 1

    rounds = SaveDialog(opened.found.library, opened.found.scopes(), opened, offered=TRAINING)
    rounds.show()
    rounds.kinds.button(SPLIT).setChecked(True)
    ways = rounds.ways[SPLIT]
    assert ways.plan() == Plan() and ways.shares[0].isVisible() and not ways.folds.isVisible()  # once is the default
    ways.often.setCurrentIndex(1)
    assert ways.folds.isVisible() and not ways.shares[0].isVisible()
    wait(lambda: ways.fits)
    assert "5 rounds" in ways.result.text()
    rounds.save_to(str(tmp_path / "out"))
    wait(lambda: rounds.pages.currentIndex() == 2)
    assert rounds.parts.itemAt(4).widget().name == "Fold 5" and "5 rounds" in rounds.reasons.text()


def test_only_what_the_search_shows_is_saved(opened):
    found = opened.found
    found.search.setText("liver")
    wait(lambda: len(found.shown) == 1)
    (_, all_series, _), (name, series, photos) = found.scopes()
    assert name == "What the list shows: 1 scan" and len(series) == 1 and not photos and len(all_series) == 2


def test_a_mistake_is_explained_and_can_be_corrected(opened, make_scan):
    dialog = SaveDialog(opened.found.library, opened.found.scopes(), opened)
    dialog.show()
    dialog.save_to(str(make_scan.folder))
    wait(lambda: dialog.error.isVisible())
    assert "outside the scanned folder" in dialog.error.text() and dialog.pages.currentIndex() == 0


def test_missing_folder_leads_back_to_the_start(window):
    window.open_folder("/no/such/folder")
    wait(lambda: window.start.error.isVisible())
    assert "does not exist" in window.start.error.text()


def test_empty_folder_says_what_to_do(window, tmp_path):
    (tmp_path / "empty").mkdir()
    window.open_folder(str(tmp_path / "empty"))
    wait(lambda: window.pages.currentWidget() is window.found)
    to_list(window)
    assert "no scans or photos" in window.found.empty.text() and not window.found.save.isEnabled()


def test_forget_removes_what_was_remembered(opened, tmp_path):
    assert recent_folders() and list((tmp_path / "home").glob("*.sqlite"))
    opened.start.forget()
    assert not recent_folders() and not list((tmp_path / "home").glob("*.sqlite"))


def test_all_fields(opened):
    from scantidy.gui.fields import all_fields

    names = [name for name, _, _ in all_fields(opened.found.library.series[0].first.path)]
    assert "Patient's Name" in names and "Pixel Spacing" in names


def test_segmentation_is_drawn_on_its_scan_and_can_be_switched_off(window, tmp_path):
    import numpy as np

    from scantidy.read.nifti import make_nifti

    label = np.zeros((20, 24, 12), np.uint8)
    label[4:9, 5:10, 8:10] = 1
    folder = tmp_path / "in/case_01"
    folder.mkdir(parents=True)
    (folder / "case_01_t1.nii").write_bytes(make_nifti(np.random.default_rng(0).integers(0, 99, (20, 24, 12), np.int16), np.eye(4)))
    (folder / "case_01_seg.nii").write_bytes(make_nifti(label, np.eye(4)))
    window.open_folder(str(tmp_path / "in"))
    wait(lambda: window.pages.currentWidget() is window.found)
    to_list(window)
    details, picture = window.found.details, window.found.details.picture
    for row in range(2):  # the scan, and the segmentation itself: both show the scan with the outline
        window.found.scans.selectRow(row)
        wait(lambda: picture.view is not None and picture.view.outlines and picture.image is not None)
        assert details.shown.name == "t1" and picture.corner in ("9 of 12", "10 of 12") and picture.view.piece.sides == ("R", "A")
    (key,) = picture.colours
    drawn = window.grab().toImage()
    box = details.structures.itemAt(1).widget()
    box.setChecked(False)
    assert not picture.colours and window.grab().toImage() != drawn
    box.setChecked(True)
    assert key in picture.colours


def test_enlarge_hides_the_list_and_escape_brings_it_back(opened):
    found = opened.found
    found.scans.activated.emit(found.scans.currentIndex())
    assert not found.middle.isVisible() and not found.sidebar.isVisible() and found.details.enlarge.text() == "Back to the list"
    found.leave()
    assert found.middle.isVisible() and found.sidebar.isVisible()


def test_zoom_keeps_the_point_under_the_mouse(opened):
    from PySide6.QtCore import QPointF

    picture = opened.found.details.picture
    wait(lambda: picture.image is not None)

    def under(point):
        area = picture.area()
        return (point.x() - area.x()) / area.width(), (point.y() - area.y()) / area.height()

    mouse = QPointF(picture.width() / 2 + 20, picture.height() / 2 - 10)
    before = under(mouse)
    picture.zoom_at(4, mouse)
    assert picture.zoom == 4 and under(mouse) == pytest.approx(before, abs=0.01)
    picture.zoom_at(0.01, mouse)
    assert picture.zoom == 1 and picture.area().center().x() == pytest.approx(picture.width() / 2)


def test_brightness_for_ct(opened):
    details = opened.found.details
    wait(lambda: details.picture.image is not None)
    before = details.picture.image.copy()
    details.window_choice.setCurrentText("Lung")
    assert details.picture.window_ == (-600, 1500) and details.picture.image != before


def test_a_slide_becomes_sharp_when_looked_at_closely(window, tmp_path):
    import numpy as np
    import tifffile

    (tmp_path / "in").mkdir()
    tissue = np.random.default_rng(0).integers(0, 255, (5000, 6000, 3), np.uint8)
    tifffile.imwrite(tmp_path / "in/slide.tif", tissue, tile=(256, 256), photometric="rgb")
    window.open_folder(str(tmp_path / "in"))
    wait(lambda: window.pages.currentWidget() is window.found)
    to_list(window)
    picture = window.found.details.picture
    wait(lambda: picture.is_slide)
    picture.zoom_at(20, picture.rect().center().toPointF())
    wait(lambda: picture.sharp is not None)
    part, image = picture.sharp
    assert part.width() < 0.2 and image.width() >= picture.width() - 2


def test_the_copy_can_be_looked_through(opened, tmp_path):
    (tmp_path / "out").mkdir()
    dialog = SaveDialog(opened.found.library, opened.found.scopes(), opened)
    dialog.look_at.connect(opened.open_folder)
    dialog.show()
    dialog.kinds.button(PRIVATE).setChecked(True)
    dialog.save_to(str(tmp_path / "out"))
    wait(lambda: dialog.pages.currentIndex() == 2)
    dialog.look_through()
    wait(lambda: opened.pages.currentWidget() is opened.found and "without patient details" in opened.found.library.root)
    to_list(opened)
    assert all(s.patient.startswith("P-") for s in opened.found.library.series)


def test_ruler_uses_round_numbers():
    from scantidy.gui.picture import ruler_length

    assert [ruler_length(v) for v in (73, 0.31, 1000, 2.5)] == [50, 0.2, 1000, 2]


def test_patients_are_found_by_scanner_settings(opened, make_scan):
    for i, (voltage, kernel) in enumerate([("120", "B30f"), ("120", "B70f"), ("100", "B30f")]):
        make_scan(f"more/{i}", series=f"7.{i}", StudyInstanceUID=f"7.{i}", PatientID=f"Q{i // 2}", KVP=voltage, ConvolutionKernel=kernel)
    opened.open_folder(str(make_scan.folder))
    wait(lambda: opened.pages.currentWidget() is opened.found and len(opened.found.library.series) == 5)
    to_list(opened)
    row, found = opened.found.settings, opened.found
    settings = {s.word: s for s in row.names}

    def tick(word, value):
        button = row.buttons[settings[word]]
        button.menu().aboutToShow.emit()
        next(a for a in button.menu().actions() if a.text().startswith(value)).trigger()

    tick("kernel", "B30f")
    assert len(found.shown) == 2 and row.counted.text() == "2 patients, 2 scans"
    tick("voltage", "100")
    assert [s.patient for s in found.shown] == ["Q1"] and "100 kV" in row.buttons[settings["voltage"]].text()
    tick("voltage", "120")
    assert len(found.shown) == 2
    tick("voltage", "100")
    row.whole.setChecked(True)
    assert len(found.shown) == 2 and {s.patient for s in found.shown} == {"Q0"}
    assert "What the list shows" in found.scopes()[1][0]
    row.clear.click()
    assert len(found.shown) == 5 and not row.below.isVisible()
    found.search.setText("120kv b70")
    wait(lambda: len(found.shown) == 1)


def test_any_field_can_be_chosen_changed_and_removed(opened, make_scan):
    from scantidy.gui.more import MoreFields

    for i, echo in enumerate(("30", "93", "110")):
        make_scan(f"more/{i}", series=f"7.{i}", StudyInstanceUID=f"7.{i}", PatientID=f"Q{i}", EchoTime=echo, FlipAngle="9")
    opened.open_folder(str(make_scan.folder))
    wait(lambda: opened.pages.currentWidget() is opened.found and len(opened.found.library.series) == 5)
    to_list(opened)
    row, found = opened.found.settings, opened.found

    def dialog():
        return row.findChildren(MoreFields)[-1]

    row.open_more()
    asked = dialog()
    wait(lambda: asked.pages.currentIndex() == 1)
    asked.search.setText("0018,1314")
    asked.search.setText("echo ti")
    assert asked.proxy.rowCount() == 1
    asked.pick_first()
    wait(lambda: asked.pages.currentIndex() == 2)
    assert not asked.show_them.isEnabled()
    asked.low.setText("80")
    assert asked.left.text() == "2 patients, 2 scans" and asked.list.item(1).isHidden()
    asked.high.setText("x")
    assert "not a number" in asked.left.text() and not asked.show_them.isEnabled()
    asked.high.setText("100")
    asked.show_them.click()
    assert [s.patient for s in found.shown] == ["Q1"] and row.others[0].text() == "Echo Time: 80 to 100"

    row.others[0].click()
    changed = dialog()
    assert changed.low.text() == "80" and changed.remove.isVisible()
    changed.low.clear(), changed.high.clear()
    changed.list.item(1).setCheckState(Qt.CheckState.Checked)
    changed.show_them.click()
    assert [s.patient for s in found.shown] == ["Q0"] and len(row.others) == 1
    row.others[0].click()
    dialog().remove.click()
    assert len(found.shown) == 5 and not row.others


def test_columns_of_a_table_get_buttons_and_can_be_spread(opened, make_scan):
    from scantidy.gui.more import MoreFields

    for i in range(6):
        make_scan(f"more/{i}", series=f"7.{i}", StudyInstanceUID=f"7.{i}", PatientID=f"Q{i}", PatientName=f"Q{i}")
    rows = "".join(f"Q{i},{'mutant' if i % 3 else 'wildtype'},{40 + i}\n" for i in range(6))
    (make_scan.folder / "who.csv").write_text("patient,IDH,age\n" + rows)
    opened.open_folder(str(make_scan.folder))
    wait(lambda: opened.pages.currentWidget() is opened.found and len(opened.found.library.series) == 8)
    to_list(opened)
    row = opened.found.settings
    assert not row.others
    row.offer()
    next(a for a in row.add.menu().actions() if a.text() == "IDH").trigger()
    asked = row.findChildren(MoreFields)[-1]
    assert asked.pages.currentIndex() == 2 and not asked.back.isVisible()
    assert [asked.list.item(i).text() for i in range(3)] == ["mutant   (4 patients)", "wildtype   (2 patients)", "Not stored   (1 patient)"]
    asked.list.item(1).setCheckState(Qt.CheckState.Checked)
    asked.show_them.click()
    assert sorted(s.patient for s in opened.found.shown) == ["Q0", "Q3"]
    assert [b.text() for b in row.others] == ["IDH: wildtype"]
    dialog = SaveDialog(opened.found.library, opened.found.scopes(), opened, offered=TRAINING)
    dialog.show()
    dialog.kinds.button(SPLIT).setChecked(True)
    dialog.scope.setCurrentIndex(0)  # everybody, not only what the list shows
    ways = dialog.ways[SPLIT]
    wait(lambda: bool(ways.traits))
    assert {"IDH", "age"} <= {a.text() for a in ways.even.menu().actions()}
    ways.even.menu().actions()[0].trigger()
    assert ways.even.text() == "IDH" and ways.plan().even == ("IDH",)
    ways.way.setCurrentIndex(2)  # those I choose
    ways.by.setCurrentIndex(ways.by.findData("IDH"))
    ways.set_by()
    wait(lambda: "Choose who" in ways.result.text())
    assert not dialog.go.isEnabled()
    ways.choose()
    asked = ways.findChildren(MoreFields)[-1]
    assert asked.show_them.text() == "These are the test"
    asked.list.item(1).setCheckState(Qt.CheckState.Checked)
    asked.show_them.click()
    wait(lambda: "patient" in ways.result.text())
    assert ways.values.text() == "wildtype" and ways.plan().test == ("wildtype",) and ", 2 test" in ways.result.text()
    ways.ask_field(ways.add_by)
    asked = ways.findChildren(MoreFields)[-1]
    wait(lambda: asked.pages.currentIndex() == 1)
    asked.search.setText("rescale slope")
    asked.pick_first()
    wait(lambda: ways.by.currentData() == "Rescale Slope")
    dialog.reject()


def test_a_folder_that_says_nothing_explains_why(window, tmp_path):
    import numpy as np

    from scantidy.gui.more import MoreFields
    from scantidy.read.nifti import make_nifti

    (tmp_path / "n").mkdir()
    (tmp_path / "n" / "sub-1_t1.nii").write_bytes(make_nifti(np.ones((12, 12, 6), np.int16), np.eye(4)))
    window.open_folder(str(tmp_path / "n"))
    wait(lambda: window.pages.currentWidget() is window.found)
    to_list(window)
    window.found.settings.open_more()
    asked = window.found.settings.findChildren(MoreFields)[-1]
    wait(lambda: asked.pages.currentIndex() == 1)
    assert asked.nothing.isVisible() and "NIfTI" in asked.nothing.text() and not asked.table.isVisible()


def test_any_value_can_be_wanted(opened, make_scan):
    from scantidy.gui.more import MoreFields

    for i in range(6):
        make_scan(f"more/{i}", series=f"7.{i}", StudyInstanceUID=f"7.{i}", PatientID=f"Q{i}")
    (make_scan.folder / "who.csv").write_text("patient,name,value\n" + "".join(f"Q{i},TP53,R{i}C\nQ{i},IDH,{i % 2}\n" for i in range(4)))
    opened.open_folder(str(make_scan.folder))
    wait(lambda: opened.pages.currentWidget() is opened.found and len(opened.found.library.series) == 8)
    to_list(opened)
    row = opened.found.settings
    fact = next(f for f in opened.found.library.facts if f.title == "TP53")
    row.open_more(start=fact.fresh())
    asked = row.findChildren(MoreFields)[-1]
    assert asked.list.item(0).text() == "Any value   (4 patients)"
    asked.list.item(0).setCheckState(Qt.CheckState.Checked)
    asked.show_them.click()
    assert len(opened.found.shown) == 4 and row.others[-1].text() == "TP53: any value"


def test_what_is_known_about_a_patient_is_shown(opened, make_scan, tmp_path):
    from scantidy.gui.save import VOLUMES

    for i in range(4):
        make_scan(f"more/{i}", series=f"7.{i}", StudyInstanceUID=f"7.{i}", PatientID=f"BraTS2021_{i:05d}", PatientName="", StudyDate="")
    for i in range(2):
        make_scan(f"more/ct{i}", series=f"8.{i}", StudyInstanceUID=f"8.{i}", PatientID=f"TCGA-0{i}-0085", PatientName="", StudyDate="")
    many = ",".join(f"gene {n}" for n in range(8))
    rows = "".join(
        f"BraTS2021_{i:05d},TCGA-0{i}-0085,{'mutant' if i % 2 else 'wildtype'},{','.join(str((i + n) % 3) for n in range(8))}\n"
        for i in range(4)
    )
    (make_scan.folder / "who.csv").write_text(f"a,b,IDH,{many}\n" + rows)
    opened.open_folder(str(make_scan.folder / "more"))
    wait(lambda: opened.pages.currentWidget() is opened.found and len(opened.found.library.series) == 6)
    to_list(opened)
    assert opened.found.scans.isColumnHidden(1) and opened.found.scans.columnWidth(0) > 110
    (make_scan.folder / "more" / "who.csv").write_text((make_scan.folder / "who.csv").read_text())
    opened.open_folder(str(make_scan.folder / "more"))
    wait(lambda: opened.found.library.facts and opened.pages.currentWidget() is opened.found)
    to_list(opened)
    details = opened.found.details
    shown = {
        details.facts.itemAt(r, details.facts.ItemRole.LabelRole).widget().text(): details.facts.itemAt(r, details.facts.ItemRole.FieldRole)
        .widget()
        .text()
        for r in range(details.facts.rowCount())
    }
    assert shown["Patient"] == "BraTS2021_00000, also TCGA-00-0085" and shown["IDH"] == "wildtype" and details.everything.isVisible()
    assert len(details.known_about(details.item)) == 9

    (tmp_path / "out").mkdir()
    dialog = SaveDialog(opened.found.library, opened.found.scopes(), opened, offered=TRAINING)
    dialog.show()
    dialog.kinds.button(VOLUMES).setChecked(True)
    assert dialog.about.isVisible() and dialog.tables.text() == "nothing"
    dialog.tables.menu().actions()[0].trigger()
    assert dialog.tables.text() == "IDH" and dialog.added() == ["IDH"]
    assert dialog.format.isVisible() and dialog.format.currentData() == ".nii.gz"
    dialog.format.setCurrentIndex(dialog.format.findData(".nrrd"))
    assert "3D Slicer" in dialog.format_text.text()
    assert dialog.axes.currentText() == "as scanned"
    dialog.axes.setCurrentIndex(dialog.axes.findData("RAS"))
    assert "to the right" in dialog.axes_text.text()
    dialog.save_to(str(tmp_path / "out"))
    wait(lambda: dialog.pages.currentIndex() == 2)
    again = SaveDialog(opened.found.library, opened.found.scopes(), opened, offered=TRAINING)
    assert again.format.currentData() == ".nrrd" and again.axes.currentData() == ""  # only the format is remembered
    assert ",RAS," in next((tmp_path / "out").glob("*/volumes.csv")).read_text("utf-8-sig")
    QSettings().remove("volume_format")


def test_two_folders_are_compared(opened, make_scan, tmp_path):
    from scantidy.gui.compare import CompareDialog

    make_scan("0", series="5", StudyInstanceUID="5", folder="other")
    dialog = CompareDialog(opened.found.library, str(tmp_path / "other"), opened)
    dialog.show()
    wait(lambda: dialog.pages.currentIndex() == 1)
    assert dialog.headline.text() == "1 patient is in both folders" and dialog.table.item(0, 0).text() == "P1"
    dialog.accept()
    same = CompareDialog(opened.found.library, opened.found.library.root, opened)
    same.show()
    wait(lambda: "the same" in same.saying.text())
    same.reject()


# ---- patients


@pytest.fixture
def people(window, make_scan):
    """Six patients with CT and MR, except the last one. Their table says who is IDH mutant."""
    for i in range(6):
        for n, kind in enumerate(("CT", "MR") if i < 5 else ("CT",)):
            make_scan(f"{i}/{kind}", series=f"{n}.{i}", Modality=kind, StudyInstanceUID=f"7.{i}", PatientID=f"Q{i}", PatientName=f"Q{i}",
                      SeriesDescription=f"{kind} head")  # fmt: skip
    (make_scan.folder / "who.csv").write_text("patient,IDH\n" + "".join(f"Q{i},{'yes' if i % 2 else 'no'}\n" for i in range(6)))
    window.open_folder(str(make_scan.folder))
    wait(lambda: window.pages.currentWidget() is window.found)
    to_list(window)
    return window.found


def test_patients_are_rows_and_gaps_are_seen(people):
    table = people.people
    assert people.lists.currentWidget() is table and table.rows.heads == ["Patient", "CT head", "MR head", "IDH", "What to look at"]
    shown = [[table.rows.text(p, c) for c in range(4)] for p in table.rows.rows]
    assert shown[0] == ["Q0", "✓", "✓", "no"] and shown[5] == ["Q5", "✓", "–", "yes"]
    table.setCurrentIndex(table.rows.index(1, 2))
    assert people.details.item.patient == "Q1" and people.details.item.modality == "MR"  # a click on a tick shows that image
    people.tabs["Scans"].click()
    assert people.lists.currentWidget() is people.scans and len(people.scans.rows.rows) == 11
    people.tabs["Patients"].click()
    assert people.lists.currentWidget() is table


def test_the_first_row_is_not_a_selection(people):
    assert [name for name, _, _ in people.scopes()] == ["Everything: 11 scans"]
    for row in (0, 1):
        people.people.selectionModel().select(
            people.people.rows.index(row, 0),
            people.people.selectionModel().SelectionFlag.Select | people.people.selectionModel().SelectionFlag.Rows,
        )
    assert people.scopes()[-1][0] == "Selected: 4 scans"


def test_only_patients_with_everything_and_the_same_again_from_a_recipe(people, tmp_path):
    from scantidy.recipe import save_recipe

    row = people.settings
    row.fill_needs()
    offered = {a.text().split("\t")[0]: a for a in row.needs.menu().actions()}
    assert offered["MR head"].text() == "MR head\t5"
    offered["MR head"].trigger()
    assert row.needs.text() == "Must have: MR head" and len(people.people.rows.rows) == 5 and len(people.shown) == 10
    save_recipe(row.as_recipe(), tmp_path / "r.json")
    name, series, _ = people.scopes()[-1]
    recipes = people.recipes(people.scopes())
    assert name == "What the list shows: 10 scans" and recipes[1]["has all of"] == ["MR head"] and recipes[0]["has all of"] == []

    row.clear.click()
    assert len(people.shown) == 11 and row.needs.text() == "Must have"
    row.use_recipe(str(tmp_path / "r.json"))
    assert len(people.shown) == 10 and not row.told.isVisible()
    (tmp_path / "x.json").write_text("{}")
    row.use_recipe(str(tmp_path / "x.json"))
    assert "not a recipe" in row.told.text() and len(people.shown) == 10


def test_a_recipe_with_a_split_offers_the_same_split(people, tmp_path):
    split = {"shares": [50, 25, 25], "seed": 3, "even": ["IDH"]}
    dialog = SaveDialog(people.library, people.scopes(), people, offered=TRAINING, recipes=people.recipes(people.scopes()), split=split)
    dialog.show()
    ways = dialog.ways[SPLIT]
    assert [b.value() for b in ways.shares] == [50, 25, 25] and ways.even.text() == "IDH"
    wait(lambda: ways.fits)
    (tmp_path / "out").mkdir()
    dialog.save_to(str(tmp_path / "out"))
    wait(lambda: dialog.pages.currentIndex() != 1)
    import json

    assert json.loads((dialog.outcome.folder / "recipe.json").read_text())["split"] == split


def test_two_windows_for_saving(people):
    copies = SaveDialog(people.library, people.scopes(), people)
    copies.show()
    training = SaveDialog(people.library, people.scopes(), people, offered=TRAINING)
    training.show()
    assert [f.radio.text() for f in copies.frames if f.isVisible()] == ["Sorted copy", "Copy without patient details", "Table"]
    assert [f.radio.text() for f in training.frames if f.isVisible()][-1] == "Folder for nnU-Net"
    training.kinds.button(NNUNET).setChecked(True)
    assert not training.go.isEnabled()  # no segmentations here


def test_fields_come_in_groups(people):
    from scantidy.gui.more import MoreFields

    people.settings.open_more()
    asked = people.settings.findChildren(MoreFields)[-1]
    wait(lambda: asked.pages.currentIndex() == 1)
    names = [asked.groups.item(i).text() for i in range(asked.groups.count())]
    assert names[0] == "All" and names[-4:] == ["Patient", "Scanner", "Image", "Study"]
    everything = asked.proxy.rowCount()
    asked.groups.setCurrentRow(names.index("Patient"))
    assert 0 < asked.proxy.rowCount() < everything
    asked.search.setText("tube")  # a search looks everywhere
    assert asked.proxy.rowCount() >= 1


def test_the_images_can_be_checked_too(window, tmp_path):
    from test_training import heads

    from scantidy.read.nifti import make_nifti

    make = heads(swap={4})
    for i in range(24):
        for sequence in ("t1", "t2"):
            path = tmp_path / f"glioma/case_{i:03d}/case_{i:03d}_{sequence}.nii"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(make_nifti(make(i, sequence), np.eye(4)))
    window.open_folder(str(tmp_path / "glioma"))
    wait(lambda: window.pages.currentWidget() is window.found)
    to_list(window)
    found = window.found
    assert found.verdict.text().endswith("No problems found.") and found.closer.isVisible()
    assert found.people.isColumnHidden(len(found.people.rows.heads) - 1)
    found.closer.click()
    wait(lambda: not found.closer.isVisible())
    assert "2 images look odd" in found.verdict.text() and not found.people.isColumnHidden(len(found.people.rows.heads) - 1)
    found.sidebar.choose("Names may be swapped")
    assert [p.name for p in found.people.rows.rows] == ["case_004"]


# ---- keep and skip, and the small pictures


def test_keep_and_skip_with_the_keyboard(people, window):
    window.activateWindow()
    people.decide_and_go_on(True)
    assert people.library.decisions.skipped[0].id == "Q0" and people.people.currentIndex().row() == 1
    people.decide_and_go_on(False)
    assert people.people.currentIndex().row() == 2 and people.verdict.text()
    table = people.people.rows
    assert [table.text(p, 4) for p in table.rows[:3]][:2] == ["Skipped", "Kept"]
    assert people.settings.counted.text() == "6 patients, 11 scans, 1 patient skipped"
    name, series, _ = people.scopes()[0]
    assert name == "Everything: 9 scans (1 patient skipped)" and not any(s.patient == "Q0" for s in series)
    assert "Skipped" in [people.sidebar.item(i).text() for i in range(people.sidebar.count())]


def test_a_reason_can_be_written_and_the_decision_taken_back(people):
    decide = people.details.decide
    assert decide.about.text() == "Use this patient?" and not decide.why.isVisible()
    decide.skip.click()
    assert decide.why.isVisible() and people.people.currentIndex().row() == 0
    decide.why.setText("moved a lot")
    decide.why.editingFinished.emit()
    assert people.library.decisions.skipped[0].because == "moved a lot"
    decide.skip.click()
    assert not people.library.decisions


def test_in_the_list_of_scans_one_scan_is_skipped(people):
    people.tabs["Scans"].click()
    assert people.details.decide.about.text() == "Use this scan?"
    people.details.decide.skip.click()
    assert people.scopes()[0][0] == "Everything: 10 scans (1 scan skipped)"


def test_the_list_of_problems_gets_shorter(opened):
    found = opened.found
    found.sidebar.choose("Slices missing")
    found.decide_and_go_on(False)
    names = [found.sidebar.item(i).text() for i in range(found.sidebar.count())]
    assert "Slices missing" not in names and "Kept" in names and found.filter.text == "Overview"


def test_small_pictures(people):
    people.tabs["Pictures"].click()
    grid = people.overview.grid
    assert [people.overview.kinds.itemText(i) for i in range(2)] == ["CT head", "MR head"] and len(grid.rows.rows) == 6
    grid.grab()
    wait(lambda: len(grid.rows.pixmaps) == 6 and all(grid.rows.pixmaps.values()))
    grid.setCurrentIndex(grid.rows.index(2))
    assert people.details.item.patient == "Q2"
    people.overview.kinds.setCurrentText("MR head")
    assert len(grid.rows.rows) == 5 and people.details.item.modality == "MR"
    people.decide_and_go_on(True)
    assert people.library.decisions.skipped[0].id == "Q0" and grid.currentIndex().row() == 1
    grid.grab()


def test_everything_to_filter_by_is_in_one_menu(people):
    people.settings.offer()
    texts = [a.text() for a in people.settings.add.menu().actions() if a.text()]
    assert texts[0] == "Must have" and "IDH" in texts and texts[-2:] == ["Open a recipe", "Save this choice as a recipe"]
    assert not people.settings.isVisible()  # nothing chosen: no second row


def test_a_warning_before_the_split(window, make_scan):
    for i in range(30):
        make_scan(f"{i}", series=f"1.{i}", StudyInstanceUID=f"7.{i}", PatientID=f"Q{i:02d}", KVP=80 if i % 2 else 120)
    (make_scan.folder / "who.csv").write_text("patient,IDH\n" + "".join(f"Q{i:02d},{'yes' if i % 2 else 'no'}\n" for i in range(30)))
    window.open_folder(str(make_scan.folder))
    wait(lambda: window.pages.currentWidget() is window.found)
    to_list(window)
    dialog = SaveDialog(window.found.library, window.found.scopes(), window, offered=TRAINING)
    dialog.show()
    wait(lambda: dialog.warned.isVisible())
    assert "Tube voltage alone tells IDH right in 100 of 100" in dialog.warned.text()
    dialog.reject()


def test_forgetting_folders_asks_before_it_deletes_decisions(people, window, monkeypatch):
    from scantidy.decisions import all_files

    people.decide_and_go_on(True)
    monkeypatch.setattr(window.start, "sure", lambda count: False)
    window.start.forget()
    assert all_files()
    monkeypatch.setattr(window.start, "sure", lambda count: count == 1)
    window.start.forget()
    assert not all_files()


# ---- the overview, and the way back


def test_the_overview_says_what_to_do_first(window, make_scan):
    from scantidy.gui.report import Row

    for i in range(4):
        for z in (0, 1, 2, 3, 6, 7, 8) if i == 2 else (0, 1, 2, 3):
            make_scan(f"{i}/{z}", z=z, series=f"1.{i}", StudyInstanceUID=f"7.{i}", PatientID=f"Q{i}", PatientName=f"Q{i}")
    window.open_folder(str(make_scan.folder))
    wait(lambda: window.pages.currentWidget() is window.found)
    found = window.found
    assert found.on_report and found.report.title.text() == "1 thing to sort out first"
    row = next(r for r in found.report.findChildren(Row) if r.accessibleName().startswith("Slices missing"))
    assert row.accessibleName() == "Slices missing, 1 scan" and "squeezed" in row.accessibleDescription()
    found.decide_and_go_on(True)  # nothing is selected here, so the key does nothing
    assert not found.library.decisions
    row.pressed.emit()
    assert found.banner.isVisible() and "squeezed" in found.banner.why.text() and "Copy the missing files" in found.banner.do.text()
    assert [s.patient for s in found.shown] == ["Q2"]


def test_undo_goes_back_step_by_step(people):
    people.decide_and_go_on(True)
    people.decide_and_go_on(False)
    assert people.below.said.text() == "Q1 kept" and people.below.undo.isVisible()
    people.undo()
    assert len(people.library.decisions.made) == 1
    people.below.undo.click()
    assert not people.library.decisions and not people.below.undo.isVisible()
    people.undo()  # nothing left: nothing happens


def test_numbers_on_the_left_are_the_rows_in_the_table(people):
    for name in ("All patients", "CT head", "MR head"):
        people.sidebar.choose(name)
        assert people.filter.count == len(people.people.rows.rows), name


def test_every_finding_is_explained():
    import re

    from pathlib import Path

    import scantidy

    from scantidy.check.advice import ADVICE
    from scantidy.check.library import BRIEF

    source = "".join(
        p.read_text(encoding="utf-8") for d in ("check", "learn") for p in Path(scantidy.__file__).parent.joinpath(d).glob("*.py")
    )
    used = set(re.findall(r'(?:Finding|add)\(\s*"([a-z-]+)",', source))
    assert used and used <= set(ADVICE) and set(BRIEF) == set(ADVICE)


def test_the_place_is_shown_before_anything_is_saved(people, tmp_path):
    (tmp_path / "out").mkdir()
    QSettings().setValue("save_to", str(tmp_path / "out"))
    dialog = SaveDialog(people.library, people.scopes(), people)
    dialog.show()
    assert dialog.where.toolTip() == str(tmp_path / "out")
    dialog.go.click()
    wait(lambda: dialog.pages.currentIndex() == 2)
    assert dialog.outcome.folder.parent == tmp_path / "out"


def test_a_recipe_opens_with_its_way(people):
    split = {"seed": 1, "even": [], "folds": 3, "way": "chosen", "by": "IDH", "test": ["yes"]}
    dialog = SaveDialog(people.library, people.scopes(), people, offered=TRAINING, split=split)
    dialog.show()
    ways = dialog.ways[SPLIT]
    wait(lambda: ways.fits)
    assert ways.plan().as_recipe() == split and ways.values.text() == "yes" and "for a final test" in ways.result.text()
    dialog.reject()
    wrong = SaveDialog(people.library, people.scopes(), people, offered=TRAINING, split=split | {"by": "Nonsense"})
    wrong.show()
    assert "Nonsense" in wrong.error.text() and wrong.error.isVisible()
    wrong.reject()


def test_the_app_has_its_logo(window):
    from pathlib import Path

    from PySide6.QtGui import QIcon

    import scantidy.gui

    folder = Path(scantidy.gui.__path__[0])
    assert all(QIcon(str(folder / name)).availableSizes() for name in ("logo.png", "logo-small.png"))
