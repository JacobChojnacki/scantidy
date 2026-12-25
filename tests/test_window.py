"""The window, used the way a person uses it."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QApplication

from clapeg.gui import theme
from clapeg.gui.app import Window, recent_folders
from clapeg.gui.save import PRIVATE, SORTED, SPLIT, TABLE, SaveDialog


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
    app.setApplicationName("clapeg-test"), app.setOrganizationName("clapeg-test")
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
    return window


def test_open_shows_everything_and_the_first_image(opened):
    found = opened.found
    assert [found.sidebar.item(i).text() for i in range(3)] == ["All scans", "All photos", "What to look at"]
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
    wait(lambda: len(found.scans.rows.rows) == 1)
    found.search.setText("nothing like this")
    wait(lambda: found.lists.currentIndex() == 2)
    found.search.setText("")
    wait(lambda: len(found.scans.rows.rows) == 2)
    found.sidebar.choose("Ultrasound")
    assert [s.modality for s in found.scans.rows.rows] == ["US"]
    found.sidebar.choose("Slices missing")
    assert [s.modality for s in found.scans.rows.rows] == ["CT"]
    found.sidebar.choose("All photos")
    found.search.setText("iphone 2023")
    wait(lambda: len(found.photos.rows.rows) == 1)


@pytest.mark.parametrize("kind, saved", [(SORTED, 10), (PRIVATE, 10), (TABLE, 2)])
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
    (tmp_path / "out").mkdir()
    dialog = SaveDialog(opened.found.library, opened.found.scopes(), opened)
    dialog.show()
    dialog.kinds.button(SPLIT).setChecked(True)
    dialog.save_to(str(tmp_path / "out"))
    wait(lambda: dialog.pages.currentIndex() == 2)
    assert "from 1 independent group" in dialog.summary.text() and dialog.outcome.counts["test"][0] == 1


def test_only_what_the_search_shows_is_saved(opened):
    found = opened.found
    found.search.setText("liver")
    wait(lambda: len(found.scans.rows.rows) == 1)
    (_, all_series, _), (name, series, photos) = found.scopes()
    assert name == "What the list shows: 1 series" and len(series) == 1 and not photos and len(all_series) == 2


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
    assert "no scans or photos" in window.found.empty.text() and not window.found.save.isEnabled()


def test_forget_removes_what_was_remembered(opened, tmp_path):
    assert recent_folders() and list((tmp_path / "home").glob("*.sqlite"))
    opened.start.forget()
    assert not recent_folders() and not list((tmp_path / "home").glob("*.sqlite"))


def test_all_fields(opened):
    from clapeg.gui.fields import all_fields

    names = [name for name, _, _ in all_fields(opened.found.library.series[0].first.path)]
    assert "Patient's Name" in names and "Pixel Spacing" in names
