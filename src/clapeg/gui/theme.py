"""Colours and shapes. The tints come from X-ray film: a pale blue base, black where the image is."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class Theme:
    ground: str
    surface: str
    ink: str
    quiet: str
    line: str
    accent: str
    on_accent: str
    selected: str
    problem: str
    note: str
    slice: str
    film: str = "#05090c"


LIGHT = Theme("#e6eef2", "#ffffff", "#14222c", "#566773", "#c6d3da", "#0a6484", "#ffffff", "#d3e7ef", "#c22f1c", "#8a5800", "#4d7f96")
DARK = Theme("#10171c", "#19232a", "#e6edf1", "#9aabb6", "#2d3b44", "#5cb8d8", "#06222d", "#21414f", "#ff806c", "#e2ad52", "#6aa5bd")


def current() -> Theme:
    dark = QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    return DARK if dark else LIGHT


def apply(app: QApplication) -> None:
    t = current()
    palette = QPalette()
    roles = QPalette.ColorRole
    for role, colour in {
        roles.Window: t.ground, roles.Base: t.surface, roles.AlternateBase: t.surface, roles.Text: t.ink, roles.WindowText: t.ink,
        roles.Button: t.surface, roles.ButtonText: t.ink, roles.Highlight: t.selected, roles.HighlightedText: t.ink,
        roles.PlaceholderText: t.quiet, roles.ToolTipBase: t.surface, roles.ToolTipText: t.ink, roles.Link: t.accent,
    }.items():  # fmt: skip
        palette.setColor(role, QColor(colour))
    for role in (roles.Text, roles.WindowText, roles.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(t.quiet))
    app.setPalette(palette)
    colours = {name: getattr(t, name) for name in Theme.__dataclass_fields__}
    app.setStyleSheet(STYLE.format(**colours, pictures=Path(__file__).parent.as_posix(), name="dark" if t is DARK else "light"))


STYLE = """
QWidget {{ font-size: 13px; }}
QLabel[role="title"] {{ font-size: 26px; font-weight: 600; }}
QLabel[role="heading"] {{ font-size: 16px; font-weight: 600; }}
QLabel[role="quiet"] {{ color: {quiet}; }}
QLabel[role="problem"] {{ color: {problem}; }}
QLabel[role="note"] {{ color: {note}; }}
QPushButton {{ background: {surface}; color: {ink}; border: 1px solid {line}; border-radius: 5px; padding: 7px 14px; }}
QPushButton:hover {{ border-color: {accent}; }}
QPushButton:focus {{ border: 2px solid {accent}; padding: 6px 13px; }}
QPushButton:disabled {{ color: {quiet}; border-color: {line}; }}
QPushButton:checked {{ background: {selected}; border-color: {accent}; }}
QPushButton[role="main"] {{ background: {accent}; color: {on_accent}; border-color: {accent}; font-weight: 600; }}
QPushButton[role="main"]:focus {{ border: 2px solid {ink}; }}
QPushButton[role="main"]:disabled {{ background: {line}; color: {quiet}; border-color: {line}; }}
QPushButton[role="link"] {{ background: transparent; border: none; color: {accent}; padding: 4px 0; text-align: left; }}
QPushButton[role="link"]:hover, QPushButton[role="link"]:focus {{ text-decoration: underline; }}
QPushButton[role="filter"] {{ padding: 4px 10px; }}
QPushButton[role="filter"]:focus {{ padding: 3px 9px; }}
QPushButton[role="filter"][on="true"] {{ background: {selected}; border-color: {accent}; font-weight: 600; }}
QPushButton::menu-indicator {{ image: none; }}
QListWidget#values::item {{ padding: 5px 8px; }}
QListWidget::indicator {{ width: 14px; height: 14px; border: 1px solid {quiet}; border-radius: 3px; background: {surface}; }}
QListWidget::indicator:checked {{ background: {accent}; border-color: {accent}; image: url("{pictures}/tick-{name}.svg"); }}
QMenu {{ background: {surface}; color: {ink}; border: 1px solid {line}; padding: 6px 0; }}
QMenu::item {{ padding: 6px 18px 6px 12px; }}
QMenu::item:disabled {{ color: {quiet}; }}
QMenu::item:selected {{ background: {selected}; }}
QMenu::indicator {{ width: 14px; height: 14px; margin-left: 10px; border: 1px solid {quiet}; border-radius: 3px; background: {surface}; }}
QMenu::indicator:checked {{ background: {accent}; border-color: {accent}; image: url("{pictures}/tick-{name}.svg"); }}
QPushButton[role="tab"] {{ background: transparent; border: none; border-bottom: 3px solid transparent; border-radius: 0;
    padding: 8px 2px 6px 2px; margin-right: 18px; font-size: 15px; color: {quiet}; }}
QPushButton[role="tab"]:checked {{ color: {ink}; font-weight: 600; border-bottom-color: {accent}; }}
QPushButton[role="tab"]:focus {{ color: {accent}; }}
QLineEdit, QComboBox {{ background: {surface}; color: {ink}; border: 1px solid {line}; border-radius: 5px; padding: 6px 9px; min-height: 18px; }}
QLineEdit:focus, QComboBox:focus {{ border-color: {accent}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QTableView, QListView {{ background: {surface}; border: 1px solid {line}; outline: none; selection-background-color: {selected};
    selection-color: {ink}; }}
QTableView::item {{ padding: 0 8px; border: none; border-bottom: 1px solid {ground}; }}
QHeaderView::section {{ background: {surface}; color: {quiet}; border: none; border-bottom: 1px solid {line}; padding: 7px 11px; }}
QSplitter::handle {{ background: {ground}; }}
QProgressBar {{ background: {line}; border: none; border-radius: 3px; height: 6px; max-height: 6px; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 3px; }}
QFrame#drop {{ background: {surface}; border: 2px dashed {slice}; border-radius: 10px; }}
QFrame#drop[over="true"] {{ background: {selected}; border: 2px solid {accent}; }}
QListWidget#sidebar {{ background: {surface}; border: 1px solid {line}; padding: 6px 0; }}
QTextEdit {{ background: {surface}; border: 1px solid {line}; padding: 8px; }}
QFrame#side {{ background: {surface}; border: 1px solid {line}; }}
QFrame#choice {{ background: {surface}; border: 1px solid {line}; border-radius: 6px; }}
QFrame#choice[on="true"] {{ border: 2px solid {accent}; }}
QRadioButton, QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 14px; height: 14px; border: 1px solid {quiet}; background: {surface}; }}
QCheckBox::indicator {{ border-radius: 3px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; image: url("{pictures}/tick-{name}.svg"); }}
QRadioButton::indicator:checked {{ background: {accent}; border-color: {accent}; image: url("{pictures}/dot-{name}.svg"); }}
QCheckBox::indicator:disabled {{ border-color: {line}; }}
QCheckBox::indicator:focus, QRadioButton::indicator:focus {{ border: 2px solid {accent}; }}
QRadioButton[role="choice"] {{ font-size: 15px; font-weight: 600; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {line}; border-radius: 3px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {quiet}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; }}
QToolTip {{ background: {surface}; color: {ink}; border: 1px solid {line}; padding: 4px; }}
"""
