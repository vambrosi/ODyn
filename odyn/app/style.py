"""
The one stylesheet the app uses: flat, rounded controls with some room
around their text, and a highlight when the mouse is over a button.

Colors come from the palette (`palette(...)`), so the look follows the
system's light or dark theme instead of fighting it.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QLabel, QStyle

RADIUS = 6

# Text sizes: the bottom panel (its tab buttons and its output), and the name of
# a page or of what is at its side
PANEL_FONT_PT = 13
TITLE_PX = 15

# How far the texts of the bottom bar are from the sides of the window
STATUS_INSET_PX = 14

# The icons in the side bars, and the room around the buttons: the foot is
# larger so the last button does not sit on the bottom bar's line
BAR_ICON_PX = 28
BAR_MARGINS = (6, 8, 6, 14)

# How wide a registry page's form (Mice, Odors, Panels) opens, and the least
# it can be dragged to: wide enough for each page's widest row
FORM_PX = 580

# The gap between a form's rows, set rather than left to the platform's style
# so rows built from several widgets (a mouse's lines) are the same size
ROW_SPACING_PX = 6

# A field with the usual text is this tall, with this room above and below the
# text, and this far from its name
FIELD_PX = 32
FIELD_PADDING_PX = 6
LABEL_GAP_PX = 10

# The height of a line in a text of several, over that of its letters
LINE_HEIGHT = 125

# The rows of a table, and the room at both sides of the text of a cell
TABLE_ROW_PX = 33
CELL_PADDING_PX = 8

# The room around what is at the side of a table (a form, a card), and between
# its sections
SIDE_MARGINS = (16, 12, 16, 12)
SECTIONS_PX = 14

# The gap between the buttons at the bottom of a form
BUTTON_SPACING_PX = 8

# The session and part pages stop growing at this width and are
# centered in what is left. The gap between the two columns of a part
PAGE_MAX_PX = 1000
COLUMNS_PX = 24

# What a dropdown needs besides its text: the padding on both sides, the
# drop-down arrow's width, the border, and a little air (see STYLESHEET)
COMBO_EXTRA_PX = 2 * 8 + 24 + 2 + 12

# Styling a control's frame makes Qt drop the native arrows, so they are
# drawn from these (a mid gray that reads on light and dark backgrounds)
ICONS = Path(__file__).parent / "icons"
DOWN = (ICONS / "arrow-down.svg").as_posix()
UP = (ICONS / "arrow-up.svg").as_posix()

STYLESHEET = f"""
QPushButton {{
    background: palette(button);
    color: palette(button-text);
    border: 1px solid palette(mid);
    border-radius: {RADIUS}px;
    padding: 7px 12px;
}}
QPushButton:hover {{
    background: palette(midlight);
    border-color: palette(highlight);
}}
QPushButton:pressed {{
    background: palette(mid);
}}
QPushButton:checked {{
    background: palette(highlight);
    color: palette(highlighted-text);
    border-color: palette(highlight);
}}
QPushButton:disabled {{
    color: palette(mid);
    border-color: palette(midlight);
}}

/* Drawn here rather than natively: macOS draws its slider at the top of
   the control, off the middle of the row it is in */
QSlider::groove:horizontal {{
    height: 4px;
    border-radius: 2px;
    background: palette(mid);
}}
QSlider::sub-page:horizontal {{
    height: 4px;
    border-radius: 2px;
    background: palette(highlight);
}}
QSlider::handle:horizontal {{
    width: 16px;
    margin: -7px 0px;
    border-radius: 9px;
    background: palette(light);
    border: 1px solid palette(mid);
}}
QSlider::sub-page:horizontal:disabled {{
    background: palette(mid);
}}

QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: palette(base);
    color: palette(text);
    border: 1px solid palette(mid);
    border-radius: {RADIUS}px;
    padding: {FIELD_PADDING_PX}px 8px;
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QComboBox:focus,
QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: palette(highlight);
}}
QSpinBox, QDoubleSpinBox {{
    padding: {FIELD_PADDING_PX - 1}px 8px; /* Qt gives these some of its own */
}}
QLineEdit#shown {{
    background: transparent;
    border-color: transparent;
}}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    /* locked, not faded: the text reads as well as anywhere, the box is
       the window's color instead of the fields' (lighter in dark mode,
       darker in light mode) */
    color: palette(text);
    background: palette(window);
}}
QLineEdit#locked, QPlainTextEdit#locked {{
    /* read-only, looking like a locked field, but its text can be copied */
    background: palette(window);
}}
QComboBox#choice {{
    /* picks how a page shows, so it looks as a button */
    background: palette(button);
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: center right;
    border: none;
    width: 24px;
}}
QComboBox::down-arrow {{
    image: url("{DOWN}");
    width: 10px;
    height: 6px;
}}
QComboBox QAbstractItemView {{
    border: 1px solid palette(mid);
    border-radius: {RADIUS}px;
    selection-background-color: palette(highlight);
}}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: padding;
    border: none;
    width: 18px;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-position: top right;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-position: bottom right;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url("{UP}");
    width: 10px;
    height: 6px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url("{DOWN}");
    width: 10px;
    height: 6px;
}}

QListWidget, QTableView, QTreeView, QScrollArea, QGroupBox {{
    border: 1px solid palette(mid);
    border-radius: {RADIUS}px;
}}
QTableView#registryTable, QTreeView#registryTable, QScrollArea#registryForm {{
    /* edge to edge: the bars' and the divider's lines frame them */
    border: none;
}}

QLabel#title {{
    font-size: {TITLE_PX}px;
    font-weight: 600;
}}
QLabel#path {{
    font-size: {TITLE_PX}px;
}}
QLabel#heading {{
    font-weight: 600;
}}
QPushButton#small {{
    padding: 5px 10px;
}}
QPushButton#icon {{
    padding: 4px;
}}
QPushButton::menu-indicator {{
    image: none;
    width: 0px;
}}
"""


# Text colors that are not the palette's: what the app computed, what is
# wrong, what is worth a look. Two sets, since the dark theme needs paler ones
TEXT_COLORS = {
    "light": {
        "computed": "#555555",
        "error": "#b00020",
        "warning": "#8a6d00",
        "ok": "#1b7f3a",
        "info": "#1f5fbf",
    },
    "dark": {
        "computed": "#b8b8b8",
        "error": "#ff8a80",
        "warning": "#ffd54f",
        "ok": "#81c995",
        "info": "#8ab4f8",
    },
}


def is_dark() -> bool:
    """Whether the application palette is a dark theme."""
    app = QApplication.instance()

    if app is None:
        return False

    return app.palette().window().color().lightness() < 128


def heading(text: str = "", name: str = "heading") -> QLabel:
    """The name of a section, or of all that is at a side (`"title"`)."""
    label = QLabel(text)
    label.setObjectName(name)

    return label


def required_label(text: str, required: bool = True) -> QLabel:
    """A form label. (Required fields use the error color.)"""
    label = QLabel(text)

    if required:
        label.setStyleSheet(text_style("error"))
        label.setToolTip("Required")

    return label


def text_color(kind: str) -> QColor:
    """The color of `computed`, `error`, `warning`, `ok` or `info` text."""
    return QColor(TEXT_COLORS["dark" if is_dark() else "light"][kind])


def text_style(kind: str) -> str:
    """The same color (see `text_color`), as a stylesheet."""
    return f"color: {text_color(kind).name()};"


def apply(app: None | QApplication = None) -> None:
    """Put the stylesheet on the application (once is enough)."""
    app = app or QApplication.instance()

    if app is not None and app.styleSheet() != STYLESHEET:
        app.setStyleSheet(STYLESHEET)


def mix(color: QColor, other: QColor, amount: float) -> QColor:
    """`color` moved `amount` of the way to `other`."""
    return QColor(
        *(
            round(x + (y - x) * amount)
            for x, y in zip(color.getRgb()[:3], other.getRgb()[:3])
        )
    )


def window_colors() -> dict[str, str]:
    """
    The window's own colors, from the palette so light and dark both work.

    `line` is every division (beside the bars, above the bottom panel, above
    the bottom bar), and `rule` the lighter one between the rows of a table;
    `band` is the background of a heading among those; `soft` is that of the
    bottom panel's open tab, and `dim` the text of the others.
    """
    palette = QApplication.palette()
    window = palette.color(QPalette.ColorRole.Window)
    text = palette.color(QPalette.ColorRole.WindowText)
    base = palette.color(QPalette.ColorRole.Base)

    return {
        "line": window.darker(165 if is_dark() else 118).name(),
        "rule": mix(base, text, 0.12).name(),
        "band": mix(base, text, 0.045).name(),
        "soft": mix(window, text, 0.12).name(),
        "dim": mix(text, window, 0.35).name(),
    }


def window_stylesheet() -> str:
    """
    What the main window adds to `STYLESHEET`: square frames and plain
    division lines everywhere; only buttons and input fields are rounded.
    """
    c = window_colors()
    # What Qt leaves at both sides of the text of a cell: more on a Mac
    metric = QStyle.PixelMetric.PM_FocusFrameHMargin
    own = QApplication.style().pixelMetric(metric) + 1

    return f"""
QScrollArea {{
    border: none;
}}
QListWidget, QTableView, QTreeView {{
    border-radius: 0px;
}}
QTableView, QTreeView {{
    outline: none; /* no frame around the cell clicked */
}}
QTableView::item, QTreeView::item {{
    border: none;
    border-bottom: 1px solid {c['rule']};
    padding: 0px {CELL_PADDING_PX - own}px;
}}
QTableView::item:selected, QTreeView::item:selected {{
    background: palette(highlight);
    color: palette(highlighted-text);
}}
QHeaderView, QHeaderView::section {{
    background: palette(window);
    border: none;
    font-weight: 600;
}}
QHeaderView::section {{
    border-bottom: 1px solid {c['line']};
    padding: 6px {CELL_PADDING_PX}px;
}}
QHeaderView#frozen {{
    /* over the names of the other columns, with a line between them */
    border-right: 1px solid {c['line']};
}}
QHeaderView::up-arrow, QHeaderView::down-arrow {{
    image: url("{UP}");
    width: 10px;
    height: 6px;
    subcontrol-position: center right;
    right: 6px;
}}
QHeaderView::down-arrow {{
    image: url("{DOWN}");
}}
QGroupBox {{
    /* a section of a page: a line, its name, and what is in it */
    border: none;
    border-top: 1px solid {c['line']};
    border-radius: 0px;
    margin-top: 8px;
    padding-top: 34px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: border;
    subcontrol-position: top left;
    top: 10px;
    left: -2px; /* what Qt puts before the name */
}}
QGroupBox::title:checked, QGroupBox::title:unchecked {{
    left: 0px; /* but not before a box to check */
}}
QGroupBox#first, QGroupBox#column {{
    /* named as the page is, and as what is beside it */
    border-top: none;
    margin-top: 0px;
}}
QGroupBox#first {{
    padding-top: 40px;
    font-size: {TITLE_PX}px;
}}
QFrame#box {{
    background: palette(base);
    border: 1px solid {c['rule']};
    border-radius: {RADIUS}px;
}}
QTextEdit#note {{
    background: transparent;
    border: none;
    border-radius: 0px;
    padding: 0px;
}}
QToolButton#flag {{
    background: transparent;
    border: none;
    padding: 0px;
}}
QPushButton#link {{
    background: transparent;
    border: none;
    padding: 2px 0px;
    color: {text_color("info").name()};
}}
QPushButton#link:hover {{
    text-decoration: underline;
}}
QFrame#line {{
    background: {c['line']};
    border: none;
}}
QStatusBar {{
    background: palette(window);
    border-top: 1px solid {c['line']};
}}
QStatusBar::item {{
    border: none;
}}
QSplitter#middle::handle:vertical {{
    /* one line at the top of a 5 px handle, so it is easy to grab; the
       rest is the bottom panel's color, open or closed */
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {c['line']}, stop:0.2 {c['line']},
        stop:0.201 palette(base), stop:1 palette(base));
}}
QSplitter#middle[panelOpen="false"]::handle:vertical {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {c['line']}, stop:0.2 {c['line']},
        stop:0.201 palette(window), stop:1 palette(window));
}}
QSplitter#tableAndForm::handle:horizontal,
QSplitter#traces::handle:horizontal {{
    /* one line in the middle of a 5 px handle, so it is easy to grab */
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 palette(window), stop:0.4 palette(window),
        stop:0.41 {c['line']}, stop:0.6 {c['line']},
        stop:0.61 palette(window), stop:1 palette(window));
}}
QSplitter#traces::handle:vertical {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 palette(window), stop:0.4 palette(window),
        stop:0.41 {c['line']}, stop:0.6 {c['line']},
        stop:0.61 palette(window), stop:1 palette(window));
}}
QSplitter#traces::handle:hover, QSplitter#traces::handle:pressed {{
    /* lit up under the mouse, as macOS can stop showing the resize cursor
       once the window is maximized (QTBUG-105998) */
    background: palette(highlight);
}}
QScrollArea#notes {{
    border-left: 1px solid {c['line']};
    border-radius: 0px;
}}
QTabWidget::pane {{
    border: none;
}}
QTabBar {{
    /* drawn the same on every system (macOS would draw its own buttons) */
    qproperty-drawBase: 0;
}}
QTabBar::tab {{
    background: palette(window);
    color: {c['dim']};
    border: 1px solid {c['line']};
    border-bottom: none;
    border-top-left-radius: {RADIUS}px;
    border-top-right-radius: {RADIUS}px;
    padding: 4px 14px;
    margin-right: 2px;
}}
QTabBar::tab:selected {{
    background: palette(base);
    color: palette(text);
}}
QTabBar::tab:hover:!selected {{
    color: palette(text);
}}
QToolBar {{
    background: palette(window);
    border: none;
    spacing: 4px;
}}
QToolBar::separator {{
    background: {c['line']};
}}
QToolBar::separator:vertical {{
    height: 1px;
    margin: 6px 4px;
}}
QToolBar::separator:horizontal {{
    width: 1px;
    margin: 4px 6px;
}}
QToolBar QToolButton {{
    border: 1px solid transparent;
    border-radius: {RADIUS}px;
    padding: 4px;
}}
QToolBar QToolButton:hover {{
    background: palette(midlight);
    border-color: palette(highlight);
}}
QToolBar QToolButton:checked {{
    background: palette(highlight);
    border-color: palette(highlight);
}}
QToolBar QToolButton:checked:disabled {{
    background: transparent;
    border-color: transparent;
}}
QListWidget#offered {{
    /* in a panel with a frame of its own */
    border: none;
    outline: none;
    padding: 4px;
}}
QListWidget#offered::item {{
    border-radius: 4px;
    padding: 4px 6px;
}}
QListWidget#offered::item:hover:!selected {{
    background: {c['band']};
}}
QListWidget#offered::item:selected {{
    background: palette(highlight);
    color: palette(highlighted-text);
}}
QToolBar#filters {{
    spacing: 8px;
}}
QToolBar#filters QToolButton {{
    background: palette(button);
    border-color: palette(highlight);
    padding: 4px 9px;
}}
QToolBar QToolButton#qt_toolbar_ext_button {{
    /* Qt's button for what a short bar has no room for: only 12 px long, so
       with the padding of the others nothing is left of it. Its own arrow is
       black, in the dark too */
    background: transparent;
    border-color: transparent;
    padding: 0px;
    qproperty-icon: url("{DOWN}");
}}
QFrame#card {{
    /* floats over an image or a page */
    background: palette(window);
    border: 1px solid palette(mid);
    border-radius: {RADIUS}px;
}}
QLabel#key {{
    background: palette(base);
    border: 1px solid palette(mid);
    border-radius: 4px;
    padding: 0px 5px;
}}
QLabel#tip {{
    border: 1px solid palette(highlight);
    border-radius: {RADIUS}px;
    padding: 2px 8px;
    margin: 6px 0px 6px {STATUS_INSET_PX - 2}px;
}}
QLabel#selection {{
    background: palette(highlight);
    color: palette(highlighted-text);
    border: 1px solid palette(highlight);
    border-radius: {RADIUS}px;
    padding: 2px 8px;
    margin: 6px 0px;
}}
QWidget#bottomPanel {{
    background: palette(base);
}}
QWidget#bottomPanel[open="false"] {{
    background: palette(window);
}}
QPushButton#panelTab {{
    font-size: {PANEL_FONT_PT}pt;
    background: transparent;
    border: none;
    border-radius: {RADIUS}px;
    padding: 3px 10px;
    color: {c['dim']};
}}
QPushButton#panelTab:hover {{
    color: palette(window-text);
}}
QPushButton#panelTab:checked {{
    background: {c['soft']};
    color: palette(window-text);
}}
QToolButton#panelToggle {{
    border: none;
    border-radius: {RADIUS}px;
    padding: 2px;
}}
QToolButton#panelToggle:hover {{
    background: {c['soft']};
}}
QPlainTextEdit#panelText {{
    background: palette(base);
    color: palette(window-text);
    border: none;
    padding: 0px 6px;
}}
"""
