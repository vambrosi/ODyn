"""
The main window: two bars of buttons around the page being shown, a panel of
text under it, a bottom bar, and the worker thread that owns the database.

- **Left bar**: DB views and insertions at the top, the Recorder at the bottom.
- **Right bar**: the day's sessions, each followed by its parts (experiments
  `e1`, `e2`..., and its z-stacks), at the top, and what you can do to them
  at the bottom (add, remove, undo, check, and submit).
- **Bottom panel**: what Check and Submit found, and the `odyn` log.
- **Bottom bar**: what is being hovered or was selected, and the user.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..utils import logger
from . import style
from .cache import cache_folder, cache_size, human_size
from .context import Context
from ..drafts.draft import FOLDER_OF, Draft, drafts_folder
from .forms import WheelGuard
from .guide import Guide
from .pane_qc import QcPane
from .pane_recorder import RecorderPane
from .pane_registry import MicePane, OdorsPane, PanelsPane, UsersPane
from .pane_session import Sessions
from .pane_tables import TablesPane
from .panel import BottomPanel, PanelLogHandler
from .symbols import icon, label_icon
from .worker import DatabaseWorker

# How long a message from the app (not a hovered button) stays on the bar
STATUS_MS = 8000


def line(vertical: bool) -> QFrame:
    """A 1 px division in the window's line color (see `style`)."""
    frame = QFrame()
    frame.setObjectName("line")

    if vertical:
        frame.setFixedWidth(1)
    else:
        frame.setFixedHeight(1)

    return frame


class PageStack(QStackedWidget):
    """
    The middle's pages, each in a scroll area, so the bottom panel can take any
    height and the page above it scrolls. Sized by the page showing, not by
    the tallest of them (a plain stack would keep every page as tall as the
    tallest page needs).

    `addWidget`, `currentWidget` and `setCurrentWidget` take and give the
    pages themselves, not their scroll areas.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._areas: dict[QWidget, QScrollArea] = {}
        self.currentChanged.connect(lambda _: self.updateGeometry())

    def addWidget(self, page: QWidget) -> int:  # noqa: N802 (Qt's name)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(page)
        self._areas[page] = area

        return super().addWidget(area)

    def currentWidget(self) -> None | QWidget:  # noqa: N802 (Qt's name)
        area = super().currentWidget()

        return area.widget() if isinstance(area, QScrollArea) else area

    def setCurrentWidget(self, page: QWidget) -> None:  # noqa: N802 (Qt's name)
        super().setCurrentWidget(self._areas.get(page, page))

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt's name)
        area = super().currentWidget()

        return area.minimumSizeHint() if area is not None else super().minimumSizeHint()

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt's name)
        area = super().currentWidget()

        return area.sizeHint() if area is not None else super().sizeHint()


class MainWindow(QMainWindow):
    """
    The app.

    Built only once the worker has opened the database (`opened`), so every
    pane's first load finds it there. `worker.start()` is the caller's job,
    which is what lets a test build the window around a worker on a
    temporary database.

    What the middle shows is `view`: `"page"` for a left-bar page, or
    `"session"` / `"part"` for the selected draft (`context.draft`) and
    part (`context.part`: an experiment or the z-stacks), which the right
    bar highlights.
    """

    def __init__(
        self,
        worker: DatabaseWorker,
        drafts: None | Path = None,
        recorder_source=None,
        recorder_camera=None,
    ):
        super().__init__()
        style.apply()
        self.setStyleSheet(style.window_stylesheet())
        self.worker = worker
        self.context = Context(worker, worker.main_folder, drafts or drafts_folder())

        # Scrolling a form never changes a value under the pointer
        self.wheel_guard = WheelGuard(self)
        QApplication.instance().installEventFilter(self.wheel_guard)
        self.context.window = self
        self.setWindowTitle(
            f"ODyn - {worker.main_folder} ({worker.project or 'default'})"
        )
        self.resize(1300, 850)
        self.view = "page"

        # The middle: the pages over the bottom panel
        self.pages = PageStack()
        middle = QSplitter(Qt.Orientation.Vertical)
        middle.setObjectName("middle")
        middle.setHandleWidth(5)
        middle.setChildrenCollapsible(False)
        middle.addWidget(self.pages)
        self.panel = BottomPanel(middle)
        middle.addWidget(self.panel)
        middle.setStretchFactor(0, 1)
        middle.setStretchFactor(1, 0)

        # One row, edge to edge: bar | line | middle | line | bar. The bars
        # carry their own margins, so the lines run the full height.
        central = QWidget()
        self.row = QHBoxLayout(central)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(0)
        self.setCentralWidget(central)

        self.group = QActionGroup(self)
        self.group.setExclusionPolicy(QActionGroup.ExclusionPolicy.ExclusiveOptional)

        self.users = UsersPane(self.context)
        self.mice = MicePane(self.context)
        self.odors = OdorsPane(self.context)
        self.panels = PanelsPane(self.context)
        self.tables = TablesPane(self.context)
        self.qc = QcPane(self.context)
        self.recorder = RecorderPane(
            self.context, source=recorder_source, camera=recorder_camera
        )
        self.sessions = Sessions(self.context)
        self.context.live_draft = lambda path: next(
            (d for d in self.sessions.drafts if d.path == Path(path)), None
        )
        self.pages.addWidget(self.sessions.session_page)
        self.pages.addWidget(self.sessions.part_page)
        self.pages.addWidget(self.sessions.no_session_page)

        # Left: registries and browsing
        self.left = self._bar("Pages")
        self.row.addWidget(line(vertical=True))
        self.row.addWidget(middle, 1)
        self.row.addWidget(line(vertical=True))
        self.page_actions: dict[QWidget, QAction] = {}

        for entry in (
            ("users", "Users", self.users),
            None,
            ("mice", "Mice", self.mice),
            ("odors", "Odors", self.odors),
            ("panels", "Panels", self.panels),
            ("tables", "Tables", self.tables),
            None,
            ("qc", "Quality Control", self.qc),
        ):
            if entry is None:
                self.left.addSeparator()
            else:
                key, title, pane = entry
                self._page_action(self.left, key, title, pane)

        # Right: the day's sessions (rebuilt as they change), the day's
        # actions at the foot
        self.right = self._bar("Today")
        self.today_foot = self._foot(self.right)
        self.today: dict[tuple[int, None | str], QAction] = {}
        self.today_extras: list[QAction] = []

        self.commands: list[QAction] = []

        for entry in (
            ("add-session", "Add session", self._add_session),
            ("add-experiment", "Add experiment", self.sessions.add_experiment),
            ("add-zstacks", "Add z-stacks", self.sessions.add_zstacks),
            ("recorder", "Record the selected experiment", self.recorder),
            None,
            ("undo", "Nothing to undo", self._undo),
            ("remove", "Nothing selected to remove", self._remove),
            ("check-session", "Check session", self.sessions.check),
            ("submit-session", "Submit session", self.sessions.submit),
        ):
            if entry is None:
                self.right.addSeparator()
                continue

            key, tip, action = entry

            if isinstance(action, QWidget):  # a page, like the left bar's
                self.commands.append(self._page_action(self.right, key, tip, action))
                continue

            command = self._command(self.right, icon(key), tip)
            command.triggered.connect(lambda _=False, a=action: a())
            self.commands.append(command)

            if key == "undo":
                self.undo_action = command
            elif key == "remove":
                self.remove_action = command

        # Bottom: what is hovered or said on the left, the user on the right,
        # both the same distance from their edge (the boxes' margins are in
        # `style`). The left text is a label (see `event`) because Qt's own
        # status message would sit too close to the edge.
        bar = self.statusBar()
        bar.setSizeGripEnabled(False)
        self.tip = QLabel()
        self.tip.setObjectName("tip")
        bar.addWidget(self.tip)
        self.tip.hide()
        # A database this computer cannot write: said once, and kept in view,
        # first of the widgets at the right
        self.read_only_label = QLabel("Read-only database")
        self.read_only_label.setStyleSheet(style.text_style("warning"))
        self.read_only_label.setToolTip(worker.read_only)
        self.read_only_label.setVisible(bool(worker.read_only))
        bar.addPermanentWidget(self.read_only_label)
        self.selection = QLabel()
        self.selection.setObjectName("selection")
        bar.addPermanentWidget(self.selection)
        self.cache_label = ClickLabel()
        self.cache_label.setContentsMargins(16, 0, 0, 0)
        self.cache_label.setStatusTip(
            "Tests downloaded to this computer (QC page); click to open the folder"
        )
        self.cache_label.clicked.connect(self._open_cache)
        bar.addPermanentWidget(self.cache_label)
        self.context.cache_changed.connect(self._show_cache)
        self._show_cache()
        self.user_label = QLabel()
        self.user_label.setContentsMargins(16, 0, style.STATUS_INSET_PX, 0)
        bar.addPermanentWidget(self.user_label)

        if worker.read_only:
            self.context.report(
                "Read-only database",
                f"This computer cannot write to {worker.db.path} "
                f"({worker.read_only}), so nothing done here can be saved: "
                "picks, annotations and submissions fail. The lab's group needs "
                "write access to the file (on the cluster: chmod g+w on it)",
            )
        self._tip_timer = QTimer(self)
        self._tip_timer.setSingleShot(True)
        self._tip_timer.timeout.connect(lambda: self._set_tip(""))

        # The odyn log goes to the panel's Log tab
        self.log_handler = PanelLogHandler()
        self.log_handler.setLevel(logging.INFO)
        self.log_handler.signal.line.connect(self.panel.append_log)
        logger.addHandler(self.log_handler)

        self.context.status.connect(self.say)
        self.context.user_changed.connect(self._show_user)
        self.context.selection_changed.connect(self._follow)
        self.context.draft_changed.connect(self._rebuild_today)
        self.sessions.listed.connect(self._rebuild_today)

        # (a submit can leave the stack pointing at a draft that moved away)
        self.sessions.removals_changed.connect(self._refresh_undo)
        self.sessions.listed.connect(self._refresh_undo)
        self.sessions.reported.connect(lambda text: self.panel.show_text("Check", text))
        self.qc.restored.connect(self._restored)
        self.sessions.part_added.connect(
            lambda name: self.open_part(self.context.draft, name)
        )

        # Picking a name is the first thing to do; the day's work comes next
        self.users.picked.connect(lambda _: self._after_login())

        # With no session selected, arrows explain the bars' buttons. Undo and
        # Remove say what they do in general, not their current state.
        self.guide = Guide(
            central,
            lambda: [
                (
                    self.left,
                    [a for p, a in self.page_actions.items() if p is not self.recorder],
                    {},
                ),
                (
                    self.right,
                    self.commands,
                    {
                        self.undo_action: "Undo the last remove",
                        self.remove_action: "Remove the selected session, experiment or z-stacks",
                    },
                ),
            ],
            keep_clear=self.sessions.no_session_page.message,
        )
        self.pages.currentChanged.connect(
            lambda: self.guide.set_active(
                self.pages.currentWidget() is self.sessions.no_session_page
            )
        )

        self._show_user(self.context.user)
        self._rebuild_today()
        self._refresh_undo()
        self.show_page(self.users)

    # ----------------------------------------------------------------- #
    # What the middle section shows
    # ----------------------------------------------------------------- #

    def show_page(self, pane: QWidget) -> None:
        """Show a left-bar page."""
        self.view = "page"
        self.pages.setCurrentWidget(pane)
        self.page_actions[pane].setChecked(True)

    @property
    def selected(self) -> None | str:
        """
        What Remove would remove, as written in the bottom bar: the last thing
        opened on the right bar (None once it is removed). Kept in the context,
        since the recorder records the part only when it is this.
        """
        return self.context.focus

    @selected.setter
    def selected(self, value: None | str) -> None:
        self.context.focus = value
        self.recorder.follow()

    def _restored(self, path) -> None:
        """A draft taken back from the cluster: list it and open it."""
        self.sessions.reload_drafts()
        self.open_session(self.context.live_draft(path))

    def open_session(self, draft: None | Draft) -> None:
        """Select `draft` and show its session page."""
        keep = self.context.part if draft is self.context.draft else None
        self.context.select(draft, keep)
        self.view = "session"
        self.selected = None if draft is None else "session"
        self._show_session_page()
        self._highlight()

    def open_part(self, draft: None | Draft, name: str) -> None:
        """Select part `name` of `draft` and show its page."""
        self.context.select(draft, name)
        self.view = "part"
        self.selected = "part"
        self.pages.setCurrentWidget(self.sessions.part_page)
        self._highlight()

    def _add_session(self) -> None:
        self.open_session(self.sessions.new())

    def _undo(self) -> None:
        """Bring back the latest removal and show it."""
        restored = self.sessions.undo()

        if restored is None:
            return

        draft, part = restored

        if part is None:
            self.open_session(draft)
        else:
            self.open_part(draft, part)

    def _remove(self) -> None:
        """
        Remove the selected part (its session is shown next) or session
        (nothing is selected next), so a double click removes only one.
        """
        draft = self.context.draft

        if self.selected == "part":
            self.sessions.remove_part(self.context.part)
            self.open_session(draft)
        elif self.selected == "session":
            self.sessions.remove()
            self.open_session(None)

    def _show_selection(self) -> None:
        """The selected session or part on the bottom bar and on Remove."""
        draft, part = self.context.draft, self.context.part

        if self.selected is None or draft is None:
            name = what = None
        elif self.selected == "part" and part is not None:
            name, what = f"{draft.where}/{part}", draft.describe(part)
        else:
            name, what = draft.where, f"session {draft.where}"

        self.selection.setText(name or "")
        self.selection.setVisible(name is not None)
        tip = "Nothing selected to remove" if what is None else f"Remove {what}"
        self.remove_action.setEnabled(name is not None)
        self.remove_action.setToolTip(tip)
        self.remove_action.setStatusTip(tip)

    def _refresh_undo(self) -> None:
        """Gray the Undo button out when nothing can be undone."""
        tip = self.sessions.next_undo()
        self.undo_action.setEnabled(tip is not None)
        self.undo_action.setToolTip(tip or "Nothing to undo")
        self.undo_action.setStatusTip(tip or "Nothing to undo")

    def _after_login(self) -> None:
        # With no session yet, the empty page says where to add one
        self.open_session(self.sessions.current)

    def _follow(self) -> None:
        """
        The selection moved (a part was removed, say): a part's
        page follows it, or falls back to its session.
        """
        if self.context.draft is None:
            self.selected = None
        elif self.selected == "part" and self.context.part is None:
            self.selected = "session"

        if self.view == "part" and self.selected != "part":
            self.view = "session"

        if self.view == "session":
            self._show_session_page()

        self._highlight()

    def _show_session_page(self) -> None:
        """The selected session's page (or a page with a prompt)."""
        self.pages.setCurrentWidget(
            self.sessions.session_page
            if self.context.draft is not None
            else self.sessions.no_session_page
        )

    def _highlight(self) -> None:
        """Check the button of what the middle shows; name the selection."""
        self._show_selection()

        if self.view == "page":
            return

        key = (
            id(self.context.draft),
            self.context.part if self.view == "part" else None,
        )
        wanted = self.today.get(key)

        if wanted is not None:
            wanted.setChecked(True)
        elif self.group.checkedAction() is not None:
            self.group.checkedAction().setChecked(False)

    # ----------------------------------------------------------------- #
    # The right bar's sessions
    # ----------------------------------------------------------------- #

    def _rebuild_today(self) -> None:
        """One block per draft: the session, then its parts."""
        self._follow()  # a part removed: its page goes first

        for action in [*self.today.values(), *self.today_extras]:
            self.right.removeAction(action)
            self.group.removeAction(action)
            action.deleteLater()

        self.today.clear()
        self.today_extras.clear()

        for position, draft in enumerate(self.sessions.drafts):
            if position:
                separator = QAction(self)
                separator.setSeparator(True)
                self.right.insertAction(self.today_foot, separator)
                self.today_extras.append(separator)

            session = self._today_action(
                label_icon(self.sessions.label(draft)),
                draft.where,
                lambda _=False, d=draft: self.open_session(d),
            )
            self.today[(id(draft), None)] = session

            for entry in draft.parts:
                name = str(entry["name"])
                self.today[(id(draft), name)] = self._today_action(
                    # Experiments by their name; the z-stacks by a picture
                    icon(name) if entry.get("kind") in FOLDER_OF else label_icon(name),
                    f"{draft.where}/{name}",
                    lambda _=False, d=draft, n=name: self.open_part(d, n),
                )

        self._highlight()

    def _today_action(self, symbol: QIcon, tip: str, opened) -> QAction:
        action = QAction(symbol, "", self)
        action.setToolTip(tip)
        action.setStatusTip(tip)
        action.setCheckable(True)
        action.triggered.connect(opened)
        self.group.addAction(action)
        self.right.insertAction(self.today_foot, action)
        self._shape(self.right, action)

        return action

    # ----------------------------------------------------------------- #
    # Building the bars
    # ----------------------------------------------------------------- #

    def _bar(self, name: str) -> QToolBar:
        """A vertical bar of icons in its own margins, added to the row."""
        bar = QToolBar(name)
        bar.setOrientation(Qt.Orientation.Vertical)
        bar.setMovable(False)
        bar.setIconSize(QSize(style.BAR_ICON_PX, style.BAR_ICON_PX))
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        holder = QWidget()
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(*style.BAR_MARGINS)
        holder_layout.addWidget(bar)
        self.row.addWidget(holder)

        return bar

    def _foot(self, bar: QToolBar) -> QAction:
        """Push what follows to the bottom of the bar, under a separator."""
        filler = QWidget()
        filler.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        foot = bar.addWidget(filler)
        bar.addSeparator()

        return foot

    def _page_action(
        self, bar: QToolBar, key: str, title: str, pane: QWidget
    ) -> QAction:
        self.pages.addWidget(pane)
        action = QAction(icon(key), "", self)
        action.setToolTip(title)
        action.setStatusTip(title)
        action.setCheckable(True)
        action.triggered.connect(lambda: self.show_page(pane))
        self.group.addAction(action)
        bar.addAction(action)
        self._shape(bar, action)
        self.page_actions[pane] = action

        return action

    def _command(self, bar: QToolBar, symbol: QIcon, tip: str) -> QAction:
        """A plain (not checkable) bar button."""
        action = QAction(symbol, "", self)
        action.setToolTip(tip)
        action.setStatusTip(tip)
        bar.addAction(action)
        self._shape(bar, action)

        return action

    def _shape(self, bar: QToolBar, action: QAction) -> None:
        button = bar.widgetForAction(action)

        if isinstance(button, QToolButton):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    # ----------------------------------------------------------------- #
    # The bottom bar
    # ----------------------------------------------------------------- #

    def say(self, text: str) -> None:
        """A message from the app, on the bottom bar for a few seconds."""
        self._set_tip(text)
        self._tip_timer.start(STATUS_MS)

    def _set_tip(self, text: str) -> None:
        """The bottom bar's left box, hidden when there is nothing to say."""
        self.tip.setText(text)
        self.tip.setVisible(bool(text))

    def event(self, event: QEvent) -> bool:
        """What a hovered button does goes to the bottom bar's left label."""
        if event.type() == QEvent.Type.StatusTip:
            self._tip_timer.stop()
            self._set_tip(event.tip())
            return True

        return super().event(event)

    def _show_user(self, user: None | str) -> None:
        self.user_label.setText(f"user: {user}" if user else "no user picked")

    def _show_cache(self) -> None:
        size = cache_size(self.context.cache_base)
        self.cache_label.setText(f"Local cache: {human_size(size)}")

    def _open_cache(self) -> None:
        folder = cache_folder(self.context.cache_base)
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if self.recorder.active:
            answer = QMessageBox.question(
                self,
                "Recording",
                "A recording is running.\nStop it and close?",
            )

            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

            self.recorder.close_down()

        if self.context.converting:
            answer = QMessageBox.question(
                self,
                "Camera",
                "Camera videos are being written. Close anyway?\n"
                "(Submitting later will finish them.)",
            )

            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        if self.recorder.copier.running:
            answer = QMessageBox.question(
                self,
                "Copying",
                "A recording is being copied. Close anyway?\n"
                "(Submitting later will try to copy it again.)",
            )

            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        self.recorder.close_camera()
        self.qc.close_down()
        logger.removeHandler(self.log_handler)
        self.worker.stop()
        event.accept()


class ClickLabel(QLabel):
    """A label that can be clicked, for the status bar."""

    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

        super().mousePressEvent(event)


def open_window(
    main_folder: str | Path,
    project: None | str = None,
    user: None | str = None,
    can_create: bool = False,
    drafts: None | Path = None,
    recorder_source=None,
    recorder_camera=None,
) -> tuple[QApplication, DatabaseWorker, "list[MainWindow]"]:
    """
    Start the worker and, once the database is open, show the window.

    Returns the application, the worker and a one-element list the window is
    put in when it appears (empty until then), so a caller can wait on it.
    """
    app = QApplication.instance() or QApplication([])
    app.setApplicationName(APP_NAME)
    _set_app_icon(app)
    worker = DatabaseWorker(main_folder, project, user=user, can_create=can_create)
    windows: list[MainWindow] = []

    def opened():
        window = MainWindow(
            worker,
            drafts=drafts,
            recorder_source=recorder_source,
            recorder_camera=recorder_camera,
        )
        windows.append(window)
        window.show()

        # Restarted after an update (see `update`)
        from .update import notices

        updated, note = notices()

        if updated:
            window.say(updated)

        if note:
            window.context.report("ODyn updated", note)

    def failed(message: str):
        QMessageBox.critical(None, "ODyn", f"Could not open the database:\n{message}")
        app.quit()

    worker.opened.connect(opened)
    worker.open_failed.connect(failed)
    worker.start()

    return app, worker, windows


APP_NAME = "ODyn"
APP_ICON = Path(__file__).parent / "assets" / "odyn.png"


def _set_app_icon(app: QApplication) -> None:
    """The app's own icon on its windows (and, on Windows, its taskbar button)."""
    if APP_ICON.exists():
        app.setWindowIcon(QIcon(str(APP_ICON)))

    if sys.platform == "win32":
        # Otherwise Windows groups the window under python.exe's icon
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("odyn.app")
        except (AttributeError, OSError):
            pass
