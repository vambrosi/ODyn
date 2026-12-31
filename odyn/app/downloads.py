"""
Downloading the files of experiments to this computer (`cache`), off the main
thread, and the line that says how far it is.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QElapsedTimer, QThread, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QWidget

from . import cache
from .offers import Offer, Offers

# How often a download says how far it is (ms), and what it says when stopped
REPORT_MS = 250
CANCELLED = "cancelled"


class Downloads(QThread):
    """
    Downloads experiments' files one after the other, off the database thread
    (a share can be slow). `progress(done, total, text)` tells the bytes
    copied of all to copy and, in words, which experiment, how fast and how
    long is left; `done` how many experiments were downloaded and, if it
    stopped early, why ("cancelled" when asked to stop).
    """

    progress = Signal(object, object, str)  # bytes: can pass 2 GB
    done = Signal(int, str)

    def __init__(
        self,
        main_folder: Path,
        experiments: list[tuple[str, list[Path]]],
        base: Path,
    ):
        super().__init__()
        self.main_folder = main_folder
        self.experiments = experiments  # (what to call it, its folders)
        self.base = base

    def run(self) -> None:
        count = len(self.experiments)
        clock = QElapsedTimer()
        clock.start()
        last = -REPORT_MS

        try:
            total = sum(
                path.stat().st_size
                for _, folders in self.experiments
                for folder in folders
                for path in cache.pending(self.main_folder, folder, self.base)
            )
        except OSError as error:
            self.done.emit(0, str(error))
            return

        done = 0

        for index, (label, folders) in enumerate(self.experiments):
            where = f"{label} ({index + 1} of {count})" if count > 1 else label

            def copied(_name: str, size: int) -> None:
                nonlocal done, last

                if self.isInterruptionRequested():
                    raise InterruptedError(CANCELLED)

                done += size
                now = clock.elapsed()

                if now - last >= REPORT_MS:
                    last = now
                    self.progress.emit(
                        done, total, progress_line(where, done, total, now)
                    )

            try:
                copied("", 0)

                for folder in folders:
                    cache.download(self.main_folder, folder, self.base, progress=copied)
            except (OSError, InterruptedError) as error:
                self.done.emit(
                    index, CANCELLED if str(error) == CANCELLED else f"{label}: {error}"
                )
                return

        self.done.emit(count, "")


def progress_line(where: str, done: int, total: int, elapsed_ms: float) -> str:
    """`Downloading e1: 120 MB of 560 MB, 12 MB/s, about 40 s left`."""
    line = f"Downloading {where}: {cache.human_size(done)} of {cache.human_size(total)}"
    seconds = elapsed_ms / 1000

    if done and seconds >= 1:
        rate = done / seconds
        left = (total - done) / rate
        line += f", {cache.human_size(rate)}/s, about {_duration(left)} left"

    return line


def _duration(seconds: float) -> str:
    """`40 s`, `3 min`, `1 h 20 min`."""
    if seconds < 60:
        return f"{max(1, round(seconds))} s"

    if seconds < 3600:
        return f"{round(seconds / 60)} min"

    hours, minutes = divmod(round(seconds / 60), 60)

    return f"{hours} h {minutes} min"


class DownloadLine(QWidget):
    """
    How far a download is, with a button to `stop` it. It shows while there is
    one, from `show_progress` until it is hidden.
    """

    def __init__(self, stop: Callable[[], None], parent=None):
        super().__init__(parent)
        self.stop = stop
        self.text = QLabel()
        self.text.setMinimumWidth(1)  # cut in a narrow window, not widening it
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(120)
        self.cancel = Offers()
        tip = "Stop the download (what was copied stays)"
        self.cancel.show_offers([Offer("closed", tip, self._stop, "Cancel")])
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 0, 0, 0)

        for widget in (self.text, self.bar, self.cancel):
            row.addWidget(widget)

        self.hide()

    def show_progress(self, done: int, text: str) -> None:
        """How far it is, of 1000 and in words."""
        self.bar.setValue(done)
        self.text.setText(text)
        self.show()

    def _stop(self) -> None:
        self.stop()
        self.text.setText("Stopping the download...")
