"""
What can be done with something, as buttons that change with it.

**USAGE**
```python
buttons = Offers()
buttons.show_offers([Offer("download", "Download 96 MB", fetch, "Download")])
```
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from .symbols import colored_icon

# Among what can be done at the steps of an experiment, what is about its files
# on this computer
FILES = "files"


class Offer(NamedTuple):
    """
    Something to `do`. Its button has the `text`, or the `icon` without one, and
    the bottom bar says the `tip` while the pointer is on it.
    """

    icon: str
    tip: str
    do: Callable[[], None]
    text: str = ""


class Offers(QWidget):
    """A button for each `Offer`. With none, it takes no room."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.offers: Sequence[Offer] = ()
        self.buttons: list[QPushButton] = []
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.hide()

    def show_offers(self, offers: Sequence[Offer]) -> None:
        same = [one._replace(do=None) for one in self.offers] == [
            one._replace(do=None) for one in offers
        ]
        self.offers = offers  # what they do can change without it showing

        if same:
            return

        for button in self.buttons:
            button.hide()
            button.deleteLater()

        self.buttons = [self._button(n, offer) for n, offer in enumerate(offers)]
        self.setVisible(bool(offers))

    def _button(self, n: int, offer: Offer) -> QPushButton:
        button = QPushButton(offer.text)
        button.setObjectName("small" if offer.text else "icon")
        button.setStatusTip(offer.tip)
        button.setAccessibleName(offer.text or offer.tip)
        button.clicked.connect(lambda: self.offers[n].do())

        if not offer.text:
            button.setIcon(colored_icon(offer.icon, "computed"))

        self.layout().addWidget(button)

        return button
