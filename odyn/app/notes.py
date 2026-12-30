"""
The notes and flags at the side of a QC window: what was written about the
experiments of its group, their sessions and mice, and the group itself.

`read_notes` reads them from the database, as the window opens, and
`NotesPanel` shows them.
"""

from __future__ import annotations

from html import escape
from typing import NamedTuple

import pandas as pd

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QScrollArea, QVBoxLayout, QWidget

from ..utils import show_day
from . import style

PANEL_PX = 280

# One query through the index of the annotations, as over a network the whole
# tables take a hundred times the round trips. The table keeps the older values
# of a key, and SQLite gives the other columns from the row with the MAX.
NOTES_QUERY = """
WITH members AS (
    SELECT group_id, exp_id, exp_path, session_id, session_date, mouse_id
    FROM group_experiments
    JOIN experiments USING (exp_id)
    JOIN sessions USING (session_id)
    WHERE group_id = ?
)
, targets AS (
    SELECT 1 AS place, 'experiment' AS target_type, exp_id AS target_id
        , 'Experiment ' || exp_path AS title
    FROM members
    UNION
    SELECT 2, 'session', session_id
        , 'Session ' || strftime('%Y%m%d', session_date) || '/m' || mouse_id
    FROM members
    UNION
    SELECT 3, 'mouse', mouse_id, 'Mouse m' || mouse_id
    FROM members
    UNION
    SELECT 4, 'group', group_id, 'Group ' || group_id
    FROM members
)
SELECT title, key, value, user, called_at, MAX(annotation_id) AS latest
FROM targets
LEFT JOIN annotations
    ON annotations.target_type = targets.target_type
    AND annotations.target_id = targets.target_id
    AND key IN ('note', 'flag')
LEFT JOIN method_calls USING (method_call_id)
GROUP BY place, targets.target_id, key
HAVING place < 4 OR key IS NOT NULL -- few groups have a note of their own
ORDER BY place, targets.target_id;
"""


class Note(NamedTuple):
    """
    What was written about `title` (an experiment, a session...), last `by`
    whom and when. With `by` empty, nothing was.
    """

    title: str
    by: str
    flagged: bool
    text: str


def read_notes(db, group_id: int) -> list[Note]:
    """The notes about group `group_id`, those of its experiments first."""
    rows = db.from_query(NOTES_QUERY, [group_id])
    notes = []

    for title, about in rows.groupby("title", sort=False):
        # A key cleared has no value, and a flag taken back is 0
        written = {
            row.key: row
            for row in about.itertuples()
            if not pd.isna(row.value) and row.value
        }
        last = max(written.values(), key=lambda row: row.latest, default=None)
        by = "" if last is None else f"{last.user}, {show_day(last.called_at)}"
        text = str(written["note"].value) if "note" in written else ""
        notes.append(Note(title, by, "flag" in written, text))

    return notes


class NotesPanel(QScrollArea):
    """The notes of a group, to read and copy (`shown`, once read)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.shown: None | list[Note] = None
        self.text = QLabel("Not read yet")
        self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(*style.SIDE_MARGINS)
        layout.addWidget(style.heading("Notes", "title"))
        layout.addWidget(self.text)
        layout.addStretch(1)
        self.setObjectName("notes")
        self.setFixedWidth(PANEL_PX)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the arrows are the window's
        self.setWidgetResizable(True)
        self.setWidget(holder)
        self.hide()

    def show_notes(self, notes: list[Note]) -> None:
        """Show `notes`, each under what it is about, who wrote it and when."""
        self.shown = notes
        dim, red = style.text_style("computed"), style.text_style("error")
        # With one experiment, the title of the window says which
        alone = sum(note.title.startswith("Experiment") for note in notes) < 2
        parts = []

        for note in notes:
            title = note.title.split()[0] if alone and "/" in note.title else note.title
            flag = f'&nbsp; <b style="{red}">Flagged</b>' if note.flagged else ""
            parts.append(
                '<table width="100%" cellspacing="0" cellpadding="0" '
                f'style="margin-top: 14px"><tr><td><b>{escape(title)}</b>{flag}</td>'
                f'<td align="right" style="{dim}">{escape(note.by) or "none"}</td>'
                "</tr></table>"
            )

            if note.text:
                text = escape(note.text.strip()).replace("\n", "<br>")
                lines = f"margin: 0; line-height: {style.LINE_HEIGHT}%"
                parts.append(f'<p style="{lines}">{text}</p>')

        self.text.setText("".join(parts))
