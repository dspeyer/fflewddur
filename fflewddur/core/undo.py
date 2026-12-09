"""Undo/redo as a stack of reversible commands.

Every destructive edit in the app funnels through :class:`ReplaceRegion`, which
swaps a span of frames for a different span and remembers what used to be
there.  Cut, paste, delete, insert-silence and every in-place effect are all
special cases of that one primitive, so undo works for free as features land.
The other is :class:`SetMelody`, for the notes drawn over the analysis, which
are part of the history but not of the file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .document import AudioDocument


class Command:
    """A single reversible edit."""

    label = "Edit"
    #: Whether this edit changes what Save writes.  One that does not is still
    #: undoable, but undoing or redoing it never makes the file dirty.
    dirties = True

    def apply(self, doc: "AudioDocument") -> None:
        raise NotImplementedError

    def revert(self, doc: "AudioDocument") -> None:
        raise NotImplementedError


class ReplaceRegion(Command):
    """Replace frames [start, end) with `new_data`.

    `new_data` may be empty (a deletion) and `start == end` is allowed (an
    insertion).  The displaced audio is captured on first apply.

    Where the selection and cursor end up afterwards depends on what the edit
    did.  An edit that keeps the length (every in-place effect) leaves them
    exactly as they were, so applying an effect to the whole file does not
    suddenly select the whole file.  An edit that changes the length either
    selects what it inserted (`select_result`, for paste-like edits) or drops
    the selection and parks the cursor where the removed audio was.  Undo
    always restores what the user had before the edit.
    """

    def __init__(
        self,
        start: int,
        end: int,
        new_data: np.ndarray,
        label: str = "Edit",
        select_result: bool = False,
    ):
        self.label = label
        self.start = int(start)
        self.end = int(end)
        self.new_data = np.ascontiguousarray(new_data, dtype=np.float32)
        self.select_result = select_result
        self.old_data: np.ndarray | None = None
        self._selection_before: tuple[int, int] | None = None
        self._cursor_before = 0

    @property
    def changes_length(self) -> bool:
        return len(self.new_data) != self.end - self.start

    def apply(self, doc: "AudioDocument") -> None:
        buffer = doc.samples
        if self.old_data is None:
            self.old_data = buffer[self.start : self.end].copy()
        self._selection_before = doc.selection
        self._cursor_before = doc.cursor

        doc._set_samples(
            np.concatenate([buffer[: self.start], self.new_data, buffer[self.end :]])
        )

        stop = self.start + len(self.new_data)
        if self.select_result:
            # Asked for the result to be selected, so select it — a paste that
            # happens to be the same length as what it landed on is still a
            # paste, and should look like one.
            doc.set_selection(self.start, stop)
            doc.cursor = stop
        elif not self.changes_length:
            # An effect applied in place: leave the user's selection alone.
            self._restore_edit_state(doc)
        else:
            doc.clear_selection()
            doc.cursor = self.start

    def revert(self, doc: "AudioDocument") -> None:
        assert self.old_data is not None, "revert() before apply()"
        buffer = doc.samples
        stop = self.start + len(self.new_data)
        doc._set_samples(
            np.concatenate([buffer[: self.start], self.old_data, buffer[stop:]])
        )
        self._restore_edit_state(doc)

    def _restore_edit_state(self, doc: "AudioDocument") -> None:
        if self._selection_before is None:
            doc.clear_selection()
        else:
            doc.set_selection(*self._selection_before)
        doc.cursor = self._cursor_before


class SetMelody(Command):
    """Swap the document's melody for another, `None` included.

    The melody is not saved with the audio, so this never dirties the file:
    a title marked unsaved over a change Save would not keep is a false alarm.
    """

    dirties = False

    def __init__(self, before, after, label: str = "Edit Notes"):
        self.label = label
        self.before = before
        self.after = after

    def apply(self, doc: "AudioDocument") -> None:
        doc._set_melody(self.after)

    def revert(self, doc: "AudioDocument") -> None:
        doc._set_melody(self.before)


class UndoStack:
    """Linear undo history with a save-point marker."""

    def __init__(self, on_changed: Callable[[], None] | None = None):
        self._commands: list[Command] = []
        self._index = 0  # number of commands currently applied
        self._save_index = 0
        self.on_changed = on_changed

    def _changed(self) -> None:
        if self.on_changed is not None:
            self.on_changed()

    @property
    def can_undo(self) -> bool:
        return self._index > 0

    @property
    def can_redo(self) -> bool:
        return self._index < len(self._commands)

    @property
    def undo_label(self) -> str | None:
        return self._commands[self._index - 1].label if self.can_undo else None

    @property
    def redo_label(self) -> str | None:
        return self._commands[self._index].label if self.can_redo else None

    @property
    def is_at_save_point(self) -> bool:
        """True if the audio is what was last saved.

        Not just the index: edits that do not dirty (the melody) may lie
        between here and the save point without the file differing.
        """
        if self._save_index < 0:
            return False
        low, high = sorted((self._index, self._save_index))
        return not any(c.dirties for c in self._commands[low:high])

    def mark_saved(self) -> None:
        self._save_index = self._index
        self._changed()

    def push(self, doc: "AudioDocument", command: Command) -> None:
        """Apply `command` and make it the new history head."""
        command.apply(doc)
        if self._save_index > self._index:
            if any(c.dirties for c in self._commands[self._index : self._save_index]):
                # The saved state now lives on an abandoned branch; it is no
                # longer reachable by undoing, so the document can never be
                # clean again until the next save.
                self._save_index = -1
            else:
                # Only non-dirtying edits were abandoned, so the audio here is
                # still the audio that was saved.
                self._save_index = self._index
        del self._commands[self._index :]
        self._commands.append(command)
        self._index += 1
        self._changed()

    def undo(self, doc: "AudioDocument") -> bool:
        if not self.can_undo:
            return False
        self._index -= 1
        self._commands[self._index].revert(doc)
        self._changed()
        return True

    def redo(self, doc: "AudioDocument") -> bool:
        if not self.can_redo:
            return False
        self._commands[self._index].apply(doc)
        self._index += 1
        self._changed()
        return True

    def clear(self) -> None:
        self._commands.clear()
        self._index = 0
        self._save_index = 0
        self._changed()
