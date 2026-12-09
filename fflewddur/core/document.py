"""The editable audio document.

One document == one tab.  It owns the sample buffer, the edit state the user
manipulates (cursor and selection), and the undo history.  Views subscribe to
its signals rather than polling it.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Callable

import numpy as np
from gi.repository import GObject

from . import audio_io
from .peaks import PeakPyramid
from .undo import ReplaceRegion, SetMelody, UndoStack
from .util import as_float_frames

_untitled_counter = itertools.count(1)


class AudioDocument(GObject.GObject):
    """A sample buffer plus everything the UI needs to know about it."""

    __gsignals__ = {
        # The sample buffer changed: length, contents, or both.
        "data-changed": (GObject.SignalFlags.RUN_FIRST, None, ()),
        # The selected range changed (or was cleared).
        "selection-changed": (GObject.SignalFlags.RUN_FIRST, None, ()),
        # The edit cursor moved.
        "cursor-changed": (GObject.SignalFlags.RUN_FIRST, None, ()),
        # The melody (notes detected, drawn or imported) changed.
        "melody-changed": (GObject.SignalFlags.RUN_FIRST, None, ()),
        # Title, path, dirty flag or undo availability changed.
        "state-changed": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }

    def __init__(
        self,
        samples: np.ndarray,
        samplerate: int,
        path: Path | None = None,
        subtype: str | None = None,
        name: str | None = None,
    ):
        super().__init__()
        self._samples = as_float_frames(samples)
        self.samplerate = int(samplerate)
        self.path = Path(path) if path is not None else None
        self.subtype = subtype
        self._name = name
        self._peaks: PeakPyramid | None = None
        self._revision = 0
        self._cursor = 0
        self._selection: tuple[int, int] | None = None
        self._melody = None
        self.undo_stack = UndoStack(on_changed=self._on_history_changed)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def new_empty(
        cls, samplerate: int = 44100, channels: int = 2, duration: float = 0.0
    ) -> "AudioDocument":
        frames = int(round(duration * samplerate))
        samples = np.zeros((frames, channels), dtype=np.float32)
        return cls(samples, samplerate, name=f"Untitled {next(_untitled_counter)}")

    @classmethod
    def load(cls, path: Path | str) -> "AudioDocument":
        path = Path(path)
        samples, samplerate, subtype = audio_io.load(path)
        return cls(samples, samplerate, path=path, subtype=subtype)

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        if self.path is not None:
            return self.path.name
        return self._name or "Untitled"

    @property
    def is_dirty(self) -> bool:
        return not self.undo_stack.is_at_save_point

    @property
    def title(self) -> str:
        return ("*" if self.is_dirty else "") + self.name

    # ------------------------------------------------------------------
    # Buffer
    # ------------------------------------------------------------------

    @property
    def samples(self) -> np.ndarray:
        """The raw buffer, shaped (frames, channels).  Treat as read-only."""
        return self._samples

    @property
    def n_frames(self) -> int:
        return self._samples.shape[0]

    @property
    def n_channels(self) -> int:
        return self._samples.shape[1]

    @property
    def duration(self) -> float:
        return self.n_frames / self.samplerate if self.samplerate else 0.0

    @property
    def revision(self) -> int:
        """Bumped on every change to the buffer.

        Views key their caches on this rather than recomputing on each expose.
        """
        return self._revision

    @property
    def peaks(self) -> PeakPyramid:
        """Peak pyramid for the current buffer, rebuilt lazily after edits."""
        if self._peaks is None:
            self._peaks = PeakPyramid(self._samples)
        return self._peaks

    def _set_samples(self, samples: np.ndarray) -> None:
        """Swap in a new buffer.  Called by undo commands, not by views."""
        self._samples = as_float_frames(samples)
        # TODO: rebuild only the levels covering the edited span.  Full rebuild
        # is O(n) and shows up on long files once edits get interactive.
        self._peaks = None
        self._revision += 1
        self._clamp_positions()
        self.emit("data-changed")

    def region(self, start: int, end: int) -> np.ndarray:
        """A copy of frames [start, end), clamped to the buffer."""
        start, end = self._clamp_range(start, end)
        return self._samples[start:end].copy()

    # ------------------------------------------------------------------
    # Cursor and selection
    # ------------------------------------------------------------------

    @property
    def cursor(self) -> int:
        return self._cursor

    @cursor.setter
    def cursor(self, frame: int) -> None:
        frame = int(max(0, min(frame, self.n_frames)))
        if frame != self._cursor:
            self._cursor = frame
            self.emit("cursor-changed")

    @property
    def selection(self) -> tuple[int, int] | None:
        """Selected range as (start, end), or None when nothing is selected."""
        return self._selection

    @property
    def has_selection(self) -> bool:
        return self._selection is not None and self._selection[1] > self._selection[0]

    def set_selection(self, start: int, end: int) -> None:
        start, end = self._clamp_range(start, end)
        new = None if end <= start else (start, end)
        if new != self._selection:
            self._selection = new
            self.emit("selection-changed")

    def clear_selection(self) -> None:
        if self._selection is not None:
            self._selection = None
            self.emit("selection-changed")

    def select_all(self) -> None:
        self.set_selection(0, self.n_frames)

    def selection_or_all(self) -> tuple[int, int]:
        """The range an effect should act on: the selection, else everything."""
        if self.has_selection:
            return self._selection  # type: ignore[return-value]
        return (0, self.n_frames)

    def _clamp_range(self, start: int, end: int) -> tuple[int, int]:
        start, end = int(start), int(end)
        if start > end:
            start, end = end, start
        return max(0, min(start, self.n_frames)), max(0, min(end, self.n_frames))

    def _clamp_positions(self) -> None:
        self._cursor = min(self._cursor, self.n_frames)
        if self._selection is not None:
            start, end = self._clamp_range(*self._selection)
            self._selection = None if end <= start else (start, end)

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------

    def replace_region(
        self,
        start: int,
        end: int,
        new_data: np.ndarray,
        label: str = "Edit",
        select_result: bool = False,
    ) -> None:
        """Undoable swap of frames [start, end) for `new_data`."""
        start, end = self._clamp_range(start, end)
        new_data = as_float_frames(new_data)
        if new_data.shape[0] and new_data.shape[1] != self.n_channels:
            new_data = _match_channels(new_data, self.n_channels)
        self.undo_stack.push(
            self, ReplaceRegion(start, end, new_data, label, select_result)
        )

    def mix_region(
        self,
        at: int,
        incoming: np.ndarray,
        label: str = "Paste: Combine",
        select_result: bool = True,
    ) -> None:
        """Sum `incoming` into the buffer from `at`, both parts kept.

        The file grows if the incoming audio runs past the end, so nothing is
        thrown away.  Sums are not limited: two loud things added together
        clip, the waveform marks it, and Normalize is the cure.
        """
        at = max(0, min(int(at), self.n_frames))
        incoming = as_float_frames(incoming)
        if not incoming.shape[0]:
            return
        if incoming.shape[1] != self.n_channels:
            incoming = _match_channels(incoming, self.n_channels)

        end = at + incoming.shape[0]
        existing = self._samples[at:end]
        if existing.shape[0] < incoming.shape[0]:
            silence = np.zeros(
                (incoming.shape[0] - existing.shape[0], self.n_channels), np.float32
            )
            existing = np.concatenate([existing, silence])
        self.replace_region(at, end, existing + incoming, label, select_result)

    def apply_to_region(
        self,
        start: int,
        end: int,
        fn: Callable[[np.ndarray, int], np.ndarray],
        label: str,
    ) -> None:
        """Run `fn(samples, samplerate)` over a region as one undoable edit."""
        start, end = self._clamp_range(start, end)
        if end <= start:
            return
        result = fn(self._samples[start:end].copy(), self.samplerate)
        self.replace_region(start, end, result, label)

    @property
    def melody(self):
        """The notes over the analysis, a MidiOverlay, or None."""
        return self._melody

    def set_melody(self, melody, label: str = "Edit Notes") -> None:
        """Undoable swap of the melody; nothing is pushed if nothing changed."""
        if _same_melody(self._melody, melody):
            return
        self.undo_stack.push(self, SetMelody(self._melody, melody, label))

    def _set_melody(self, melody) -> None:
        """Swap in a melody.  Called by undo commands, not by views."""
        self._melody = melody
        self.emit("melody-changed")

    def undo(self) -> bool:
        return self.undo_stack.undo(self)

    def redo(self) -> bool:
        return self.undo_stack.redo(self)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path | str | None = None) -> None:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise audio_io.AudioIOError("No filename given")
        audio_io.save(target, self._samples, self.samplerate, self.subtype)
        self.path = target
        self.undo_stack.mark_saved()
        self.emit("state-changed")

    def _on_history_changed(self) -> None:
        self.emit("state-changed")


def _same_melody(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if getattr(a, "key", None) != getattr(b, "key", None):
        return False  # rounding notes already in the key still records it
    return a.notes.shape == b.notes.shape and bool(np.all(a.notes == b.notes))


def _match_channels(data: np.ndarray, channels: int) -> np.ndarray:
    """Fold or fan out `data` so it has `channels` channels."""
    have = data.shape[1]
    if have == channels:
        return data
    if have == 1:
        return np.repeat(data, channels, axis=1)
    if channels == 1:
        return data.mean(axis=1, keepdims=True).astype(np.float32)
    if have > channels:
        return np.ascontiguousarray(data[:, :channels])
    pad = np.zeros((data.shape[0], channels - have), dtype=np.float32)
    return np.concatenate([data, pad], axis=1)
