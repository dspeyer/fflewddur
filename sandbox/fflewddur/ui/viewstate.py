"""Shared scroll/zoom state for one editor tab.

The ruler and the waveform canvas must agree pixel-for-pixel on which frame
sits at which x coordinate, so that mapping lives here rather than in either
widget.  A Gtk.Adjustment is exposed for the scrollbar to drive.
"""

from __future__ import annotations

from gi.repository import GObject, Gtk

#: Most zoomed-in view: 32 pixels per sample.
MIN_FRAMES_PER_PIXEL = 1.0 / 32.0

#: Fallback when a document is empty and there is nothing to fit.
DEFAULT_FRAMES_PER_PIXEL = 256.0


class ViewState(GObject.GObject):
    """Maps frames to x coordinates for a single document view."""

    __gsignals__ = {
        # Zoom or scroll position changed; redraw.
        "changed": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }

    def __init__(self, document):
        super().__init__()
        self.document = document
        self._width = 1
        self._frames_per_pixel = DEFAULT_FRAMES_PER_PIXEL
        self._start = 0.0
        self._updating = False

        self.adjustment = Gtk.Adjustment(
            value=0, lower=0, upper=max(1, document.n_frames), page_size=1
        )
        self.adjustment.connect("value-changed", self._on_adjustment_changed)
        document.connect("data-changed", lambda *_: self._sync_adjustment())

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    @property
    def width(self) -> int:
        """Width of the canvas in pixels."""
        return self._width

    def set_width(self, width: int) -> None:
        width = max(1, int(width))
        if width == self._width:
            return
        self._width = width
        self._apply(self._frames_per_pixel, self._start)

    @property
    def frames_per_pixel(self) -> float:
        return self._frames_per_pixel

    @property
    def start(self) -> float:
        """Leftmost visible frame."""
        return self._start

    @property
    def end(self) -> float:
        return self._start + self._width * self._frames_per_pixel

    @property
    def visible_frames(self) -> float:
        return self._width * self._frames_per_pixel

    def frame_to_x(self, frame: float) -> float:
        return (frame - self._start) / self._frames_per_pixel

    def x_to_frame(self, x: float) -> int:
        return int(round(self._start + x * self._frames_per_pixel))

    # ------------------------------------------------------------------
    # Zoom and scroll
    # ------------------------------------------------------------------

    @property
    def max_frames_per_pixel(self) -> float:
        """Zoomed out far enough to show the whole document and no further."""
        if self.document.n_frames <= 0:
            return DEFAULT_FRAMES_PER_PIXEL
        return max(MIN_FRAMES_PER_PIXEL, self.document.n_frames / self._width)

    def _apply(self, frames_per_pixel: float, start: float) -> None:
        frames_per_pixel = min(
            max(frames_per_pixel, MIN_FRAMES_PER_PIXEL), self.max_frames_per_pixel
        )
        span = self._width * frames_per_pixel
        limit = max(0.0, self.document.n_frames - span)
        start = min(max(0.0, start), limit)
        changed = (
            frames_per_pixel != self._frames_per_pixel or start != self._start
        )
        self._frames_per_pixel = frames_per_pixel
        self._start = start
        self._sync_adjustment()
        if changed:
            self.emit("changed")

    def zoom_by(self, factor: float, anchor_x: float | None = None) -> None:
        """Zoom in (factor < 1) or out (factor > 1), holding `anchor_x` fixed."""
        if anchor_x is None:
            anchor_x = self._width / 2.0
        anchor_frame = self._start + anchor_x * self._frames_per_pixel
        new_fpp = self._frames_per_pixel * factor
        self._apply(new_fpp, anchor_frame - anchor_x * new_fpp)

    def zoom_to_fit(self) -> None:
        self._apply(self.max_frames_per_pixel, 0.0)

    def zoom_to_range(self, start: int, end: int) -> None:
        if end <= start:
            return
        self._apply((end - start) / self._width, start)

    def scroll_by_pixels(self, pixels: float) -> None:
        self._apply(self._frames_per_pixel, self._start + pixels * self._frames_per_pixel)

    def scroll_to_frame(self, frame: float, align: float = 0.5) -> None:
        """Scroll so `frame` sits at `align` across the view (0=left, 1=right)."""
        self._apply(self._frames_per_pixel, frame - align * self.visible_frames)

    def ensure_visible(self, frame: float, margin: float = 0.1) -> None:
        """Scroll only if `frame` is outside the middle of the view."""
        span = self.visible_frames
        low = self._start + span * margin
        high = self._start + span * (1.0 - margin)
        if frame < low:
            self._apply(self._frames_per_pixel, frame - span * margin)
        elif frame > high:
            self._apply(self._frames_per_pixel, frame - span * (1.0 - margin))

    # ------------------------------------------------------------------
    # Scrollbar plumbing
    # ------------------------------------------------------------------

    def _sync_adjustment(self) -> None:
        span = self.visible_frames
        total = max(self.document.n_frames, span)
        self._updating = True
        self.adjustment.configure(
            self._start,  # value
            0,  # lower
            total,  # upper
            span * 0.1,  # step increment
            span * 0.9,  # page increment
            span,  # page size
        )
        self._updating = False

    def _on_adjustment_changed(self, adjustment: Gtk.Adjustment) -> None:
        if self._updating:
            return
        self._apply(self._frames_per_pixel, adjustment.get_value())
