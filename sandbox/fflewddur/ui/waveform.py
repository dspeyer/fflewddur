"""The waveform canvas.

Draws one lane per channel from the document's peak pyramid.  Selection,
zooming, scrolling and the markers all come from
:class:`~fflewddur.ui.canvas.TimelineCanvas`; what is left here is the
amplitude-vs-time painting itself.
"""

from __future__ import annotations

import math

import numpy as np

from .canvas import TimelineCanvas
from .theme import PALETTE, set_source

#: Lanes never get squeezed thinner than this.
MIN_LANE_HEIGHT = 40

#: Samples are drawn individually once a pixel covers fewer frames than this.
SAMPLE_DOTS_FPP = 0.25

#: Anything at or above this magnitude gets a clipping marker.
CLIP_THRESHOLD = 0.999

_CHANNEL_NAMES = {1: ("M",), 2: ("L", "R"), 4: ("FL", "FR", "RL", "RR")}


class WaveformView(TimelineCanvas):
    """Scrollable, selectable rendering of an :class:`AudioDocument`."""

    __gtype_name__ = "FflewddurWaveformView"

    def __init__(self, document, view_state, playback):
        self._mins: np.ndarray | None = None
        self._maxs: np.ndarray | None = None
        self._sel_x: tuple[float, float] | None = None
        super().__init__(document, view_state, playback)

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def natural_lane_height(self) -> int:
        return MIN_LANE_HEIGHT

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def prepare_frame(self, width: int, lane_height: float) -> None:
        """One envelope query per draw serves every lane."""
        doc = self.document
        start = int(math.floor(self.view.start))
        end = int(math.ceil(self.view.end))
        self._mins, self._maxs = doc.peaks.envelope(doc.samples, start, end, width)

        selection = doc.selection
        self._sel_x = (
            None
            if selection is None
            else (self.view.frame_to_x(selection[0]), self.view.frame_to_x(selection[1]))
        )

    def draw_lane(self, cr, channel: int, top: float, height: float, width: int) -> None:
        set_source(cr, PALETTE.lane if channel % 2 == 0 else PALETTE.lane_alt)
        cr.rectangle(0, top, width, height)
        cr.fill()

        middle = top + height / 2
        set_source(cr, PALETTE.center_line)
        cr.set_line_width(1.0)
        cr.move_to(0, round(middle) + 0.5)
        cr.line_to(width, round(middle) + 0.5)
        cr.stroke()

        amplitude = height / 2 - 2
        if amplitude <= 0:
            return

        if self.view.frames_per_pixel <= SAMPLE_DOTS_FPP:
            self._draw_samples(cr, channel, middle, amplitude, width)
        else:
            mins = self._mins[:, channel]
            maxs = self._maxs[:, channel]
            self._build_envelope_path(cr, mins, maxs, middle, amplitude, width)
            set_source(cr, PALETTE.wave)
            cr.fill()
            if self._sel_x is not None and self._sel_x[1] > self._sel_x[0]:
                sel_x0, sel_x1 = self._sel_x
                cr.save()
                cr.rectangle(sel_x0, top, sel_x1 - sel_x0, height)
                cr.clip()
                self._build_envelope_path(cr, mins, maxs, middle, amplitude, width)
                set_source(cr, PALETTE.wave_selected)
                cr.fill()
                cr.restore()
            self._draw_clipping(cr, mins, maxs, top, height, width)

        self._draw_channel_label(cr, channel, top)

    @staticmethod
    def _build_envelope_path(cr, mins, maxs, middle, amplitude, width):
        """One rectangle per pixel column, floored at 1px so silence still reads."""
        tops = middle - np.clip(maxs, -1.0, 1.0) * amplitude
        bottoms = middle - np.clip(mins, -1.0, 1.0) * amplitude
        heights = np.maximum(bottoms - tops, 1.0)
        for x in range(min(width, len(tops))):
            cr.rectangle(x, tops[x], 1.0, heights[x])

    def _draw_samples(self, cr, channel, middle, amplitude, width):
        """Zoomed past 1:1 — draw the individual samples, joined by a line."""
        doc = self.document
        first = max(0, int(math.floor(self.view.start)))
        last = min(doc.n_frames, int(math.ceil(self.view.end)) + 1)
        if last <= first:
            return
        values = doc.samples[first:last, channel]
        xs = [self.view.frame_to_x(first + i) for i in range(len(values))]
        ys = [middle - float(np.clip(v, -1.0, 1.0)) * amplitude for v in values]

        set_source(cr, PALETTE.wave)
        cr.set_line_width(1.0)
        cr.move_to(xs[0], ys[0])
        for x, y in zip(xs[1:], ys[1:]):
            cr.line_to(x, y)
        cr.stroke()

        if self.view.frames_per_pixel <= 0.05:  # room for dots
            for x, y in zip(xs, ys):
                cr.arc(x, y, 2.0, 0, 2 * math.pi)
                cr.fill()

    @staticmethod
    def _draw_clipping(cr, mins, maxs, top, height, width):
        clipped = np.nonzero((maxs >= CLIP_THRESHOLD) | (mins <= -CLIP_THRESHOLD))[0]
        if not len(clipped):
            return
        set_source(cr, PALETTE.wave_clipped)
        for x in clipped[:width]:
            cr.rectangle(int(x), top, 1, 2)
            cr.rectangle(int(x), top + height - 2, 1, 2)
        cr.fill()

    def _draw_channel_label(self, cr, channel: int, top: float) -> None:
        names = _CHANNEL_NAMES.get(self.document.n_channels)
        label = names[channel] if names else str(channel + 1)
        set_source(cr, PALETTE.label)
        cr.select_font_face("sans")
        cr.set_font_size(10)
        cr.move_to(6, top + 14)
        cr.show_text(label)
