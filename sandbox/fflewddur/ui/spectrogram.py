"""The spectrogram canvas.

Time runs along x as everywhere else; y is log frequency at a fixed 48 pixels
per octave, so a lane is as tall as the spectrum is wide in octaves and the
view scrolls vertically rather than squashing the scale.

The whole document is analysed once, into a
:class:`~fflewddur.dsp.spectrogram.SpectrogramCache`, and every later scroll or
zoom is a reduction over that cache rather than an FFT.  Analysis is far too
slow to sit in a draw handler — seconds on a long file — so it runs on a worker
thread, and the lane says so while it works.
"""

from __future__ import annotations

import threading

import cairo
import numpy as np
from gi.repository import GLib

from ..core.util import format_hz
from ..dsp.spectrogram import SpectrogramAnalyzer, SpectrogramCache
from .canvas import TimelineCanvas
from .colormap import intensity_to_cairo_rgb24
from .theme import PALETTE, set_source

#: Gridline frequencies: octaves either side of 1 kHz.
_GRID_OCTAVES = range(-6, 6)

_CHANNEL_NAMES = {1: ("M",), 2: ("L", "R"), 4: ("FL", "FR", "RL", "RR")}


class SpectrogramView(TimelineCanvas):
    """FFT spectrogram with a log-frequency axis."""

    __gtype_name__ = "FflewddurSpectrogramView"

    #: 48 px/octave is the whole point; never stretch to fill.
    expands_vertically = False

    def __init__(self, document, view_state, playback):
        self.analyzer = SpectrogramAnalyzer(document.samplerate)
        self._cache: SpectrogramCache | None = None
        self._generation = 0  # bumped to disown a build already in flight
        self._building = False
        self._progress = 0.0
        self._image_key = None
        self._surfaces: list[cairo.ImageSurface] = []
        self._buffers: list[np.ndarray] = []  # cairo draws straight from these
        super().__init__(document, view_state, playback)

        document.connect("data-changed", lambda *_: self.invalidate_analysis())

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def natural_lane_height(self) -> int:
        return self.analyzer.n_rows

    def frequency_at(self, y: float, top: float, height: float) -> float:
        if height <= 0:
            return -1.0
        row = (top + height - y) * self.analyzer.n_rows / height
        return self.analyzer.frequency_of_row(row)

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    @property
    def analysis_ready(self) -> bool:
        """False while the lane is still showing the progress text."""
        return self._cache is not None

    def invalidate_analysis(self) -> None:
        """Drop the cache and, if anyone is looking, start rebuilding it."""
        self._cache = None
        self._discard_images()
        self._generation += 1
        self._building = False
        if self.get_mapped():
            self._start_build()

    def do_map(self):
        # Nothing is analysed until the lane is actually on screen.  Opening
        # several files at once therefore analyses the tab being looked at,
        # and the others when they are switched to.
        TimelineCanvas.do_map(self)
        if self._cache is None and not self._building:
            self._start_build()

    def _start_build(self) -> None:
        if self.document.n_frames == 0:
            return
        self._generation += 1
        generation = self._generation
        samples = self.document.samples  # edits rebind, so this stays valid
        revision = self.document.revision
        self._building = True
        self._progress = 0.0

        def progress(fraction):
            GLib.idle_add(self._on_progress, generation, fraction)

        def cancelled():
            return generation != self._generation

        def work():
            cache = SpectrogramCache(
                self.analyzer,
                samples,
                revision=revision,
                progress=progress,
                cancelled=cancelled,
            )
            GLib.idle_add(self._on_built, generation, cache)

        threading.Thread(target=work, daemon=True, name="spectrogram").start()

    def _on_progress(self, generation: int, fraction: float) -> bool:
        if generation == self._generation:
            self._progress = fraction
            self.queue_draw()
        return False

    def _on_built(self, generation: int, cache: SpectrogramCache) -> bool:
        if generation == self._generation and cache.complete:
            self._cache = cache
            self._building = False
            self._discard_images()
            self.queue_draw()
        return False

    # ------------------------------------------------------------------
    # Images
    # ------------------------------------------------------------------

    def _discard_images(self) -> None:
        self._image_key = None
        self._surfaces = []
        self._buffers = []

    def prepare_frame(self, width: int, lane_height: float) -> None:
        if self._cache is None:
            return
        key = (self._cache.revision, self.view.start, self.view.frames_per_pixel, width)
        if key == self._image_key and self._surfaces:
            return

        self._surfaces = []
        self._buffers = []
        for channel in range(max(1, self.document.n_channels)):
            intensity = self._cache.columns(
                channel, self.view.start, self.view.frames_per_pixel, width
            )
            # Row 0 is the lowest frequency; screen row 0 is the top.
            self._surfaces.append(self._make_surface(np.flipud(intensity), width))
        self._image_key = key

    def _make_surface(self, intensity: np.ndarray, width: int) -> cairo.ImageSurface:
        height = intensity.shape[0]
        pixels = intensity_to_cairo_rgb24(intensity)
        stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_RGB24, width)
        if stride != width * 4:
            padded = np.zeros((height, stride // 4, 4), np.uint8)
            padded[:, :width] = pixels
            pixels = padded
        # The surface borrows this memory, so it has to outlive the surface.
        self._buffers.append(pixels)
        return cairo.ImageSurface.create_for_data(
            memoryview(pixels), cairo.FORMAT_RGB24, width, height, stride
        )

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw_lane(self, cr, channel: int, top: float, height: float, width: int) -> None:
        if channel < len(self._surfaces):
            surface = self._surfaces[channel]
            rows = surface.get_height()
            cr.save()
            cr.rectangle(0, top, width, height)
            cr.clip()
            cr.translate(0, top)
            if rows and abs(height - rows) > 0.5:
                cr.scale(1.0, height / rows)
            cr.set_source_surface(surface, 0, 0)
            cr.get_source().set_filter(cairo.FILTER_NEAREST)
            cr.paint()
            cr.restore()
        elif self._building:
            self._draw_progress(cr, top, height, width)

        self._draw_frequency_grid(cr, top, height, width)
        if channel > 0:
            set_source(cr, PALETTE.lane_border)
            cr.set_line_width(1.0)
            cr.move_to(0, round(top) + 0.5)
            cr.line_to(width, round(top) + 0.5)
            cr.stroke()
        self._draw_channel_label(cr, channel, top, width)

    def _draw_progress(self, cr, top: float, height: float, width: int) -> None:
        text = f"Analysing… {round(self._progress * 100)}%"
        set_source(cr, PALETTE.label)
        cr.select_font_face("sans")
        cr.set_font_size(12)
        extents = cr.text_extents(text)
        cr.move_to((width - extents.width) / 2, top + height / 2)
        cr.show_text(text)

    def _draw_frequency_grid(self, cr, top: float, height: float, width: int) -> None:
        analyzer = self.analyzer
        rows = analyzer.n_rows
        nyquist = self.document.samplerate / 2.0
        cr.select_font_face("sans")
        cr.set_font_size(9)
        cr.set_line_width(1.0)

        for octave in _GRID_OCTAVES:
            frequency = 1000.0 * (2.0**octave)
            if not analyzer.f_min <= frequency <= nyquist:
                continue
            y = top + height - analyzer.row_of_frequency(frequency) * height / rows
            if not top <= y <= top + height:
                continue
            set_source(cr, PALETTE.grid_line)
            cr.move_to(0, round(y) + 0.5)
            cr.line_to(width, round(y) + 0.5)
            cr.stroke()

            label = format_hz(frequency)
            set_source(cr, PALETTE.ruler_text)
            cr.move_to(4, y - 3)
            cr.show_text(label)

    def _draw_channel_label(self, cr, channel: int, top: float, width: int) -> None:
        names = _CHANNEL_NAMES.get(self.document.n_channels)
        label = names[channel] if names else str(channel + 1)
        set_source(cr, PALETTE.label)
        cr.select_font_face("sans")
        cr.set_font_size(10)
        extents = cr.text_extents(label)
        cr.move_to(width - extents.width - 6, top + 14)
        cr.show_text(label)
