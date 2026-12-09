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

import math
import threading

import cairo
import numpy as np
from gi.repository import Gdk, GLib, GObject, Gtk

from ..core.midi import MidiOverlay
from ..core.util import (
    A4_HZ,
    A4_MIDI,
    format_hz,
    format_shift,
    note_name,
    white_keys_between,
)
from ..dsp.melody import MIN_NOTE_SECONDS, merge_overlapping, split_note
from ..dsp.spectrogram import FOI_MIN_OCTAVES, SpectrogramAnalyzer, SpectrogramCache
from .canvas import EDGE_GRAB_PX, TimelineCanvas
from .colormap import intensity_to_cairo_rgb24
from .theme import PALETTE, set_source

#: Gridline frequencies: octaves of 1 Hz, so every line is a doubling of the
#: one below and the ladder is the same wherever you put the band.  1 Hz is
#: under any f_min and 2**19 Hz is past any sample rate, so this covers every
#: axis there can be; the ones outside the analysed range drop out as they
#: come.  These carry the line across the image and the frequency label.
_GRID_OCTAVES = range(0, 20)

#: ...and the As named among them, so the axis says which octave it is without
#: arithmetic.  A0 is the bottom of a piano and A9 is past any sample rate
#: anybody uses, which covers every axis there can be.
#:
#: A rather than C because of where it falls.  Every power of two is 262 cents
#: above the A below it — 5 px of the 24 an octave gets outside the band — and
#: a frequency is printed above its own line while a note is printed below its
#: own, so the two labels clear each other and can share the left margin.  C
#: sits 38 cents from those same lines, under a pixel, and could not.
#:
#: They get no line of their own either way: a second ladder of full-width
#: lines five pixels off the first is a stripe, not a grid.  A tick at the
#: left marks where the A really is.
_GRID_A_OCTAVES = range(0, 10)


def tick_label(frequency: float) -> str:
    """A gridline's frequency, rounded to what anybody reads it as.

    These are powers of two of a hertz, so above a kilohertz they come out at
    1.024, 2.048, 4.096 — near enough the round number that printing the exact
    value would be noise on an axis.  A whole number of kilohertz is what the
    line means.  `format_hz` keeps three significant figures, which is right
    for a readout of wherever the pointer happens to be and wrong here.
    """
    if frequency >= 1000:
        return f"{round(frequency / 1000)} kHz"
    return f"{round(frequency)} Hz"

#: How close the pointer must come to an FOI line to grab it, in pixels.
FOI_GRAB_PX = 6

#: The grip drawn at the left end of each FOI line.
_GRIP_WIDTH = 13
_GRIP_HEIGHT = 9

#: Note ticks on the frequency axis, and the pixels between two semitones
#: below which their names would collide and are left off.
_NOTE_TICK_PX = 5
_NOTE_LABEL_PX = 7

#: How close the pointer must come to a note bar to take hold of it.
_OVERLAY_GRAB_PX = 4

#: Half of a quarter tone: an overlaid note reaches this far either side of
#: its own pitch, so the bar is a quarter tone thick.
_QUARTER_TONE = 2.0 ** (1.0 / 48.0)

#: Half a semitone: a detected note is drawn as tall as the rounding that
#: named it, which is also what makes the ovals read as ovals.
_SEMITONE_EDGE = 2.0 ** (1.0 / 24.0)

#: How close the pointer must come to a detected note to take hold of it.
_MELODY_GRAB_PX = 6

#: How big the dragged note's name is written, in pixels.  Far taller than the
#: note it sits on — a semitone is four pixels — because it is a readout of
#: where the note has got to, not a part of the note.
MELODY_NAME_PX = 28

#: How long a note drawn with a single click is.  Drag while drawing and it
#: is however long you drag; this is what a click on its own means.
DRAWN_SECONDS = 0.25

#: A note narrower than this has no room for separate edge and body targets,
#: so all of it moves and none of it resizes.
_MELODY_RESIZABLE_PX = 3 * EDGE_GRAB_PX

#: The bin that appears while a note is being dragged, and how far below the
#: top of whatever is on screen it sits.
TRASH_PX = 58
TRASH_MARGIN_PX = 10

_CHANNEL_NAMES = {1: ("M",), 2: ("L", "R"), 4: ("FL", "FR", "RL", "RR")}


class SpectrogramView(TimelineCanvas):
    """FFT spectrogram with a log-frequency axis."""

    __gtype_name__ = "FflewddurSpectrogramView"

    __gsignals__ = {
        # The overlay was dragged to a new offset, in seconds.
        "overlay-offset-changed": (
            GObject.SignalFlags.RUN_FIRST,
            None,
            (GObject.TYPE_DOUBLE,),
        ),
        # A transpose was dragged out and let go of, in semitones.
        "transpose-requested": (
            GObject.SignalFlags.RUN_FIRST,
            None,
            (GObject.TYPE_DOUBLE,),
        ),
        # A note was drawn, moved, resized, split or thrown away; carries
        # the new melody and what to call the edit in the undo history.
        "melody-edited": (
            GObject.SignalFlags.RUN_FIRST,
            None,
            (GObject.TYPE_PYOBJECT, GObject.TYPE_STRING),
        ),
    }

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
        self._foi_drag: int | None = None  # 0 = lower handle, 1 = upper
        self._foi = self.analyzer.foi
        self._overlay = None
        self._overlay_offset = 0.0
        self._melody = None
        self._melody_drag = None  # (index, original note, x grabbed at, mode)
        self._drawing = False
        self._melody_x = 0.0
        self._melody_y = 0.0
        self._use_flats = False
        self._transpose_mode = False
        #: (lane top, lane height, row) of wherever the drag took hold.
        self._transpose_from: tuple[float, float, float] | None = None
        self._transpose_preview = 0.0  # semitones, while the button is down
        self._offset_drag: tuple[float, float] | None = None
        self._drag_x = 0.0
        self._worker: threading.Thread | None = None
        super().__init__(document, view_state, playback)

        document.connect("data-changed", lambda *_: self.invalidate_analysis())
        # A build still running when the interpreter tears down takes numpy
        # with it and aborts the process, so it is stopped on the way out.
        self.connect("destroy", lambda *_: self.cancel_analysis())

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
    # MIDI overlay
    # ------------------------------------------------------------------

    def set_overlay(self, overlay, offset: float = 0.0) -> None:
        """Notes to draw over the analysis, or None for nothing."""
        self._overlay = overlay
        self._overlay_offset = float(offset)
        self._offset_drag = None
        self.queue_draw()

    def set_overlay_offset(self, seconds: float) -> None:
        self._overlay_offset = float(seconds)
        self.queue_draw()

    @property
    def overlay_offset(self) -> float:
        """Seconds the overlay is shifted by, following the drag in progress."""
        if self._offset_drag is None:
            return self._overlay_offset
        grabbed_at, original = self._offset_drag
        moved = (self._drag_x - grabbed_at) * self.view.frames_per_pixel
        return original + moved / self.document.samplerate

    def _overlay_note_at(self, x: float, y: float) -> bool:
        """Is the pointer on one of the drawn note bars?"""
        if self._overlay is None or not len(self._overlay):
            return False
        top, height = self.lane_geometry(y)
        if height <= 0:
            return False
        rate = self.document.samplerate
        when = self.view.x_to_frame(x) / rate - self.overlay_offset
        notes = self._overlay.notes
        covering = (notes[:, 0] <= when) & (notes[:, 1] >= when)
        if not covering.any():
            return False
        frequencies = A4_HZ * 2.0 ** ((notes[covering, 2] - A4_MIDI) / 12.0)
        rows = self.analyzer.row_of_frequency(frequencies)
        centres = top + height - rows * height / self.analyzer.n_rows
        return bool(np.any(np.abs(centres - y) <= _OVERLAY_GRAB_PX))

    def set_melody(self, melody) -> None:
        """Notes found by detection, or None to take them off."""
        if melody is not self._melody:
            # Replaced under a drag (an undo, say): the index it holds now
            # points into some other melody, so let go of it.
            self._melody_drag = None
        self._melody = melody
        self.queue_draw()

    @property
    def melody(self):
        return self._melody

    # -- dragging one of them ------------------------------------------

    def _melody_note_at(self, x: float, y: float, margin_px: float = 0.0):
        """Index of the detected note under the pointer, or None.

        `margin_px` widens the reach in time, so an edge can be taken hold of
        from just outside the note as well as just inside it.
        """
        if self._melody is None or not len(self._melody):
            return None
        top, height = self.lane_geometry(y)
        if height <= 0:
            return None
        rate = self.document.samplerate
        when = self.view.x_to_frame(x) / rate
        margin = margin_px * self.view.frames_per_pixel / rate
        notes = self._melody.notes
        covering = np.nonzero(
            (notes[:, 0] - margin <= when) & (notes[:, 1] + margin >= when)
        )[0]
        if not covering.size:
            return None
        frequencies = A4_HZ * 2.0 ** ((notes[covering, 2] - A4_MIDI) / 12.0)
        rows = self.analyzer.row_of_frequency(frequencies)
        centres = top + height - rows * height / self.analyzer.n_rows
        near = np.abs(centres - y) <= _MELODY_GRAB_PX
        return int(covering[np.argmax(near)]) if near.any() else None

    def set_use_flats(self, flats: bool) -> None:
        """Spell black notes as flats rather than sharps.

        Only the dragged note's name is affected: the frequency axis names
        naturals and As, which are spelled the same either way.
        """
        self._use_flats = bool(flats)
        self.queue_draw()

    def set_draw_notes(self, enabled: bool) -> None:
        """While on, clicking bare spectrogram puts a note there."""
        self._drawing = bool(enabled)
        self.queue_draw()

    def _draw_note_at(self, x: float, y: float) -> bool:
        """Start a new note under the pointer.  False if there is no pitch."""
        frequency = self.frequency_under(y)
        if frequency <= 0:
            return False
        rate = self.document.samplerate
        begins = self.view.x_to_frame(x) / rate
        note = (
            begins,
            begins + DRAWN_SECONDS,
            float(round(12.0 * math.log2(frequency / A4_HZ) + A4_MIDI)),
        )
        # Added straight away so it can be seen, then dragged by its far end:
        # a click leaves it the default length, a drag sizes it.
        self._melody, index = self._melody_with(note)
        self._melody_drag = (index, note, x, "draw")
        self._melody_x, self._melody_y = x, y
        return True

    def _melody_with(self, note):
        """This melody plus one note, and where that note sorted to."""
        if self._melody is None:
            overlay = MidiOverlay([note])
        else:
            overlay = self._melody.with_notes(
                np.concatenate([self._melody.notes, [note]])
            )
        wanted = np.asarray(note, dtype=np.float64)
        index = int(np.flatnonzero(np.all(overlay.notes == wanted, axis=1))[0])
        return overlay, index

    def _melody_target(self, x: float, y: float):
        """(index, "start" | "end" | "move") under the pointer, or None.

        An edge is the more particular thing to be pointing at, so it wins —
        but only on a note wide enough to have edges and a middle.
        """
        index = self._melody_note_at(x, y, EDGE_GRAB_PX)
        if index is None:
            return None
        begins, ends, _ = self._melody.notes[index]
        rate = self.document.samplerate
        left = self.view.frame_to_x(begins * rate)
        right = self.view.frame_to_x(ends * rate)
        if right - left > _MELODY_RESIZABLE_PX:
            if abs(x - left) <= EDGE_GRAB_PX:
                return index, "start"
            if abs(x - right) <= EDGE_GRAB_PX:
                return index, "end"
        # Outside the note in time and not on an edge: not a target at all.
        return (index, "move") if left <= x <= right else None

    def _dragged_note(self):
        """Where the note being dragged has got to.

        Moving is free in time and snapped in pitch; dragging an edge changes
        only when the note starts or stops, and never past the other end.
        """
        index, (begins, ends, number), grabbed_x, mode = self._melody_drag
        rate = self.document.samplerate
        moved = (self._melody_x - grabbed_x) * self.view.frames_per_pixel / rate
        if mode == "draw":
            # A new note runs from where it was started to wherever the
            # pointer has got to, either way round.  Too short to have been
            # meant — a click — and it takes the default length instead.
            now = self.view.x_to_frame(self._melody_x) / rate
            low, high = (begins, now) if now > begins else (now, begins)
            if high - low < MIN_NOTE_SECONDS:
                low, high = begins, begins + DRAWN_SECONDS
            return (low, high, number)
        if mode == "start":
            return (min(begins + moved, ends - MIN_NOTE_SECONDS), ends, number)
        if mode == "end":
            return (begins, max(ends + moved, begins + MIN_NOTE_SECONDS), number)

        frequency = self.frequency_under(self._melody_y)
        if frequency > 0:
            # Snapping to named pitches is the whole point: a detected note
            # is a guess at one, and the correction is another.
            number = round(12.0 * math.log2(frequency / A4_HZ) + A4_MIDI)
        return (begins + moved, ends + moved, float(number))

    def _finish_melody_drag(self):
        """The melody as the drag leaves it, and what to call the edit."""
        index, _, _, mode = self._melody_drag
        notes = self._melody.notes
        if mode == "move" and self._over_trash(self._melody_x, self._melody_y):
            kept = np.delete(notes, index, axis=0)
            label = "Delete Note"
        else:
            label = {"draw": "Draw Note", "move": "Move Note"}.get(mode, "Resize Note")
            kept = notes.copy()
            kept[index] = self._dragged_note()
            # Dragged into a neighbour: a melody has one note at a time, so
            # they become one.
            kept = merge_overlapping(kept, index)
        self._melody_drag = None
        edited = self._melody.with_notes(kept)
        self._melody = edited
        return edited, label

    def _split_note_at(self, x: float, y: float) -> bool:
        """Double-clicked on a detected note: break it in two.

        Where it comes apart is the recording's business rather than the
        pointer's — `split_note` reads the quietest moment inside the note out
        of the analysis — so this is a double-click and not a drag.
        """
        index = self._melody_note_at(x, y)
        if index is None:
            return False
        # The press before this one took hold of the note.  Let go of it, or
        # the release still to come would finish that drag over the split.
        self._melody_drag = None
        edited = self._melody.with_notes(
            split_note(
                self._melody.notes, index, self._cache, self.document.samplerate
            )
        )
        self._melody = edited
        self.queue_draw()
        self.emit("melody-edited", edited, "Split Note")
        return True

    def _visible_rect(self):
        """The part of this canvas actually on screen, in its own coordinates.

        The lane is taller than any window and lives in a scroller, so the
        widget's own top is usually somewhere above the view.
        """
        width = self.get_allocated_width()
        scroller = self.get_ancestor(Gtk.ScrolledWindow)
        if scroller is None:
            return 0.0, 0.0, float(width), float(self.get_allocated_height())
        adjustment = scroller.get_vadjustment()
        return 0.0, adjustment.get_value(), float(width), adjustment.get_page_size()

    def _trash_rect(self):
        """Where the bin sits: top centre of whatever is on screen."""
        x, y, width, _ = self._visible_rect()
        return (x + (width - TRASH_PX) / 2.0, y + TRASH_MARGIN_PX, TRASH_PX, TRASH_PX)

    def _over_trash(self, x: float, y: float) -> bool:
        left, top, width, height = self._trash_rect()
        return left <= x <= left + width and top <= y <= top + height

    def draw_over_lanes(self, cr, width: int, height: int) -> None:
        # Only while a whole note is being carried: an edge cannot
        # meaningfully be dropped anywhere.
        if self._melody_drag is not None and self._melody_drag[3] == "move":
            self._draw_trash(cr)

    def _draw_trash(self, cr) -> None:
        """The bin, and whether the pointer is in it."""
        left, top, width, height = self._trash_rect()
        armed = self._over_trash(self._melody_x, self._melody_y)

        radius = 10.0
        cr.new_sub_path()
        for corner in range(4):
            angle = corner * math.pi / 2.0
            cr.arc(
                left + radius + (width - 2 * radius) * (corner in (1, 2)),
                top + radius + (height - 2 * radius) * (corner in (2, 3)),
                radius,
                angle - math.pi,
                angle - math.pi / 2.0,
            )
        cr.close_path()
        set_source(cr, PALETTE.trash_armed if armed else PALETTE.trash_face)
        cr.fill_preserve()
        set_source(cr, PALETTE.trash_armed_edge if armed else PALETTE.trash_edge)
        cr.set_line_width(1.5)
        cr.stroke()

        self._draw_bin_glyph(
            cr,
            left + width / 2.0,
            top + height / 2.0,
            PALETTE.trash_icon_armed if armed else PALETTE.trash_icon,
        )

    @staticmethod
    def _draw_bin_glyph(cr, cx: float, cy: float, color) -> None:
        """A dustbin drawn in strokes, centred on (cx, cy).

        Not the theme's icon: that is a 24-pixel bitmap of hairlines, which
        all but disappears on a dense display.  Strokes in logical units
        scale with the screen and stay as heavy as they are drawn here.
        """
        cr.save()
        set_source(cr, color)
        cr.set_line_width(2.5)
        cr.set_line_cap(cairo.LINE_CAP_ROUND)
        cr.set_line_join(cairo.LINE_JOIN_ROUND)

        # Lid, and the handle on top of it.
        cr.move_to(cx - 14, cy - 10)
        cr.line_to(cx + 14, cy - 10)
        cr.move_to(cx - 5, cy - 10)
        cr.line_to(cx - 5, cy - 14)
        cr.line_to(cx + 5, cy - 14)
        cr.line_to(cx + 5, cy - 10)
        # Body, narrowing a little towards the bottom.
        cr.move_to(cx - 11, cy - 6)
        cr.line_to(cx - 9, cy + 15)
        cr.line_to(cx + 9, cy + 15)
        cr.line_to(cx + 11, cy - 6)
        # Ribs.
        for dx in (-4.5, 0.0, 4.5):
            cr.move_to(cx + dx, cy - 2)
            cr.line_to(cx + dx * 0.9, cy + 11)
        cr.stroke()
        cr.restore()

    # -- drawing --------------------------------------------------------

    def _draw_melody(self, cr, top: float, height: float, width: int) -> None:
        """Each detected note as an oval: its span in time, a semitone tall."""
        if self._melody is None or not len(self._melody):
            return
        rate = self.document.samplerate
        notes = self._melody.notes
        dragged = None
        if self._melody_drag is not None:
            notes = np.delete(notes, self._melody_drag[0], axis=0)
            dragged = self._dragged_note()

        visible = (notes[:, 0] < self.view.end / rate) & (
            notes[:, 1] > self.view.start / rate
        )
        for start, end, number in notes[visible]:
            frequency = A4_HZ * 2.0 ** ((number - A4_MIDI) / 12.0)
            x0 = self.view.frame_to_x(start * rate)
            x1 = self.view.frame_to_x(end * rate)
            # A semitone tall: the width of the rounding that named it.
            y0 = self._y_of(frequency * _SEMITONE_EDGE, top, height)
            y1 = self._y_of(frequency / _SEMITONE_EDGE, top, height)
            if y1 < top or y0 > top + height:
                continue
            self._oval(cr, x0, max(y0, top), max(x1 - x0, 2.0), max(y1 - y0, 2.0))

        if dragged is not None:
            start, end, number = dragged
            frequency = A4_HZ * 2.0 ** ((number - A4_MIDI) / 12.0)
            y0 = self._y_of(frequency * _SEMITONE_EDGE, top, height)
            y1 = self._y_of(frequency / _SEMITONE_EDGE, top, height)
            if top - height <= y0 <= top + 2 * height:
                x0 = self.view.frame_to_x(start * rate)
                x1 = self.view.frame_to_x(end * rate)
                self._oval(
                    cr,
                    x0,
                    max(y0, top),
                    max(x1 - x0, 2.0),
                    max(y1 - y0, 2.0),
                    PALETTE.melody_dragged,
                )
                self._draw_melody_name(
                    cr, number, (x0 + x1) / 2.0, (y0 + y1) / 2.0
                )

    def _draw_melody_name(self, cr, number: float, x: float, y: float) -> None:
        """The dragged note's name, written across the middle of it.

        What a drag is aiming at is a pitch, and the note itself is four
        pixels tall — too small to read a name off, and the frequency axis is
        a long way to the left.  So the name goes where the eye already is.
        """
        name = note_name(int(round(number)), self._use_flats)
        cr.save()
        cr.select_font_face("sans")
        cr.set_font_size(MELODY_NAME_PX)
        extents = cr.text_extents(name)
        cr.move_to(
            x - (extents.width / 2.0 + extents.x_bearing),
            y - (extents.height / 2.0 + extents.y_bearing),
        )
        # As a path rather than show_text, so it can carry its own halo:
        # translucent letters this big vanish wherever the analysis behind
        # them is bright, and a solid backing box would hide the very thing
        # the note is being aimed against.
        cr.text_path(name)
        set_source(cr, PALETTE.melody_name_halo)
        cr.set_line_width(3.0)
        cr.stroke_preserve()
        set_source(cr, PALETTE.melody_name)
        cr.fill()
        cr.restore()

    @staticmethod
    def _oval(cr, x: float, y: float, width: float, height: float, fill=None) -> None:
        cr.save()
        cr.translate(x + width / 2.0, y + height / 2.0)
        cr.scale(max(width, 1.0) / 2.0, max(height, 1.0) / 2.0)
        cr.arc(0.0, 0.0, 1.0, 0.0, 2.0 * math.pi)
        cr.restore()
        set_source(cr, fill or PALETTE.melody_note)
        cr.fill_preserve()
        set_source(cr, PALETTE.melody_edge)
        cr.set_line_width(1.0)
        cr.stroke()

    def _draw_overlay(self, cr, top: float, height: float, width: int) -> None:
        """Each note as a bar: its span in time, a quarter tone in pitch."""
        if self._overlay is None or not len(self._overlay):
            return
        rate = self.document.samplerate
        offset = self.overlay_offset
        notes = self._overlay.between(
            self.view.start / rate - offset, self.view.end / rate - offset
        )
        if not len(notes):
            return

        dragging = self._offset_drag is not None
        set_source(cr, PALETTE.midi_note_dragged if dragging else PALETTE.midi_note)
        for start, end, number in notes:
            frequency = A4_HZ * 2.0 ** ((number - A4_MIDI) / 12.0)
            x0 = self.view.frame_to_x((start + offset) * rate)
            x1 = self.view.frame_to_x((end + offset) * rate)
            # A quarter tone thick: an eighth either side of the pitch.
            y0 = self._y_of(frequency * _QUARTER_TONE, top, height)
            y1 = self._y_of(frequency / _QUARTER_TONE, top, height)
            if y1 < top or y0 > top + height:
                continue
            cr.rectangle(
                x0, max(y0, top), max(x1 - x0, 1.0), max(y1 - y0, 1.0)
            )
        cr.fill()


    # ------------------------------------------------------------------
    # Transposing by dragging
    # ------------------------------------------------------------------

    def set_transpose_mode(self, enabled: bool) -> None:
        """While on, dragging the image transposes instead of selecting."""
        self._transpose_mode = bool(enabled)
        self._transpose_from = None
        self._transpose_preview = 0.0
        self.queue_draw()

    @property
    def transpose_preview(self) -> float:
        """Semitones the drag is currently proposing; 0 when not dragging."""
        return self._transpose_preview

    def _row_from_anchor(self, y: float) -> float:
        """Row at `y`, measured in the lane the drag started in.

        Not `lane_geometry`: that asks which lane `y` is in now, and each
        lane restarts the axis at the top, so a drag crossing into the next
        one would jump.  The formula extrapolates past either end quite
        happily, which is what a drag off the edge of a lane should do.
        """
        top, height, _ = self._transpose_from
        return (top + height - y) * self.analyzer.n_rows / height

    def _transpose_to(self, y: float) -> None:
        """Move the proposed shift with the pointer, and the picture with it.

        The rate is the axis's own: a pixel is worth whatever a pixel is
        worth there, which is four times finer inside the band of interest
        than outside it.  A drag crossing the boundary picks up both rates,
        because both ends are converted to pitch before being subtracted —
        the arithmetic integrates without being asked to.
        """
        if self._transpose_from is None:
            return
        _, _, anchor_row = self._transpose_from
        frequency_of_row = self.analyzer.frequency_of_row
        semitones = 12.0 * math.log2(
            frequency_of_row(self._row_from_anchor(y)) / frequency_of_row(anchor_row)
        )
        self._transpose_preview = max(-24.0, min(24.0, semitones))
        self.queue_draw()

    def _selected_columns(self, width: int):
        """Which pixel columns the selection covers, or None for all of them."""
        selection = self.document.selection
        if selection is None:
            return None  # no selection means the edit takes the whole file
        start, end = selection
        frames = self.view.start + np.arange(width) * self.view.frames_per_pixel
        return (frames >= start) & (frames < end)

    def _preview_rows(self, intensity: np.ndarray, columns=None) -> np.ndarray:
        """The analysis as it would look transposed, row by row.

        Not a slide of the image: the axis is denser inside the band of
        interest, so the same interval is a different number of rows in
        different places.  Each destination row fetches the pitch that would
        land on it.

        Only `columns` move — the ones the edit would actually touch.  The
        rest of the song stays where it is, to line the moving part up
        against.
        """
        analyzer = self.analyzer
        rows = np.arange(analyzer.n_rows)
        ratio = 2.0 ** (self._transpose_preview / 12.0)
        source = analyzer.row_of_frequency(analyzer.frequency_of_row(rows) / ratio)
        index = np.clip(np.round(source).astype(np.intp), 0, analyzer.n_rows - 1)
        shifted = intensity[index]
        # Rows fed from outside the analysed range have nothing to show.
        shifted[(source < 0) | (source > analyzer.n_rows - 1)] = 0
        if columns is None:
            return shifted
        out = intensity.copy()
        out[:, columns] = shifted[:, columns]
        return out

    def _draw_transpose_readout(self, cr, top: float, width: int) -> None:
        text = f"Transpose {format_shift(self._transpose_preview)}"
        cr.select_font_face("sans")
        cr.set_font_size(13)
        extents = cr.text_extents(text)
        x = (width - extents.width) / 2
        set_source(cr, PALETTE.canvas)
        cr.rectangle(x - 8, top + 6, extents.width + 16, 22)
        cr.fill()
        set_source(cr, PALETTE.transpose_readout)
        cr.move_to(x, top + 22)
        cr.show_text(text)

    # ------------------------------------------------------------------
    # Band of interest
    # ------------------------------------------------------------------

    @property
    def foi(self) -> tuple[float, float]:
        """The band given the denser rows.  Reflects the drag in progress."""
        return self._foi

    def set_foi(self, low: float, high: float) -> None:
        """Re-scale the frequency axis, and re-analyse to match."""
        scale = self.analyzer.scale.with_foi(low, high)
        current = self.analyzer.foi
        # Compared in octaves, with slack: both sides have been through log2,
        # and a rebuild costs seconds.
        if all(
            abs(np.log2(new / old)) < 1e-6 for new, old in zip(scale.foi, current)
        ):
            return
        self.analyzer = SpectrogramAnalyzer(
            self.document.samplerate,
            self.analyzer.pixels_per_octave,
            self.analyzer.f_min,
            self.analyzer.fft_size,
            self.analyzer.db_floor,
            self.analyzer.db_ceiling,
            scale.foi,
        )
        self._foi = self.analyzer.foi
        # The axis changed length, so the lane is a different height.
        self.update_height_request()
        self.invalidate_analysis()

    def _y_of(self, frequency: float, top: float, height: float) -> float:
        rows = self.analyzer.n_rows
        return top + height - self.analyzer.row_of_frequency(frequency) * height / rows

    def _handle_at(self, y: float) -> int | None:
        """Which handle `y` is grabbing, in whichever lane it falls in."""
        top, height = self.lane_geometry(y)
        if height <= 0:
            return None
        best, best_distance = None, FOI_GRAB_PX
        for index, frequency in enumerate(self._foi):
            distance = abs(self._y_of(frequency, top, height) - y)
            if distance <= best_distance:
                best, best_distance = index, distance
        return best

    def _drag_to(self, y: float) -> None:
        """Move the dragged handle; the other one stays put."""
        frequency = self.frequency_under(y)
        if frequency <= 0:
            return
        low, high = self._foi
        scale = self.analyzer.scale
        gap = 2.0**FOI_MIN_OCTAVES
        if self._foi_drag == 0:
            low = min(max(frequency, scale.f_min), high / gap)
        else:
            high = max(min(frequency, scale.f_max), low * gap)
        self._foi = (low, high)
        # Only the handle moves: re-analysing mid-drag would cost seconds, so
        # the image underneath stays as it is until the button comes up.
        self.queue_draw()

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    @property
    def analysis_ready(self) -> bool:
        """False while the lane is still showing the progress text."""
        return self._cache is not None

    @property
    def analysis(self):
        """The finished :class:`SpectrogramCache`, or None while it builds."""
        return self._cache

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

        self._worker = threading.Thread(target=work, daemon=True, name="spectrogram")
        self._worker.start()

    def cancel_analysis(self, timeout: float = 2.0) -> None:
        """Stop any build in flight and wait briefly for it to notice."""
        self._generation += 1  # the worker checks this between bands
        self._building = False
        worker, self._worker = self._worker, None
        if worker is not None and worker.is_alive():
            worker.join(timeout)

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
        key = (
            self._cache.revision,
            self.view.start,
            self.view.frames_per_pixel,
            width,
            round(self._transpose_preview, 4),
            # Only matters while previewing, and re-rendering on every
            # selection change the rest of the time would be waste.
            self.document.selection if self._transpose_preview else None,
        )
        if key == self._image_key and self._surfaces:
            return

        self._surfaces = []
        self._buffers = []
        for channel in range(max(1, self.document.n_channels)):
            intensity = self._cache.columns(
                channel, self.view.start, self.view.frames_per_pixel, width
            )
            if self._transpose_preview:
                intensity = self._preview_rows(
                    intensity, self._selected_columns(width)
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
    # Mouse: the handles come before the selection
    # ------------------------------------------------------------------

    def do_button_press_event(self, event):
        if event.button == 1:
            handle = self._handle_at(event.y)
            if handle is not None:
                self._foi_drag = handle
                self.grab_focus()
                return True
            if self._transpose_mode:
                # The mode owns the drag; everything is measured from here,
                # in the lane it started in.
                top, height = self.lane_geometry(event.y)
                if height > 0:
                    row = (top + height - event.y) * self.analyzer.n_rows / height
                    self._transpose_from = (top, height, row)
                self._transpose_preview = 0.0
                self.grab_focus()
                return True
            if event.type == Gdk.EventType._2BUTTON_PRESS and self._split_note_at(
                event.x, event.y
            ):
                # After the FOI handles and the transpose mode, both of which
                # own the drag outright, and before taking hold of the note:
                # a double-click on one divides it instead of moving it.
                return True
            target = self._melody_target(event.x, event.y)
            if target is not None:
                index, mode = target
                self._melody_drag = (
                    index,
                    tuple(self._melody.notes[index]),
                    event.x,
                    mode,
                )
                self._melody_x, self._melody_y = event.x, event.y
                self.grab_focus()
                self.queue_draw()
                return True
            if self._drawing and self._draw_note_at(event.x, event.y):
                self.grab_focus()
                self.queue_draw()
                return True
            if self._overlay_note_at(event.x, event.y):
                # Taking hold of the notes slides them in time; the selection
                # is still there for every other pixel of the canvas.
                self._drag_x = event.x
                self._offset_drag = (event.x, self._overlay_offset)
                self.grab_focus()
                self.queue_draw()
                return True
        return TimelineCanvas.do_button_press_event(self, event)

    def do_motion_notify_event(self, event):
        if self._foi_drag is not None:
            self._drag_to(event.y)
            return True
        if self._transpose_from is not None:
            self._transpose_to(event.y)
            return True
        if self._melody_drag is not None:
            self._melody_x, self._melody_y = event.x, event.y
            self.queue_draw()
            return True
        if self._offset_drag is not None:
            self._drag_x = event.x
            self.queue_draw()
            return True
        if self._transpose_mode:
            self._set_cursor_name("ns-resize")
            return True
        if self._handle_at(event.y) is not None:
            self._set_cursor_name("ns-resize")
            self.emit(
                "position-hovered",
                self.view.x_to_frame(event.x),
                self.frequency_under(event.y),
            )
            return True
        target = self._melody_target(event.x, event.y)
        if target is not None:
            self._set_cursor_name("col-resize" if target[1] != "move" else "grab")
            return True
        if self._drawing:
            self._set_cursor_name("crosshair")
            return True
        if self._overlay_note_at(event.x, event.y):
            self._set_cursor_name("grab")
            self.emit(
                "position-hovered",
                self.view.x_to_frame(event.x),
                self.frequency_under(event.y),
            )
            return True
        return TimelineCanvas.do_motion_notify_event(self, event)

    def do_button_release_event(self, event):
        if self._foi_drag is not None and event.button == 1:
            self._foi_drag = None
            self.set_foi(*self._foi)
            return True
        if self._transpose_from is not None and event.button == 1:
            semitones = self._transpose_preview
            self._transpose_from = None
            self._transpose_preview = 0.0
            self.queue_draw()
            self.emit("transpose-requested", semitones)
            return True
        if self._melody_drag is not None and event.button == 1:
            self._melody_x, self._melody_y = event.x, event.y
            edited, label = self._finish_melody_drag()
            self.queue_draw()
            self.emit("melody-edited", edited, label)
            return True
        if self._offset_drag is not None and event.button == 1:
            self._drag_x = event.x
            offset = self.overlay_offset
            self._offset_drag = None
            self.set_overlay_offset(offset)
            self.emit("overlay-offset-changed", offset)
            return True
        return TimelineCanvas.do_button_release_event(self, event)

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

        self._draw_melody(cr, top, height, width)
        self._draw_overlay(cr, top, height, width)
        self._draw_frequency_grid(cr, top, height, width)
        self._draw_note_names(cr, top, height)
        self._draw_foi_handles(cr, top, height, width)
        self._draw_channel_label(cr, channel, top, width)
        if self._transpose_preview and channel == 0:
            self._draw_transpose_readout(cr, top, width)

    def _draw_progress(self, cr, top: float, height: float, width: int) -> None:
        text = f"Analysing… {round(self._progress * 100)}%"
        set_source(cr, PALETTE.label)
        cr.select_font_face("sans")
        cr.set_font_size(12)
        extents = cr.text_extents(text)
        cr.move_to((width - extents.width) / 2, top + height / 2)
        cr.show_text(text)

    def grid_notes(self) -> list[tuple[int, float]]:
        """(MIDI number, frequency) for every A the axis names outside the band.

        Anything the analysis cannot show is left out, and so is anything
        inside the band of interest — `_draw_note_names` draws that A itself,
        along with the rest of the naturals.
        """
        nyquist = self.document.samplerate / 2.0
        low, high = self._foi
        found = []
        for octave in _GRID_A_OCTAVES:
            midi = A4_MIDI + 12 * (octave - 4)  # A0 is MIDI 21
            frequency = A4_HZ * 2.0 ** ((midi - A4_MIDI) / 12.0)
            if not self.analyzer.f_min <= frequency <= nyquist:
                continue
            if low <= frequency <= high:
                continue
            found.append((midi, frequency))
        return found

    def _obscured_by_handle(self, y: float, top: float, height: float) -> bool:
        """An FOI handle carries its own label across this height."""
        return any(
            abs(self._y_of(edge, top, height) - y) < _GRIP_HEIGHT
            for edge in self._foi
        )

    def _draw_frequency_grid(self, cr, top: float, height: float, width: int) -> None:
        cr.select_font_face("sans")
        cr.set_font_size(9)
        cr.set_line_width(1.0)
        self._draw_frequency_ticks(cr, top, height, width)
        self._draw_a_names(cr, top, height)

    def grid_frequencies(self) -> list[float]:
        """Every gridline frequency the analysis can show: the powers of two."""
        nyquist = self.document.samplerate / 2.0
        return [
            float(2**octave)
            for octave in _GRID_OCTAVES
            if self.analyzer.f_min <= 2**octave <= nyquist
        ]

    def _draw_frequency_ticks(self, cr, top: float, height: float, width: int) -> None:
        """A line across the image and its frequency, octave by octave.

        The whole height of the lane, inside the band of interest as well as
        out: one ladder of round numbers down the left, which is what the
        notes beside it are then read against.
        """
        for frequency in self.grid_frequencies():
            y = self._y_of(frequency, top, height)
            if not top <= y <= top + height:
                continue
            if self._obscured_by_handle(y, top, height):
                continue
            set_source(cr, PALETTE.grid_line)
            cr.move_to(0, round(y) + 0.5)
            cr.line_to(width, round(y) + 0.5)
            cr.stroke()

            set_source(cr, PALETTE.ruler_text)
            cr.move_to(4, y - 3)
            cr.show_text(tick_label(frequency))

    def _draw_a_names(self, cr, top: float, height: float) -> None:
        """The As, named down the same margin as the frequencies.

        Inside the band `_draw_note_names` names every natural; out here there
        is room for one note an octave, and A is the one that fits.  Each sits
        221 cents under a kHz line — four pixels — and a frequency is printed
        above its own line while a note is printed below its own, so the two
        interleave down the margin instead of colliding.  A tick rather than a
        line: a second ladder of full-width rules four pixels off the first
        would read as a stripe.
        """
        for midi, frequency in self.grid_notes():
            y = self._y_of(frequency, top, height)
            if not top <= y <= top + height:
                continue
            if self._obscured_by_handle(y, top, height):
                continue
            # The octave gets about 24 px out here, which is room enough —
            # but a lane squeezed below its natural height has less, and a
            # name nobody can read is worse than no name.
            if abs(self._y_of(frequency * 2.0, top, height) - y) < _NOTE_LABEL_PX:
                continue
            set_source(cr, PALETTE.note_tick)
            cr.rectangle(0, round(y), _NOTE_TICK_PX, 1)
            cr.fill()
            set_source(cr, PALETTE.note_text)
            cr.move_to(_NOTE_TICK_PX + 3, round(y) + 3)
            cr.show_text(note_name(midi))

    def _draw_note_names(self, cr, top: float, height: float) -> None:
        """Name the naturals inside the band, a tick apiece.

        The dense rows are there to tell notes apart, so the band gets a
        musical ruler rather than a numeric one.  No lines across the image:
        the frequency ticks already rule the lane an octave at a time, and a
        C is never more than 38 cents from one of them, so a line per C would
        double every rule the eye has to read past.  The names drop out if the
        lane is squeezed too small to read them.

        Names and frequencies both start at the left margin, which means that
        once an octave, where a round number falls just under a C, they print
        over each other.  Deliberate: the alternative is a second column, and
        one straight edge down the axis is worth more than the handful of
        collisions it costs.
        """
        notes = white_keys_between(*self._foi)
        if not notes:
            return
        cr.select_font_face("sans")
        cr.set_font_size(8)
        cr.set_line_width(1.0)

        # A semitone is the closest two naturals ever get, so it decides
        # whether there is room for text at all.
        semitone = abs(
            self._y_of(notes[0][0] * 2.0 ** (1 / 12.0), top, height)
            - self._y_of(notes[0][0], top, height)
        )
        room_for_names = semitone >= _NOTE_LABEL_PX

        for frequency, name in notes:
            y = self._y_of(frequency, top, height)
            if not top <= y <= top + height:
                continue
            set_source(cr, PALETTE.note_tick)
            cr.rectangle(0, round(y), _NOTE_TICK_PX, 1)
            cr.fill()
            # A handle label owns its height; the notes at the very edges of
            # the band would print straight through it.
            crowded = any(
                abs(self._y_of(edge, top, height) - y) < _GRIP_HEIGHT
                for edge in self._foi
            )
            if room_for_names and not crowded:
                set_source(cr, PALETTE.note_text)
                cr.move_to(_NOTE_TICK_PX + 3, round(y) + 3)
                cr.show_text(name)

    def _draw_foi_handles(self, cr, top: float, height: float, width: int) -> None:
        """The two draggable edges of the band of interest, one line each."""
        cr.select_font_face("sans")
        cr.set_font_size(9)
        cr.set_line_width(1.0)
        for index, frequency in enumerate(self._foi):
            y = self._y_of(frequency, top, height)
            if not top - 1 <= y <= top + height + 1:
                continue
            dragging = self._foi_drag == index
            set_source(cr, PALETTE.foi_line_active if dragging else PALETTE.foi_line)
            cr.move_to(0, round(y) + 0.5)
            cr.line_to(width, round(y) + 0.5)
            cr.stroke()

            set_source(cr, PALETTE.foi_grip)
            cr.rectangle(0, round(y) - _GRIP_HEIGHT / 2, _GRIP_WIDTH, _GRIP_HEIGHT)
            cr.fill()
            # Two notches, so the grip reads as something to take hold of.
            set_source(cr, PALETTE.foi_grip_text)
            for offset in (-2, 1):
                cr.rectangle(3, round(y) + offset, _GRIP_WIDTH - 6, 1)
            cr.fill()

            label = format_hz(frequency)
            extents = cr.text_extents(label)
            set_source(cr, PALETTE.foi_grip)
            cr.move_to(_GRIP_WIDTH + 4, round(y) + extents.height / 2)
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
