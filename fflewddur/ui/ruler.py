"""Time ruler drawn above the waveform."""

from __future__ import annotations

import math

from gi.repository import Gdk, Gtk

from ..core.util import format_time
from .theme import PALETTE, set_source

HEIGHT = 22

#: Smallest comfortable gap between labelled ticks, in pixels.
MIN_LABEL_SPACING = 90

#: Tick intervals in seconds, coarsening.  Chosen so labels stay round.
TICK_STEPS = (
    0.00001, 0.00002, 0.00005,
    0.0001, 0.0002, 0.0005,
    0.001, 0.002, 0.005,
    0.01, 0.02, 0.05,
    0.1, 0.2, 0.5,
    1, 2, 5, 10, 15, 30,
    60, 120, 300, 600, 900, 1800,
    3600, 7200, 10800,
)


class TimeRuler(Gtk.DrawingArea):
    """Ticks and timecode labels, sharing the waveform's ViewState."""

    __gtype_name__ = "FflewddurTimeRuler"

    def __init__(self, document, view_state):
        super().__init__()
        self.document = document
        self.view = view_state
        self.set_size_request(-1, HEIGHT)
        self.add_events(
            Gdk.EventMask.BUTTON_PRESS_MASK | Gdk.EventMask.BUTTON1_MOTION_MASK
        )
        view_state.connect("changed", lambda *_: self.queue_draw())
        document.connect("data-changed", lambda *_: self.queue_draw())
        document.connect("cursor-changed", lambda *_: self.queue_draw())

    def do_draw(self, cr):
        width = self.get_allocated_width()
        height = self.get_allocated_height()

        set_source(cr, PALETTE.ruler_bg)
        cr.paint()
        set_source(cr, PALETTE.ruler_tick)
        cr.set_line_width(1.0)
        cr.move_to(0, height - 0.5)
        cr.line_to(width, height - 0.5)
        cr.stroke()

        samplerate = self.document.samplerate
        if samplerate <= 0 or self.view.frames_per_pixel <= 0:
            return True

        seconds_per_pixel = self.view.frames_per_pixel / samplerate
        step = _choose_step(seconds_per_pixel)
        minor = step / 5.0
        precision = _precision_for(step)

        start_time = self.view.start / samplerate
        end_time = self.view.end / samplerate

        cr.select_font_face("sans")
        cr.set_font_size(10)

        # Minor ticks first, so major ticks draw over them.
        set_source(cr, PALETTE.ruler_tick_minor)
        index = math.floor(start_time / minor)
        while index * minor <= end_time:
            x = round(self.view.frame_to_x(index * minor * samplerate)) + 0.5
            cr.move_to(x, height - 4)
            cr.line_to(x, height)
            index += 1
        cr.stroke()

        index = math.floor(start_time / step)
        while index * step <= end_time:
            t = index * step
            x = round(self.view.frame_to_x(t * samplerate)) + 0.5
            set_source(cr, PALETTE.ruler_tick)
            cr.move_to(x, height - 8)
            cr.line_to(x, height)
            cr.stroke()
            if t >= 0:
                set_source(cr, PALETTE.ruler_text)
                cr.move_to(x + 4, height - 10)
                cr.show_text(format_time(int(round(t * samplerate)), samplerate, precision))
            index += 1

        cursor_x = self.view.frame_to_x(self.document.cursor)
        if -1 <= cursor_x <= width + 1:
            set_source(cr, PALETTE.cursor)
            cr.move_to(cursor_x, height)
            cr.line_to(cursor_x - 4, height - 6)
            cr.line_to(cursor_x + 4, height - 6)
            cr.close_path()
            cr.fill()
        return True

    def do_button_press_event(self, event):
        if event.button == 1:
            self.document.cursor = self.view.x_to_frame(event.x)
            return True
        return False

    def do_motion_notify_event(self, event):
        if event.state & Gdk.ModifierType.BUTTON1_MASK:
            self.document.cursor = self.view.x_to_frame(event.x)
            return True
        return False


def _choose_step(seconds_per_pixel: float) -> float:
    target = MIN_LABEL_SPACING * seconds_per_pixel
    for step in TICK_STEPS:
        if step >= target:
            return float(step)
    return float(TICK_STEPS[-1])


def _precision_for(step: float) -> int:
    """Enough decimals that adjacent labels never read the same."""
    for precision in range(6):
        if step >= 10.0 ** -precision:
            return precision
    return 6
