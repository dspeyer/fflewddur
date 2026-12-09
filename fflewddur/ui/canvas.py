"""Shared behaviour for the timeline canvases.

The waveform and the spectrogram differ only in what they paint inside a
channel lane.  Selection dragging, zooming, scrolling, the edit cursor and the
playhead are identical, so they live here and each view implements
:meth:`draw_lane`.
"""

from __future__ import annotations

from gi.repository import Gdk, GLib, GObject, Gtk

from .theme import PALETTE, set_source

#: Grab radius, in pixels, for dragging an existing selection edge.
EDGE_GRAB_PX = 5

#: Below this a click is a click, not a zero-width drag-selection.
CLICK_SLOP_PX = 3

#: Blank canvas between one channel's lane and the next, so two lanes of the
#: same material do not read as one.
LANE_GAP_PX = 8


class TimelineCanvas(Gtk.DrawingArea):
    """A time-axis canvas with one lane per channel."""

    __gsignals__ = {
        # Pointer is over this frame and (for views with a frequency axis)
        # this frequency in Hz.  Frame is -1 once the pointer leaves.
        "position-hovered": (
            GObject.SignalFlags.RUN_FIRST,
            None,
            (GObject.TYPE_INT64, GObject.TYPE_DOUBLE),
        ),
    }

    #: Whether the lane should stretch to fill extra vertical space.  Views
    #: with a fixed vertical scale (pixels per octave) say no and scroll.
    expands_vertically = True

    def __init__(self, document, view_state, playback):
        super().__init__()
        self.document = document
        self.view = view_state
        self.playback = playback

        self._drag_mode: str | None = None  # None | "select" | "edge"
        self._drag_anchor = 0
        self._press_x = 0.0
        self._autoscroll_id = 0
        self._autoscroll_dx = 0.0

        self.set_can_focus(True)
        self.set_vexpand(self.expands_vertically)
        if not self.expands_vertically:
            self.set_valign(Gtk.Align.START)
        self.update_height_request()

        self.add_events(
            Gdk.EventMask.BUTTON_PRESS_MASK
            | Gdk.EventMask.BUTTON_RELEASE_MASK
            | Gdk.EventMask.POINTER_MOTION_MASK
            | Gdk.EventMask.LEAVE_NOTIFY_MASK
            | Gdk.EventMask.SCROLL_MASK
            | Gdk.EventMask.SMOOTH_SCROLL_MASK
            | Gdk.EventMask.KEY_PRESS_MASK
        )

        for signal in ("data-changed", "selection-changed", "cursor-changed"):
            document.connect(signal, lambda *_: self.queue_draw())
        document.connect("data-changed", lambda *_: self.update_height_request())
        view_state.connect("changed", lambda *_: self.queue_draw())
        playback.connect("position-changed", self._on_playback_position)
        playback.connect("stopped", lambda *_: self.queue_draw())

        self.connect("size-allocate", self._on_size_allocate)
        self.connect("realize", self._on_realize)

    # ------------------------------------------------------------------
    # Hooks for subclasses
    # ------------------------------------------------------------------

    def natural_lane_height(self) -> int:
        """Preferred height of one channel lane, in pixels."""
        raise NotImplementedError

    def prepare_frame(self, width: int, lane_height: float) -> None:
        """Called once per draw, before any lane is painted."""

    def draw_lane(self, cr, channel: int, top: float, height: float, width: int) -> None:
        raise NotImplementedError

    def draw_over_lanes(self, cr, width: int, height: int) -> None:
        """Anything belonging to the canvas rather than to one lane."""


    def frequency_at(self, y: float, top: float, height: float) -> float:
        """Frequency under the pointer, or -1 for views without a pitch axis."""
        return -1.0

    # ------------------------------------------------------------------
    # Housekeeping
    # ------------------------------------------------------------------

    def update_height_request(self) -> None:
        channels = max(1, self.document.n_channels)
        self.set_size_request(
            -1, self.natural_lane_height() * channels + self._total_gap()
        )

    def _total_gap(self) -> int:
        return LANE_GAP_PX * (max(1, self.document.n_channels) - 1)

    def lane_height(self) -> float:
        """Height of one channel's lane, once the gaps are taken out."""
        channels = max(1, self.document.n_channels)
        usable = self.get_allocated_height() - self._total_gap()
        return max(1.0, usable / channels)

    def lane_geometry(self, y: float) -> tuple[float, float]:
        """(top, height) of the lane `y` falls in."""
        channels = max(1, self.document.n_channels)
        height = self.lane_height()
        lane = min(max(int(y // (height + LANE_GAP_PX)), 0), channels - 1)
        return lane * (height + LANE_GAP_PX), height

    def _on_realize(self, _widget):
        window = self.get_window()
        if window is not None:
            window.set_cursor(Gdk.Cursor.new_from_name(self.get_display(), "text"))

    def _on_size_allocate(self, _widget, allocation):
        self.view.set_width(allocation.width)

    def _on_playback_position(self, playback):
        if playback.document is self.document:
            # TODO: invalidate only the playhead columns; a full redraw at
            # 30 Hz is affordable only because the analysis result is cached.
            self.queue_draw()

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def do_draw(self, cr):
        width = self.get_allocated_width()
        height = self.get_allocated_height()

        set_source(cr, PALETTE.canvas)
        cr.paint()

        if self.document.n_frames == 0:
            self._draw_placeholder(cr, width, height, "Empty document")
            return True

        channels = max(1, self.document.n_channels)
        lane_height = self.lane_height()
        self.prepare_frame(width, lane_height)
        for channel in range(channels):
            top = channel * (lane_height + LANE_GAP_PX)
            self.draw_lane(cr, channel, top, lane_height, width)

        set_source(cr, PALETTE.lane_gutter)
        for channel in range(1, channels):
            top = channel * (lane_height + LANE_GAP_PX) - LANE_GAP_PX
            cr.rectangle(0, top, width, LANE_GAP_PX)
        cr.fill()

        self.draw_over_lanes(cr, width, height)
        self._draw_selection(cr, width, height)
        self._draw_marker(cr, self.document.cursor, height, PALETTE.cursor)
        if self.playback.is_playing and self.playback.document is self.document:
            self._draw_marker(cr, self.playback.position, height, PALETTE.playhead)
        return True

    def _draw_selection(self, cr, width, height) -> None:
        selection = self.document.selection
        if selection is None:
            return
        x0 = self.view.frame_to_x(selection[0])
        x1 = self.view.frame_to_x(selection[1])
        if x1 <= 0 or x0 >= width:
            return
        set_source(cr, PALETTE.selection)
        cr.rectangle(x0, 0, x1 - x0, height)
        cr.fill()
        set_source(cr, PALETTE.selection_edge)
        cr.set_line_width(1.0)
        for x in (x0, x1):
            cr.move_to(round(x) + 0.5, 0)
            cr.line_to(round(x) + 0.5, height)
        cr.stroke()

    def _draw_marker(self, cr, frame, height, color) -> None:
        x = self.view.frame_to_x(frame)
        if -1 <= x <= self.get_allocated_width() + 1:
            set_source(cr, color)
            cr.set_line_width(1.0)
            cr.move_to(round(x) + 0.5, 0)
            cr.line_to(round(x) + 0.5, height)
            cr.stroke()

    def _draw_placeholder(self, cr, width, height, text) -> None:
        set_source(cr, PALETTE.label)
        cr.select_font_face("sans")
        cr.set_font_size(12)
        extents = cr.text_extents(text)
        cr.move_to((width - extents.width) / 2, height / 2)
        cr.show_text(text)

    # ------------------------------------------------------------------
    # Mouse
    # ------------------------------------------------------------------

    def do_button_press_event(self, event):
        if event.button != 1:
            return False
        self.grab_focus()
        frame = self.view.x_to_frame(event.x)
        self._press_x = event.x
        selection = self.document.selection

        edge = self._edge_at(event.x)
        if edge is not None and selection is not None:
            self._drag_mode = "edge"
            self._drag_anchor = selection[1] if edge == 0 else selection[0]
        elif event.state & Gdk.ModifierType.SHIFT_MASK:
            self._drag_mode = "select"
            self._drag_anchor = (
                selection[0] if selection is not None else self.document.cursor
            )
            self.document.set_selection(self._drag_anchor, frame)
        else:
            self._drag_mode = "select"
            self._drag_anchor = frame
            self.document.clear_selection()
            self.document.cursor = frame
        return True

    def frequency_under(self, y: float) -> float:
        """Frequency at `y`, or -1 for views without a pitch axis."""
        top, height = self.lane_geometry(y)
        return self.frequency_at(y, top, height) if height else -1.0

    def do_motion_notify_event(self, event):
        frequency = self.frequency_under(event.y)
        self.emit("position-hovered", self.view.x_to_frame(event.x), frequency)

        if self._drag_mode is None:
            edge = self._edge_at(event.x)
            self._set_cursor_name("col-resize" if edge is not None else "text")
            return False

        self.document.set_selection(self._drag_anchor, self.view.x_to_frame(event.x))
        self._update_autoscroll(event.x)
        return True

    def do_button_release_event(self, event):
        if event.button != 1 or self._drag_mode is None:
            return False
        if self._drag_mode == "select" and abs(event.x - self._press_x) < CLICK_SLOP_PX:
            self.document.clear_selection()
            self.document.cursor = self.view.x_to_frame(event.x)
        elif self.document.has_selection:
            self.document.cursor = self.document.selection[0]
        self._drag_mode = None
        self._stop_autoscroll()
        return True

    def do_leave_notify_event(self, _event):
        self.emit("position-hovered", -1, -1.0)
        return False

    def do_scroll_event(self, event):
        dx = dy = 0.0
        if event.direction == Gdk.ScrollDirection.SMOOTH:
            _, dx, dy = event.get_scroll_deltas()
        elif event.direction == Gdk.ScrollDirection.UP:
            dy = -1.0
        elif event.direction == Gdk.ScrollDirection.DOWN:
            dy = 1.0
        elif event.direction == Gdk.ScrollDirection.LEFT:
            dx = -1.0
        elif event.direction == Gdk.ScrollDirection.RIGHT:
            dx = 1.0

        if event.state & Gdk.ModifierType.CONTROL_MASK:
            if dy:
                self.view.zoom_by(1.25 if dy > 0 else 0.8, event.x)
            return True

        # Shift turns a vertical wheel sideways.  GTK only does this inside
        # a ScrolledWindow, and the time axis is ours, not an adjustment.
        if event.state & Gdk.ModifierType.SHIFT_MASK and not dx:
            dx, dy = dy, 0.0

        if dx:
            self.view.scroll_by_pixels(dx * self.get_allocated_width() * 0.15)
            return True
        if dy and not self.expands_vertically:
            # Tall views scroll vertically; let the scrolled window have it.
            return False
        if dy:
            self.view.scroll_by_pixels(dy * self.get_allocated_width() * 0.15)
        return True

    # ------------------------------------------------------------------
    # Drag helpers
    # ------------------------------------------------------------------

    def _edge_at(self, x: float) -> int | None:
        selection = self.document.selection
        if selection is None:
            return None
        for index, frame in enumerate(selection):
            if abs(self.view.frame_to_x(frame) - x) <= EDGE_GRAB_PX:
                return index
        return None

    def _set_cursor_name(self, name: str) -> None:
        window = self.get_window()
        if window is None:
            return
        window.set_cursor(Gdk.Cursor.new_from_name(self.get_display(), name))

    def _update_autoscroll(self, x: float) -> None:
        width = self.get_allocated_width()
        if x < 0:
            self._autoscroll_dx = max(x, -80)
        elif x > width:
            self._autoscroll_dx = min(x - width, 80)
        else:
            self._stop_autoscroll()
            return
        if not self._autoscroll_id:
            self._autoscroll_id = GLib.timeout_add(30, self._on_autoscroll)

    def _on_autoscroll(self) -> bool:
        if self._drag_mode is None:
            self._autoscroll_id = 0
            return False
        self.view.scroll_by_pixels(self._autoscroll_dx)
        edge = self.view.start if self._autoscroll_dx < 0 else self.view.end
        self.document.set_selection(self._drag_anchor, int(edge))
        return True

    def _stop_autoscroll(self) -> None:
        if self._autoscroll_id:
            GLib.source_remove(self._autoscroll_id)
            self._autoscroll_id = 0
