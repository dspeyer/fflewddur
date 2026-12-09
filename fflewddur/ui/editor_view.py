"""One editor tab: ruler, canvases, scrollbar and a per-document info strip.

The waveform and the spectrogram are stacked in a vertically scrolling area.
The spectrogram is taller than any window (48 px per octave, per channel), so
it scrolls rather than squashes; the waveform keeps its place above it.
"""

from __future__ import annotations

from gi.repository import GObject, Gtk

from ..core.util import describe_pitch, format_hz, format_time
from .ruler import TimeRuler
from .spectrogram import SpectrogramView
from .viewstate import ViewState
from .waveform import WaveformView

ZOOM_STEP = 1.6

#: Tenths in the info row.  It is read at a glance and sits next to a moving
#: pointer readout, so the digit is always printed, zero or not: a field that
#: changes width makes the whole row jump.
ROW_PRECISION = 1


def row_time(frames: int, samplerate: int) -> str:
    return format_time(frames, samplerate, ROW_PRECISION)


def _widest_pitch_tail(samplerate: int) -> int:
    """Longest " · 466 Hz · A#4 +0¢" this file can produce, in characters.

    Sampled rather than reasoned about: where kHz arrives, where the octave
    number gains a digit and where the cents gain a sign all interact.
    """
    nyquist = max(samplerate / 2.0, 40.0)
    steps = 200
    ratio = (nyquist / 20.0) ** (1.0 / (steps - 1))
    widest = 0
    frequency = 20.0
    for _ in range(steps):
        tail = f" · {format_hz(frequency)} · {describe_pitch(frequency)}"
        widest = max(widest, len(tail))
        frequency *= ratio
    return widest


_CHANNEL_LAYOUTS = {1: "Mono", 2: "Stereo", 4: "Quad", 6: "5.1"}


class EditorView(Gtk.Box):
    """The whole visual editor for a single :class:`AudioDocument`."""

    __gtype_name__ = "FflewddurEditorView"

    __gsignals__ = {
        # A MIDI overlay was loaded, hidden, shown or closed.
        "overlay-changed": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }

    def __init__(self, document, playback):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.document = document
        self.playback = playback
        self.view = ViewState(document)
        self.overlay = None
        self.overlay_visible = True
        self.overlay_offset = 0.0
        self.use_flats = False
        self._midi_updating = False

        self.ruler = TimeRuler(document, self.view)
        self.waveform = WaveformView(document, self.view, playback)
        self.spectrogram = SpectrogramView(document, self.view, playback)
        self.scrollbar = Gtk.Scrollbar(
            orientation=Gtk.Orientation.HORIZONTAL, adjustment=self.view.adjustment
        )

        self.pack_start(self.ruler, False, False, 0)
        self.pack_start(self._build_canvas_area(), True, True, 0)
        self.pack_start(self.scrollbar, False, False, 0)
        self.pack_start(self._build_info_bar(), False, False, 0)

        for signal in ("data-changed", "selection-changed", "cursor-changed"):
            document.connect(signal, lambda *_: self._refresh_info())
        document.connect("melody-changed", self._on_melody_changed)
        for canvas in (self.waveform, self.spectrogram):
            canvas.connect("position-hovered", self._on_hover)
        self.spectrogram.connect("overlay-offset-changed", self._on_overlay_dragged)
        self.spectrogram.connect("melody-edited", self._on_melody_edited)
        playback.connect("position-changed", self._on_playback_position)
        self._refresh_info()
        self.show_all()

    def _build_canvas_area(self) -> Gtk.Widget:
        """The spectrogram, optionally under a waveform strip, on a draggable split."""
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        # Overlay scrollbars keep the spectrogram exactly as wide as the
        # waveform and the ruler; a space-taking one would shift its time axis.
        scroller.set_overlay_scrolling(True)
        scroller.add(self.spectrogram)

        # show_all() would otherwise undo the waveform's hidden default.
        self.waveform.set_no_show_all(True)

        self._pane = Gtk.Paned(orientation=Gtk.Orientation.VERTICAL)
        self._pane.pack1(self.waveform, True, False)
        self._pane.pack2(scroller, True, True)
        return self._pane

    def _on_playback_position(self, playback) -> None:
        """Keep the playhead on screen while it runs past the right edge."""
        if playback.document is self.document:
            self.view.ensure_visible(playback.position)

    # ------------------------------------------------------------------
    # Info strip
    # ------------------------------------------------------------------

    def _build_info_bar(self) -> Gtk.Widget:
        """The tab's one row: what the file is, what is selected, what is
        under the pointer, and the overlay's controls when there is one."""
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        bar.set_border_width(4)

        self.format_label = Gtk.Label(xalign=0.0)
        self.selection_label = Gtk.Label(xalign=0.0)
        # Held at a fixed width: it changes on every pointer move, and it is
        # the rightmost thing in the row, so anything it does to its own size
        # shoves the overlay controls back and forth.
        self.cursor_label = Gtk.Label(xalign=1.0)
        self.cursor_label.set_ellipsize(3)  # Pango.EllipsizeMode.END
        self._cursor_tail_chars = _widest_pitch_tail(self.document.samplerate)
        self._cursor_chars = 0

        for label in (self.format_label, self.selection_label, self.cursor_label):
            label.get_style_context().add_class("dim-label")

        bar.pack_start(self.format_label, False, False, 0)
        bar.pack_start(Gtk.Separator(orientation=Gtk.Orientation.VERTICAL), False, False, 0)
        bar.pack_start(self.selection_label, False, False, 0)
        bar.pack_end(self.cursor_label, False, False, 0)
        bar.pack_end(self._build_overlay_controls(), False, False, 0)
        return bar

    def _build_overlay_controls(self) -> Gtk.Widget:
        """Which overlay is loaded, and the three things you can do to it."""
        self.midi_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
        self.midi_label = Gtk.Label(xalign=1.0)
        self.midi_label.set_ellipsize(3)  # Pango.EllipsizeMode.END
        self.midi_label.set_max_width_chars(22)
        self.midi_label.get_style_context().add_class("dim-label")
        # Its own label, so a long filename ellipsizes without taking the
        # offset with it.
        self.midi_offset_label = Gtk.Label(xalign=1.0)
        self.midi_offset_label.get_style_context().add_class("dim-label")

        # The one button here that does something to the audio rather than to
        # the view, so it keeps its frame: the border is what says "press me".
        # Wired to the action, so it greys itself out when there is no
        # selection to search in.
        self.midi_snap = Gtk.Button(focus_on_click=False)
        self.midi_snap.add(
            Gtk.Image.new_from_icon_name("go-jump-symbolic", Gtk.IconSize.MENU)
        )
        self.midi_snap.set_tooltip_text(
            "Snap: shift the overlay to fit the notes to the audio, "
            "within the selection"
        )
        self.midi_snap.set_action_name("win.snap-midi")

        self.midi_toggle = Gtk.ToggleButton(
            relief=Gtk.ReliefStyle.NONE, focus_on_click=False
        )
        # An open eye means the notes are on screen; the tooltip says what
        # clicking will do, since the icon is saying what is true now.
        self.midi_eye = Gtk.Image.new_from_icon_name(
            "view-reveal-symbolic", Gtk.IconSize.MENU
        )
        self.midi_toggle.add(self.midi_eye)
        self.midi_toggle.connect("toggled", self._on_midi_toggled)

        close = Gtk.Button(relief=Gtk.ReliefStyle.NONE, focus_on_click=False)
        close.add(Gtk.Image.new_from_icon_name("window-close-symbolic", Gtk.IconSize.MENU))
        close.set_tooltip_text("Close the overlay")
        close.connect("clicked", lambda *_: self.set_overlay(None))

        for child in (
            self.midi_label,
            self.midi_offset_label,
            self.midi_snap,
            self.midi_toggle,
            close,
            # Trailing, so it hides along with the rest of the cluster.
            Gtk.Separator(orientation=Gtk.Orientation.VERTICAL),
        ):
            self.midi_box.pack_start(child, False, False, 0)

        # Nothing to show until a file is loaded.
        self.midi_box.set_no_show_all(True)
        return self.midi_box

    def _refresh_overlay_controls(self) -> None:
        if self.overlay is None:
            self.midi_box.hide()
            return
        # no_show_all keeps the window's show_all away from this box, but it
        # also blocks show_all *on* the box, so the children are shown one by
        # one and the box itself with a plain show(), which ignores the flag.
        for child in self.midi_box.get_children():
            child.show_all()
        self.midi_box.show()

        self.midi_label.set_text(self.overlay.name)
        self.midi_label.set_tooltip_text(
            f"{self.overlay.path} — {len(self.overlay)} notes"
            if self.overlay.path
            else self.overlay.name
        )
        self.midi_offset_label.set_text(
            f"{self.overlay_offset:+.2f} s" if abs(self.overlay_offset) >= 0.005 else ""
        )
        # Setting the toggle would otherwise bounce straight back here.
        self._midi_updating = True
        try:
            self.midi_toggle.set_active(self.overlay_visible)
            self._show_midi_eye(self.overlay_visible)
        finally:
            self._midi_updating = False

    def _show_midi_eye(self, showing: bool) -> None:
        self.midi_eye.set_from_icon_name(
            "view-reveal-symbolic" if showing else "view-conceal-symbolic",
            Gtk.IconSize.MENU,
        )
        self.midi_toggle.set_tooltip_text(
            "Hide the overlaid notes" if showing else "Show the overlaid notes"
        )

    def _on_midi_toggled(self, button) -> None:
        if self._midi_updating:
            return
        self._show_midi_eye(button.get_active())
        self.set_overlay_visible(button.get_active())

    def _refresh_info(self) -> None:
        doc = self.document
        rate = doc.samplerate
        layout = _CHANNEL_LAYOUTS.get(doc.n_channels, f"{doc.n_channels} channels")
        self.format_label.set_text(
            f"{rate / 1000:g} kHz · {layout} · {row_time(doc.n_frames, rate)}"
        )
        self.selection_label.set_text(self._selection_text())
        self._size_cursor_field()
        self.cursor_label.set_text(f"Cursor {row_time(doc.cursor, rate)}")

    def _size_cursor_field(self) -> None:
        """Reserve room for the longest readout this file can show.

        Only the duration moves it — editing a file past a minute or an hour
        widens the timestamp — so this is a no-op nearly every time.
        """
        doc = self.document
        longest_time = row_time(max(doc.n_frames, 1), doc.samplerate)
        # One to spare: the width is counted in average characters, and a
        # readout is mostly digits, which are usually narrower than that.
        chars = 1 + max(
            len(f"Cursor {longest_time}"),
            len(longest_time) + self._cursor_tail_chars,
        )
        if chars != self._cursor_chars:
            self._cursor_chars = chars
            self.cursor_label.set_width_chars(chars)
            self.cursor_label.set_max_width_chars(chars)

    def _selection_text(self) -> str:
        doc = self.document
        if not doc.has_selection:
            return "No selection"
        start, end = doc.selection
        rate = doc.samplerate
        return (
            f"Selection {row_time(start, rate)} – {row_time(end, rate)}"
            f"  ({row_time(end - start, rate)})"
        )

    def _on_hover(self, _widget, frame: int, frequency: float) -> None:
        if frame < 0:
            self.cursor_label.set_text(
                f"Cursor {row_time(self.document.cursor, self.document.samplerate)}"
            )
            return
        text = row_time(frame, self.document.samplerate)
        if frequency > 0:
            text += (
                f" · {format_hz(frequency)}"
                f" · {describe_pitch(frequency, self.use_flats)}"
            )
        self.cursor_label.set_text(text)

    def set_use_flats(self, flats: bool) -> None:
        """Spell black notes as flats rather than sharps, here and on the canvas."""
        self.use_flats = bool(flats)
        self.spectrogram.set_use_flats(self.use_flats)
        # The readout is rewritten on the next pointer move; the cursor line
        # it falls back to has no pitch in it, so there is nothing to redo.

    # ------------------------------------------------------------------
    # Zoom, driven by window actions
    # ------------------------------------------------------------------

    def zoom_in(self) -> None:
        self.view.zoom_by(1.0 / ZOOM_STEP)

    def zoom_out(self) -> None:
        self.view.zoom_by(ZOOM_STEP)

    def zoom_fit(self) -> None:
        self.view.zoom_to_fit()

    def zoom_to_selection(self) -> None:
        if self.document.has_selection:
            self.view.zoom_to_range(*self.document.selection)

    def scroll_to_cursor(self) -> None:
        self.view.ensure_visible(self.document.cursor)

    def grab_canvas_focus(self) -> None:
        # A hidden widget cannot take focus, and the waveform usually is one.
        canvas = self.waveform if self.waveform_visible else self.spectrogram
        canvas.grab_focus()

    # ------------------------------------------------------------------
    # MIDI overlay
    # ------------------------------------------------------------------

    def set_overlay(self, overlay) -> None:
        """Show `overlay` over the spectrogram, or None to close it."""
        self.overlay = overlay
        self.overlay_visible = overlay is not None
        self.overlay_offset = 0.0
        self._apply_overlay()

    @property
    def melody(self):
        """The notes over the analysis; the document keeps them, for undo."""
        return self.document.melody

    def set_melody(self, melody, label: str = "Edit Notes") -> None:
        """Show notes over the analysis, or None to clear them.  Undoable."""
        self.document.set_melody(melody, label)

    def _on_melody_edited(self, _spectrogram, melody, label) -> None:
        """A note was edited on the canvas; record it in the history."""
        self.document.set_melody(melody, label)
        # An edit that changed nothing pushes nothing, and the canvas is left
        # holding an equal copy; give it back the document's own.
        self.spectrogram.set_melody(self.document.melody)

    def _on_melody_changed(self, _document) -> None:
        self.spectrogram.set_melody(self.document.melody)
        self.emit("overlay-changed")

    def set_overlay_visible(self, visible: bool) -> None:
        self.overlay_visible = bool(visible)
        self._apply_overlay()

    def set_overlay_offset(self, seconds: float) -> None:
        """Slide the overlay in time, in seconds."""
        self.overlay_offset = float(seconds)
        self.spectrogram.set_overlay_offset(self.overlay_offset)
        self._refresh_overlay_controls()
        self.emit("overlay-changed")

    def _apply_overlay(self) -> None:
        showing = self.overlay if self.overlay_visible else None
        self.spectrogram.set_overlay(showing, self.overlay_offset)
        self._refresh_overlay_controls()
        self.emit("overlay-changed")

    def _on_overlay_dragged(self, _spectrogram, seconds: float) -> None:
        self.set_overlay_offset(seconds)

    # ------------------------------------------------------------------
    # Waveform
    # ------------------------------------------------------------------

    @property
    def waveform_visible(self) -> bool:
        return self.waveform.get_visible()

    def set_waveform_visible(self, visible: bool) -> None:
        if visible and not self.waveform.get_visible():
            self._pane.set_position(self._default_split())
        self.waveform.set_visible(visible)

    def _default_split(self) -> int:
        """A waveform strip over the spectrogram, never thinner than its lanes."""
        height = self._pane.get_allocated_height()
        minimum, _ = self.waveform.get_preferred_height()
        return max(minimum, height // 4)
