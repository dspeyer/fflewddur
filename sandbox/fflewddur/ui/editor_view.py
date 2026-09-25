"""One editor tab: ruler, canvases, scrollbar and a per-document info strip.

The waveform and the spectrogram are stacked in a vertically scrolling area.
The spectrogram is taller than any window (48 px per octave, per channel), so
it scrolls rather than squashes; the waveform keeps its place above it.
"""

from __future__ import annotations

from gi.repository import GObject, Gtk

from ..core.util import format_hz, format_time
from .ruler import TimeRuler
from .spectrogram import SpectrogramView
from .viewstate import ViewState
from .waveform import WaveformView

ZOOM_STEP = 1.6

_CHANNEL_LAYOUTS = {1: "Mono", 2: "Stereo", 4: "Quad", 6: "5.1"}

_SUBTYPE_LABELS = {
    "PCM_S8": "8-bit PCM",
    "PCM_U8": "8-bit PCM",
    "PCM_16": "16-bit PCM",
    "PCM_24": "24-bit PCM",
    "PCM_32": "32-bit PCM",
    "FLOAT": "32-bit float",
    "DOUBLE": "64-bit float",
    "VORBIS": "Vorbis",
    "OPUS": "Opus",
    "MPEG_LAYER_III": "MP3",
}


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
        for canvas in (self.waveform, self.spectrogram):
            canvas.connect("position-hovered", self._on_hover)
        self.spectrogram.connect("overlay-offset-changed", self._on_overlay_dragged)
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
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        bar.set_border_width(4)

        self.format_label = Gtk.Label(xalign=0.0)
        self.selection_label = Gtk.Label(xalign=0.0)
        self.cursor_label = Gtk.Label(xalign=1.0)

        for label in (self.format_label, self.selection_label, self.cursor_label):
            label.get_style_context().add_class("dim-label")

        bar.pack_start(self.format_label, False, False, 0)
        bar.pack_start(Gtk.Separator(orientation=Gtk.Orientation.VERTICAL), False, False, 0)
        bar.pack_start(self.selection_label, False, False, 0)
        bar.pack_end(self.cursor_label, False, False, 0)
        return bar

    def _refresh_info(self) -> None:
        doc = self.document
        rate = doc.samplerate
        layout = _CHANNEL_LAYOUTS.get(doc.n_channels, f"{doc.n_channels} channels")
        depth = _SUBTYPE_LABELS.get(doc.subtype or "", doc.subtype or "32-bit float")
        self.format_label.set_text(
            f"{rate / 1000:g} kHz · {layout} · {depth} · {format_time(doc.n_frames, rate)}"
        )
        self.selection_label.set_text(self._selection_text())
        self.cursor_label.set_text(f"Cursor {format_time(doc.cursor, rate)}")

    def _selection_text(self) -> str:
        doc = self.document
        if not doc.has_selection:
            return "No selection"
        start, end = doc.selection
        rate = doc.samplerate
        return (
            f"Selection {format_time(start, rate)} – {format_time(end, rate)}"
            f"  ({format_time(end - start, rate)} · {end - start:,} samples)"
        )

    def _on_hover(self, _widget, frame: int, frequency: float) -> None:
        if frame < 0:
            self.cursor_label.set_text(
                f"Cursor {format_time(self.document.cursor, self.document.samplerate)}"
            )
            return
        text = format_time(frame, self.document.samplerate)
        if frequency > 0:
            text += f" · {format_hz(frequency)}"
        self.cursor_label.set_text(text)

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

    def set_overlay_visible(self, visible: bool) -> None:
        self.overlay_visible = bool(visible)
        self._apply_overlay()

    def set_overlay_offset(self, seconds: float) -> None:
        """Slide the overlay in time, in seconds."""
        self.overlay_offset = float(seconds)
        self.spectrogram.set_overlay_offset(self.overlay_offset)
        self.emit("overlay-changed")

    def _apply_overlay(self) -> None:
        showing = self.overlay if self.overlay_visible else None
        self.spectrogram.set_overlay(showing, self.overlay_offset)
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
