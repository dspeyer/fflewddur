"""The main window: menu bar, toolbar, tabbed editors, status bar."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from gi.repository import Gio, GLib, Gtk

from .. import APP_NAME
from ..core import audio_io
from ..core.document import AudioDocument
from ..core.midi import MidiError, read_midi
from ..dsp.align import best_offset
from ..dsp import EFFECTS_BY_ID
from . import dialogs, menus
from .editor_view import EditorView

#: Length of a default "Insert Silence", in seconds.
SILENCE_SECONDS = 1.0

#: How long a transient status message stays up, in milliseconds.
STATUS_TIMEOUT_MS = 6000


class MainWindow(Gtk.ApplicationWindow):
    """Single window hosting every open document as a tab."""

    __gtype_name__ = "FflewddurMainWindow"

    def __init__(self, application):
        super().__init__(application=application, title=APP_NAME)
        self.set_default_size(1100, 700)

        self.playback = application.playback
        self.clipboard = application.audio_clipboard
        self._status_timeout = 0
        # Showing the waveform is a window-wide choice, so tabs agree and a
        # new tab opens the way the last one looked.  The spectrogram is not
        # optional: it is what the editor shows.
        self._waveform_visible = False
        self._midi_updating = False

        self._build_ui()
        self._create_actions()
        self.playback.connect("started", lambda *_: self._update_actions())
        self.playback.connect("stopped", lambda *_: self._update_actions())
        self.connect("delete-event", self._on_delete_event)
        self._update_actions()

    def _on_delete_event(self, *_args) -> bool:
        # Returning True keeps the window open; the user cancelled a save.
        return not self.close_all_editors()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.add(root)

        root.pack_start(Gtk.MenuBar.new_from_model(menus.build_menubar()), False, False, 0)
        root.pack_start(self._build_toolbar(), False, False, 0)

        self.notebook = Gtk.Notebook(scrollable=True, show_border=False)
        self.notebook.connect("switch-page", self._on_switch_page)
        self.notebook.connect("page-removed", lambda *_: self._update_actions())
        root.pack_start(self.notebook, True, True, 0)

        self.placeholder = self._build_placeholder()
        root.pack_start(self.placeholder, True, True, 0)

        root.pack_start(self._build_status_bar(), False, False, 0)

    def _build_toolbar(self) -> Gtk.Widget:
        toolbar = Gtk.Toolbar()
        toolbar.set_style(Gtk.ToolbarStyle.ICONS)
        toolbar.get_style_context().add_class("primary-toolbar")
        for entry in menus.TOOLBAR_ITEMS:
            if entry is None:
                toolbar.insert(Gtk.SeparatorToolItem(), -1)
                continue
            icon, tooltip, action = entry
            button = Gtk.ToolButton(icon_name=icon, label=tooltip)
            button.set_tooltip_text(tooltip)
            button.set_action_name(action)
            toolbar.insert(button, -1)
        return toolbar

    def _build_placeholder(self) -> Gtk.Widget:
        """Shown instead of the notebook when nothing is open."""
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        box.set_valign(Gtk.Align.CENTER)
        icon = Gtk.Image.new_from_icon_name("audio-x-generic", Gtk.IconSize.DIALOG)
        icon.set_pixel_size(64)
        icon.get_style_context().add_class("dim-label")
        title = Gtk.Label()
        title.set_markup("<big>No audio open</big>")
        title.get_style_context().add_class("dim-label")
        hint = Gtk.Label(label="Open a file (Ctrl+O) or create a new one (Ctrl+N).")
        hint.get_style_context().add_class("dim-label")
        box.pack_start(icon, False, False, 0)
        box.pack_start(title, False, False, 0)
        box.pack_start(hint, False, False, 0)
        return box

    def _build_status_bar(self) -> Gtk.Widget:
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        bar.set_border_width(4)
        self.status_label = Gtk.Label(xalign=0.0, label="Ready")
        self.status_label.set_ellipsize(3)  # Pango.EllipsizeMode.END
        self.backend_label = Gtk.Label(xalign=1.0, label=f"Audio: {self.playback.description}")
        for label in (self.status_label, self.backend_label):
            label.get_style_context().add_class("dim-label")
        bar.pack_start(self.status_label, True, True, 0)
        bar.pack_end(self.backend_label, False, False, 0)
        bar.pack_end(Gtk.Separator(orientation=Gtk.Orientation.VERTICAL), False, False, 0)
        bar.pack_end(self._build_midi_status(), False, False, 0)
        return bar

    def _build_midi_status(self) -> Gtk.Widget:
        """Which overlay is loaded, and the two things you can do to it."""
        self.midi_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
        self.midi_label = Gtk.Label(xalign=1.0)
        self.midi_label.set_ellipsize(3)  # Pango.EllipsizeMode.END
        self.midi_label.set_max_width_chars(22)
        self.midi_label.get_style_context().add_class("dim-label")
        # Its own label, so a long filename ellipsizes without taking the
        # offset with it.
        self.midi_offset_label = Gtk.Label(xalign=1.0)
        self.midi_offset_label.get_style_context().add_class("dim-label")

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

        # Wired to the action, so it greys itself out when there is no
        # selection to search in.
        self.midi_snap = Gtk.Button(
            label="Snap", relief=Gtk.ReliefStyle.NONE, focus_on_click=False
        )
        self.midi_snap.set_tooltip_text(
            "Shift the overlay to fit the notes to the audio, within the selection"
        )
        self.midi_snap.set_action_name("win.snap-midi")

        close = Gtk.Button(relief=Gtk.ReliefStyle.NONE, focus_on_click=False)
        close.add(Gtk.Image.new_from_icon_name("window-close-symbolic", Gtk.IconSize.MENU))
        close.set_tooltip_text("Close the overlay")
        close.connect("clicked", lambda *_: self._with_editor(EditorView.set_overlay, None))

        self.midi_box.pack_start(self.midi_label, False, False, 0)
        self.midi_box.pack_start(self.midi_snap, False, False, 0)
        self.midi_box.pack_start(self.midi_offset_label, False, False, 0)
        self.midi_box.pack_start(self.midi_toggle, False, False, 0)
        self.midi_box.pack_start(close, False, False, 0)
        # Nothing to show until a file is loaded.
        self.midi_box.set_no_show_all(True)
        return self.midi_box

    def _refresh_midi_status(self) -> None:
        editor = self.current_editor
        overlay = editor.overlay if editor is not None else None
        if overlay is None:
            self.midi_box.hide()
            return
        # no_show_all keeps the window's show_all away from this box, but it
        # also blocks show_all *on* the box, so the children are shown one by
        # one and the box itself with a plain show(), which ignores the flag.
        for child in self.midi_box.get_children():
            child.show_all()
        self.midi_box.show()
        offset = editor.overlay_offset
        self.midi_label.set_text(overlay.name)
        self.midi_offset_label.set_text(
            f"{offset:+.2f} s" if abs(offset) >= 0.005 else ""
        )
        self.midi_label.set_tooltip_text(
            f"{overlay.path} — {len(overlay)} notes" if overlay.path else overlay.name
        )
        # The handler would bounce straight back into the editor.
        with self._midi_toggle_held():
            self.midi_toggle.set_active(editor.overlay_visible)
            self._show_midi_eye(editor.overlay_visible)

    @contextmanager
    def _midi_toggle_held(self):
        self._midi_updating = True
        try:
            yield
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
        showing = button.get_active()
        self._show_midi_eye(showing)
        self._with_editor(EditorView.set_overlay_visible, showing)

    def do_show(self):
        Gtk.ApplicationWindow.do_show(self)
        self._update_placeholder()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _create_actions(self) -> None:
        handlers = {
            "save": self._on_save,
            "save-as": self._on_save_as,
            "close-tab": self._on_close_tab,
            "undo": self._on_undo,
            "redo": self._on_redo,
            "cut": self._on_cut,
            "copy": self._on_copy,
            "paste": self._on_paste,
            "delete": self._on_delete,
            "trim": self._on_trim,
            "open-midi": self._on_open_midi,
            "snap-midi": self._on_snap_midi,
            "insert-silence": self._on_insert_silence,
            "select-all": self._on_select_all,
            "select-none": self._on_select_none,
            "play": self._on_play,
            "pause": self._on_pause,
            "stop": self._on_stop,
            "go-start": self._on_go_start,
            "go-end": self._on_go_end,
            "zoom-in": lambda *_: self._with_editor(EditorView.zoom_in),
            "zoom-out": lambda *_: self._with_editor(EditorView.zoom_out),
            "zoom-fit": lambda *_: self._with_editor(EditorView.zoom_fit),
            "zoom-selection": lambda *_: self._with_editor(EditorView.zoom_to_selection),
        }
        for name, handler in handlers.items():
            action = Gio.SimpleAction.new(name, None)
            action.connect("activate", handler)
            self.add_action(action)

        effect_action = Gio.SimpleAction.new("effect", GLib.VariantType.new("s"))
        effect_action.connect("activate", self._on_effect)
        self.add_action(effect_action)

        waveform_action = Gio.SimpleAction.new_stateful(
            "show-waveform", None, GLib.Variant("b", False)
        )
        waveform_action.connect("change-state", self._on_show_waveform)
        self.add_action(waveform_action)

    def _update_actions(self) -> None:
        editor = self.current_editor
        doc = editor.document if editor else None
        has_doc = doc is not None
        has_selection = bool(doc and doc.has_selection)
        has_audio = bool(doc and doc.n_frames)

        enabled = {
            "save": has_doc and doc.is_dirty,
            "save-as": has_doc,
            "close-tab": has_doc,
            "undo": has_doc and doc.undo_stack.can_undo,
            "redo": has_doc and doc.undo_stack.can_redo,
            "cut": has_selection,
            "copy": has_selection,
            "paste": has_doc and not self.clipboard.is_empty,
            "delete": has_selection,
            "trim": has_selection,
            "insert-silence": has_doc,
            "select-all": has_audio,
            "select-none": has_selection,
            "play": has_audio,
            "pause": self.playback.is_playing,
            "stop": self.playback.is_playing,
            "go-start": has_doc,
            "go-end": has_doc,
            "zoom-in": has_audio,
            "zoom-out": has_audio,
            "zoom-fit": has_audio,
            "zoom-selection": has_selection,
            "effect": has_audio,
            "show-waveform": has_doc,
            "open-midi": has_doc,
            # Nothing to search without a selection to search inside.
            "snap-midi": has_selection and editor is not None and editor.overlay,
        }
        for name, is_enabled in enabled.items():
            action = self.lookup_action(name)
            if action is not None:
                action.set_enabled(bool(is_enabled))

        self.set_title(f"{doc.title} — {APP_NAME}" if doc else APP_NAME)
        self._refresh_midi_status()

    # ------------------------------------------------------------------
    # Tabs
    # ------------------------------------------------------------------

    @property
    def current_editor(self) -> EditorView | None:
        page = self.notebook.get_current_page()
        if page < 0:
            return None
        return self.notebook.get_nth_page(page)

    @property
    def editors(self) -> list[EditorView]:
        return [
            self.notebook.get_nth_page(i) for i in range(self.notebook.get_n_pages())
        ]

    def _with_editor(self, method, *args) -> None:
        editor = self.current_editor
        if editor is not None:
            method(editor, *args)

    def add_document(self, document: AudioDocument) -> EditorView:
        """Open `document` in a new tab and focus it."""
        editor = EditorView(document, self.playback)
        page = self.notebook.append_page(editor, self._build_tab_label(editor))
        self.notebook.set_tab_reorderable(editor, True)
        self.notebook.show_all()
        self.notebook.set_current_page(page)
        editor.set_waveform_visible(self._waveform_visible)
        self._update_placeholder()

        editor.connect("overlay-changed", self._on_overlay_changed)
        document.connect("state-changed", lambda *_: self._on_document_state(editor))
        document.connect("selection-changed", lambda *_: self._update_actions())
        document.connect("data-changed", lambda *_: self._update_actions())

        # The canvas has no width until it is laid out, so fitting the whole
        # file into view has to wait for the first allocation.
        GLib.idle_add(self._fit_once, editor)
        self._update_actions()
        return editor

    def _fit_once(self, editor: EditorView) -> bool:
        if editor.get_parent() is not None:
            editor.zoom_fit()
            editor.grab_canvas_focus()
        return False

    def _build_tab_label(self, editor: EditorView) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
        label = Gtk.Label(label=editor.document.title)
        label.set_ellipsize(3)  # Pango.EllipsizeMode.END
        # An ellipsizing label asks for no width at all, which collapses the
        # tab to "..."; width_chars sets the floor, max_width_chars the cap.
        label.set_width_chars(10)
        label.set_max_width_chars(24)
        close = Gtk.Button(relief=Gtk.ReliefStyle.NONE, focus_on_click=False)
        close.add(Gtk.Image.new_from_icon_name("window-close-symbolic", Gtk.IconSize.MENU))
        close.set_tooltip_text("Close")
        close.connect("clicked", lambda *_: self.close_editor(editor))
        box.pack_start(label, True, True, 0)
        box.pack_start(close, False, False, 0)
        box.show_all()
        editor._tab_label = label  # refreshed on state-changed
        return box

    def _on_document_state(self, editor: EditorView) -> None:
        label = getattr(editor, "_tab_label", None)
        if label is not None:
            label.set_text(editor.document.title)
            label.set_tooltip_text(str(editor.document.path or editor.document.name))
        if editor is self.current_editor:
            self._update_actions()

    def _on_switch_page(self, _notebook, _page, _index) -> None:
        # The notebook's own "current page" is still the old one during this
        # signal, so defer until it has settled.
        GLib.idle_add(self._update_actions)

    def _update_placeholder(self) -> None:
        empty = self.notebook.get_n_pages() == 0
        self.notebook.set_visible(not empty)
        self.placeholder.set_visible(empty)
        if empty:
            self.placeholder.show_all()

    def close_editor(self, editor: EditorView, force: bool = False) -> bool:
        """Close one tab.  Returns False if the user cancelled."""
        document = editor.document
        if not force and document.is_dirty:
            response = dialogs.confirm_discard(self, document.name)
            if response == "cancel":
                return False
            if response == "save" and not self._save_document(editor):
                return False
        if self.playback.document is document:
            self.playback.stop()
        page = self.notebook.page_num(editor)
        if page >= 0:
            self.notebook.remove_page(page)
        self._update_placeholder()
        self._update_actions()
        return True

    def close_all_editors(self) -> bool:
        for editor in self.editors:
            if not self.close_editor(editor):
                return False
        return True

    # ------------------------------------------------------------------
    # File actions
    # ------------------------------------------------------------------

    def _on_save(self, *_args) -> None:
        editor = self.current_editor
        if editor is not None:
            self._save_document(editor)

    def _on_save_as(self, *_args) -> None:
        editor = self.current_editor
        if editor is not None:
            self._save_document(editor, force_prompt=True)

    def _save_document(self, editor: EditorView, force_prompt: bool = False) -> bool:
        document = editor.document
        path = document.path
        if path is None or force_prompt:
            path = dialogs.choose_save_path(self, document)
            if path is None:
                return False
        try:
            document.save(path)
        except audio_io.AudioIOError as exc:
            dialogs.show_error(self, "Could not save", str(exc))
            return False
        self.set_status(f"Saved {path}")
        self._on_document_state(editor)
        return True

    def _on_close_tab(self, *_args) -> None:
        editor = self.current_editor
        if editor is not None:
            self.close_editor(editor)

    # ------------------------------------------------------------------
    # Edit actions
    # ------------------------------------------------------------------

    def _on_undo(self, *_args) -> None:
        editor = self.current_editor
        if editor and editor.document.undo():
            self.set_status(f"Undid {editor.document.undo_stack.redo_label}")

    def _on_redo(self, *_args) -> None:
        editor = self.current_editor
        if editor and editor.document.redo():
            self.set_status(f"Redid {editor.document.undo_stack.undo_label}")

    def _on_copy(self, *_args) -> None:
        editor = self.current_editor
        if editor is None or not editor.document.has_selection:
            return
        document = editor.document
        start, end = document.selection
        self.clipboard.put(document.region(start, end), document.samplerate)
        self.set_status(f"Copied {end - start} frames")
        self._update_actions()

    def _on_cut(self, *_args) -> None:
        editor = self.current_editor
        if editor is None or not editor.document.has_selection:
            return
        self._on_copy()
        document = editor.document
        start, end = document.selection
        document.replace_region(start, end, _empty_like(document), "Cut")

    def _on_paste(self, *_args) -> None:
        editor = self.current_editor
        if editor is None:
            return
        document = editor.document
        data = self.clipboard.get_for(document.samplerate)
        if data is None:
            return
        if not self.clipboard.rate_matches(document.samplerate):
            self.set_status(
                f"Pasted at {self.clipboard.samplerate} Hz into a "
                f"{document.samplerate} Hz file — pitch will be off "
                "until resampling lands"
            )
        if document.has_selection:
            start, end = document.selection
        else:
            start = end = document.cursor
        document.replace_region(start, end, data, "Paste", select_result=True)

    def _on_delete(self, *_args) -> None:
        editor = self.current_editor
        if editor is None or not editor.document.has_selection:
            return
        document = editor.document
        start, end = document.selection
        document.replace_region(start, end, _empty_like(document), "Delete")

    def _on_trim(self, *_args) -> None:
        editor = self.current_editor
        if editor is None or not editor.document.has_selection:
            return
        document = editor.document
        start, end = document.selection
        kept = document.region(start, end)
        document.replace_region(0, document.n_frames, kept, "Trim")
        editor.zoom_fit()

    def _on_insert_silence(self, *_args) -> None:
        editor = self.current_editor
        if editor is None:
            return
        document = editor.document
        frames = int(SILENCE_SECONDS * document.samplerate)
        silence = np.zeros((frames, document.n_channels), dtype=np.float32)
        at = document.cursor
        document.replace_region(at, at, silence, "Insert Silence", select_result=True)

    def _on_select_all(self, *_args) -> None:
        editor = self.current_editor
        if editor is not None:
            editor.document.select_all()

    def _on_select_none(self, *_args) -> None:
        editor = self.current_editor
        if editor is not None:
            editor.document.clear_selection()

    def _on_effect(self, _action, parameter) -> None:
        editor = self.current_editor
        if editor is None:
            return
        effect = EFFECTS_BY_ID.get(parameter.get_string())
        if effect is None:
            return
        document = editor.document
        start, end = document.selection_or_all()
        document.apply_to_region(start, end, effect.fn, effect.label)
        self.set_status(f"Applied {effect.label}")

    # ------------------------------------------------------------------
    # MIDI overlay
    # ------------------------------------------------------------------

    def _on_open_midi(self, *_args) -> None:
        editor = self.current_editor
        if editor is None:
            return
        path = dialogs.choose_midi_path(self)
        if path is None:
            return
        try:
            overlay = read_midi(path)
        except (MidiError, OSError) as exc:
            dialogs.show_error(self, "Could not open MIDI file", str(exc))
            return
        editor.set_overlay(overlay)
        if not len(overlay):
            self.set_status(f"{overlay.name} holds no notes")
        else:
            self.set_status(f"Overlaid {len(overlay)} notes from {overlay.name}")

    def _on_snap_midi(self, *_args) -> None:
        editor = self.current_editor
        if editor is None or editor.overlay is None:
            return
        if not editor.document.has_selection:
            return
        cache = editor.spectrogram.analysis
        if cache is None:
            self.set_status("Still analysing — try again in a moment")
            return

        start, end = editor.document.selection
        # A quarter note is as far as anything is allowed to move: further and
        # a convincing fit is probably the wrong beat.
        limit = editor.overlay.seconds_per_quarter
        alignment = best_offset(
            cache,
            editor.overlay,
            editor.document.samplerate,
            start,
            end,
            editor.overlay_offset,
            limit,
        )
        if alignment is None:
            self.set_status("Nothing in the selection to snap to")
            return

        moved = alignment.offset - editor.overlay_offset
        editor.set_overlay_offset(alignment.offset)
        if abs(moved) < 1e-9:
            self.set_status("Already the best fit within a quarter note")
        else:
            self.set_status(
                f"Snapped {moved:+.3f} s, to {alignment.offset:+.3f} s "
                f"(searched ±{limit:.2f} s)"
            )

    def _on_overlay_changed(self, editor) -> None:
        if editor is self.current_editor:
            self._refresh_midi_status()

    # ------------------------------------------------------------------
    # View
    # ------------------------------------------------------------------

    def _on_show_waveform(self, action, state) -> None:
        action.set_state(state)
        self._waveform_visible = state.get_boolean()
        for editor in self.editors:
            editor.set_waveform_visible(self._waveform_visible)
        self.set_status(
            "Waveform shown" if self._waveform_visible else "Waveform hidden"
        )

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    def _on_play(self, *_args) -> None:
        editor = self.current_editor
        if editor is None:
            return
        if self.playback.is_playing:
            self.playback.stop()
            return
        document = editor.document
        if document.has_selection:
            start, end = document.selection
            # Pause leaves the cursor inside the selection, so carry on from
            # there rather than starting the selection over.
            if start < document.cursor < end:
                start = document.cursor
        else:
            start, end = document.cursor, None
            if start >= document.n_frames:
                start = 0
        self.playback.play(document, start, end)

    def _on_pause(self, *_args) -> None:
        """Stop, but leave the cursor under the playhead so Play resumes."""
        if not self.playback.is_playing:
            return
        document = self.playback.document
        position = self.playback.position
        self.playback.stop()
        if document is not None:
            document.cursor = position

    def _on_stop(self, *_args) -> None:
        self.playback.stop()

    def _on_go_start(self, *_args) -> None:
        editor = self.current_editor
        if editor is not None:
            editor.document.cursor = 0
            editor.scroll_to_cursor()

    def _on_go_end(self, *_args) -> None:
        editor = self.current_editor
        if editor is not None:
            editor.document.cursor = editor.document.n_frames
            editor.scroll_to_cursor()

    # ------------------------------------------------------------------
    # Status bar
    # ------------------------------------------------------------------

    def set_status(self, message: str) -> None:
        self.status_label.set_text(message)
        if self._status_timeout:
            GLib.source_remove(self._status_timeout)
        self._status_timeout = GLib.timeout_add(STATUS_TIMEOUT_MS, self._clear_status)

    def _clear_status(self) -> bool:
        self.status_label.set_text("Ready")
        self._status_timeout = 0
        return False


def _empty_like(document: AudioDocument) -> np.ndarray:
    return np.zeros((0, document.n_channels), dtype=np.float32)
