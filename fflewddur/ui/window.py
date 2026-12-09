"""The main window: menu bar, toolbar and tabbed editors.

Nothing sits below the notebook: each tab carries its own single row of
readouts and overlay controls.
"""

from __future__ import annotations

import numpy as np
from gi.repository import Gio, GLib, Gtk

from .. import APP_NAME
from ..core import audio_io
from ..core.document import AudioDocument
from ..core.lilypond import to_lilypond
from ..core.midi import MidiError, read_midi
from ..core.notes_io import NotesError, read_notes, write_notes
from ..dsp.align import best_offset
from ..dsp.melody import detect_melody, pitch_lean, render_melody
from ..dsp.pitch import pitch_shift
from ..dsp.tuning import estimate_offset
from ..dsp import EFFECTS_BY_ID
from . import dialogs, icons, menus
from .editor_view import EditorView

#: Effects that ask for their parameters first, named rather than referenced:
#: everything else calls `dialogs.something(...)` at the point of use, and a
#: dict of function objects captured at import time would not be the same
#: thing — it snapshots whatever `dialogs` held when this module loaded.
#: Keeping the mapping here rather than in `dsp` leaves the effects
#: themselves free of the UI.
EFFECT_SETTINGS = {"echo": "choose_echo"}

#: Length of a default "Insert Silence", in seconds.
SILENCE_SECONDS = 1.0


class MainWindow(Gtk.ApplicationWindow):
    """Single window hosting every open document as a tab."""

    __gtype_name__ = "FflewddurMainWindow"

    def __init__(self, application):
        super().__init__(application=application, title=APP_NAME)
        self.set_default_size(1100, 700)

        self.playback = application.playback
        self.clipboard = application.audio_clipboard
        # Showing the waveform is a window-wide choice, so tabs agree and a
        # new tab opens the way the last one looked.  The spectrogram is not
        # optional: it is what the editor shows.
        self._waveform_visible = False
        # Transposing by dragging is a mode, and window-wide like the
        # waveform toggle, so tabs behave the same way.
        self._transpose_dragging = False
        # Drawing notes is the other mode that claims the plain drag.
        self._drawing_notes = False
        # How to spell a black note.  Window-wide like the rest: it is a way
        # of reading the same thing, not a property of any one file.
        self._use_flats = False

        self._build_ui()
        self._create_actions()
        self.playback.connect("started", lambda *_: self._update_actions())
        self.playback.connect("stopped", lambda *_: self._update_actions())
        self.connect("delete-event", self._on_delete_event)
        self._update_actions()

    def _on_delete_event(self, *_args) -> bool:
        # Returning True keeps the window open; the user cancelled a save.
        return not self.close_all_editors()

    def stop_background_work(self) -> None:
        """Let go of any analysis still running, before the process exits."""
        for editor in self.editors:
            editor.spectrogram.cancel_analysis()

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

    def _build_toolbar(self) -> Gtk.Widget:
        toolbar = Gtk.Toolbar()
        toolbar.set_style(Gtk.ToolbarStyle.ICONS)
        toolbar.get_style_context().add_class("primary-toolbar")
        for entry in menus.TOOLBAR_ITEMS:
            if entry is None:
                toolbar.insert(Gtk.SeparatorToolItem(), -1)
                continue
            icon, tooltip, action = entry
            drawn = icons.image_for(icon)
            if drawn is None:
                button = Gtk.ToolButton(icon_name=icon, label=tooltip)
            else:
                # One of ours, composed over a themed icon.
                drawn.show()
                button = Gtk.ToolButton(label=tooltip)
                button.set_icon_widget(drawn)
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
            "paste-replace": self._on_paste_replace,
            "paste-combine": self._on_paste_combine,
            "delete": self._on_delete,
            "trim": self._on_trim,
            "detect-melody": self._on_detect_melody,
            "clear-melody": self._on_clear_melody,
            "round-to-key": self._on_round_to_key,
            "export-lilypond": self._on_export_lilypond,
            "import-notes": self._on_import_notes,
            "export-notes": self._on_export_notes,
            "transpose-numeric": self._on_transpose_numeric,
            "transpose-snap": self._on_transpose_snap,
            "open-midi": self._on_open_midi,
            "snap-midi": self._on_snap_midi,
            "insert-silence": self._on_insert_silence,
            "select-all": self._on_select_all,
            "select-none": self._on_select_none,
            "play": self._on_play,
            "play-notes": self._on_play_notes,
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

        drag_action = Gio.SimpleAction.new_stateful(
            "transpose-drag", None, GLib.Variant("b", False)
        )
        drag_action.connect("change-state", self._on_transpose_drag_mode)
        self.add_action(drag_action)

        draw_action = Gio.SimpleAction.new_stateful(
            "draw-notes", None, GLib.Variant("b", False)
        )
        draw_action.connect("change-state", self._on_draw_notes_mode)
        self.add_action(draw_action)

        flats_action = Gio.SimpleAction.new_stateful(
            "flat-names", None, GLib.Variant("b", False)
        )
        flats_action.connect("change-state", self._on_flat_names)
        self.add_action(flats_action)

    def _update_actions(self) -> None:
        editor = self.current_editor
        doc = editor.document if editor else None
        has_doc = doc is not None
        has_selection = bool(doc and doc.has_selection)
        has_audio = bool(doc and doc.n_frames)
        has_notes = bool(
            editor is not None and editor.melody is not None and len(editor.melody)
        )

        enabled = {
            "save": has_doc and doc.is_dirty,
            "save-as": has_doc,
            "close-tab": has_doc,
            "undo": has_doc and doc.undo_stack.can_undo,
            "redo": has_doc and doc.undo_stack.can_redo,
            "cut": has_selection,
            "copy": has_selection,
            "paste-replace": has_doc and not self.clipboard.is_empty,
            "paste-combine": has_doc and not self.clipboard.is_empty,
            "delete": has_selection,
            "trim": has_selection,
            "insert-silence": has_doc,
            "select-all": has_audio,
            "select-none": has_selection,
            "play": has_audio,
            "play-notes": has_notes,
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
            "detect-melody": has_audio,
            "draw-notes": has_audio,
            "clear-melody": bool(editor is not None and editor.melody is not None),
            "export-lilypond": has_notes,
            "round-to-key": has_notes,
            # Notes are read in seconds from the start of a document, so there
            # has to be one for them to be read against.
            "import-notes": has_doc,
            "export-notes": has_notes,
            "transpose-drag": has_audio,
            "transpose-numeric": has_audio,
            "transpose-snap": has_audio,
            # Nothing to search without a selection to search inside.
            "snap-midi": has_selection and editor is not None and editor.overlay,
        }
        for name, is_enabled in enabled.items():
            action = self.lookup_action(name)
            if action is not None:
                action.set_enabled(bool(is_enabled))

        self.set_title(f"{doc.title} — {APP_NAME}" if doc else APP_NAME)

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
        editor.set_use_flats(self._use_flats)
        self._update_placeholder()

        editor.connect("overlay-changed", self._on_overlay_changed)
        editor.spectrogram.connect("transpose-requested", self._on_transpose_dragged)
        editor.spectrogram.set_transpose_mode(self._transpose_dragging)
        editor.spectrogram.set_draw_notes(self._drawing_notes)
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
        if editor is not None:
            editor.document.undo()

    def _on_redo(self, *_args) -> None:
        editor = self.current_editor
        if editor is not None:
            editor.document.redo()

    def _on_copy(self, *_args) -> None:
        editor = self.current_editor
        if editor is None or not editor.document.has_selection:
            return
        document = editor.document
        start, end = document.selection
        self.clipboard.put(document.region(start, end), document.samplerate)
        self._update_actions()

    def _on_cut(self, *_args) -> None:
        editor = self.current_editor
        if editor is None or not editor.document.has_selection:
            return
        self._on_copy()
        document = editor.document
        start, end = document.selection
        document.replace_region(start, end, _empty_like(document), "Cut")

    def _clipboard_for(self, document):
        """What to paste, having said so if the rate is wrong."""
        data = self.clipboard.get_for(document.samplerate)
        if data is None:
            return None
        if not self.clipboard.rate_matches(document.samplerate):
            # Nothing resamples yet, so this changes the pitch of what is
            # pasted.  Worth interrupting for; it is not an everyday mistake.
            dialogs.show_warning(
                self,
                "Pasting across sample rates",
                f"The clipboard holds {self.clipboard.samplerate} Hz audio and "
                f"this file is {document.samplerate} Hz, so what you paste will "
                "play back at the wrong pitch until resampling lands.",
            )
        return data

    def _on_paste_replace(self, *_args) -> None:
        """The clipboard takes the place of the selection, or of nothing."""
        editor = self.current_editor
        if editor is None:
            return
        document = editor.document
        data = self._clipboard_for(document)
        if data is None:
            return
        if document.has_selection:
            start, end = document.selection
        else:
            start = end = document.cursor
        document.replace_region(start, end, data, "Paste: Replace", select_result=True)

    def _on_paste_combine(self, *_args) -> None:
        """The clipboard is added to what is already there, both audible."""
        editor = self.current_editor
        if editor is None:
            return
        document = editor.document
        data = self._clipboard_for(document)
        if data is None:
            return
        at = document.selection[0] if document.has_selection else document.cursor
        document.mix_region(at, data, "Paste: Combine")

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
        settings = {}
        if effect.has_settings:
            ask = EFFECT_SETTINGS.get(effect.id)
            if ask is not None:
                settings = getattr(dialogs, ask)(self)
                if settings is None:
                    return  # cancelled

        document = editor.document
        start, end = document.selection_or_all()
        document.apply_to_region(
            start,
            end,
            lambda audio, rate: effect.fn(audio, rate, **settings),
            effect.label,
        )

    # ------------------------------------------------------------------
    # Inspecting
    # ------------------------------------------------------------------

    def _on_detect_melody(self, *_args) -> None:
        editor = self.current_editor
        if editor is None:
            return
        cache = editor.spectrogram.analysis
        if cache is None:
            return  # still analysing; the lane says so
        document = editor.document
        start, end = document.selection_or_all()
        detected = detect_melody(cache, document.samplerate, start, end)
        if editor.melody is not None:
            # The key is the tune's, not this reading of it: detecting again
            # should not forget what it was rounded to.
            detected.key = editor.melody.key
        editor.set_melody(detected, "Detect Melody")
        self._update_actions()

    def _on_draw_notes_mode(self, action, state) -> None:
        action.set_state(state)
        self._drawing_notes = state.get_boolean()
        if self._drawing_notes:
            # Both modes want the plain drag; only one may have it.
            self.change_action_state("transpose-drag", GLib.Variant("b", False))
        for editor in self.editors:
            editor.spectrogram.set_draw_notes(self._drawing_notes)

    def _on_export_lilypond(self, *_args) -> None:
        """Write the detected notes out as a score."""
        editor = self.current_editor
        if editor is None or editor.melody is None or not len(editor.melody):
            return
        document = editor.document
        path = dialogs.choose_lilypond_path(self, document)
        if path is None:
            return
        try:
            path.write_text(
                # Spelled the way the window is spelling them on screen: the
                # question a score asks is the one View ▸ Flat Note Names
                # answers.
                to_lilypond(
                    editor.melody.notes,
                    title=document.name,
                    flats=self._use_flats,
                    key=editor.melody.key,
                ),
                encoding="utf-8",
            )
        except OSError as error:
            dialogs.show_error(self, "Could not write the score", str(error))

    def _on_import_notes(self, *_args) -> None:
        """Read a set of notes back in, replacing whatever is shown."""
        editor = self.current_editor
        if editor is None:
            return
        path = dialogs.choose_notes_open_path(self)
        if path is None:
            return
        try:
            notes = read_notes(path)
        except (NotesError, OSError) as error:
            dialogs.show_error(self, "Could not open the notes", str(error))
            return
        editor.set_melody(notes, "Import Notes")
        self._update_actions()

    def _on_export_notes(self, *_args) -> None:
        """Write the notes out, exactly as they are, to be read back later."""
        editor = self.current_editor
        if editor is None or editor.melody is None or not len(editor.melody):
            return
        document = editor.document
        path = dialogs.choose_notes_save_path(self, document)
        if path is None:
            return
        try:
            write_notes(path, editor.melody, source=document.path or document.name)
        except OSError as error:
            dialogs.show_error(self, "Could not write the notes", str(error))

    def _on_round_to_key(self, *_args) -> None:
        """Pull every note outside a key onto the nearest one inside it."""
        editor = self.current_editor
        if editor is None or editor.melody is None or not len(editor.melody):
            return
        melody = editor.melody
        key = dialogs.choose_key(self, melody.key)
        if key is None:
            return
        rate = editor.document.samplerate
        cache = editor.spectrogram.analysis
        # Which way each note was really sung, for the ties; only the notes
        # that will move need it.
        leans = [
            float("nan") if key.contains(number)
            else pitch_lean(cache, rate, begins, ends, number)
            for begins, ends, number in melody.notes
        ]
        rounded = melody.with_notes(key.round_notes(melody.notes, leans))
        rounded.key = key
        editor.set_melody(rounded, "Round to Key")

    def _on_clear_melody(self, *_args) -> None:
        editor = self.current_editor
        if editor is not None:
            editor.set_melody(None, "Clear Melody")
            self._update_actions()

    # ------------------------------------------------------------------
    # Transposing
    # ------------------------------------------------------------------

    def _apply_transpose(self, semitones: float, label: str) -> None:
        """One undoable pitch shift over the selection, or the whole file."""
        editor = self.current_editor
        if editor is None or abs(semitones) < 1e-9:
            return
        document = editor.document
        start, end = document.selection_or_all()
        document.apply_to_region(
            start, end, lambda audio, rate: pitch_shift(audio, rate, semitones), label
        )

    def _on_transpose_drag_mode(self, action, state) -> None:
        action.set_state(state)
        self._transpose_dragging = state.get_boolean()
        if self._transpose_dragging:
            self.change_action_state("draw-notes", GLib.Variant("b", False))
        for editor in self.editors:
            editor.spectrogram.set_transpose_mode(self._transpose_dragging)
        editor.spectrogram.set_draw_notes(self._drawing_notes)

    def _on_transpose_dragged(self, _spectrogram, semitones: float) -> None:
        if abs(semitones) < 1e-9:
            return  # let go where it started; the mode stays on for another go
        self._apply_transpose(semitones, "Transpose")
        # One transpose per arming: the next thing wanted is almost always a
        # different selection, and that needs the drag back for selecting.
        self.change_action_state("transpose-drag", GLib.Variant("b", False))

    def _on_transpose_numeric(self, *_args) -> None:
        editor = self.current_editor
        if editor is None:
            return
        semitones = dialogs.choose_transpose(self)
        if semitones:
            self._apply_transpose(semitones, "Transpose")

    def _on_transpose_snap(self, *_args) -> None:
        editor = self.current_editor
        if editor is None:
            return
        document = editor.document
        start, end = document.selection_or_all()
        estimate = estimate_offset(document.region(start, end), document.samplerate)
        if not estimate.is_confident:
            dialogs.show_warning(
                self,
                "Could not make out a tuning",
                "The partials here do not agree on one — try a passage with "
                "clearer sustained notes, or transpose by hand.",
            )
            return
        if dialogs.confirm_tuning_snap(self, estimate):
            self._apply_transpose(-estimate.cents / 100.0, "Transpose: Snap to Tuning")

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

    def _on_snap_midi(self, *_args) -> None:
        editor = self.current_editor
        if editor is None or editor.overlay is None:
            return
        if not editor.document.has_selection:
            return
        cache = editor.spectrogram.analysis
        if cache is None:
            return  # still analysing; the lane says so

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
        if alignment is not None:
            editor.set_overlay_offset(alignment.offset)

    def _on_overlay_changed(self, editor) -> None:
        # Snap needs an overlay to work on; the row itself is the tab's.
        if editor is self.current_editor:
            self._update_actions()

    # ------------------------------------------------------------------
    # View
    # ------------------------------------------------------------------

    def _on_show_waveform(self, action, state) -> None:
        action.set_state(state)
        self._waveform_visible = state.get_boolean()
        for editor in self.editors:
            editor.set_waveform_visible(self._waveform_visible)

    def _on_flat_names(self, action, state) -> None:
        action.set_state(state)
        self._use_flats = state.get_boolean()
        for editor in self.editors:
            editor.set_use_flats(self._use_flats)

    # ------------------------------------------------------------------
    # Playback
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

    def _on_play_notes(self, *_args) -> None:
        """Play the detected notes as sine tones, over the document's clock."""
        editor = self.current_editor
        if editor is None or editor.melody is None or not len(editor.melody):
            return
        document = editor.document
        rate = document.samplerate
        notes = editor.melody.notes
        # Everything the notes cover, rather than the whole file: after the
        # last one there is nothing to hear.
        first = max(0, int(notes[:, 0].min() * rate))
        last = min(document.n_frames, int(editor.melody.duration * rate) + 1)

        if document.has_selection:
            start, end = document.selection
            # Pause leaves the cursor inside the selection, so carry on from
            # there rather than starting the selection over.
            if start < document.cursor < end:
                start = document.cursor
        else:
            start, end = document.cursor, last
            # Sitting past the last note, play them all rather than nothing.
            if start >= last:
                start = first
        if end <= start:
            return
        tones = render_melody(notes, rate, start, end - start, document.n_channels)
        self.playback.play(document, start, end, audio=tones, origin=start)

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


def _empty_like(document: AudioDocument) -> np.ndarray:
    return np.zeros((0, document.n_channels), dtype=np.float32)
