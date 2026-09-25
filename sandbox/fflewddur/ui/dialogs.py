"""Modal dialogs: open, save, discard confirmation, errors, about."""

from __future__ import annotations

from pathlib import Path

from gi.repository import Gtk

from .. import APP_NAME, __version__
from ..core.audio_io import AUDIO_EXTENSIONS
from ..diagnostics import system_report


def _add_filters(chooser: Gtk.FileChooser) -> None:
    audio = Gtk.FileFilter()
    audio.set_name("Audio files")
    for extension in AUDIO_EXTENSIONS:
        audio.add_pattern(f"*{extension}")
        audio.add_pattern(f"*{extension.upper()}")
    chooser.add_filter(audio)

    every = Gtk.FileFilter()
    every.set_name("All files")
    every.add_pattern("*")
    chooser.add_filter(every)


def choose_open_paths(parent: Gtk.Window) -> list[Path]:
    """Ask for one or more audio files to open."""
    chooser = Gtk.FileChooserDialog(
        title="Open Audio",
        transient_for=parent,
        action=Gtk.FileChooserAction.OPEN,
    )
    chooser.add_buttons(
        "_Cancel", Gtk.ResponseType.CANCEL, "_Open", Gtk.ResponseType.ACCEPT
    )
    chooser.set_select_multiple(True)
    _add_filters(chooser)
    try:
        if chooser.run() == Gtk.ResponseType.ACCEPT:
            return [Path(name) for name in chooser.get_filenames()]
        return []
    finally:
        chooser.destroy()


def choose_midi_path(parent: Gtk.Window) -> Path | None:
    """Ask for a MIDI file to overlay on the spectrogram."""
    chooser = Gtk.FileChooserDialog(
        title="Open MIDI Overlay",
        transient_for=parent,
        action=Gtk.FileChooserAction.OPEN,
    )
    chooser.add_buttons(
        "_Cancel", Gtk.ResponseType.CANCEL, "_Open", Gtk.ResponseType.ACCEPT
    )
    midi = Gtk.FileFilter()
    midi.set_name("MIDI files")
    for pattern in ("*.mid", "*.MID", "*.midi", "*.MIDI", "*.smf"):
        midi.add_pattern(pattern)
    chooser.add_filter(midi)
    every = Gtk.FileFilter()
    every.set_name("All files")
    every.add_pattern("*")
    chooser.add_filter(every)
    try:
        if chooser.run() == Gtk.ResponseType.ACCEPT:
            return Path(chooser.get_filename())
        return None
    finally:
        chooser.destroy()


def choose_save_path(parent: Gtk.Window, document) -> Path | None:
    """Ask where to write `document`."""
    chooser = Gtk.FileChooserDialog(
        title="Save Audio As",
        transient_for=parent,
        action=Gtk.FileChooserAction.SAVE,
    )
    chooser.add_buttons(
        "_Cancel", Gtk.ResponseType.CANCEL, "_Save", Gtk.ResponseType.ACCEPT
    )
    chooser.set_do_overwrite_confirmation(True)
    _add_filters(chooser)
    if document.path is not None:
        chooser.set_filename(str(document.path))
    else:
        chooser.set_current_name(f"{document.name}.wav")
    try:
        if chooser.run() == Gtk.ResponseType.ACCEPT:
            return Path(chooser.get_filename())
        return None
    finally:
        chooser.destroy()


def confirm_discard(parent: Gtk.Window, name: str) -> str:
    """Returns "save", "discard" or "cancel"."""
    dialog = Gtk.MessageDialog(
        transient_for=parent,
        modal=True,
        message_type=Gtk.MessageType.WARNING,
        text=f"Save changes to “{name}” before closing?",
    )
    dialog.format_secondary_text("Your edits will be lost if you don't save them.")
    dialog.add_buttons(
        "Close _Without Saving", Gtk.ResponseType.REJECT,
        "_Cancel", Gtk.ResponseType.CANCEL,
        "_Save", Gtk.ResponseType.ACCEPT,
    )
    dialog.set_default_response(Gtk.ResponseType.ACCEPT)
    try:
        response = dialog.run()
    finally:
        dialog.destroy()
    if response == Gtk.ResponseType.ACCEPT:
        return "save"
    if response == Gtk.ResponseType.REJECT:
        return "discard"
    return "cancel"


def show_warning(parent: Gtk.Window, primary: str, secondary: str = "") -> None:
    """Something worked, but not the way you probably wanted."""
    dialog = Gtk.MessageDialog(
        transient_for=parent,
        modal=True,
        message_type=Gtk.MessageType.WARNING,
        buttons=Gtk.ButtonsType.CLOSE,
        text=primary,
    )
    if secondary:
        dialog.format_secondary_text(secondary)
    dialog.run()
    dialog.destroy()


def show_error(parent: Gtk.Window, primary: str, secondary: str = "") -> None:
    dialog = Gtk.MessageDialog(
        transient_for=parent,
        modal=True,
        message_type=Gtk.MessageType.ERROR,
        buttons=Gtk.ButtonsType.CLOSE,
        text=primary,
    )
    if secondary:
        dialog.format_secondary_text(secondary)
    dialog.run()
    dialog.destroy()


def build_system_info_dialog(parent: Gtk.Window, report: str) -> Gtk.Dialog:
    """The dialog itself, unrun, so it can be built without blocking."""
    dialog = Gtk.Dialog(
        title="System Information", transient_for=parent, modal=True
    )
    dialog.add_buttons("_Copy", Gtk.ResponseType.APPLY, "_Close", Gtk.ResponseType.CLOSE)
    dialog.set_default_size(560, 460)

    view = Gtk.TextView(editable=False, cursor_visible=False, monospace=True)
    view.set_left_margin(8)
    view.set_right_margin(8)
    # An error message or a list of formats is long; wrap it rather than make
    # anyone scroll sideways to find out what went wrong.
    view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
    view.get_buffer().set_text(report)

    scroller = Gtk.ScrolledWindow()
    scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
    scroller.add(view)
    scroller.set_vexpand(True)
    dialog.get_content_area().add(scroller)
    return dialog


def show_system_info(parent: Gtk.Window, playback=None) -> None:
    """The report from `diagnostics`, in something you can copy out of."""
    report = system_report(playback)
    dialog = build_system_info_dialog(parent, report)
    dialog.show_all()
    try:
        while True:
            response = dialog.run()
            if response != Gtk.ResponseType.APPLY:
                break
            # Copy leaves the dialog up, so it can be read after copying.
            clipboard = Gtk.Clipboard.get_default(dialog.get_display())
            clipboard.set_text(report, -1)
    finally:
        dialog.destroy()


def show_about(parent: Gtk.Window) -> None:
    dialog = Gtk.AboutDialog(
        transient_for=parent,
        modal=True,
        program_name=APP_NAME,
        version=__version__,
        comments="An audio editor for people the other ones annoy.",
        logo_icon_name="audio-x-generic",
    )
    dialog.run()
    dialog.destroy()
