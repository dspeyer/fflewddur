"""Modal dialogs: open, save, discard confirmation, errors, about."""

from __future__ import annotations

import math
from pathlib import Path

from gi.repository import Gtk

from .. import APP_NAME, __version__
from ..core.audio_io import AUDIO_EXTENSIONS
from ..core.keys import SCALES, Key
from ..core.notes_io import NOTES_SUFFIX
from ..core.util import format_shift
from ..dsp import effects
from ..diagnostics import system_report


def _add_filter(chooser: Gtk.FileChooser, name: str, *patterns: str) -> None:
    every = Gtk.FileFilter()
    every.set_name(name)
    for pattern in patterns:
        every.add_pattern(pattern)
    chooser.add_filter(every)


def _add_everything_filter(chooser: Gtk.FileChooser) -> None:
    """Always last: a filter is a hint, never a rule about what may be opened."""
    _add_filter(chooser, "All files", "*")


def _add_filters(chooser: Gtk.FileChooser) -> None:
    patterns = []
    for extension in AUDIO_EXTENSIONS:
        patterns += [f"*{extension}", f"*{extension.upper()}"]
    _add_filter(chooser, "Audio files", *patterns)
    _add_everything_filter(chooser)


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
    _add_filter(
        chooser, "MIDI files", "*.mid", "*.MID", "*.midi", "*.MIDI", "*.smf"
    )
    _add_everything_filter(chooser)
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


def choose_lilypond_path(parent: Gtk.Window, document) -> Path | None:
    """Ask where to write a LilyPond score of the detected melody."""
    chooser = Gtk.FileChooserDialog(
        title="Export LilyPond",
        transient_for=parent,
        action=Gtk.FileChooserAction.SAVE,
    )
    chooser.add_buttons(
        "_Cancel", Gtk.ResponseType.CANCEL, "_Export", Gtk.ResponseType.ACCEPT
    )
    chooser.set_do_overwrite_confirmation(True)
    _add_filter(chooser, "LilyPond files", "*.ly", "*.LY")
    _add_everything_filter(chooser)
    chooser.set_current_name(f"{document.name}.ly")
    try:
        if chooser.run() == Gtk.ResponseType.ACCEPT:
            return Path(chooser.get_filename())
        return None
    finally:
        chooser.destroy()


def _add_notes_filter(chooser: Gtk.FileChooser) -> None:
    _add_filter(chooser, "Note files", f"*{NOTES_SUFFIX}", "*.json", "*.JSON")
    _add_everything_filter(chooser)


def choose_notes_open_path(parent: Gtk.Window) -> Path | None:
    """Ask for a set of notes to lay over the analysis."""
    chooser = Gtk.FileChooserDialog(
        title="Import Notes",
        transient_for=parent,
        action=Gtk.FileChooserAction.OPEN,
    )
    chooser.add_buttons(
        "_Cancel", Gtk.ResponseType.CANCEL, "_Import", Gtk.ResponseType.ACCEPT
    )
    _add_notes_filter(chooser)
    try:
        if chooser.run() == Gtk.ResponseType.ACCEPT:
            return Path(chooser.get_filename())
        return None
    finally:
        chooser.destroy()


def choose_notes_save_path(parent: Gtk.Window, document) -> Path | None:
    """Ask where to write the notes found on `document`."""
    chooser = Gtk.FileChooserDialog(
        title="Export Notes",
        transient_for=parent,
        action=Gtk.FileChooserAction.SAVE,
    )
    chooser.add_buttons(
        "_Cancel", Gtk.ResponseType.CANCEL, "_Export", Gtk.ResponseType.ACCEPT
    )
    chooser.set_do_overwrite_confirmation(True)
    _add_notes_filter(chooser)
    chooser.set_current_name(f"{document.name}{NOTES_SUFFIX}")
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


def choose_transpose(parent: Gtk.Window, semitones: float = 0.0) -> float | None:
    """Ask how far to transpose, in semitones and cents.  None cancels."""
    dialog = Gtk.Dialog(title="Transpose", transient_for=parent, modal=True)
    dialog.add_buttons(
        "_Cancel", Gtk.ResponseType.CANCEL, "_Transpose", Gtk.ResponseType.ACCEPT
    )
    dialog.set_default_response(Gtk.ResponseType.ACCEPT)

    grid = Gtk.Grid(column_spacing=8, row_spacing=8)
    grid.set_border_width(12)
    whole = int(semitones)
    # Two fields rather than one decimal: a fifth up and eleven cents flat is
    # how the amount is thought about, not 6.89.
    steps = Gtk.SpinButton.new_with_range(-24, 24, 1)
    steps.set_value(whole)
    cents = Gtk.SpinButton.new_with_range(-99, 99, 1)
    cents.set_value(round((semitones - whole) * 100))
    for row, (label, widget) in enumerate(
        (("Semitones:", steps), ("Cents:", cents))
    ):
        grid.attach(Gtk.Label(label=label, xalign=1.0), 0, row, 1, 1)
        grid.attach(widget, 1, row, 1, 1)

    summary = Gtk.Label(xalign=0.0)
    summary.get_style_context().add_class("dim-label")
    grid.attach(summary, 0, 2, 2, 1)

    def refresh(*_args):
        total = steps.get_value() + cents.get_value() / 100.0
        summary.set_text(
            "No change" if not total else f"{format_shift(total)}, duration unchanged"
        )

    steps.connect("value-changed", refresh)
    cents.connect("value-changed", refresh)
    refresh()

    dialog.get_content_area().add(grid)
    dialog.show_all()
    try:
        if dialog.run() != Gtk.ResponseType.ACCEPT:
            return None
        return steps.get_value() + cents.get_value() / 100.0
    finally:
        dialog.destroy()


def choose_echo(parent: Gtk.Window) -> dict | None:
    """Delay and decay for the echo.  None cancels; the defaults usually do."""
    dialog = Gtk.Dialog(title="Echo", transient_for=parent, modal=True)
    dialog.add_buttons(
        "_Cancel", Gtk.ResponseType.CANCEL, "_Apply", Gtk.ResponseType.ACCEPT
    )
    dialog.set_default_response(Gtk.ResponseType.ACCEPT)

    grid = Gtk.Grid(column_spacing=8, row_spacing=8)
    grid.set_border_width(12)
    delay = Gtk.SpinButton.new_with_range(0.01, 5.0, 0.05)
    delay.set_digits(2)
    delay.set_value(effects.ECHO_SECONDS)
    ratio = Gtk.SpinButton.new_with_range(0.0, effects.ECHO_MAX_RATIO, 0.05)
    ratio.set_digits(2)
    ratio.set_value(effects.ECHO_RATIO)
    for row, (label, widget) in enumerate(
        (("Delay (seconds):", delay), ("Each repeat, times:", ratio))
    ):
        grid.attach(Gtk.Label(label=label, xalign=1.0), 0, row, 1, 1)
        grid.attach(widget, 1, row, 1, 1)

    summary = Gtk.Label(xalign=0.0, wrap=True, max_width_chars=42)
    summary.get_style_context().add_class("dim-label")
    grid.attach(summary, 0, 2, 2, 1)

    def refresh(*_args):
        seconds, times = delay.get_value(), ratio.get_value()
        if times <= 0:
            summary.set_text("No repeats: the audio is left as it is.")
            return
        # How many repeats before it is 60 dB down and effectively gone.
        audible = math.ceil(math.log(0.001) / math.log(times))
        summary.set_text(
            f"A repeat every {seconds:.2f} s, each {times:.0%} as loud as the "
            f"one before — about {audible} of them before they fade out. "
            "The tail stops at the end of the selection."
        )

    delay.connect("value-changed", refresh)
    ratio.connect("value-changed", refresh)
    refresh()

    dialog.get_content_area().add(grid)
    dialog.show_all()
    try:
        if dialog.run() != Gtk.ResponseType.ACCEPT:
            return None
        return {"seconds": delay.get_value(), "ratio": ratio.get_value()}
    finally:
        dialog.destroy()


def choose_key(parent: Gtk.Window, key=None):
    """Ask for a tonic and a scale to round the notes to.  None cancels.

    The tonic is typed rather than picked: "F#" is quicker to type than to
    find in a list of seventeen, and the spelling the person types — F♯ or
    G♭ — is the one the score will use.
    """
    dialog = Gtk.Dialog(title="Round to Key", transient_for=parent, modal=True)
    dialog.add_buttons(
        "_Cancel", Gtk.ResponseType.CANCEL, "_Round", Gtk.ResponseType.ACCEPT
    )
    dialog.set_default_response(Gtk.ResponseType.ACCEPT)

    grid = Gtk.Grid(column_spacing=8, row_spacing=8)
    grid.set_border_width(12)
    tonic = Gtk.Entry(activates_default=True, width_chars=6)
    tonic.set_text(key.tonic if key is not None else "C")
    scale = Gtk.ComboBoxText()
    for each in SCALES:
        scale.append(each.id, each.label)
    scale.set_active_id(key.scale_id if key is not None else SCALES[0].id)
    for row, (label, widget) in enumerate((("Tonic:", tonic), ("Scale:", scale))):
        grid.attach(Gtk.Label(label=label, xalign=1.0), 0, row, 1, 1)
        grid.attach(widget, 1, row, 1, 1)

    summary = Gtk.Label(xalign=0.0, wrap=True, max_width_chars=42)
    summary.get_style_context().add_class("dim-label")
    grid.attach(summary, 0, 2, 2, 1)
    round_button = dialog.get_widget_for_response(Gtk.ResponseType.ACCEPT)

    def chosen():
        try:
            return Key.parse(tonic.get_text(), scale.get_active_id())
        except ValueError:
            return None

    def refresh(*_args):
        wanted = chosen()
        round_button.set_sensitive(wanted is not None)
        if wanted is None:
            summary.set_text("Type a note name: C, F#, Bb…")
            return
        notes = " ".join(
            letter + {-2: "𝄫", -1: "♭", 0: "", 1: "♯", 2: "𝄪"}[alter]
            for letter, alter in wanted.scale_spelling()
        )
        summary.set_text(
            f"{notes}\nNotes outside these move to the nearest one; a tie "
            "goes the way the note was sung."
        )

    tonic.connect("changed", refresh)
    scale.connect("changed", refresh)
    refresh()

    dialog.get_content_area().add(grid)
    dialog.show_all()
    try:
        if dialog.run() != Gtk.ResponseType.ACCEPT:
            return None
        return chosen()
    finally:
        dialog.destroy()


def confirm_tuning_snap(parent: Gtk.Window, estimate) -> bool:
    """Show what the tuning came out as, and ask before acting on it."""
    direction = "sharp" if estimate.cents > 0 else "flat"
    dialog = Gtk.MessageDialog(
        transient_for=parent,
        modal=True,
        message_type=Gtk.MessageType.QUESTION,
        text=f"This audio is about {abs(estimate.cents):.0f} cents {direction}.",
    )
    dialog.format_secondary_text(
        f"Transpose it {format_shift(-estimate.cents / 100.0)} to bring it to "
        f"A=440 equal temperament?\n\n"
        f"Measured from {estimate.partials} partials "
        f"(agreement {estimate.confidence:.0%})."
    )
    dialog.add_buttons(
        "_Cancel", Gtk.ResponseType.CANCEL, "_Transpose", Gtk.ResponseType.ACCEPT
    )
    dialog.set_default_response(Gtk.ResponseType.ACCEPT)
    try:
        return dialog.run() == Gtk.ResponseType.ACCEPT
    finally:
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
        copyright="Copyright \u00a9 2026 Daniel Speyer",
        # GTK draws the licence itself from the type, so there is no text
        # here to drift out of step with COPYING.
        license_type=Gtk.License.GPL_3_0,
        website="https://example.invalid/fflewddur",
    )
    dialog.run()
    dialog.destroy()
