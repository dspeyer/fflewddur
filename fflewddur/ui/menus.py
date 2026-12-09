"""Menu model and toolbar layout.

Both are built from the same action names, so a menu item and its toolbar
button are always the same action with the same enabled state.
"""

from __future__ import annotations

from gi.repository import Gio, GLib

from ..dsp import EFFECTS

#: Accelerators, keyed by the fully-qualified action name.
ACCELERATORS = {
    "app.new": ["<Control>n"],
    "app.open": ["<Control>o"],
    "app.quit": ["<Control>q"],
    "win.save": ["<Control>s"],
    "win.save-as": ["<Control><Shift>s"],
    "win.close-tab": ["<Control>w"],
    "win.open-midi": ["<Control>m"],
    "win.import-notes": ["<Control>i"],
    "win.export-notes": ["<Control><Shift>i"],
    "win.undo": ["<Control>z"],
    "win.redo": ["<Control><Shift>z", "<Control>y"],
    "win.cut": ["<Control>x"],
    "win.copy": ["<Control>c"],
    "win.paste-replace": ["<Control>v"],
    "win.paste-combine": ["<Control><Shift>v"],
    "win.delete": ["Delete"],
    "win.trim": ["<Control>t"],
    "win.select-all": ["<Control>a"],
    "win.select-none": ["<Control><Shift>a"],
    "win.play": ["space"],
    "win.play-notes": ["<Shift>space"],
    "win.pause": ["p"],
    "win.stop": ["<Control>space"],
    "win.go-start": ["Home"],
    "win.go-end": ["End"],
    "win.zoom-in": ["<Control>plus", "<Control>equal", "<Control>KP_Add"],
    "win.zoom-out": ["<Control>minus", "<Control>KP_Subtract"],
    "win.zoom-fit": ["<Control>0"],
    "win.zoom-selection": ["<Control>e"],
    "win.show-waveform": ["<Control><Shift>w"],
    "win.detect-melody": ["<Control>d"],
    "win.draw-notes": ["<Control><Shift>d"],
    "win.transpose-numeric": ["<Control>u"],
    "win.transpose-drag": ["<Control><Shift>u"],
}


#: (icon name, tooltip, action name); None inserts a separator.
TOOLBAR_ITEMS = (
    ("document-new", "New", "app.new"),
    ("document-open", "Open", "app.open"),
    ("document-save", "Save", "win.save"),
    ("audio-x-generic", "Open MIDI Overlay", "win.open-midi"),
    None,
    ("edit-undo", "Undo", "win.undo"),
    ("edit-redo", "Redo", "win.redo"),
    None,
    ("edit-cut", "Cut", "win.cut"),
    ("edit-copy", "Copy", "win.copy"),
    ("edit-paste", "Paste: Replace", "win.paste-replace"),
    # Drawn by ui/icons.py: the paste icon with a plus badge.
    ("edit-paste-combine", "Paste: Combine", "win.paste-combine"),
    None,
    ("media-skip-backward", "Rewind to Start", "win.go-start"),
    ("media-playback-start", "Play", "win.play"),
    # Drawn by ui/icons.py: the play icon with a pair of eighth notes badged
    # onto it.
    ("media-playback-start-notes", "Play Notes", "win.play-notes"),
    ("media-playback-pause", "Pause", "win.pause"),
    ("media-playback-stop", "Stop", "win.stop"),
    None,
    ("zoom-in", "Zoom In", "win.zoom-in"),
    ("zoom-out", "Zoom Out", "win.zoom-out"),
    ("zoom-fit-best", "Zoom to Fit", "win.zoom-fit"),
)


def _section(*items) -> Gio.Menu:
    section = Gio.Menu()
    for label, action in items:
        section.append(label, action)
    return section


def build_menubar() -> Gio.Menu:
    """The GMenuModel behind the menu bar."""
    menubar = Gio.Menu()

    file_menu = Gio.Menu()
    file_menu.append_section(
        None,
        _section(
            ("_New", "app.new"),
            ("_Open…", "app.open"),
            ("Open _MIDI Overlay…", "win.open-midi"),
        ),
    )
    file_menu.append_section(
        None, _section(("_Save", "win.save"), ("Save _As…", "win.save-as"))
    )
    # "Open Notes" and "Save Notes" would both want N, which New has, and both
    # would read as though the notes were the document.  Import and Export say
    # what these are — a second file beside the audio — and leave the letters
    # free, which is the same trade Export LilyPond already makes.
    file_menu.append_section(
        None,
        _section(
            ("_Import Notes…", "win.import-notes"),
            ("_Export Notes…", "win.export-notes"),
        ),
    )
    file_menu.append_section(None, _section(("_Close Tab", "win.close-tab")))
    file_menu.append_section(None, _section(("_Quit", "app.quit")))
    menubar.append_submenu("_File", file_menu)

    edit_menu = Gio.Menu()
    edit_menu.append_section(
        None, _section(("_Undo", "win.undo"), ("_Redo", "win.redo"))
    )
    edit_menu.append_section(
        None,
        _section(
            ("Cu_t", "win.cut"),
            ("_Copy", "win.copy"),
            ("_Paste: Replace", "win.paste-replace"),
            ("Paste: Co_mbine", "win.paste-combine"),
            ("_Delete", "win.delete"),
        ),
    )
    edit_menu.append_section(
        None,
        _section(
            ("Trim to Selection", "win.trim"),
            ("Insert Silence", "win.insert-silence"),
        ),
    )
    edit_menu.append_section(
        None,
        _section(("Select _All", "win.select-all"), ("Select _None", "win.select-none")),
    )
    menubar.append_submenu("_Edit", edit_menu)

    view_menu = Gio.Menu()
    view_menu.append_section(
        None,
        _section(
            ("Zoom _In", "win.zoom-in"),
            ("Zoom _Out", "win.zoom-out"),
            ("Zoom to _Selection", "win.zoom-selection"),
            ("Zoom to _Fit", "win.zoom-fit"),
        ),
    )
    # Stateful actions, so GTK draws these with check marks.  A black note has
    # two names and nothing detects a key, which is the one thing that would
    # settle which to use; off means sharps.  N rather than F for the
    # mnemonic — Zoom to Fit has that.
    view_menu.append_section(
        None,
        _section(
            ("Show _Waveform", "win.show-waveform"),
            ("Flat _Note Names", "win.flat-names"),
        ),
    )
    menubar.append_submenu("_View", view_menu)

    playback_menu = Gio.Menu()
    playback_menu.append_section(
        None,
        _section(
            ("_Play/Stop", "win.play"),
            ("Play _Notes", "win.play-notes"),
            ("Pa_use", "win.pause"),
            ("_Stop", "win.stop"),
        ),
    )
    playback_menu.append_section(
        None,
        _section(("Go to _Start", "win.go-start"), ("Go to _End", "win.go-end")),
    )
    menubar.append_submenu("_Playback", playback_menu)

    # "Effects" would be a second E after Edit, and hiding its mnemonic
    # mid-word ("Effe_cts") is not something anyone would guess.
    modify_menu = Gio.Menu()
    for effect in EFFECTS:
        item = Gio.MenuItem.new(
            effect.label + ("…" if effect.has_settings else ""), None
        )
        item.set_action_and_target_value("win.effect", GLib.Variant("s", effect.id))
        modify_menu.append_item(item)
    menubar.append_submenu("_Modify", modify_menu)

    inspect_menu = Gio.Menu()
    inspect_menu.append_section(
        None,
        _section(
            ("_Detect Melody", "win.detect-melody"),
            ("_Round to Key…", "win.round-to-key"),
            ("_Clear Melody", "win.clear-melody"),
        ),
    )
    inspect_menu.append_section(
        None, _section(("_Export LilyPond…", "win.export-lilypond"))
    )
    # Stateful, so GTK draws it with a check mark.
    inspect_menu.append_section(None, _section(("Dra_w Notes", "win.draw-notes")))
    menubar.append_submenu("_Inspect", inspect_menu)

    transpose_menu = Gio.Menu()
    # The drag one is stateful, so GTK gives it a check mark.
    transpose_menu.append_section(
        None, _section(("By _Dragging", "win.transpose-drag"))
    )
    transpose_menu.append_section(
        None,
        _section(
            ("_Numeric…", "win.transpose-numeric"),
            ("_Snap to Tuning", "win.transpose-snap"),
        ),
    )
    menubar.append_submenu("_Transpose", transpose_menu)

    help_menu = Gio.Menu()
    help_menu.append_section(
        None,
        _section(
            ("_System Information", "app.system-info"),
            ("_About", "app.about"),
        ),
    )
    menubar.append_submenu("_Help", help_menu)

    return menubar
