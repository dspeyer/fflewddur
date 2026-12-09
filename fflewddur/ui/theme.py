"""Colours for the custom-drawn widgets.

The waveform canvas deliberately does not follow the GTK theme: editors want a
dark, low-contrast field so the signal is the brightest thing on screen.  Keep
every literal colour in here so it stays swappable.
"""

from __future__ import annotations

from dataclasses import dataclass

Color = tuple[float, float, float, float]


def rgba(hex_string: str, alpha: float = 1.0) -> Color:
    value = hex_string.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    return (r, g, b, alpha)


@dataclass(frozen=True)
class Palette:
    canvas: Color = rgba("#161a20")
    lane: Color = rgba("#1b2028")
    lane_alt: Color = rgba("#181d24")
    lane_border: Color = rgba("#0e1116")
    #: The strip between two channels' lanes.  Both a spectrogram's silence
    #: and a waveform's background are near-black, so the divider has to be
    #: lighter than either or the lanes read as one.
    lane_gutter: Color = rgba("#2b3540")

    wave: Color = rgba("#4aa3df")
    wave_selected: Color = rgba("#8fd2ff")
    wave_clipped: Color = rgba("#ff6b6b")
    center_line: Color = rgba("#2c3742")

    selection: Color = rgba("#4aa3df", 0.18)
    selection_edge: Color = rgba("#8fd2ff", 0.9)

    cursor: Color = rgba("#ffc857")
    playhead: Color = rgba("#ff5c5c")

    ruler_bg: Color = rgba("#12161b")
    ruler_text: Color = rgba("#8b98a6")
    ruler_tick: Color = rgba("#3a4552")
    ruler_tick_minor: Color = rgba("#262f39")

    label: Color = rgba("#6e7d8c")

    #: Overlaid MIDI notes: translucent enough to read the analysis through,
    #: and fainter still while they are being dragged, so what is underneath
    #: stays visible to line them up against.
    midi_note: Color = rgba("#ffffff", 0.38)
    midi_note_dragged: Color = rgba("#ffffff", 0.17)

    #: Notes found by Inspect ▸ Detect Melody.  Green, to be told apart at a
    #: glance from the white bars of a MIDI overlay sitting over the same
    #: picture, and translucent enough to read the analysis underneath.
    melody_note: Color = rgba("#54e08a", 0.34)
    melody_edge: Color = rgba("#7dffb0", 0.55)

    #: A note being dragged, and the bin that appears to drop it in.
    melody_dragged: Color = rgba("#9dffc8", 0.55)

    #: The dragged note's name, written across the middle of it.  Translucent,
    #: because it sits over the very picture the note is being aimed against,
    #: with a dark halo so it stays legible where that picture is bright.
    melody_name: Color = rgba("#eaffef", 0.55)
    melody_name_halo: Color = rgba("#0b0f14", 0.45)
    trash_face: Color = rgba("#1b2028", 0.92)
    trash_edge: Color = rgba("#8fa0b2", 0.7)
    trash_armed: Color = rgba("#c0392b", 0.92)
    trash_armed_edge: Color = rgba("#ff8a7a", 0.95)
    trash_icon: Color = rgba("#b9c6d4")
    trash_icon_armed: Color = rgba("#ffffff")

    #: The amount shown while a transpose is being dragged out.
    transpose_readout: Color = rgba("#ffd479")

    #: Note names on the frequency axis, inside the band of interest.
    note_text: Color = rgba("#b9c6d4")
    note_tick: Color = rgba("#b9c6d4", 0.5)

    #: The band-of-interest handles, which sit over the spectrogram and have
    #: to stay findable against both black and a full-scale signal.
    foi_line: Color = rgba("#ffc857", 0.55)
    foi_line_active: Color = rgba("#ffc857", 0.95)
    foi_grip: Color = rgba("#ffc857", 0.9)
    foi_grip_text: Color = rgba("#161a20")
    grid: Color = rgba("#222a33")
    #: Frequency gridlines sit on top of the spectrogram, so they have to be
    #: visible over black without hiding quiet detail.
    grid_line: Color = rgba("#ffffff", 0.16)


PALETTE = Palette()


def set_source(cr, color: Color) -> None:
    cr.set_source_rgba(*color)
