"""Icons no theme ships.

Two of them.  Paste: Combine wants the paste icon with a plus on it, which is
a badge: the themed icon at full size with a small mark in one corner, so the
base still follows whatever icon theme is in use and only the mark is ours.
GIO's emblems put that mark in the middle of the page rather than in the
corner, which is why it is drawn here.

Play Notes wants the play icon with a pair of eighth notes over it.  The
triangle is the ordinary themed Play icon at its ordinary size, so the two
buttons sit side by side on the toolbar and read as the same thing done to
different material; the notes are laid on top, carrying a pale outline so that
neither is lost where they cross.

Two other arrangements were tried and are worth not trying again.  A notes
badge in the corner has to be big to show two beamed noteheads at all, and at
that size it covers the triangle it is badging.  Setting the notes beside a
themed triangle rather than over it reads as two pictures stuck together: the
triangle is a thin pale outline in most themes and the notes are solid, so the
triangle all but disappears and the button says "notes" rather than "play
notes".  Overlapping is what lets the triangle stay full size, and the outline
is what makes overlapping legible.

Names here are used exactly like real icon names in `menus.TOOLBAR_ITEMS`.
"""

from __future__ import annotations

import math

import cairo
from gi.repository import Gdk, Gtk

#: Badge geometry, as fractions of the icon's size.
_BADGE_RADIUS = 0.23
_BADGE_ARM = 0.11

#: The ink both drawn glyphs use, and the pale outline the notes carry so they
#: can sit over the triangle without either being lost in the other.
_INK = (0.15, 0.15, 0.15)
_OUTLINE = (0.93, 0.93, 0.93)

#: How wide that outline is, as a fraction of the icon's size.
_OUTLINE_WIDTH = 1.0 / 14.0

#: Where the notes sit on the play triangle, as fractions of the icon: over
#: its right-hand side, where the triangle is narrowing anyway, with the beam
#: clear of the apex.
_NOTES_BOX = (0.46, 0.34, 0.50, 0.62)


def themed(name: str, size: int, color=None):
    """A themed icon as a pixbuf, or None if this theme has not got it.

    A symbolic icon left to itself takes the theme's foreground colour, which
    on a light theme is near-black and vanishes on our dark canvas; `color`
    (an RGBA tuple) recolours it.
    """
    try:
        theme = Gtk.IconTheme.get_default()
        if color is None:
            return theme.load_icon(name, size, 0)
        info = theme.lookup_icon(name, size, 0)
        if info is None:
            return None
        pixbuf, _ = info.load_symbolic(Gdk.RGBA(*color), None, None, None)
        return pixbuf
    except Exception:
        return None


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------


def _eighth_notes(
    cr, x: float, y: float, width: float, height: float, outline: float = 0.0
) -> None:
    """Two beamed eighth notes filling the given box.

    Drawn rather than set in a font: at toolbar size a glyph's notehead closes
    up and the beam disappears, and there is no telling which fonts are
    installed anyway.  The right-hand note sits higher, which is what makes the
    pair read as music rather than as two dots.

    With `outline`, the whole figure is laid down once in pale grey and grown
    by that much, then again in ink on top — which is what lets it sit over the
    play triangle without either being lost in the other.  Two passes over the
    whole figure rather than an outline round each piece: a stem's halo drawn
    after its notehead would eat into the notehead.
    """
    cr.save()
    cr.translate(x, y)

    head_rx, head_ry = width * 0.26, height * 0.17
    left_head = (width * 0.26, height * 0.80)
    right_head = (width * 0.70, height * 0.63)
    # Stems rise from the right edge of each head; the beam joins their tops.
    left_stem_x = left_head[0] + head_rx * 0.82
    right_stem_x = right_head[0] + head_rx * 0.82
    left_top, right_top = height * 0.22, height * 0.05
    stem = max(1.0, width * 0.11)
    # The beam is a filled quad rather than a stroke, so it stays a solid bar
    # with the two stems at different heights.
    thickness = height * 0.20

    def heads():
        for cx, cy in (left_head, right_head):
            cr.save()
            cr.translate(cx, cy)
            # Leaning, as a notehead does, and squashed to an oval.
            cr.rotate(-0.35)
            cr.scale(head_rx, head_ry)
            cr.arc(0.0, 0.0, 1.0, 0.0, 2.0 * math.pi)
            cr.restore()
            cr.close_path()

    def stems():
        cr.move_to(left_stem_x, left_head[1])
        cr.line_to(left_stem_x, left_top)
        cr.move_to(right_stem_x, right_head[1])
        cr.line_to(right_stem_x, right_top)

    def beam():
        cr.move_to(left_stem_x - stem / 2.0, left_top)
        cr.line_to(right_stem_x + stem / 2.0, right_top)
        cr.line_to(right_stem_x + stem / 2.0, right_top + thickness)
        cr.line_to(left_stem_x - stem / 2.0, left_top + thickness)
        cr.close_path()

    if outline > 0.0:
        cr.set_source_rgb(*_OUTLINE)
        cr.set_line_join(cairo.LINE_JOIN_ROUND)
        cr.set_line_cap(cairo.LINE_CAP_ROUND)
        # Stroking a filled shape's own path grows it by half the line width
        # either side, so filling as well leaves the shape swollen by
        # `outline` all round.
        cr.set_line_width(2.0 * outline)
        for shape in (heads, beam):
            shape()
            cr.stroke()
            shape()
            cr.fill()
        cr.set_line_width(stem + 2.0 * outline)
        stems()
        cr.stroke()

    cr.set_source_rgb(*_INK)
    cr.set_line_cap(cairo.LINE_CAP_BUTT)
    cr.set_line_width(stem)
    stems()
    cr.stroke()
    for shape in (heads, beam):
        shape()
        cr.fill()
    cr.restore()


def _plus(cr, centre: float, size: int) -> None:
    arm = size * _BADGE_ARM
    cr.set_source_rgb(*_INK)
    cr.set_line_width(max(1.4, size / 14.0))
    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    cr.move_to(centre - arm, centre)
    cr.line_to(centre + arm, centre)
    cr.move_to(centre, centre - arm)
    cr.line_to(centre, centre + arm)
    cr.stroke()


# ----------------------------------------------------------------------
# The icons themselves
# ----------------------------------------------------------------------


def _paste_combine(size: int):
    """The themed paste icon with a plus badged into the bottom corner."""
    base = themed("edit-paste", size)
    if base is None:  # no such icon in this theme; let the caller fall back
        return None

    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
    cr = cairo.Context(surface)
    Gdk.cairo_set_source_pixbuf(cr, base, 0, 0)
    cr.paint()

    radius = size * _BADGE_RADIUS
    centre = size - radius - 0.5
    # A pale disc first, so the plus reads over whatever the icon puts there.
    cr.arc(centre, centre, radius, 0, 2 * math.pi)
    cr.set_source_rgb(0.99, 0.99, 0.99)
    cr.fill_preserve()
    cr.set_source_rgb(0.35, 0.35, 0.35)
    cr.set_line_width(max(1.0, size / 24.0))
    cr.stroke()

    _plus(cr, centre, size)
    return Gdk.pixbuf_get_from_surface(surface, 0, 0, size, size)


def _play_notes(size: int):
    """The themed play icon, with a pair of eighth notes laid over it.

    The triangle is the ordinary Play icon at its ordinary size, so the two
    buttons read as the same thing done to different material.  The notes sit
    on top of it and carry a pale outline, which is what keeps both legible
    where they cross.
    """
    base = themed("media-playback-start", size)
    if base is None:  # no such icon in this theme; let the caller fall back
        return None

    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
    cr = cairo.Context(surface)
    Gdk.cairo_set_source_pixbuf(cr, base, 0, 0)
    cr.paint()

    x, y, width, height = (size * f for f in _NOTES_BOX)
    _eighth_notes(cr, x, y, width, height, outline=max(1.0, size * _OUTLINE_WIDTH))
    return Gdk.pixbuf_get_from_surface(surface, 0, 0, size, size)


#: Synthetic icon name -> what draws it at a given pixel size.
BADGED = {
    "edit-paste-combine": _paste_combine,
    "media-playback-start-notes": _play_notes,
}


def badged_pixbuf(name: str, size: int):
    """One of our synthetic icons at `size`, or None if its base is missing."""
    return BADGED[name](size)


def image_for(name: str, size=Gtk.IconSize.LARGE_TOOLBAR) -> Gtk.Image | None:
    """A Gtk.Image for one of our synthetic names, or None for a real one."""
    if name not in BADGED:
        return None
    _, pixels, _ = Gtk.icon_size_lookup(size)
    pixbuf = badged_pixbuf(name, pixels)
    return None if pixbuf is None else Gtk.Image.new_from_pixbuf(pixbuf)
