"""Icons no theme ships.

Paste: Combine wants the paste icon with a plus on it, which nothing in
Adwaita provides and GIO's emblems put in the middle of the page rather than
in the corner.  So the badge is drawn over the themed icon at load time: the
base still follows whatever icon theme is in use, and only the badge is ours.

Names here are used exactly like real icon names in `menus.TOOLBAR_ITEMS`.
"""

from __future__ import annotations

import math

import cairo
from gi.repository import Gdk, Gtk

#: Synthetic icon name -> the themed icon it is drawn on top of.
PLUS_BADGED = {"edit-paste-combine": "edit-paste"}

#: Badge geometry, as fractions of the icon's size.
_BADGE_RADIUS = 0.23
_BADGE_ARM = 0.11


def image_for(name: str, size=Gtk.IconSize.LARGE_TOOLBAR) -> Gtk.Image | None:
    """A Gtk.Image for one of our synthetic names, or None for a real one."""
    base = PLUS_BADGED.get(name)
    if base is None:
        return None
    _, pixels, _ = Gtk.icon_size_lookup(size)
    pixbuf = _with_plus(base, pixels)
    return None if pixbuf is None else Gtk.Image.new_from_pixbuf(pixbuf)


def themed(name: str, size: int):
    """A themed icon as a pixbuf, or None if this theme has not got it."""
    try:
        return Gtk.IconTheme.get_default().load_icon(name, size, 0)
    except Exception:
        return None


def _with_plus(base_name: str, size: int):
    """The themed icon `base_name` with a plus badge in the bottom corner."""
    try:
        base = Gtk.IconTheme.get_default().load_icon(base_name, size, 0)
    except Exception:  # no such icon in this theme; let the caller fall back
        return None

    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
    cr = cairo.Context(surface)
    Gdk.cairo_set_source_pixbuf(cr, base, 0, 0)
    cr.paint()

    radius = size * _BADGE_RADIUS
    arm = size * _BADGE_ARM
    centre = size - radius - 0.5

    # A pale disc first, so the plus reads over whatever the icon puts there.
    cr.arc(centre, centre, radius, 0, 2 * math.pi)
    cr.set_source_rgb(0.99, 0.99, 0.99)
    cr.fill_preserve()
    cr.set_source_rgb(0.35, 0.35, 0.35)
    cr.set_line_width(max(1.0, size / 24.0))
    cr.stroke()

    cr.set_source_rgb(0.15, 0.15, 0.15)
    cr.set_line_width(max(1.4, size / 14.0))
    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    cr.move_to(centre - arm, centre)
    cr.line_to(centre + arm, centre)
    cr.move_to(centre, centre - arm)
    cr.line_to(centre, centre + arm)
    cr.stroke()

    return Gdk.pixbuf_get_from_surface(surface, 0, 0, size, size)
