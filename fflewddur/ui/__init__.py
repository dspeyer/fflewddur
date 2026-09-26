"""GTK user interface.

Importing this package pins the GTK version, so every UI module must be
reached through it (never `import gi; from gi.repository import Gtk` first).
"""

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
