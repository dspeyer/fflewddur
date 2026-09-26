"""Application object: owns the window, the playback engine and the clipboard."""

from __future__ import annotations

import sys
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")

from gi.repository import Gdk, Gio, Gtk  # noqa: E402  (must follow require_version)

from . import APP_ID
from .core import audio_io
from .core.clipboard import AudioClipboard
from .core.document import AudioDocument
from .core.playback import create_engine
from .ui import dialogs, menus
from .ui.window import MainWindow

CSS = b"""
notebook tab { padding: 2px 6px; }
"""


class FflewddurApplication(Gtk.Application):
    """Single-window GTK application."""

    def __init__(self):
        super().__init__(
            application_id=APP_ID,
            flags=Gio.ApplicationFlags.HANDLES_OPEN,
        )
        self.playback = create_engine()
        self.audio_clipboard = AudioClipboard()
        self.window: MainWindow | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def do_startup(self):
        Gtk.Application.do_startup(self)

        for name, handler in (
            ("new", self._on_new),
            ("open", self._on_open),
            ("about", self._on_about),
            ("system-info", self._on_system_info),
            ("quit", self._on_quit),
        ):
            action = Gio.SimpleAction.new(name, None)
            action.connect("activate", handler)
            self.add_action(action)

        for action_name, accels in menus.ACCELERATORS.items():
            self.set_accels_for_action(action_name, accels)

        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        screen = Gdk.Screen.get_default()
        if screen is not None:
            Gtk.StyleContext.add_provider_for_screen(
                screen, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
            )

    def do_activate(self):
        self._ensure_window().present()

    def do_open(self, files, n_files, hint):
        window = self._ensure_window()
        for gfile in files:
            self.open_path(Path(gfile.get_path()))
        window.present()

    def do_shutdown(self):
        self.playback.stop()
        if self.window is not None:
            # Every way out comes through here, including closing the last
            # window.  Analysis left running into interpreter teardown takes
            # numpy down with it and aborts the process.
            self.window.stop_background_work()
        Gtk.Application.do_shutdown(self)

    def _ensure_window(self) -> MainWindow:
        if self.window is None:
            self.window = MainWindow(self)
            self.window.show_all()
        return self.window

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------

    def open_path(self, path: Path) -> bool:
        """Open `path` in a tab, or focus the tab already showing it."""
        window = self._ensure_window()
        path = path.expanduser().resolve()

        for editor in window.editors:
            if editor.document.path == path:
                window.notebook.set_current_page(window.notebook.page_num(editor))
                return True
        try:
            document = AudioDocument.load(path)
        except audio_io.AudioIOError as exc:
            dialogs.show_error(window, "Could not open file", str(exc))
            return False
        window.add_document(document)
        return True

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _on_new(self, *_args) -> None:
        window = self._ensure_window()
        window.add_document(AudioDocument.new_empty(duration=5.0))

    def _on_open(self, *_args) -> None:
        window = self._ensure_window()
        for path in dialogs.choose_open_paths(window):
            self.open_path(path)

    def _on_about(self, *_args) -> None:
        dialogs.show_about(self._ensure_window())

    def _on_system_info(self, *_args) -> None:
        dialogs.show_system_info(self._ensure_window(), self.playback)

    def _on_quit(self, *_args) -> None:
        if self.window is not None and not self.window.close_all_editors():
            return
        self.quit()


def main(argv: list[str] | None = None) -> int:
    return FflewddurApplication().run(argv if argv is not None else sys.argv)
