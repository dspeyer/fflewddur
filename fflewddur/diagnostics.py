"""What to put in a bug report.

Nothing in the window reports which playback backend is live, which library
versions are in play, or why a file will not open.  When something is wrong
those are the first four questions, so they are gathered here and shown by
Help ▸ System Information.

This sits above `core/` because it reaches for GTK versions as well as numpy
ones; everything it does is read-only and nothing may raise, since it runs
precisely when the environment is already misbehaving.
"""

from __future__ import annotations

import platform
import sys

from . import APP_NAME, __version__


def _version(module_name: str, attribute: str = "__version__") -> str:
    """Version of an installed module, or why it is not available."""
    try:
        module = __import__(module_name)
    except Exception as exc:  # not installed, or installed and broken
        return f"not available ({type(exc).__name__}: {exc})"
    return str(getattr(module, attribute, "version unknown"))


def _audio_libraries() -> list[str]:
    lines = [f"soundfile: {_version('soundfile')}"]
    try:
        import soundfile

        lines.append(f"libsndfile: {soundfile.__libsndfile_version__}")
        formats = ", ".join(sorted(soundfile.available_formats()))
        lines.append(f"formats: {formats}")
    except Exception as exc:
        lines.append(f"libsndfile: unavailable ({exc})")
    return lines


def _playback_lines(playback) -> list[str]:
    if playback is None:
        return ["backend: none created yet"]
    lines = [f"backend: {playback.description}"]
    if getattr(playback, "reason", ""):
        lines.append(f"because: {playback.reason}")
    lines.append(f"sounddevice: {_version('sounddevice')}")
    try:
        import sounddevice

        devices = sounddevice.query_devices()
        outputs = [d for d in devices if d.get("max_output_channels", 0) > 0]
        lines.append(f"devices: {len(devices)} total, {len(outputs)} with output")
        for device in outputs[:8]:
            lines.append(
                f"  - {device['name']} "
                f"({device['max_output_channels']} ch, "
                f"{device['default_samplerate']:.0f} Hz)"
            )
        if len(outputs) > 8:
            lines.append(f"  ... and {len(outputs) - 8} more")
    except Exception as exc:
        lines.append(f"devices: could not be listed ({type(exc).__name__}: {exc})")
    return lines


def _analysis_lines() -> list[str]:
    lines = [f"numpy: {_version('numpy')}"]
    scipy = _version("scipy")
    if scipy.startswith("not available"):
        lines.append("FFT: numpy (install scipy to analyse several times faster)")
    else:
        lines.append(f"FFT: scipy {scipy}")
    return lines


def _toolkit_lines() -> list[str]:
    lines = []
    try:
        import gi

        # This can run before anything else has pinned a version — the app
        # does it at startup, a standalone `system_report()` has not.
        gi.require_version("Gtk", "3.0")
        gi.require_version("Gdk", "3.0")
        from gi.repository import Gdk, Gtk

        lines.append(
            "GTK: "
            f"{Gtk.get_major_version()}.{Gtk.get_minor_version()}"
            f".{Gtk.get_micro_version()}"
        )
        lines.append(f"PyGObject: {gi.__version__}")
        display = Gdk.Display.get_default()
        lines.append(
            "display: "
            + (f"{type(display).__name__} ({display.get_name()})" if display else "none")
        )
    except Exception as exc:
        lines.append(f"GTK: unavailable ({type(exc).__name__}: {exc})")
    try:
        import cairo

        lines.append(f"pycairo: {cairo.version}")
    except Exception as exc:
        lines.append(f"pycairo: unavailable ({exc})")
    return lines


def _environment_lines() -> list[str]:
    return [
        f"Python: {sys.version.split()[0]} ({sys.executable})",
        f"platform: {platform.platform()}",
        f"machine: {platform.machine()}",
    ]


def system_report(playback=None) -> str:
    """A plain-text report, safe to paste anywhere."""
    sections = (
        (f"{APP_NAME} {__version__}", []),
        ("Playback", _playback_lines(playback)),
        ("Audio files", _audio_libraries()),
        ("Analysis", _analysis_lines()),
        ("Toolkit", _toolkit_lines()),
        ("Environment", _environment_lines()),
    )
    out: list[str] = []
    for title, lines in sections:
        out.append(title if not lines else f"{title}:")
        out.extend(f"  {line}" for line in lines)
        out.append("")
    return "\n".join(out).strip() + "\n"
