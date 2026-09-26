"""Playback.

The UI only ever talks to :class:`PlaybackEngine`: start a range, stop, ask
where the playhead is.  Two backends implement it — a real one on PortAudio
(via `sounddevice`, an optional dependency) and a silent one that just advances
a clock, which is what you get on a machine with no audio device.  The silent
backend is not only a fallback: it keeps the whole app testable headlessly.
"""

from __future__ import annotations

import time

from gi.repository import GLib, GObject

#: How often the playhead position is pushed to the UI, in milliseconds.
TICK_MS = 33


class PlaybackEngine(GObject.GObject):
    """Base class: position bookkeeping and the UI tick timer."""

    __gsignals__ = {
        "started": (GObject.SignalFlags.RUN_FIRST, None, ()),
        "stopped": (GObject.SignalFlags.RUN_FIRST, None, ()),
        "position-changed": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }

    #: Names the backend for the diagnostics report.
    description = "none"

    def __init__(self):
        super().__init__()
        #: Why this backend and not a better one.  Nothing in the window says
        #: so any more, so it has to survive for Help ▸ System Information.
        self.reason = ""
        self._document = None
        self._start = 0
        self._end = 0
        self._position = 0
        self._playing = False
        self._tick_id = 0
        self._audio = None
        self._origin = 0

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def position(self) -> int:
        """Playhead position in frames of the document being played."""
        return self._position

    @property
    def document(self):
        return self._document

    def play(
        self,
        document,
        start: int = 0,
        end: int | None = None,
        audio=None,
        origin: int = 0,
    ) -> None:
        """Play `document` from `start` to `end`, in its own frames.

        `audio` plays something else in its place — a rendering of the
        detected notes, say — while positions stay in the document's
        timeline, so the playhead lands where the sound belongs.  `origin`
        is the document frame that `audio` starts at.
        """
        self.stop()
        n_frames = document.n_frames
        start = max(0, min(int(start), n_frames))
        end = n_frames if end is None else max(start, min(int(end), n_frames))
        if end <= start:
            return
        self._document = document
        self._audio = document.samples if audio is None else audio
        self._origin = int(origin)
        self._start = self._position = start
        self._end = end
        self._playing = True
        self._begin()
        self._start_ticker()
        self.emit("started")

    def stop(self) -> None:
        if not self._playing:
            return
        self._playing = False
        self._stop_ticker()
        self._finish()
        self.emit("stopped")

    def toggle(self, document, start: int = 0, end: int | None = None) -> None:
        if self._playing:
            self.stop()
        else:
            self.play(document, start, end)

    # -- backend hooks --------------------------------------------------

    def _begin(self) -> None:
        """Start producing sound.  Called with state already set up."""

    def _finish(self) -> None:
        """Release the device."""

    def _advance(self) -> None:
        """Update self._position; call self.stop() once the range is done."""

    # -- ticker ---------------------------------------------------------

    def _start_ticker(self) -> None:
        if not self._tick_id:
            self._tick_id = GLib.timeout_add(TICK_MS, self._on_tick)

    def _stop_ticker(self) -> None:
        if self._tick_id:
            GLib.source_remove(self._tick_id)
            self._tick_id = 0

    def _on_tick(self) -> bool:
        if not self._playing:
            self._tick_id = 0
            return False
        self._advance()
        if self._playing:
            self.emit("position-changed")
            return True
        self._tick_id = 0
        return False


class SilentEngine(PlaybackEngine):
    """Moves the playhead in real time without opening an audio device."""

    description = "silent (no audio device)"

    def __init__(self, reason: str = ""):
        super().__init__()
        self.reason = reason

    def _begin(self) -> None:
        self._t0 = time.monotonic()

    def _advance(self) -> None:
        elapsed = time.monotonic() - self._t0
        position = self._start + int(elapsed * self._document.samplerate)
        if position >= self._end:
            self._position = self._end
            self.stop()
        else:
            self._position = position


class SoundDeviceEngine(PlaybackEngine):
    """PortAudio output via the `sounddevice` package."""

    description = "sounddevice"

    def __init__(self, sounddevice_module, reason: str = ""):
        super().__init__()
        self._sd = sounddevice_module
        self.reason = reason
        self._stream = None
        self._cursor = 0  # read position, touched only by the audio thread

    def _begin(self) -> None:
        doc = self._document
        self._cursor = self._start
        samples = self._audio
        origin = self._origin

        def callback(outdata, frames, time_info, status):  # audio thread
            start = self._cursor
            stop = min(start + frames, self._end)
            # Whatever is being played may begin part-way along the
            # document's timeline; the cursor is in the document's frames.
            first, last = start - origin, stop - origin
            count = max(0, min(last, samples.shape[0]) - max(first, 0))
            if count:
                outdata[:count] = samples[max(first, 0) : max(first, 0) + count]
            if count < frames:
                outdata[count:] = 0
                self._cursor = stop
                raise self._sd.CallbackStop()
            self._cursor = stop

        self._stream = self._sd.OutputStream(
            samplerate=doc.samplerate,
            channels=doc.n_channels,
            dtype="float32",
            callback=callback,
        )
        self._stream.start()

    def _advance(self) -> None:
        self._position = min(self._cursor, self._end)
        if self._stream is not None and not self._stream.active:
            self.stop()

    def _finish(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None


def create_engine() -> PlaybackEngine:
    """Best available backend, falling back to silence.

    Each way of failing says so in `reason`, because a silent app with no
    explanation is the one bug report nobody can act on.
    """
    try:
        import sounddevice
    except Exception as exc:
        return SilentEngine(f"sounddevice will not import: {exc}")
    try:
        if not sounddevice.query_devices():
            return SilentEngine("sounddevice reports no audio devices at all")
        output = sounddevice.query_devices(kind="output")
    except Exception as exc:
        return SilentEngine(f"no usable output device: {exc}")
    name = output.get("name", "?") if isinstance(output, dict) else str(output)
    return SoundDeviceEngine(sounddevice, f"output device: {name}")
