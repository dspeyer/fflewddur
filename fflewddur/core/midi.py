"""Standard MIDI files, reduced to notes on a timeline.

Only what an overlay needs: when each note sounds, until when, and which
pitch.  Controllers, programs, lyrics and the rest are read past.  That is a
small enough slice of the format to do here rather than take a dependency —
notes, tempo, and the two ways a file can express time.

No GTK, no documents, and the result is plain numpy.
"""

from __future__ import annotations

import bisect
from pathlib import Path

import numpy as np

#: A file that names no tempo runs at 120 bpm, per the specification.
DEFAULT_TEMPO_US = 500_000

#: An unmatched note-on is held this long rather than dropped, so a file that
#: ends mid-note still shows it.
DANGLING_NOTE_SECONDS = 0.25


class MidiError(ValueError):
    """The bytes are not a MIDI file we can read."""


class MidiOverlay:
    """Notes from one MIDI file, in seconds and MIDI note numbers."""

    def __init__(
        self,
        notes: np.ndarray,
        path: Path | None = None,
        seconds_per_quarter: float = DEFAULT_TEMPO_US / 1e6,
        key=None,
    ):
        #: (n, 3) of start seconds, end seconds, note number; sorted by start.
        self.notes = np.asarray(notes, dtype=np.float64).reshape(-1, 3)
        if len(self.notes):
            self.notes = self.notes[np.argsort(self.notes[:, 0], kind="stable")]
        self.path = Path(path) if path is not None else None
        #: A quarter note at the tempo the file opens with.  Files that change
        #: tempo later still report the first one; it is a yardstick for how
        #: far things may be nudged, not a claim about the whole piece.
        self.seconds_per_quarter = float(seconds_per_quarter)
        #: The `keys.Key` these were last rounded to, if any.  It travels with
        #: the notes so that undo takes it back with them, and so that a score
        #: written from them can be written in it.
        self.key = key

    def with_notes(self, notes) -> "MidiOverlay":
        """Different notes, everything else about them kept."""
        return MidiOverlay(notes, self.path, self.seconds_per_quarter, self.key)

    @property
    def name(self) -> str:
        return self.path.name if self.path is not None else "untitled"

    @property
    def duration(self) -> float:
        return float(self.notes[:, 1].max()) if len(self.notes) else 0.0

    def __len__(self) -> int:
        return len(self.notes)

    def between(self, start: float, end: float) -> np.ndarray:
        """Every note overlapping [start, end), as the same (n, 3) layout."""
        if not len(self.notes):
            return self.notes
        overlapping = (self.notes[:, 0] < end) & (self.notes[:, 1] > start)
        return self.notes[overlapping]


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------


def read_midi(path) -> MidiOverlay:
    path = Path(path)
    return parse_midi(path.read_bytes(), path)


def parse_midi(data: bytes, path=None) -> MidiOverlay:
    tracks, division = _split_chunks(data)
    events = []
    for track in tracks:
        events.extend(_read_track(track))
    if not events:
        return MidiOverlay(np.zeros((0, 3)), path)

    # Sort by tick, and by kind within a tick: a note-off has to land before
    # a note-on so a repeated pitch does not swallow its own release.
    events.sort(key=lambda event: (event[0], _ORDER[event[1]]))
    to_seconds = _tempo_map(events, division)
    # How long the first quarter note lasts.  SMPTE files clock in absolute
    # time and have no quarter note, so they keep the default.
    seconds_per_quarter = (
        to_seconds(division) if division > 0 else DEFAULT_TEMPO_US / 1e6
    )

    held: dict[tuple[int, int], list[float]] = {}
    notes: list[tuple[float, float, int]] = []
    last = 0.0
    for tick, kind, channel, note in events:
        when = to_seconds(tick)
        last = max(last, when)
        if kind == "on":
            held.setdefault((channel, note), []).append(when)
        elif kind == "off":
            starts = held.get((channel, note))
            if starts:
                notes.append((starts.pop(0), when, note))

    for (_, note), starts in held.items():
        for start in starts:  # ran off the end of the file
            notes.append((start, max(last, start + DANGLING_NOTE_SECONDS), note))

    return MidiOverlay(
        np.array(notes, dtype=np.float64).reshape(-1, 3), path, seconds_per_quarter
    )


#: Within one tick: tempo first so it applies, then releases, then attacks.
_ORDER = {"tempo": 0, "off": 1, "on": 2}


def _split_chunks(data: bytes) -> tuple[list[bytes], int]:
    if len(data) < 14 or data[:4] != b"MThd":
        raise MidiError("not a MIDI file (no MThd header)")
    header_length = int.from_bytes(data[4:8], "big")
    if header_length < 6:
        raise MidiError("truncated MIDI header")
    division = int.from_bytes(data[12:14], "big", signed=True)

    tracks, offset = [], 8 + header_length
    while offset + 8 <= len(data):
        tag = data[offset : offset + 4]
        length = int.from_bytes(data[offset + 4 : offset + 8], "big")
        payload = data[offset + 8 : offset + 8 + length]
        if tag == b"MTrk":
            tracks.append(payload)
        offset += 8 + length  # anything else is a chunk we skip by length
    if not tracks:
        raise MidiError("MIDI file contains no tracks")
    return tracks, division


def _read_variable_length(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    for _ in range(4):
        if offset >= len(data):
            raise MidiError("truncated variable-length quantity")
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, offset
    raise MidiError("over-long variable-length quantity")


#: Channel messages carrying two data bytes; the rest carry one.
_TWO_BYTE_STATUS = (0x80, 0x90, 0xA0, 0xB0, 0xE0)


def _read_track(track: bytes) -> list[tuple[int, str, int, int]]:
    events: list[tuple[int, str, int, int]] = []
    offset, tick, status = 0, 0, 0
    while offset < len(track):
        delta, offset = _read_variable_length(track, offset)
        tick += delta
        if offset >= len(track):
            break

        byte = track[offset]
        if byte & 0x80:
            offset += 1
            current = byte
            if byte < 0xF0:
                # Only a channel message becomes the running status: a meta
                # event or sysex in between does not cancel it, and real
                # files lean on that.
                status = byte
        elif status:
            current = status
        else:
            raise MidiError("running status with no status byte to run from")

        if current == 0xFF:  # meta
            kind = track[offset]
            length, offset = _read_variable_length(track, offset + 1)
            payload = track[offset : offset + length]
            offset += length
            if kind == 0x51 and length == 3:
                events.append((tick, "tempo", 0, int.from_bytes(payload, "big")))
            elif kind == 0x2F:  # end of track
                break
        elif current in (0xF0, 0xF7):  # sysex, skipped by its own length
            length, offset = _read_variable_length(track, offset)
            offset += length
        else:
            high, channel = current & 0xF0, current & 0x0F
            size = 2 if high in _TWO_BYTE_STATUS else 1
            payload = track[offset : offset + size]
            offset += size
            if len(payload) < size:
                break
            if high == 0x90 and payload[1] > 0:
                events.append((tick, "on", channel, payload[0]))
            elif high == 0x80 or (high == 0x90 and payload[1] == 0):
                # A note-on with zero velocity is the usual way to say off.
                events.append((tick, "off", channel, payload[0]))
    return events


def _tempo_map(events, division: int):
    """Return a function from tick to seconds, honouring tempo changes."""
    if division < 0:
        # SMPTE: frames per second in the high byte, ticks per frame in the
        # low one.  The clock is absolute, so tempo events do not apply.
        frames = -(division >> 8)
        per_frame = division & 0xFF
        rate = float(frames * per_frame) or 1.0
        return lambda tick: tick / rate
    if division == 0:
        raise MidiError("MIDI file declares zero ticks per quarter note")

    ticks, seconds, per_tick = [0], [0.0], [DEFAULT_TEMPO_US / division / 1e6]
    for tick, kind, _, value in events:
        if kind != "tempo" or value <= 0:
            continue
        if tick == ticks[-1]:
            per_tick[-1] = value / division / 1e6
            continue
        seconds.append(seconds[-1] + (tick - ticks[-1]) * per_tick[-1])
        ticks.append(tick)
        per_tick.append(value / division / 1e6)

    def to_seconds(tick: int) -> float:
        index = bisect.bisect_right(ticks, tick) - 1
        return seconds[index] + (tick - ticks[index]) * per_tick[index]

    return to_seconds
