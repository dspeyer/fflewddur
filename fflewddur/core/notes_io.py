"""A set of notes, written out as JSON and read back.

What Detect Melody finds and hand-editing corrects is worth keeping.  It is
minutes of work, it lives nowhere in the audio file, and the LilyPond export
throws most of it away — rounding a performance to note values is what a score
is *for*, and the enemy of ever getting the performance back.  So the notes get
a file of their own.

The format is the data structure spelled out: a list of notes, each with a
start, an end and a pitch.  Seconds from the beginning of the document and MIDI
note numbers, because that is what a `MidiOverlay` already holds and what
everything downstream already expects.  Named fields rather than bare triples:
a notes file outlives the code that wrote it, and somebody will read one, or
write one from a script.

The reader is deliberately more forgiving than the writer.  Unknown keys are
ignored, a bare list of notes is accepted with no wrapper at all, and a note
may be given as a three-element list instead of an object.  A file written by
hand should work.

No GTK, no documents.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .keys import Key
from .midi import DEFAULT_TEMPO_US, MidiOverlay

#: Stamped into everything we write, and checked when it is there on the way
#: back in.  A missing one is not an error: see the forgiving reader above.
FORMAT = "fflewddur-notes"
FORMAT_VERSION = 1

#: What we save under, and what the file chooser offers.
NOTES_SUFFIX = ".notes.json"

#: Times are written to the microsecond.  Detection works in 20 ms slices and
#: nothing downstream resolves finer than one frame, so the digits past this
#: are float noise — they only make the file harder to read and to diff.
TIME_DECIMALS = 6

#: The order the three numbers come in when a note is given as a bare list.
FIELDS = ("start", "end", "pitch")


class NotesError(ValueError):
    """The file is not a set of notes we can read."""


# ----------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------


def to_json(melody, source=None) -> str:
    """`melody` as JSON text, one note per object.

    Takes a `MidiOverlay` or anything shaped like its `notes`.  `source` names
    the audio these came off, for whoever opens the file later; nothing reads
    it back, because laying one take's notes against another take is a thing
    worth being able to do.
    """
    heading = {"format": FORMAT, "version": FORMAT_VERSION}
    if source is not None:
        heading["source"] = str(source)
    heading["seconds_per_quarter"] = round(
        float(getattr(melody, "seconds_per_quarter", DEFAULT_TEMPO_US / 1e6)),
        TIME_DECIMALS,
    )
    key = getattr(melody, "key", None)
    if key is not None:
        heading["key"] = key.to_dict()

    # Laid out by hand rather than by `indent=`, which puts every one of a
    # note's three numbers on a line of its own and turns a tune into a
    # thousand lines.  One note per line is what makes this readable, and a
    # diff between two takes of it worth looking at.
    notes = ",\n".join(
        "    "
        + json.dumps(
            {
                "start": round(float(begins), TIME_DECIMALS),
                "end": round(float(ends), TIME_DECIMALS),
                "pitch": _tidy_pitch(number),
            }
        )
        for begins, ends, number in _notes_of(melody)
    )
    lines = [f"  {json.dumps(key)}: {json.dumps(value)}" for key, value in heading.items()]
    lines.append(f'  "notes": [\n{notes}\n  ]' if notes else '  "notes": []')
    return "{\n" + ",\n".join(lines) + "\n}\n"


def write_notes(path, melody, source=None) -> None:
    """Write `melody` to `path`.  `OSError` is the caller's to report."""
    Path(path).write_text(to_json(melody, source), encoding="utf-8")


def _notes_of(melody) -> np.ndarray:
    notes = getattr(melody, "notes", melody)
    return np.asarray(notes, dtype=np.float64).reshape(-1, 3)


def _tidy_pitch(number) -> float | int:
    """A whole semitone as an integer, so the file reads as pitches.

    Detection names its notes, so these are whole in practice; a pitch that
    somehow is not keeps its decimals rather than being rounded behind the
    reader's back.
    """
    number = float(number)
    return int(number) if number.is_integer() else round(number, 4)


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------


def read_notes(path) -> MidiOverlay:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise NotesError(f"not a text file ({error})") from error
    return from_json(text, path)


def from_json(text, path=None) -> MidiOverlay:
    """The notes in `text`, as the same `MidiOverlay` detection produces."""
    try:
        document = json.loads(text)
    except ValueError as error:
        raise NotesError(f"not JSON ({error})") from error

    if isinstance(document, list):
        # A bare list of notes, with none of the wrapper.  The likeliest shape
        # for a file somebody generated themselves.
        entries, seconds_per_quarter, key = document, DEFAULT_TEMPO_US / 1e6, None
    elif isinstance(document, dict):
        _check_stamp(document)
        entries = document.get("notes")
        if entries is None:
            raise NotesError('no "notes" in the file')
        if not isinstance(entries, list):
            raise NotesError('"notes" is not a list of notes')
        seconds_per_quarter = _quarter_of(document)
        key = _key_of(document)
    else:
        raise NotesError("the file holds no notes")

    notes = [_one_note(entry, index) for index, entry in enumerate(entries)]
    return MidiOverlay(
        np.array(notes, dtype=np.float64).reshape(-1, 3),
        path,
        seconds_per_quarter,
        key,
    )


def _check_stamp(document: dict) -> None:
    """Refuse a file that says outright it is something else."""
    stamp = document.get("format")
    if stamp is not None and stamp != FORMAT:
        raise NotesError(f"this is {stamp!r}, not {FORMAT!r}")
    version = document.get("version")
    if isinstance(version, (int, float)) and version > FORMAT_VERSION:
        raise NotesError(
            f"written in format version {version}; this build reads "
            f"{FORMAT_VERSION}"
        )


def _quarter_of(document: dict) -> float:
    """The quarter-note length, falling back to the standard 120 bpm.

    A yardstick for how far things may be nudged rather than part of the
    notes, so a missing or silly one is quietly replaced rather than refused —
    it is not what anybody opened the file for.
    """
    value = document.get("seconds_per_quarter")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value > 0:
            return float(value)
    return DEFAULT_TEMPO_US / 1e6


def _key_of(document: dict):
    """The key the notes were last rounded to, or None.

    Like the quarter note, a fact about the notes rather than the notes
    themselves: one that cannot be read is dropped, not refused, and the
    LilyPond export falls back to spelling without it.
    """
    try:
        return Key.from_dict(document["key"]) if "key" in document else None
    except ValueError:
        return None


def _one_note(entry, index: int) -> list[float]:
    if isinstance(entry, dict):
        try:
            values = [entry[field] for field in FIELDS]
        except KeyError as missing:
            raise NotesError(f"note {index} has no {missing.args[0]}") from None
    elif isinstance(entry, (list, tuple)) and len(entry) == len(FIELDS):
        values = list(entry)
    else:
        raise NotesError(f"note {index} is not a note: {entry!r}")

    numbers = []
    for field, value in zip(FIELDS, values):
        # bool is an int as far as isinstance is concerned, and `true` is not
        # a time anybody meant.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise NotesError(f"note {index}: {field} is not a number")
        if not math.isfinite(value):
            raise NotesError(f"note {index}: {field} is {value}")
        numbers.append(float(value))

    if numbers[1] < numbers[0]:
        raise NotesError(f"note {index} ends before it starts")
    return numbers
