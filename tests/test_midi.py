"""MIDI reader tests.  `pytest`, or `python3 tests/test_midi.py`."""

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fflewddur.core.midi import (
    DEFAULT_TEMPO_US,
    MidiError,
    MidiOverlay,
    parse_midi,
    read_midi,
)

# ------------------------------------------------------------------ building


def variable_length(value):
    out = bytearray([value & 0x7F])
    value >>= 7
    while value:
        out.insert(0, 0x80 | (value & 0x7F))
        value >>= 7
    return bytes(out)


def track(events):
    """events: (delta_ticks, raw_bytes)."""
    body = b"".join(variable_length(delta) + raw for delta, raw in events)
    body += variable_length(0) + b"\xff\x2f\x00"  # end of track
    return b"MTrk" + struct.pack(">I", len(body)) + body


def midi_file(tracks, division=480, fmt=1):
    header = struct.pack(">HHh", fmt, len(tracks), division)
    return b"MThd" + struct.pack(">I", len(header)) + header + b"".join(tracks)


def note(channel, number, velocity):
    return bytes([0x90 | channel, number, velocity])


def note_off(channel, number):
    return bytes([0x80 | channel, number, 0x40])


def tempo(microseconds_per_quarter):
    return b"\xff\x51\x03" + microseconds_per_quarter.to_bytes(3, "big")


# ------------------------------------------------------------------- reading


def test_a_single_note_has_the_right_pitch_and_timing():
    data = midi_file([track([(0, note(0, 60, 100)), (480, note_off(0, 60))])])
    overlay = parse_midi(data)
    assert len(overlay) == 1
    start, end, number = overlay.notes[0]
    assert number == 60
    assert start == 0.0
    # 480 ticks is one quarter note; at the default 120 bpm that is 0.5 s.
    assert abs(end - 0.5) < 1e-9


def test_note_on_with_zero_velocity_ends_the_note():
    data = midi_file([track([(0, note(0, 64, 90)), (240, note(0, 64, 0))])])
    overlay = parse_midi(data)
    assert len(overlay) == 1
    assert abs(overlay.notes[0][1] - 0.25) < 1e-9


def test_running_status_is_followed():
    # One status byte, then bare data pairs for the notes that follow.
    events = [
        (0, b"\x90\x3c\x64"),  # note on C4
        (0, b"\x3e\x64"),  # ... running status: note on D4
        (480, b"\x3c\x00"),  # ... note off C4 (zero velocity)
        (0, b"\x3e\x00"),  # ... note off D4
    ]
    overlay = parse_midi(midi_file([track(events)]))
    assert sorted(int(n) for n in overlay.notes[:, 2]) == [60, 62]
    assert np.allclose(overlay.notes[:, 1], 0.5)


def test_tempo_changes_apply_from_where_they_appear():
    events = [
        (0, tempo(DEFAULT_TEMPO_US)),  # 120 bpm
        (0, note(0, 60, 100)),
        (480, note_off(0, 60)),  # 0.5 s
        (0, tempo(DEFAULT_TEMPO_US // 2)),  # 240 bpm from here
        (0, note(0, 62, 100)),
        (480, note_off(0, 62)),  # 0.25 s
    ]
    overlay = parse_midi(midi_file([track(events)]))
    first, second = overlay.notes
    assert abs(first[1] - 0.5) < 1e-9
    assert abs(second[0] - 0.5) < 1e-9
    assert abs(second[1] - 0.75) < 1e-9, "second note should run at double speed"


def test_tempo_in_its_own_track_still_applies():
    """Format 1 keeps tempo in track 0 and notes in the others."""
    conductor = track([(0, tempo(DEFAULT_TEMPO_US // 2))])
    notes = track([(0, note(0, 69, 100)), (480, note_off(0, 69))])
    overlay = parse_midi(midi_file([conductor, notes]))
    assert abs(overlay.notes[0][1] - 0.25) < 1e-9


def test_tracks_are_merged():
    one = track([(0, note(0, 60, 100)), (480, note_off(0, 60))])
    two = track([(240, note(1, 67, 100)), (240, note_off(1, 67))])
    overlay = parse_midi(midi_file([one, two]))
    assert len(overlay) == 2
    assert [int(n) for n in overlay.notes[:, 2]] == [60, 67], "sorted by start"
    assert abs(overlay.notes[1][0] - 0.25) < 1e-9


def test_the_same_pitch_twice_over_does_not_swallow_its_release():
    events = [
        (0, note(0, 60, 100)),
        (240, note(0, 60, 100)),  # struck again before the first released
        (240, note_off(0, 60)),
        (240, note_off(0, 60)),
    ]
    overlay = parse_midi(midi_file([track(events)]))
    assert len(overlay) == 2
    assert np.allclose(overlay.notes[:, 0], [0.0, 0.25])
    assert np.allclose(overlay.notes[:, 1], [0.5, 0.75])


def test_smpte_division_is_absolute_time():
    # -25 frames per second, 40 ticks per frame: 1000 ticks per second.
    data = midi_file(
        [track([(0, note(0, 60, 100)), (1000, note_off(0, 60))])],
        division=struct.unpack(">h", struct.pack(">bB", -25, 40))[0],
    )
    overlay = parse_midi(data)
    assert abs(overlay.notes[0][1] - 1.0) < 1e-9


def test_a_note_left_hanging_is_still_shown():
    overlay = parse_midi(midi_file([track([(0, note(0, 60, 100))])]))
    assert len(overlay) == 1
    assert overlay.notes[0][1] > overlay.notes[0][0]


def test_unknown_events_are_read_past():
    events = [
        (0, b"\xb0\x07\x64"),  # control change
        (0, b"\xc0\x30"),  # program change, one data byte
        (0, b"\xff\x01\x04test"),  # a text meta event
        (0, b"\xf0\x03\x01\x02\xf7"),  # sysex
        (0, note(0, 60, 100)),
        (480, note_off(0, 60)),
    ]
    overlay = parse_midi(midi_file([track(events)]))
    assert len(overlay) == 1
    assert overlay.notes[0][2] == 60


def test_rubbish_is_rejected():
    for data in (b"", b"not a midi file at all", b"MThd\x00\x00\x00\x02ab"):
        try:
            parse_midi(data)
        except MidiError:
            continue
        raise AssertionError(f"accepted {data!r}")


def test_notes_between_picks_overlapping_ones():
    overlay = MidiOverlay([[0.0, 1.0, 60], [2.0, 3.0, 62], [0.5, 2.5, 64]])
    assert len(overlay.between(1.2, 1.8)) == 1  # only the long one spans it
    assert len(overlay.between(0.0, 4.0)) == 3
    assert len(overlay.between(3.5, 4.0)) == 0
    assert overlay.duration == 3.0
    assert len(MidiOverlay(np.zeros((0, 3))).between(0, 1)) == 0


def test_reads_from_disk(tmp_path=None):
    import tempfile

    directory = tmp_path or Path(tempfile.mkdtemp())
    path = Path(directory) / "example.mid"
    path.write_bytes(midi_file([track([(0, note(0, 60, 100)), (480, note_off(0, 60))])]))
    overlay = read_midi(path)
    assert overlay.name == "example.mid"
    assert len(overlay) == 1


# --------------------------------------------------- cross-check, if we can


def test_matches_mido_where_mido_is_installed():
    """An oracle when the environment has one; skipped when it does not."""
    try:
        import mido
    except ImportError:
        return

    events = [
        (0, tempo(400_000)),
        (0, note(0, 60, 100)),
        (0, b"\x40\x64"),  # running status
        (120, tempo(250_000)),
        (360, b"\x3c\x00"),
        (0, note_off(0, 64)),
        (240, note(1, 72, 80)),
        (480, note_off(1, 72)),
    ]
    data = midi_file([track(events)])

    ours = parse_midi(data)
    path = Path(__import__("tempfile").mkdtemp()) / "cross.mid"
    path.write_bytes(data)

    theirs = []
    held = {}
    now = 0.0
    for message in mido.MidiFile(path):
        now += message.time
        if message.type == "note_on" and message.velocity > 0:
            held.setdefault((message.channel, message.note), []).append(now)
        elif message.type in ("note_off", "note_on"):
            starts = held.get((message.channel, message.note))
            if starts:
                theirs.append((starts.pop(0), now, message.note))
    theirs.sort()

    assert len(ours) == len(theirs), f"{len(ours)} notes vs mido's {len(theirs)}"
    for (start, end, number), (their_start, their_end, their_number) in zip(
        ours.notes, theirs
    ):
        assert int(number) == their_number
        assert abs(start - their_start) < 1e-6, f"start {start} vs {their_start}"
        assert abs(end - their_end) < 1e-6, f"end {end} vs {their_end}"


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok   {name}")
            except Exception as exc:
                failures += 1
                print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
    print("all passed" if not failures else f"{failures} failure(s)")
    sys.exit(1 if failures else 0)
