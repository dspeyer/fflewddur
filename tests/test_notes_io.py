"""Saving a set of notes and reading it back."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fflewddur.core.keys import Key  # noqa: E402
from fflewddur.core.midi import DEFAULT_TEMPO_US, MidiOverlay  # noqa: E402
from fflewddur.core.notes_io import (  # noqa: E402
    FORMAT,
    FORMAT_VERSION,
    NOTES_SUFFIX,
    NotesError,
    from_json,
    read_notes,
    to_json,
    write_notes,
)

TESTS = []

NOTES = [(0.5, 1.25, 69), (1.25, 2.0, 71), (2.5, 3.75, 72)]


def test(fn):
    TESTS.append(fn)
    return fn


def overlay(notes=None, **kwargs) -> MidiOverlay:
    return MidiOverlay(np.array(NOTES if notes is None else notes).reshape(-1, 3),
                       **kwargs)


def refuses(text, because: str) -> str:
    """The message from reading `text`, having insisted it was refused."""
    try:
        from_json(text)
    except NotesError as error:
        return str(error)
    raise AssertionError(f"read {because} without complaining")


# ------------------------------------------------------------- round trip


@test
def test_a_set_of_notes_survives_the_trip():
    back = from_json(to_json(overlay()))
    assert np.allclose(back.notes, overlay().notes), back.notes


@test
def test_no_notes_is_a_file_too():
    """Clearing the melody and saving is not an error, just an empty set."""
    back = from_json(to_json(overlay([])))
    assert len(back) == 0
    assert back.notes.shape == (0, 3), back.notes.shape


@test
def test_the_quarter_note_comes_back():
    back = from_json(to_json(overlay(seconds_per_quarter=0.375)))
    assert abs(back.seconds_per_quarter - 0.375) < 1e-9, back.seconds_per_quarter


@test
def test_a_file_that_names_no_quarter_gets_the_standard_one():
    back = from_json(json.dumps({"notes": []}))
    standard = DEFAULT_TEMPO_US / 1e6
    assert abs(back.seconds_per_quarter - standard) < 1e-9


@test
def test_notes_come_back_in_order_however_they_were_written():
    back = from_json(json.dumps([[2.0, 3.0, 60], [0.0, 1.0, 62]]))
    assert list(back.notes[:, 0]) == [0.0, 2.0], back.notes


# ----------------------------------------------------------- what we write


@test
def test_the_file_says_what_it_is():
    document = json.loads(to_json(overlay()))
    assert document["format"] == FORMAT
    assert document["version"] == FORMAT_VERSION


@test
def test_a_note_is_a_start_an_end_and_a_pitch():
    first = json.loads(to_json(overlay()))["notes"][0]
    assert first == {"start": 0.5, "end": 1.25, "pitch": 69}, first


@test
def test_a_named_pitch_is_written_as_a_whole_number():
    """69.0 in the file would read as though the pitch were approximate."""
    text = to_json(overlay([(0.0, 1.0, 69.0)]))
    assert '"pitch": 69' in text, text


@test
def test_a_pitch_that_is_not_whole_keeps_its_decimals():
    back = from_json(to_json(overlay([(0.0, 1.0, 69.5)])))
    assert abs(back.notes[0, 2] - 69.5) < 1e-9, back.notes


@test
def test_times_are_written_to_the_microsecond_and_no_further():
    text = to_json(overlay([(0.1 + 0.2, 1.0, 60)]))
    assert "0.3," in text, text  # not 0.30000000000000004


@test
def test_one_note_per_line():
    """A tune is hundreds of notes; three lines each is unreadable."""
    lines = to_json(overlay()).splitlines()
    notes = [line for line in lines if line.strip().startswith('{"')]
    assert len(notes) == len(NOTES), "\n".join(lines)
    assert all(line.rstrip(",").endswith("}") for line in notes), "\n".join(notes)


@test
def test_the_audio_is_named_for_whoever_opens_the_file():
    document = json.loads(to_json(overlay(), source="/tmp/singing.wav"))
    assert document["source"] == "/tmp/singing.wav", document


@test
def test_but_the_name_is_not_needed_to_read_it_back():
    """Notes off one take are worth laying against another."""
    back = from_json(to_json(overlay()))  # no source at all
    assert len(back) == len(NOTES)


# ------------------------------------------------- what we will read anyway


@test
def test_a_bare_list_of_notes_is_a_set_of_notes():
    back = from_json(json.dumps([{"start": 0.0, "end": 1.0, "pitch": 60}]))
    assert np.allclose(back.notes, [[0.0, 1.0, 60]]), back.notes


@test
def test_a_note_may_be_three_numbers_in_a_row():
    back = from_json(json.dumps({"notes": [[0.0, 1.0, 60]]}))
    assert np.allclose(back.notes, [[0.0, 1.0, 60]]), back.notes


@test
def test_keys_we_do_not_know_are_left_alone():
    back = from_json(
        json.dumps(
            {
                "notes": [{"start": 0.0, "end": 1.0, "pitch": 60, "velocity": 90}],
                "written_by": "somebody else",
            }
        )
    )
    assert len(back) == 1


@test
def test_an_unstamped_file_is_read():
    assert len(from_json(json.dumps({"notes": [[0, 1, 60]]}))) == 1


@test
def test_a_note_of_no_length_is_allowed():
    """Nothing produces one, but it says nothing false either."""
    assert len(from_json(json.dumps([[1.0, 1.0, 60]]))) == 1


# -------------------------------------------------- what we will not read


@test
def test_something_that_is_not_json():
    assert "not JSON" in refuses("MThd\x00\x00\x00\x06", "a MIDI file")


@test
def test_a_file_that_says_it_is_something_else():
    text = json.dumps({"format": "some-other-thing", "notes": []})
    assert "some-other-thing" in refuses(text, "a foreign format")


@test
def test_a_format_from_the_future():
    text = json.dumps({"format": FORMAT, "version": FORMAT_VERSION + 1, "notes": []})
    message = refuses(text, "a newer format version")
    assert "version" in message, message


@test
def test_a_file_with_no_notes_in_it():
    assert "notes" in refuses(json.dumps({"format": FORMAT}), "a file of no notes")


@test
def test_notes_that_are_not_a_list():
    assert "list" in refuses(json.dumps({"notes": {"start": 0}}), "one note alone")


@test
def test_a_note_missing_one_of_its_three():
    text = json.dumps({"notes": [{"start": 0.0, "end": 1.0}]})
    message = refuses(text, "a note with no pitch")
    assert "pitch" in message, message


@test
def test_a_time_that_is_not_a_number():
    text = json.dumps({"notes": [{"start": "soon", "end": 1.0, "pitch": 60}]})
    message = refuses(text, "a start of 'soon'")
    assert "start" in message, message


@test
def test_true_is_not_a_time():
    """`isinstance(True, int)`, so this needs saying out loud."""
    text = json.dumps({"notes": [[True, 1.0, 60]]})
    assert "start" in refuses(text, "a start of true")


@test
def test_a_time_that_is_not_finite():
    assert "end" in refuses('{"notes": [[0.0, Infinity, 60]]}', "an endless note")


@test
def test_a_note_that_ends_before_it_starts():
    text = json.dumps({"notes": [[2.0, 1.0, 60]]})
    assert "ends before" in refuses(text, "a backwards note")


@test
def test_the_complaint_says_which_note():
    text = json.dumps({"notes": [[0, 1, 60], [1, 2, 62], "the third one"]})
    assert "note 2" in refuses(text, "a note that is a string")


@test
def test_the_file_is_not_notes_at_all():
    assert refuses("42", "a bare number")


# ------------------------------------------------------------ through a file


@test
def test_written_and_read_from_disk():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / f"tune{NOTES_SUFFIX}"
        write_notes(path, overlay(), source="tune.wav")
        back = read_notes(path)
    assert np.allclose(back.notes, overlay().notes), back.notes
    assert back.path == path, back.path


@test
def test_a_binary_file_is_refused_rather_than_crashing():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "notes.json"
        path.write_bytes(b"\xff\xfe\x00\x01 not text")
        try:
            read_notes(path)
        except NotesError as error:
            assert "not a text file" in str(error), error
        else:
            raise AssertionError("read a binary file as notes")


@test
def test_an_array_of_notes_can_be_written_without_an_overlay():
    """`to_json` takes what a caller has, which is sometimes just notes."""
    back = from_json(to_json(np.array(NOTES)))
    assert np.allclose(back.notes, overlay().notes), back.notes


# -------------------------------------------------------------------- key


@test
def test_the_key_they_were_rounded_to_comes_back():
    key = Key.parse("Bb", "minor")
    back = from_json(to_json(overlay(key=key)))
    assert back.key == key, back.key
    assert json.loads(to_json(overlay(key=key)))["key"] == {
        "tonic": "Bb", "scale": "minor"
    }


@test
def test_notes_never_rounded_say_nothing_about_a_key():
    assert "key" not in json.loads(to_json(overlay()))
    assert from_json(to_json(overlay())).key is None


@test
def test_a_key_that_cannot_be_read_is_dropped_not_refused():
    for bad in ('"C major"', '{"tonic": "H", "scale": "major"}',
                '{"tonic": "C", "scale": "bebop"}'):
        back = from_json('{"key": %s, "notes": [[0, 1, 60]]}' % bad)
        assert back.key is None and len(back) == 1, bad


def main() -> int:
    failures = 0
    for fn in sorted(TESTS, key=lambda f: f.__name__):
        try:
            fn()
        except AssertionError as error:
            print(f"  FAIL {fn.__name__}: {error}")
            failures += 1
        else:
            print(f"  ok   {fn.__name__}")
    print("all passed" if not failures else f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
