"""Core model tests.  Run with `pytest`, or directly: `python3 tests/test_core.py`."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fflewddur.core.document import AudioDocument
from fflewddur.core.peaks import PeakPyramid
from fflewddur.dsp import effects


def make_doc(frames=100_000, channels=2, samplerate=44100):
    t = np.arange(frames, dtype=np.float32) / samplerate
    tone = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    samples = np.stack([tone * 0.8, tone * 0.4], axis=1)[:, :channels]
    return AudioDocument(samples, samplerate, name="test")


# ----------------------------------------------------------------- peaks


def test_pyramid_matches_bruteforce():
    doc = make_doc()
    pyramid = doc.peaks
    columns = 97
    mins, maxs = pyramid.envelope(doc.samples, 0, doc.n_frames, columns)
    assert mins.shape == (columns, doc.n_channels)
    # The pyramid reads coarser blocks than the exact column boundaries, so it
    # may overstate a column's extent -- but never understate it, and never
    # exceed the extent of the whole buffer.
    assert mins.min() >= doc.samples.min() - 1e-6
    assert maxs.max() <= doc.samples.max() + 1e-6
    exact_min = doc.samples.min(axis=0)
    exact_max = doc.samples.max(axis=0)
    assert np.all(mins.min(axis=0) <= exact_min + 1e-3)
    assert np.all(maxs.max(axis=0) >= exact_max - 1e-3)


def test_pyramid_exact_when_zoomed_in():
    doc = make_doc(frames=5000)
    # 200 frames across 200 columns -> one frame per column, read from raw.
    mins, maxs = doc.peaks.envelope(doc.samples, 1000, 1200, 200)
    assert np.allclose(mins, doc.samples[1000:1200], atol=1e-6)
    assert np.allclose(maxs, doc.samples[1000:1200], atol=1e-6)


def test_pyramid_edge_cases():
    empty = np.zeros((0, 2), np.float32)
    pyramid = PeakPyramid(empty)
    mins, maxs = pyramid.envelope(empty, 0, 0, 10)
    assert mins.shape == (10, 2)

    tiny = np.ones((3, 1), np.float32)
    pyramid = PeakPyramid(tiny)
    mins, maxs = pyramid.envelope(tiny, 0, 3, 50)  # more columns than frames
    assert mins.shape == (50, 1)
    assert np.all(maxs == 1.0)


# -------------------------------------------------------------- editing


def test_replace_region_and_undo():
    doc = make_doc(frames=1000)
    original = doc.samples.copy()
    doc.replace_region(100, 200, np.zeros((0, 2), np.float32), "Delete")
    assert doc.n_frames == 900
    assert np.array_equal(doc.samples[:100], original[:100])
    assert np.array_equal(doc.samples[100:], original[200:])

    assert doc.undo()
    assert doc.n_frames == 1000
    assert np.array_equal(doc.samples, original)

    assert doc.redo()
    assert doc.n_frames == 900
    assert not doc.redo()


def test_insert_and_channel_matching():
    doc = make_doc(frames=1000, channels=2)
    mono = np.ones((50, 1), np.float32)
    doc.replace_region(500, 500, mono, "Paste")
    assert doc.n_frames == 1050
    assert np.all(doc.samples[500:550] == 1.0)  # fanned out to both channels
    doc.undo()
    assert doc.n_frames == 1000


def test_dirty_tracking(tmp_path=None):
    doc = make_doc(frames=1000)
    assert not doc.is_dirty
    doc.apply_to_region(0, 500, effects.silence, "Silence")
    assert doc.is_dirty
    doc.undo()
    assert not doc.is_dirty, "undoing back to the save point should be clean"


def test_selection_clamped_by_edits():
    doc = make_doc(frames=1000)
    doc.set_selection(900, 1000)
    doc.replace_region(0, 950, np.zeros((0, 2), np.float32), "Delete")
    assert doc.n_frames == 50
    start, end = doc.selection_or_all()
    assert 0 <= start <= end <= doc.n_frames


def test_effect_leaves_selection_alone():
    doc = make_doc(frames=1000)
    # No selection: applying to the whole file must not select the whole file.
    doc.apply_to_region(0, doc.n_frames, effects.reverse, "Reverse")
    assert not doc.has_selection

    # With a selection: it survives the edit, and survives undo.
    doc.set_selection(100, 200)
    doc.cursor = 150
    doc.apply_to_region(100, 200, effects.reverse, "Reverse")
    assert doc.selection == (100, 200)
    assert doc.cursor == 150
    doc.undo()
    assert doc.selection == (100, 200)


def test_delete_clears_selection_and_parks_cursor():
    doc = make_doc(frames=1000)
    doc.set_selection(300, 400)
    doc.replace_region(300, 400, np.zeros((0, 2), np.float32), "Delete")
    assert not doc.has_selection
    assert doc.cursor == 300
    doc.undo()
    assert doc.selection == (300, 400)


def test_paste_selects_what_it_inserted():
    doc = make_doc(frames=1000)
    doc.set_selection(0, 50)
    chunk = np.ones((80, 2), np.float32)
    doc.replace_region(500, 500, chunk, "Paste", select_result=True)
    assert doc.selection == (500, 580)
    assert doc.cursor == 580
    doc.undo()
    assert doc.selection == (0, 50)


def test_combine_sums_instead_of_replacing():
    doc = make_doc(frames=1000)
    before = doc.samples.copy()
    incoming = np.full((100, 2), 0.25, np.float32)

    doc.mix_region(200, incoming, "Paste: Combine")
    assert doc.n_frames == 1000, "mixing into the middle changes no lengths"
    assert np.allclose(doc.samples[200:300], before[200:300] + 0.25, atol=1e-6)
    assert np.array_equal(doc.samples[:200], before[:200]), "before is untouched"
    assert np.array_equal(doc.samples[300:], before[300:]), "after is untouched"
    assert doc.selection == (200, 300), "what was pasted ends up selected"

    doc.undo()
    assert np.array_equal(doc.samples, before)


def test_combine_grows_the_file_when_it_has_to():
    doc = make_doc(frames=1000)
    before = doc.samples.copy()
    incoming = np.full((300, 2), 0.1, np.float32)

    doc.mix_region(900, incoming, "Paste: Combine")
    assert doc.n_frames == 1200, "the tail that ran past the end was kept"
    # Overlapping part is summed; the rest is the incoming audio over silence.
    assert np.allclose(doc.samples[900:1000], before[900:1000] + 0.1, atol=1e-6)
    assert np.allclose(doc.samples[1000:1200], 0.1, atol=1e-6)
    doc.undo()
    assert doc.n_frames == 1000 and np.array_equal(doc.samples, before)


def test_combine_matches_channels_like_replace_does():
    doc = make_doc(frames=500, channels=2)
    before = doc.samples.copy()
    doc.mix_region(0, np.full((50, 1), 0.2, np.float32))
    assert np.allclose(doc.samples[:50], before[:50] + 0.2, atol=1e-6), "mono fanned out"


def test_combine_is_not_limited_and_can_clip():
    """Summing two loud things is allowed to go over; Normalize is the cure."""
    doc = AudioDocument(np.full((10, 1), 0.8, np.float32), 44100, name="loud")
    doc.mix_region(0, np.full((10, 1), 0.8, np.float32))
    assert float(doc.samples.max()) > 1.0


def test_combine_at_the_very_end_is_an_append():
    doc = make_doc(frames=100)
    doc.mix_region(doc.n_frames, np.full((20, 2), 0.3, np.float32))
    assert doc.n_frames == 120
    assert np.allclose(doc.samples[100:], 0.3, atol=1e-6)


def test_combine_does_nothing_with_nothing():
    doc = make_doc(frames=100)
    before = doc.samples.copy()
    doc.mix_region(50, np.zeros((0, 2), np.float32))
    assert np.array_equal(doc.samples, before)
    assert not doc.undo_stack.can_undo, "an empty paste is not an edit"


def test_peaks_rebuilt_after_edit():
    doc = make_doc(frames=100_000)
    before = doc.peaks
    doc.apply_to_region(0, doc.n_frames, effects.silence, "Silence")
    assert doc.peaks is not before
    _, maxs = doc.peaks.envelope(doc.samples, 0, doc.n_frames, 50)
    assert np.all(maxs == 0.0)


# --------------------------------------------------------------- effects


def test_effects_are_shape_preserving():
    doc = make_doc(frames=10_000)
    for effect in effects.EFFECTS:
        out = effect.fn(doc.samples.copy(), doc.samplerate)
        assert out.shape == doc.samples.shape, effect.id
        assert out.dtype == np.float32, effect.id


def test_echo_repeats_at_the_delay_and_decays_by_the_ratio():
    from fflewddur.dsp.effects import echo

    impulse = np.zeros((1000, 1), np.float32)
    impulse[0] = 1.0
    out = echo(impulse, 1000, seconds=0.25, ratio=0.5)
    hits = np.nonzero(np.abs(out[:, 0]) > 1e-6)[0]
    assert hits.tolist() == [0, 250, 500, 750], hits
    assert np.allclose(out[hits, 0], [1.0, 0.5, 0.25, 0.125], atol=1e-6)
    assert out.shape == impulse.shape, "an effect never changes the length"


def test_echo_leaves_the_original_underneath():
    from fflewddur.dsp.effects import echo

    source = make_doc(frames=5000, channels=1).samples
    out = echo(source, 1000, seconds=1.0, ratio=0.5)
    # Before the first repeat arrives, nothing has been added.
    assert np.allclose(out[:1000], source[:1000], atol=1e-6)
    assert not np.allclose(out[1000:], source[1000:], atol=1e-6)


def test_echo_cannot_be_made_to_run_away():
    from fflewddur.dsp.effects import ECHO_MAX_RATIO, echo

    impulse = np.zeros((5000, 1), np.float32)
    impulse[0] = 1.0
    for ratio in (1.0, 1.5, 99.0):
        out = echo(impulse, 1000, seconds=0.1, ratio=ratio)
        assert np.all(np.isfinite(out))
        peak = float(np.max(np.abs(out)))
        assert peak <= 1.0 + 1e-6, f"ratio {ratio} grew to {peak}"
    # Clamped to just under one, so it still decays.
    out = echo(impulse, 1000, seconds=0.1, ratio=5.0)
    assert abs(float(out[100, 0]) - ECHO_MAX_RATIO) < 1e-6


def test_echo_does_nothing_when_it_cannot():
    from fflewddur.dsp.effects import echo

    source = make_doc(frames=2000, channels=2).samples
    for kwargs in (
        {"seconds": 0.0},           # no delay
        {"seconds": -1.0},          # nonsense delay
        {"ratio": 0.0},             # silent repeats
        {"seconds": 10.0},          # longer than the region
    ):
        out = echo(source, 1000, **kwargs)
        assert np.array_equal(out, source), kwargs
        assert out is not source, "still a copy, never the caller's array"


def test_echo_treats_channels_separately():
    from fflewddur.dsp.effects import echo

    stereo = np.zeros((1000, 2), np.float32)
    stereo[0, 0] = 1.0     # left only
    stereo[100, 1] = 1.0   # right only, later
    out = echo(stereo, 1000, seconds=0.2, ratio=0.5)
    assert abs(out[200, 0] - 0.5) < 1e-6 and abs(out[200, 1]) < 1e-6
    assert abs(out[300, 1] - 0.5) < 1e-6 and abs(out[300, 0]) < 1e-6


def test_echo_is_undoable_like_any_effect():
    from fflewddur.dsp.effects import echo

    doc = make_doc(frames=20_000)
    before = doc.samples.copy()
    doc.apply_to_region(0, doc.n_frames,
                        lambda a, r: echo(a, r, seconds=0.05, ratio=0.5), "Echo")
    assert not np.allclose(doc.samples, before)
    assert doc.n_frames == len(before), "the file is the same length"
    doc.undo()
    assert np.array_equal(doc.samples, before)


# --------------------------------------------------------------- melody


def _melody(*notes):
    from fflewddur.core.midi import MidiOverlay

    return MidiOverlay(np.array(notes, dtype=np.float64).reshape(-1, 3))


def test_melody_changes_are_undoable():
    doc = make_doc()
    seen = []
    doc.connect("melody-changed", lambda *_: seen.append(doc.melody))
    detected = _melody((0.1, 0.4, 60), (0.5, 0.9, 62))
    moved = _melody((0.1, 0.4, 60), (0.5, 0.9, 64))

    doc.set_melody(detected, "Detect Melody")
    doc.set_melody(moved, "Move Note")
    assert doc.undo_stack.undo_label == "Move Note"
    doc.undo()
    assert doc.melody is detected
    doc.undo()
    assert doc.melody is None
    doc.redo()
    doc.redo()
    assert doc.melody is moved
    assert seen == [detected, moved, detected, None, detected, moved]


def test_unchanged_melody_is_not_an_edit():
    doc = make_doc()
    doc.set_melody(_melody((0.1, 0.4, 60)))
    doc.set_melody(_melody((0.1, 0.4, 60)))  # an equal copy: a click, not a drag
    doc.undo()
    assert doc.melody is None and not doc.undo_stack.can_undo
    doc.set_melody(None)
    assert not doc.undo_stack.can_undo, "clearing nothing is not an edit"


def test_melody_edits_never_dirty_the_file():
    doc = make_doc(frames=5000)
    doc.set_melody(_melody((0.01, 0.05, 60)))
    assert not doc.is_dirty, "Save would not keep the notes, so do not ask"

    doc.apply_to_region(0, 100, lambda a, r: a * 0.5, "Gain")
    doc.undo_stack.mark_saved()
    doc.set_melody(None)
    doc.undo()
    assert not doc.is_dirty, "undoing past a melody edit is still the saved audio"
    doc.undo()
    assert doc.is_dirty, "but undoing the gain is not"
    doc.redo()
    assert not doc.is_dirty


def test_melody_edit_after_undo_keeps_the_save_point():
    doc = make_doc(frames=5000)
    doc.set_melody(_melody((0.01, 0.05, 60)))
    doc.undo_stack.mark_saved()
    doc.undo()
    # Abandoning a melody edit leaves the audio as saved.
    doc.set_melody(_melody((0.01, 0.05, 62)))
    assert not doc.is_dirty

    doc.apply_to_region(0, 100, lambda a, r: a * 0.5, "Gain")
    doc.undo_stack.mark_saved()
    doc.undo()
    # Abandoning an audio edit does not.
    doc.set_melody(None)
    assert doc.is_dirty


def test_an_edited_melody_keeps_its_key():
    from fflewddur.core.keys import Key

    key = Key.parse("D", "minor")
    melody = _melody((0.1, 0.4, 62))
    melody.key = key
    edited = melody.with_notes([(0.1, 0.4, 65)])
    assert edited.key == key and edited.notes[0][2] == 65


def test_rounding_notes_already_in_the_key_still_records_the_key():
    from fflewddur.core.keys import Key

    doc = make_doc()
    doc.set_melody(_melody((0.1, 0.4, 60)))
    keyed = doc.melody.with_notes(doc.melody.notes)
    keyed.key = Key.parse("C", "major")
    doc.set_melody(keyed, "Round to Key")
    assert doc.melody.key == Key.parse("C", "major")
    doc.undo()
    assert doc.melody.key is None, "and undo forgets it again"


def test_echo_defaults_are_usable_without_asking():
    from fflewddur.dsp.effects import ECHO_RATIO, ECHO_SECONDS, echo

    assert 0.05 < ECHO_SECONDS < 1.0, "audible as a repeat, not as a room"
    assert 0.0 < ECHO_RATIO < 1.0, "decays"
    doc = make_doc(frames=44100 * 2)
    out = echo(doc.samples, 44100)
    assert not np.allclose(out, doc.samples), "the defaults do something"


def test_normalize_hits_target():
    samples = (np.random.default_rng(0).random((1000, 2)).astype(np.float32) - 0.5) * 0.1
    out = effects.normalize(samples, 44100)
    assert abs(float(np.max(np.abs(out))) - 10 ** (-0.3 / 20)) < 1e-4


# ------------------------------------------------------------------ I/O


def test_white_keys_are_named_and_tuned():
    from fflewddur.core.util import note_name, white_keys_between

    assert note_name(69) == "A4"
    assert note_name(60) == "C4"  # middle C
    assert note_name(21) == "A0"  # bottom of a piano

    notes = white_keys_between(250.0, 1000.0)
    names = [name for _, name in notes]
    assert names[:8] == ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
    assert "A#4" not in names and "Db4" not in names, "naturals only"

    frequencies = dict((name, hz) for hz, name in notes)
    assert abs(frequencies["A4"] - 440.0) < 1e-9
    assert abs(frequencies["C4"] - 261.6255653) < 1e-6
    # Ascending, and inside the range asked for.
    hz = [f for f, _ in notes]
    assert hz == sorted(hz)
    assert all(250.0 <= f <= 1000.0 for f in hz)
    # An octave holds exactly seven of them.
    assert len(white_keys_between(261.62, 523.26)) == 8  # C4..C5 inclusive


def test_no_two_actions_claim_the_same_key():
    """A duplicate accelerator silently gives the key to one of them."""
    import collections

    from fflewddur.ui.menus import ACCELERATORS

    claimed = collections.defaultdict(list)
    for action, keys in ACCELERATORS.items():
        for key in keys:
            claimed[key].append(action)
    clashes = {key: names for key, names in claimed.items() if len(names) > 1}
    assert not clashes, f"two actions on one key: {clashes}"


def test_format_time_rolls_over_instead_of_printing_sixty():
    from fflewddur.core.util import format_time

    R = 44100

    def at(seconds, precision=1):
        return format_time(int(round(seconds * R)), R, precision)

    # One digit, always printed, so the field keeps its width.
    assert at(0) == "0:00.0"
    assert at(3.04) == "0:03.0"
    assert at(59.94) == "0:59.9"
    assert len(at(0)) == len(at(3.04)) == len(at(59.94))

    # Rounding up to a whole minute has to carry, not print ":60".
    assert at(59.95) == "1:00.0"
    assert at(59.98) == "1:00.0"
    assert at(119.97) == "2:00.0"
    assert at(3599.98) == "1:00:00.0"
    assert at(3599.9999, 3) == "1:00:00.000"
    assert at(59.6, 0) == "1:00"

    # Nothing in any field may read as sixty.
    for tenths in range(0, 7200):
        assert ":60" not in at(tenths / 10.0), tenths

    assert at(-0.5) == "-0:00.5"
    assert format_time(1000, 0) == "--"


def test_black_notes_can_be_spelled_either_way():
    from fflewddur.core.util import (
        FLAT_NAMES,
        SHARP_NAMES,
        describe_pitch,
        nearest_note,
        note_name,
    )

    assert note_name(70) == "A#4"
    assert note_name(70, flats=True) == "Bb4"
    assert nearest_note(466.16, flats=True) == "Bb4"
    assert describe_pitch(466.1638, flats=True) == "Bb4 +0¢"

    # The naturals do not move, which is why the frequency axis never has to
    # ask which spelling is in force.
    for midi in (60, 62, 64, 65, 67, 69, 71):
        assert note_name(midi) == note_name(midi, flats=True), midi

    # Every black note has a name in both tables, and they differ.
    black = [i for i in range(12) if SHARP_NAMES[i] != FLAT_NAMES[i]]
    assert black == [1, 3, 6, 8, 10], black
    assert [FLAT_NAMES[i] for i in black] == ["Db", "Eb", "Gb", "Ab", "Bb"]

    # Same width either way, which is what lets the readout keep a fixed size.
    assert all(len(SHARP_NAMES[i]) == len(FLAT_NAMES[i]) for i in range(12))


def test_nearest_note_names_the_closest_semitone():
    from fflewddur.core.util import nearest_note

    assert nearest_note(440.0) == "A4"
    assert nearest_note(261.6256) == "C4"
    assert nearest_note(466.16) == "A#4", "black keys get named too"
    assert nearest_note(27.5) == "A0"
    assert nearest_note(4186.01) == "C8"
    # Rounds to the nearer of the two: the boundary is a quarter tone up.
    assert nearest_note(452.0) == "A4"
    assert nearest_note(454.0) == "A#4"
    # Nothing sensible to say about silence.
    assert nearest_note(0.0) == ""
    assert nearest_note(-1.0) == ""


def test_pitch_readout_says_how_far_off_it_is():
    import numpy as np

    from fflewddur.core.util import cents_off, describe_pitch

    assert describe_pitch(440.0) == "A4 +0¢"
    assert describe_pitch(440.0 * 2 ** (12 / 1200)) == "A4 +12¢"
    assert describe_pitch(440.0 * 2 ** (-25 / 1200)) == "A4 −25¢"
    assert describe_pitch(466.1638) == "A#4 +0¢"
    # Either side of the changeover, the deviation flips sign.
    assert describe_pitch(452.0).startswith("A4 +")
    assert describe_pitch(454.0).startswith("A#4 −")
    assert describe_pitch(0.0) == ""

    # A minus sign, not a hyphen that could be read as part of the name.
    assert "−" in describe_pitch(430.0) and "-" not in describe_pitch(430.0)

    # Never further than half a semitone from the note it names.
    sampled = np.exp(np.linspace(np.log(20.0), np.log(20000.0), 5000))
    assert max(abs(cents_off(float(f))) for f in sampled) <= 50.0
    assert cents_off(0.0) == 0.0


def test_white_keys_handle_empty_and_silly_ranges():
    from fflewddur.core.util import white_keys_between

    assert white_keys_between(440.0, 440.0) == [(440.0, "A4")]
    assert white_keys_between(450.0, 460.0) == []  # no natural in there
    assert white_keys_between(1000.0, 100.0) == []
    assert white_keys_between(0.0, 100.0) == []
    assert white_keys_between(-5.0, 100.0) == []


def test_save_and_load_roundtrip():
    import tempfile

    doc = make_doc(frames=5000)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.wav"
        doc.save(path)
        assert not doc.is_dirty
        assert doc.path == path
        reloaded = AudioDocument.load(path)
        assert reloaded.n_frames == doc.n_frames
        assert reloaded.samplerate == doc.samplerate
        assert np.allclose(reloaded.samples, doc.samples, atol=1e-4)
        assert reloaded.name == "test.wav"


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
