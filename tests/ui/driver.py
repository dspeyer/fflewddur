"""Drive the whole app headlessly and check what it draws.

There is no display in this container, so the app runs against `broadwayd`
and every step renders the window into a PNG.  Reading those catches things
no unit test will: a control that never appears, a label that ellipsizes away,
a preview that moves the wrong pixels.

    broadwayd :5 &
    GDK_BACKEND=broadway BROADWAY_DISPLAY=:5 python3 tests/ui/driver.py

Exits non-zero if any check fails.  Screenshots and the generated audio land
in `--out` (default `tests/ui/out`).  Judge a run by the checks it prints, not
by its exit code alone: see the notes in that directory about broadwayd.

Each step is a function registered with @step; they share one document and run
in order, so later steps rely on what earlier ones left behind.
"""
import argparse
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cairo
import fflewddur.ui.menus as MENUS
from fflewddur.app import FflewddurApplication
from gi.repository import Gdk, GLib, Gtk

from fixtures import ensure

_parser = argparse.ArgumentParser(description=__doc__)
_parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out")
ARGS, _ = _parser.parse_known_args()
SCRATCH = ARGS.out
WAV, MIDI_PATH = ensure(SCRATCH)

steps = []
errors = []


def shot(win, name):
    alloc = win.get_allocation()
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, alloc.width, alloc.height)
    cr = cairo.Context(surface)
    win.draw(cr)
    surface.write_to_png(str(SCRATCH / f"{name}.png"))


def check(cond, msg):
    if not cond:
        print("ASSERT FAIL:", msg)
        errors.append(msg)


def settle(win):
    """Drain events *and* the resize queue, or the draw sees a stale layout."""
    for _ in range(5):
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)
        win.check_resize()


def run_for(win, seconds):
    """Let the main loop (and the playback ticker) run for a while."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)
        time.sleep(0.005)


def wait_for_analysis(win, timeout=120.0):
    spectrogram = win.current_editor.spectrogram
    deadline = time.time() + timeout
    while not spectrogram.analysis_ready and time.time() < deadline:
        settle(win)
        time.sleep(0.005)
    settle(win)
    check(spectrogram.analysis_ready, "analysis finished within the timeout")


def run_steps(app):
    win = app.window
    try:
        for name, fn in steps:
            fn(app, win)
            settle(win)
            shot(win, name)
            print("shot", name)
    except Exception:
        import traceback
        traceback.print_exc()
        errors.append("exception")
    app.quit()
    return False


def act(win, name, param=None):
    action = win.lookup_action(name)
    assert action is not None, f"no action {name}"
    assert action.get_enabled(), f"action {name} is disabled"
    action.activate(param)


def step(name):
    def wrap(fn):
        steps.append((name, fn))
        return fn
    return wrap


@step("01-analysing")
def _(app, win):
    # Screenshot straight after opening, before the worker can finish, to
    # catch the progress text.
    app.open_path(WAV)
    settle(win)
    editor = win.current_editor
    check(not editor.waveform_visible, "waveform starts hidden")
    check(editor.spectrogram.get_visible(), "spectrogram is always shown")


@step("02-spectrogram-only")
def _(app, win):
    wait_for_analysis(win)
    editor = win.current_editor
    rows = editor.spectrogram.analyzer.n_rows
    height = editor.spectrogram.get_allocated_height()
    check(height >= rows * 2, f"both lanes at full scale: {height} px for 2 x {rows}")
    check(not editor.waveform_visible, "still no waveform")
    check(editor.spectrogram.has_focus() or editor.spectrogram.is_focus(),
          "the spectrogram takes the keyboard focus when it is the only canvas")


@step("03-waveform-added")
def _(app, win):
    act(win, "show-waveform")
    settle(win)
    editor = win.current_editor
    check(editor.waveform_visible, "waveform appeared")
    check(editor.waveform.get_allocated_height() >= 80,
          f"waveform strip is usable: {editor.waveform.get_allocated_height()} px")
    check(editor.waveform.get_allocated_width()
          == editor.spectrogram.get_allocated_width(), "canvases share one time axis")


@step("04-scrolled-through-audio")
def _(app, win):
    """The point of the cache: scrolling must not analyse anything."""
    editor = win.current_editor
    spectrogram = editor.spectrogram
    width = spectrogram.get_allocated_width()
    lane = spectrogram.get_allocated_height() / max(1, editor.document.n_channels)
    editor.view.zoom_to_range(0, editor.document.samplerate)  # 1 second per screen

    times = []
    for _ in range(20):
        editor.view.scroll_by_pixels(width * 0.15)
        start = time.perf_counter()
        spectrogram.prepare_frame(width, lane)
        times.append(1000 * (time.perf_counter() - start))
    worst, typical = max(times), statistics.median(times)
    print(f"    scroll redraw: median {typical:.1f} ms, worst {worst:.1f} ms")
    check(typical < 30.0, f"scrolling stays interactive (median {typical:.1f} ms)")
    check(worst < 60.0, f"no scroll step stalls (worst {worst:.1f} ms)")
    check(spectrogram.analysis_ready, "scrolling did not invalidate the analysis")


@step("05-scrolled-down")
def _(app, win):
    settle(win)
    scroller = win.current_editor.spectrogram.get_ancestor(Gtk.ScrolledWindow)
    adj = scroller.get_vadjustment()
    check(adj.get_upper() > adj.get_page_size(), "the stacked lanes overflow and scroll")
    adj.set_value(adj.get_upper() / 2.5)


@step("06-after-an-edit")
def _(app, win):
    editor = win.current_editor
    doc = editor.document
    hz = editor.spectrogram.frequency_at(300.0, 0.0, editor.spectrogram.analyzer.n_rows)
    check(100 < hz < 20000, f"frequency_at gave a sane pitch: {hz}")
    act(win, "zoom-fit")
    doc.set_selection(0, int(1.0 * doc.samplerate))
    act(win, "effect", GLib.Variant("s", "silence"))
    check(not editor.spectrogram.analysis_ready, "the edit dropped the stale analysis")
    wait_for_analysis(win)


@step("07-paused")
def _(app, win):
    editor = win.current_editor
    doc = editor.document
    act(win, "select-none")
    doc.cursor = 0
    act(win, "play")
    check(win.playback.is_playing, "playback started")
    run_for(win, 0.3)
    playhead = win.playback.position
    check(playhead > 0, f"playhead advanced before pausing: {playhead}")
    act(win, "pause")
    check(not win.playback.is_playing, "pause stopped playback")
    check(doc.cursor == playhead or abs(doc.cursor - playhead) < doc.samplerate // 10,
          f"cursor left under the playhead: cursor {doc.cursor}, playhead {playhead}")


@step("08-resumed")
def _(app, win):
    doc = win.current_editor.document
    resume_from = doc.cursor
    check(resume_from > 0, "there is somewhere to resume from")
    act(win, "play")
    check(win.playback.is_playing, "playback resumed")
    check(win.playback.position >= resume_from,
          f"resumed at the cursor: {win.playback.position} vs {resume_from}")
    act(win, "stop")
    check(doc.cursor == resume_from, "plain stop leaves the cursor alone")


@step("09-paused-inside-a-selection")
def _(app, win):
    doc = win.current_editor.document
    rate = doc.samplerate
    doc.set_selection(rate, 4 * rate)
    doc.cursor = rate
    act(win, "play")
    run_for(win, 0.3)
    act(win, "pause")
    paused_at = doc.cursor
    check(rate < paused_at < 4 * rate, f"paused inside the selection at {paused_at}")
    act(win, "play")
    check(win.playback.position >= paused_at,
          "resumed from the pause point, not the selection start "
          f"({win.playback.position} vs {paused_at})")
    act(win, "stop")
    act(win, "select-none")


@step("10-rewound")
def _(app, win):
    doc = win.current_editor.document
    doc.cursor = 3 * doc.samplerate
    win.current_editor.scroll_to_cursor()
    settle(win)
    act(win, "go-start")
    check(doc.cursor == 0, f"rewind put the cursor at the start, got {doc.cursor}")
    check(win.current_editor.view.start == 0.0,
          f"and scrolled the view back to it, got {win.current_editor.view.start}")

    toolbar_actions = [item[2] for item in MENUS.TOOLBAR_ITEMS if item]
    check("win.go-start" in toolbar_actions, "rewind is on the toolbar")
    check(toolbar_actions.index("win.go-start") < toolbar_actions.index("win.play"),
          "rewind sits before play, as on a transport")


def eye_icon(win):
    """Which icon the show/hide toggle is wearing."""
    return win.current_editor.midi_eye.get_icon_name()[0]


def press(widget, x, y, kind="press"):
    """Synthesise a button event the widget's handler will accept."""
    event = Gdk.EventButton()
    event.type = {"press": Gdk.EventType.BUTTON_PRESS,
                  "double": Gdk.EventType._2BUTTON_PRESS,
                  "release": Gdk.EventType.BUTTON_RELEASE}[kind]
    event.window = widget.get_window()
    event.button = 1
    event.x, event.y = float(x), float(y)
    return (widget.do_button_release_event(event) if kind == "release"
            else widget.do_button_press_event(event))


def double_click(widget, x, y):
    """The whole sequence GTK delivers: press, release, press, 2BUTTON, release.

    The second press takes hold of whatever is there before the double-click
    event arrives, which is exactly the thing the split has to survive.
    """
    press(widget, x, y)
    press(widget, x, y, "release")
    press(widget, x, y)
    handled = press(widget, x, y, "double")
    press(widget, x, y, "release")
    return handled


def motion(widget, x, y):
    event = Gdk.EventMotion()
    event.type = Gdk.EventType.MOTION_NOTIFY
    event.window = widget.get_window()
    event.x, event.y = float(x), float(y)
    return widget.do_motion_notify_event(event)


@step("11-foi-handles")
def _(app, win):
    spec = win.current_editor.spectrogram
    low, high = spec.foi
    check((round(low), round(high)) == (125, 1000),
          f"handles start at 125 Hz and 1 kHz, got {low:.1f} and {high:.1f}")

    # Twice the rows per octave inside the band, half outside.
    scale = spec.analyzer.scale
    def per_octave(f0, f1):
        return (scale.row_of_frequency(f1) - scale.row_of_frequency(f0)) / math.log2(f1 / f0)
    check(abs(per_octave(200, 400) - 96) < 0.01, f"inside: {per_octave(200, 400):.1f} rows/octave")
    check(abs(per_octave(2000, 4000) - 24) < 0.01, f"outside: {per_octave(2000, 4000):.1f} rows/octave")


@step("12-foi-dragged")
def _(app, win):
    spec = win.current_editor.spectrogram
    top, height = spec.lane_geometry(1.0)
    rows_before = spec.analyzer.n_rows
    target = 4000.0
    y_high = spec._y_of(spec.foi[1], top, height)
    check(press(spec, 40, y_high), "grabbed the upper handle")

    y_target = spec._y_of(target, top, height)
    motion(spec, 40, y_target)
    check(abs(spec.foi[1] - target) / target < 0.05,
          f"handle followed the pointer to {spec.foi[1]:.0f} Hz")
    check(spec.analyzer.n_rows == rows_before,
          "nothing re-analysed while the button is still down")
    check(spec.analysis_ready, "the old image is still on screen mid-drag")
    settle(win)
    shot(win, "12a-mid-drag")

    press(spec, 40, y_target, "release")
    check(not spec.analysis_ready, "releasing threw the stale analysis away")
    check(spec.analyzer.n_rows != rows_before,
          f"the axis was rebuilt: {rows_before} -> {spec.analyzer.n_rows} rows")
    scale = spec.analyzer.scale
    per_octave = ((scale.row_of_frequency(3000) - scale.row_of_frequency(1500))
                  / math.log2(2))
    check(abs(per_octave - 96) < 0.01,
          f"1.5-3 kHz is now inside the band: {per_octave:.1f} rows/octave")
    wait_for_analysis(win)


@step("13-foi-handles-cannot-cross")
def _(app, win):
    spec = win.current_editor.spectrogram
    top, height = spec.lane_geometry(1.0)
    low_before = spec.foi[0]
    press(spec, 40, spec._y_of(spec.foi[0], top, height))
    motion(spec, 40, spec._y_of(20000.0, top, height))  # drag the low one way up
    check(spec.foi[0] < spec.foi[1], f"handles stayed in order: {spec.foi}")
    check(math.log2(spec.foi[1] / spec.foi[0]) >= 0.249,
          f"and a quarter octave apart: {spec.foi}")
    press(spec, 40, spec._y_of(20000.0, top, height), "release")
    wait_for_analysis(win)
    check(spec.foi[0] > low_before, "the low handle did move")


@step("13b-lane-gap")
def _(app, win):
    from fflewddur.ui.canvas import LANE_GAP_PX
    editor = win.current_editor
    for canvas, name in ((editor.spectrogram, "spectrogram"), (editor.waveform, "waveform")):
        top0, height0 = canvas.lane_geometry(1.0)
        top1, _ = canvas.lane_geometry(top0 + height0 + LANE_GAP_PX + 1)
        check(top1 - (top0 + height0) == LANE_GAP_PX,
              f"{name}: {LANE_GAP_PX} px between lanes, got {top1 - (top0 + height0)}")
    # The gap must not eat into the spectrogram's rows.
    spec = editor.spectrogram
    check(spec.get_allocated_height()
          >= spec.analyzer.n_rows * editor.document.n_channels + LANE_GAP_PX,
          "the lane still gets a pixel per row, plus the gap")


@step("13c-a-notes-outside-the-band")
def _(app, win):
    import numpy as np
    from fflewddur.core.util import note_name
    import fflewddur.ui.spectrogram as SPEC

    editor = win.current_editor
    spec = editor.spectrogram
    # Whatever band the steps above left: the axis has to work for any of them,
    # and re-analysing here would change what every later step is looking at.
    low, high = spec._foi
    named = spec.grid_notes()
    names = [note_name(midi) for midi, _ in named]
    check(names, f"the axis names some As outside the band: {names}")
    check(all(name.startswith("A") and name[1].isdigit() for name in names),
          f"all naturals, all A: {names}")
    check(all(not low <= frequency <= high for _, frequency in named),
          f"and none inside the band, which names its own: {names}")
    check(names == sorted(set(names), key=lambda n: int(n[1:])),
          f"one per octave, in order: {names}")

    # Both sides of the band are annotated, not just above it.
    check(any(frequency < low for _, frequency in named), f"below the band: {names}")
    check(any(frequency > high for _, frequency in named), f"above it too: {names}")

    # Sharing the margin with the frequencies only works because of where the
    # As fall: 262 cents under each gridline, about 5 px out here.  An A prints
    # below its own line and a frequency above its own, so they interleave.
    # C sits 38 cents away — under a pixel — and could not.
    rows = spec.analyzer.n_rows
    closest = 99.0
    for tick in spec.grid_frequencies():
        if low <= tick <= high:
            continue
        apart = min(abs(spec._y_of(tick, 0.0, rows) - spec._y_of(hz, 0.0, rows))
                    for _, hz in named)
        closest = min(closest, apart)
    check(closest >= 3.0,
          f"the nearest A to a gridline is {closest:.1f} px away, too close to "
          "share the margin")

    # And they are really painted, in the margin, among the frequencies.
    original = SPEC.SpectrogramView._draw_a_names
    SPEC.SpectrogramView._draw_a_names = lambda *args: None
    try:
        without = canvas_pixels(spec)
    finally:
        SPEC.SpectrogramView._draw_a_names = original
    painted = canvas_pixels(spec)
    changed = np.any(painted != without, axis=2)
    check(changed.any(), "the A names put ink on the canvas")
    if changed.any():
        columns = np.nonzero(changed.any(axis=0))[0]
        check(columns.min() <= 2,
              f"starting with the tick at the margin: x={columns.min()}")
        check(columns.max() < 40,
              f"and staying in the margin rather than crossing the image: "
              f"x={columns.max()}")
        print(f"    (A names at x={columns.min()}-{columns.max()})")

    # The kHz ladder is still there, sharing that margin.
    original_khz = SPEC.SpectrogramView._draw_frequency_ticks
    SPEC.SpectrogramView._draw_frequency_ticks = lambda *args: None
    try:
        no_khz = canvas_pixels(spec)
    finally:
        SPEC.SpectrogramView._draw_frequency_ticks = original_khz
    khz = np.any(painted != no_khz, axis=2)
    check(khz.any(), "the kHz lines and labels are still drawn")

    # The two labels never print over each other.  A gridline runs the full
    # width, so a name crossing one does share pixels with it — that is the
    # name sitting on the grid, not two labels colliding, so those rows are
    # left out: a gridline is a row inked nearly all the way across.
    gridline = khz.mean(axis=1) > 0.5
    clash = np.nonzero((changed & khz).any(axis=1) & ~gridline)[0]
    check(clash.size == 0,
          f"a frequency and a note print over each other on {clash.size} rows: "
          f"{clash[:6]}")

    print(f"    (outside the band: {' '.join(names)})")


MIDI = MIDI_PATH


@step("14-midi-overlay")
def _(app, win):
    # Drive the real action, with the file chooser answered for us.
    import fflewddur.ui.dialogs as dialogs
    original = dialogs.choose_midi_path
    dialogs.choose_midi_path = lambda parent: MIDI
    try:
        act(win, "open-midi")
    finally:
        dialogs.choose_midi_path = original

    editor = win.current_editor
    check(editor.overlay is not None, "an overlay was loaded")
    check(len(editor.overlay) == 27, f"27 notes, got {len(editor.overlay)}")
    check(editor.overlay.name == "sample.mid", editor.overlay.name)
    check(win.current_editor.midi_box.get_visible(), "the status bar shows the overlay")
    check(win.current_editor.midi_label.get_visible() and win.current_editor.midi_toggle.get_visible(),
          "and its controls are actually on screen, not just the box")
    check(win.current_editor.midi_label.get_text() == "sample.mid",
          f"status bar names the file: {win.current_editor.midi_label.get_text()!r}")
    check(eye_icon(win) == "view-reveal-symbolic",
          f"an open eye while the notes are on screen, got {eye_icon(win)}")
    check(win.current_editor.midi_toggle.get_active(), "and the toggle reads as on")
    settle(win)

    # A note's bar is a quarter tone thick, so it magnifies with the band.
    spec = editor.spectrogram
    top, height = spec.lane_geometry(1.0)
    quarter = 2.0 ** (1.0 / 48.0)

    def thickness(hz):
        return abs(spec._y_of(hz / quarter, top, height)
                   - spec._y_of(hz * quarter, top, height))

    low, high = spec.foi
    inside = math.sqrt(low * high)
    outside = low / 4.0
    check(abs(thickness(inside) - 4.0) < 0.01,
          f"inside the band a quarter tone is 4 px, got {thickness(inside):.2f}")
    check(abs(thickness(outside) - 1.0) < 0.01,
          f"outside it is 1 px, got {thickness(outside):.2f}")


@step("15-midi-hidden")
def _(app, win):
    win.current_editor.midi_toggle.set_active(False)  # eye closes
    settle(win)
    editor = win.current_editor
    check(not editor.overlay_visible, "hidden")
    check(editor.spectrogram._overlay is None, "the canvas stopped drawing it")
    check(editor.overlay is not None, "but the file is still loaded")
    check(eye_icon(win) == "view-conceal-symbolic",
          f"the eye closed, got {eye_icon(win)}")
    check("Show" in (win.current_editor.midi_toggle.get_tooltip_text() or ""),
          "and the tooltip says what a click would do")


@step("16-midi-shown-again")
def _(app, win):
    win.current_editor.midi_toggle.set_active(True)
    settle(win)
    editor = win.current_editor
    check(editor.overlay_visible and editor.spectrogram._overlay is not None,
          "drawing again")
    check(eye_icon(win) == "view-reveal-symbolic", "the eye opened again")


@step("17-midi-closed")
def _(app, win):
    editor = win.current_editor
    editor.set_overlay(None)
    settle(win)
    check(editor.overlay is None, "closed")
    check(not win.current_editor.midi_box.get_visible(), "and the status bar controls went away")


@step("18-midi-rejects-rubbish")
def _(app, win):
    import fflewddur.ui.dialogs as dialogs
    bad = SCRATCH / "not-a-midi.mid"
    bad.write_bytes(b"this is not a MIDI file")
    errors_shown = []
    original_choose, original_error = dialogs.choose_midi_path, dialogs.show_error
    dialogs.choose_midi_path = lambda parent: bad
    dialogs.show_error = lambda parent, primary, secondary="": errors_shown.append(primary)
    try:
        act(win, "open-midi")
    finally:
        dialogs.choose_midi_path, dialogs.show_error = original_choose, original_error
    check(errors_shown == ["Could not open MIDI file"],
          f"a bad file is reported, not raised: {errors_shown}")
    check(win.current_editor.overlay is None, "and nothing was loaded")


@step("19-midi-reloaded-for-the-last-shots")
def _(app, win):
    from fflewddur.core.midi import read_midi
    win.current_editor.set_overlay(read_midi(MIDI))
    settle(win)


def a_note_bar(spec, editor):
    """Screen position of a point on some overlaid note bar."""
    import numpy as np
    from fflewddur.core.util import A4_HZ, A4_MIDI
    rate = editor.document.samplerate
    top, height = spec.lane_geometry(1.0)
    for start, end, number in spec._overlay.notes:
        middle = (start + end) / 2 + spec.overlay_offset
        x = editor.view.frame_to_x(middle * rate)
        frequency = A4_HZ * 2.0 ** ((number - A4_MIDI) / 12.0)
        y = spec._y_of(frequency, top, height)
        if 5 < x < spec.get_allocated_width() - 5 and top < y < top + height:
            return x, y, float(start)
    return None


@step("20-midi-grabbed")
def _(app, win):
    editor = win.current_editor
    spec = editor.spectrogram
    spot = a_note_bar(spec, editor)
    check(spot is not None, "found a note bar on screen to grab")
    x, y, _ = spot

    check(not spec._overlay_note_at(x, y - 40), "empty air is not a note")
    check(spec._overlay_note_at(x, y), "the bar itself is")

    check(press(spec, x, y), "grabbed the notes")
    check(spec._offset_drag is not None, "and a drag is under way")
    # Dragging must not start a time selection.
    check(not editor.document.has_selection, "no selection was started")

    motion(spec, x + 120, y)
    seconds = 120 * editor.view.frames_per_pixel / editor.document.samplerate
    check(abs(spec.overlay_offset - seconds) < 1e-6,
          f"the overlay followed the pointer: {spec.overlay_offset:.3f} s vs {seconds:.3f}")
    check(editor.overlay_offset == 0.0, "but nothing is committed until release")
    settle(win)
    shot(win, "20a-mid-drag")

    press(spec, x + 120, y, "release")
    check(spec._offset_drag is None, "the drag ended")
    check(abs(editor.overlay_offset - seconds) < 1e-6,
          f"and the offset was committed: {editor.overlay_offset:.3f} s")
    check(f"{seconds:+.2f} s" == win.current_editor.midi_offset_label.get_text(),
          f"the status bar shows it: {win.current_editor.midi_offset_label.get_text()!r}")


@step("21-midi-dragged-back")
def _(app, win):
    editor = win.current_editor
    spec = editor.spectrogram
    spot = a_note_bar(spec, editor)
    check(spot is not None, "the notes are still grabbable after moving")
    x, y, _ = spot
    press(spec, x, y)
    motion(spec, x - 200, y)
    press(spec, x - 200, y, "release")
    check(editor.overlay_offset < 0.0,
          f"dragged past where it started, to {editor.overlay_offset:.3f} s")
    # Put it back for the remaining shots.
    editor.set_overlay_offset(0.0)
    settle(win)
    check(win.current_editor.midi_offset_label.get_text() == "", "zero offset is not spelled out")


@step("22-snap-needs-a-selection")
def _(app, win):
    editor = win.current_editor
    editor.document.clear_selection()
    settle(win)
    check(not win.lookup_action("snap-midi").get_enabled(),
          "Snap is disabled with no selection")
    check(not win.current_editor.midi_snap.get_sensitive(), "and the button is greyed out")

    doc = editor.document
    doc.set_selection(0, doc.n_frames)
    settle(win)
    check(win.lookup_action("snap-midi").get_enabled(), "a selection enables it")
    check(win.current_editor.midi_snap.get_sensitive(), "and un-greys the button")


@step("23-snapped")
def _(app, win):
    editor = win.current_editor
    doc = editor.document
    # Knock it out by a fifth of a second, then let the search find it.
    editor.set_overlay_offset(0.20)
    settle(win)
    check(abs(editor.overlay_offset - 0.20) < 1e-9, "knocked out of place")

    # What the search would say, to check the button applies exactly that.
    # (Whether zero is the right answer is test_align.py's job, on clean
    # material; this file's sample is a sweep with a second of it silenced.)
    from fflewddur.dsp.align import best_offset
    quarter = editor.overlay.seconds_per_quarter
    check(abs(quarter - 0.5) < 1e-9, f"a quarter note here is 0.5 s, got {quarter}")
    start, end = doc.selection
    expected = best_offset(editor.spectrogram.analysis, editor.overlay,
                           doc.samplerate, start, end, 0.20, quarter)
    check(expected is not None, "the search had something to work with")
    check(expected.score >= expected.baseline,
          "the search never returns a worse fit than it started from")

    act(win, "snap-midi")
    settle(win)
    found = editor.overlay_offset
    check(abs(found - expected.offset) < 1e-9,
          f"the button applied the search result: {found:+.3f} vs {expected.offset:+.3f}")
    check(abs(found - 0.20) > 1e-9, "and it actually moved")
    check(abs(found - 0.20) <= quarter + 1e-9, "within a quarter note")


@step("24-snap-stays-within-a-quarter-note")
def _(app, win):
    editor = win.current_editor
    editor.set_overlay_offset(2.0)  # four quarter notes out
    settle(win)
    act(win, "snap-midi")
    settle(win)
    quarter = editor.overlay.seconds_per_quarter
    moved = abs(editor.overlay_offset - 2.0)
    check(moved <= quarter + 1e-6,
          f"moved {moved:.3f} s, more than the {quarter:.2f} s allowed")
    editor.set_overlay_offset(0.0)
    editor.document.clear_selection()
    settle(win)


@step("25-hover-readout")
def _(app, win):
    editor = win.current_editor
    spec = editor.spectrogram
    top, height = spec.lane_geometry(1.0)
    # Hover where A4 sits, and where the waveform has no pitch to report.
    y = spec._y_of(440.0, top, height)
    motion(spec, 300, y)
    settle(win)
    text = editor.cursor_label.get_text()
    check("A4" in text, f"the readout names the note: {text!r}")
    # One digit of seconds, always printed.
    import re as _re
    stamps = _re.findall(r"\d+:\d\d\.\d+", editor.format_label.get_text()
                         + " " + editor.selection_label.get_text() + " " + text)
    check(stamps and all(len(st.split(".")[1]) == 1 for st in stamps),
          f"timestamps carry exactly one decimal: {stamps}")
    check("¢" in text, f"and how far off it is: {text!r}")
    check("Hz" in text or "kHz" in text, f"and still gives the frequency: {text!r}")

    y_sharp = spec._y_of(466.16, top, height)
    motion(spec, 300, y_sharp)
    settle(win)
    sharp = editor.cursor_label.get_text()
    check("A#4" in sharp, f"including the black keys: {sharp!r}")
    shot(win, "25a-note-readout")

    editor.set_waveform_visible(True)
    settle(win)
    wave_top, wave_height = editor.waveform.lane_geometry(1.0)
    motion(editor.waveform, 300, wave_top + wave_height / 2)
    settle(win)
    on_wave = editor.cursor_label.get_text()
    check("Hz" not in on_wave and "A" not in on_wave.replace("Audio", ""),
          f"the waveform has no pitch axis, so no note: {on_wave!r}")
    editor.set_waveform_visible(False)
    settle(win)


@step("25b-cursor-field-is-fixed")
def _(app, win):
    """Whatever the pointer says, the field is the same size."""
    editor = win.current_editor
    spec = editor.spectrogram
    top, height = spec.lane_geometry(1.0)

    widths, texts, midi_x = set(), [], set()
    samples = [
        ("idle", None),
        ("low", spec._y_of(31.0, top, height)),
        ("A4", spec._y_of(440.0, top, height)),
        ("sharp", spec._y_of(466.16, top, height)),
        ("high", spec._y_of(15000.0, top, height)),
    ]
    for _name, y in samples:
        if y is None:
            editor._refresh_info()  # the resting "Cursor 0:00.0" form
        else:
            motion(spec, 400, y)
        settle(win)
        widths.add(editor.cursor_label.get_allocated_width())
        midi_x.add(editor.midi_box.get_allocation().x)
        texts.append(editor.cursor_label.get_text())

    check(len(widths) == 1,
          f"the cursor field keeps one width across {len(texts)} readouts: {widths}")
    check(len(set(len(t) for t in texts)) > 1,
          f"...even though the text length varies: {texts}")
    check(len(midi_x) == 1,
          f"so nothing to its left is shoved about: {midi_x}")
    # Nothing was so long it had to be cut short.
    check(not any("…" in t for t in texts), f"no readout was ellipsized: {texts}")


@step("25c-system-information")
def _(app, win):
    """The report, and the dialog that shows it — built, not run: it is modal."""
    from fflewddur.diagnostics import system_report
    from fflewddur.ui import dialogs

    action = app.lookup_action("system-info")
    check(action is not None and action.get_enabled(), "Help has a working entry")

    report = system_report(app.playback)
    check(app.playback.description in report,
          f"the live backend is named: {app.playback.description!r}")
    check("because:" in report, "and why it is the one in use")
    check("broadway" in report.lower(),
          f"the display it is talking to is identified: {report!r}"[:200])

    dialog = dialogs.build_system_info_dialog(win, report)
    dialog.show_all()
    settle(win)
    view = dialog.get_content_area().get_children()[0].get_child()
    buffer = view.get_buffer()
    shown = buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), False)
    check(shown == report, "the dialog shows exactly the report")
    check(not view.get_editable(), "and it cannot be typed into")
    dialog.destroy()
    settle(win)


@step("25d-paste-replace-and-combine")
def _(app, win):
    import numpy as np
    editor = win.current_editor
    doc = editor.document
    rate = doc.samplerate

    check(win.lookup_action("paste-replace") is not None, "Paste: Replace exists")
    check(win.lookup_action("paste-combine") is not None, "Paste: Combine exists")

    # Both pastes are on the toolbar, and the combine one wears a drawn icon.
    from fflewddur.ui import icons
    toolbar = win.get_child().get_children()[1]
    buttons = [c for c in toolbar.get_children() if isinstance(c, Gtk.ToolButton)]
    by_action = {b.get_action_name(): b for b in buttons}
    check("win.paste-replace" in by_action and "win.paste-combine" in by_action,
          f"both pastes have buttons: {sorted(a for a in by_action if 'paste' in a)}")

    check(icons.image_for("edit-paste") is None, "real icon names are left alone")
    badged = by_action["win.paste-combine"].get_icon_widget()
    check(isinstance(badged, Gtk.Image) and badged.get_pixbuf() is not None,
          "the combine button carries a drawn pixbuf, not a theme name")
    plain = icons.image_for("edit-paste-combine").get_pixbuf()
    base = Gtk.IconTheme.get_default().load_icon("edit-paste", plain.get_width(), 0)
    check(plain.get_width() == base.get_width(), "same size as the icon it badges")
    check(plain.get_pixels() != base.get_pixels(), "and visibly different from it")

    # Copy a second of audio, then try each paste on a quiet stretch.
    doc.set_selection(2 * rate, 3 * rate)
    act(win, "copy")
    settle(win)
    check(win.lookup_action("paste-combine").get_enabled(),
          "a full clipboard enables both pastes")

    before = doc.samples.copy()
    length = doc.n_frames
    clip = win.clipboard.get_for(rate)

    # Replace: the selection is swapped out, so lengths only change by the
    # difference between the two.
    doc.set_selection(0, rate // 2)
    act(win, "paste-replace")
    settle(win)
    check(doc.n_frames == length - rate // 2 + len(clip),
          f"replace swapped the selection: {doc.n_frames} vs {length}")
    check(np.allclose(doc.samples[:len(clip)], clip, atol=1e-6),
          "and what is there now is the clipboard, not a sum")
    check(doc.selection == (0, len(clip)), "the pasted audio is selected")
    act(win, "undo")
    settle(win)
    check(doc.n_frames == length and np.allclose(doc.samples, before, atol=1e-6),
          "undo put it back")

    # Combine: both survive, added together, and the length is unchanged
    # because the clipboard fits.
    doc.set_selection(0, rate // 2)
    act(win, "paste-combine")
    settle(win)
    check(doc.n_frames == length, f"combine kept the length: {doc.n_frames}")
    expected = before[:len(clip)] + clip
    check(np.allclose(doc.samples[:len(clip)], expected, atol=1e-6),
          "the two are summed, not one or the other")
    check(doc.selection == (0, len(clip)), "what was combined in is selected")
    act(win, "undo")
    settle(win)
    check(np.allclose(doc.samples, before, atol=1e-6), "undo put that back too")
    doc.clear_selection()
    settle(win)


def peak_between(doc, start, end, low, high, channel=0):
    """Strongest frequency within [low, high] of a slice.

    Bounded on purpose: the sample's right channel holds three tones of equal
    strength, so "the loudest partial" flips between them and any ratio taken
    from it is nonsense.
    """
    import numpy as np
    chunk = doc.samples[start:end, channel]
    spectrum = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
    freqs = np.fft.rfftfreq(len(chunk), 1 / doc.samplerate)
    window = (freqs >= low) & (freqs <= high)
    return float(freqs[window][np.argmax(spectrum[window])])


@step("25e-transpose-numeric")
def _(app, win):
    import fflewddur.ui.dialogs as dialogs
    editor = win.current_editor
    doc = editor.document
    rate = doc.samplerate

    for name in ("transpose-numeric", "transpose-snap", "transpose-drag"):
        action = win.lookup_action(name)
        check(action is not None and action.get_enabled(), f"{name} is there and live")

    # Transpose the right channel's steady tones up a fifth, over a selection.
    doc.set_selection(3 * rate, 5 * rate)
    # Follow the 220 Hz tone specifically, up to where a fifth would put it.
    before = peak_between(doc, 3 * rate, 5 * rate, 180, 280, channel=1)
    length = doc.n_frames

    original = dialogs.choose_transpose
    dialogs.choose_transpose = lambda parent, semitones=0.0: 7.0
    try:
        act(win, "transpose-numeric")
    finally:
        dialogs.choose_transpose = original
    settle(win)

    after = peak_between(doc, 3 * rate, 5 * rate, 280, 400, channel=1)
    ratio = after / before
    check(abs(1200 * math.log2(ratio) - 700) < 40,
          f"a fifth up: {before:.0f} Hz -> {after:.0f} Hz ({1200*math.log2(ratio):+.0f}c)")
    check(doc.n_frames == length, f"the file is the same length: {doc.n_frames}")
    check(doc.undo_stack.can_undo, "and it is one undoable edit")
    settle(win)
    shot(win, "25e-transposed")

    act(win, "undo")
    settle(win)
    check(abs(peak_between(doc, 3 * rate, 5 * rate, 180, 280, channel=1) - before) < 2,
          "undo put the pitch back")


@step("25f-transpose-by-dragging")
def _(app, win):
    from fflewddur.dsp.tuning import estimate_offset

    editor = win.current_editor
    spec = editor.spectrogram
    doc = editor.document
    rate = doc.samplerate
    doc.set_selection(3 * rate, 5 * rate)
    top, height = spec.lane_geometry(1.0)

    # Off: a drag on the image selects, as it always did.
    check(not spec._transpose_mode, "the mode starts off")
    y = spec._y_of(600.0, top, height)
    press(spec, 300, y)
    motion(spec, 500, y)
    press(spec, 500, y, "release")
    check(spec.transpose_preview == 0.0, "no transposition was proposed")
    check(doc.selection != (3 * rate, 5 * rate),
          "with the mode off a drag still selects")
    doc.set_selection(3 * rate, 5 * rate)

    act(win, "transpose-drag")
    settle(win)
    check(spec._transpose_mode, "the mode is on")

    # The rate is the axis's own, so a pixel is worth four times less inside
    # the band of interest than outside it.  Every probe below returns to
    # where it started, so it proposes nothing and edits nothing.
    low, high = spec.foi
    rates = {}
    for label, hz in (("inside", math.sqrt(low * high)), ("outside", low / 4)):
        anchor = spec._y_of(hz, top, height)
        if spec._handle_at(anchor) is not None:
            continue  # a band-of-interest handle lives here; it gets the drag
        press(spec, 300, anchor)
        motion(spec, 300, anchor - 4)
        rates[label] = spec.transpose_preview * 100 / 4
        motion(spec, 300, anchor)
        press(spec, 300, anchor, "release")
    check(abs(rates.get("inside", 0) - 12.5) < 0.1,
          f"inside the band a pixel is 12.5 cents: {rates.get('inside'):.2f}")
    check(abs(rates.get("outside", 0) - 50.0) < 0.1,
          f"outside it, four times that: {rates.get('outside'):.2f}")

    # A drag that leaves the band picks up both rates on the way out.
    edge = spec._y_of(low, top, height)
    press(spec, 300, edge - 10)
    for past in (10, 40):
        motion(spec, 300, edge + past)
        want = -(10 * 1200 / 96) - past * (1200 / 24)
        check(abs(spec.transpose_preview * 100 - want) < 1.0,
              f"10 px inside plus {past} outside should be {want:.0f} cents, "
              f"got {spec.transpose_preview * 100:.0f}")
    motion(spec, 300, edge - 10)
    press(spec, 300, edge - 10, "release")

    # Crossing between the two lanes must not jump: each lane restarts the
    # axis at the top, so re-reading the pitch over there would.
    boundary = top + height
    press(spec, 300, boundary - 30)
    steps = []
    for dy in (10, 25, 29, 31, 40):
        motion(spec, 300, boundary - 30 + dy)
        steps.append(spec.transpose_preview * 100)
    deltas = [b - a for a, b in zip(steps, steps[1:])]
    check(all(d < 0 for d in deltas), f"dragging down only ever lowers: {steps}")
    check(max(abs(d) for d in deltas) < 16 * 50 + 1,
          f"and no step is bigger than its pixels allow: {deltas}")
    motion(spec, 300, boundary - 30)
    press(spec, 300, boundary - 30, "release")
    check(not doc.undo_stack.can_undo or doc.undo_stack.undo_label != "Transpose",
          "none of the probing drags committed anything")
    check(spec._transpose_mode, "and letting go where you started leaves it armed")

    # Now a real one: pull a pitch onto the one 40 cents above it.  A whole
    # number of semitones would be invisible to the tuning meter, which is
    # the unambiguous way to measure what happened to the audio.
    tuned = estimate_offset(doc.region(3 * rate, 5 * rate)[:, 1:2], rate)
    check(abs(tuned.cents) < 8, f"the sample starts in tune: {tuned}")

    grabbed = spec._y_of(600.0, top, height)
    landing = spec._y_of(600.0 * 2 ** (0.4 / 12), top, height)
    press(spec, 300, grabbed)
    motion(spec, 300, landing)
    check(abs(spec.transpose_preview - 0.4) < 0.001,
          f"dropping it there proposes exactly that: {spec.transpose_preview:+.3f}")
    during = estimate_offset(doc.region(3 * rate, 5 * rate)[:, 1:2], rate)
    check(abs(during.cents - tuned.cents) < 3,
          "nothing is applied to the audio while the button is down")
    settle(win)

    # Only the selection moves: the rest of the song has to stay put to line
    # the moving part up against.  Compare the pixels the canvas built while
    # dragging with the ones it builds with no drag at all.
    import numpy as np
    # The image can only be compared once there is an analysis to draw; an
    # edit a moment ago may still be being chewed on.
    wait_for_analysis(win)
    width = spec.get_allocated_width()
    spec._image_key = None            # build the image the drag would show
    spec.prepare_frame(width, height)
    dragging = spec._buffers[0][:, :width].copy()
    columns = spec._selected_columns(width)
    check(columns is not None and columns.any() and not columns.all(),
          "the selection covers part of the view, not all of it")

    spec._transpose_preview = 0.0       # what it looks like with no drag
    spec._image_key = None
    spec.prepare_frame(width, height)
    still = spec._buffers[0][:, :width].copy()
    spec._transpose_preview = 0.4     # put the drag back as it was
    spec._image_key = None

    inside_changed = np.any(dragging[:, columns] != still[:, columns])
    outside_same = np.array_equal(dragging[:, ~columns], still[:, ~columns])
    check(inside_changed, "the selected part of the picture moved")
    check(outside_same, "and not one pixel outside it did")
    shot(win, "25f-drag-preview")

    press(spec, 300, landing, "release")
    settle(win)
    check(spec.transpose_preview == 0.0, "the preview is cleared on release")
    after = estimate_offset(doc.region(3 * rate, 5 * rate)[:, 1:2], rate)
    check(abs(after.cents - 40) < 9, f"and the audio moved 40 cents sharp: {after}")

    # Having done one, the mode lets go, so the next drag picks a selection.
    check(not spec._transpose_mode, "the mode turned itself off afterwards")
    check(not win.lookup_action("transpose-drag").get_state().get_boolean(),
          "and the menu no longer shows it ticked")
    doc.set_selection(0, rate)
    was = doc.undo_stack.undo_label
    press(spec, 300, grabbed)
    motion(spec, 400, grabbed - 20)
    press(spec, 400, grabbed - 20, "release")
    check(spec.transpose_preview == 0.0, "a drag straight afterwards proposes nothing")
    check(doc.selection != (0, rate), "it selects, which is what the mode was for")
    check(doc.undo_stack.undo_label == was, "and transposes nothing a second time")

    act(win, "undo")
    settle(win)


@step("25g-snap-to-tuning")
def _(app, win):
    import numpy as np
    import fflewddur.ui.dialogs as dialogs
    from fflewddur.dsp.tuning import estimate_offset

    editor = win.current_editor
    doc = editor.document
    rate = doc.samplerate

    # The right channel holds steady tones at 220/440/880: dead in tune.
    region = doc.region(3 * rate, 5 * rate)[:, 1:2]
    check(abs(estimate_offset(region, rate).cents) < 6,
          f"the sample reads as in tune: {estimate_offset(region, rate)}")

    # Knock it 25 cents flat, then let Snap find its way back.
    doc.set_selection(3 * rate, 5 * rate)
    from fflewddur.dsp.pitch import pitch_shift
    doc.apply_to_region(3 * rate, 5 * rate,
                        lambda a, r: pitch_shift(a, r, -0.25), "Detune")
    settle(win)
    knocked = estimate_offset(doc.region(3 * rate, 5 * rate)[:, 1:2], rate)
    check(abs(knocked.cents + 25) < 8, f"now reads flat: {knocked}")

    asked = []
    original = dialogs.confirm_tuning_snap
    dialogs.confirm_tuning_snap = lambda parent, estimate: asked.append(estimate) or True
    try:
        act(win, "transpose-snap")
    finally:
        dialogs.confirm_tuning_snap = original
    settle(win)

    check(len(asked) == 1, "it asked before touching anything")
    check(abs(asked[0].cents + 25) < 8, f"and said how far out: {asked[0]}")
    fixed = estimate_offset(doc.region(3 * rate, 5 * rate)[:, 1:2], rate)
    check(abs(fixed.cents) < 8, f"afterwards it is back in tune: {fixed}")

    act(win, "undo")
    act(win, "undo")
    doc.clear_selection()
    settle(win)


@step("25h-echo")
def _(app, win):
    import numpy as np
    import fflewddur.ui.dialogs as dialogs
    from fflewddur.dsp.effects import ECHO_RATIO, ECHO_SECONDS, EFFECTS_BY_ID

    editor = win.current_editor
    doc = editor.document
    rate = doc.samplerate

    check("echo" in EFFECTS_BY_ID, "Echo is in the Modify menu's registry")
    check(EFFECTS_BY_ID["echo"].has_settings,
          "and is marked as wanting settings, so the menu gives it an ellipsis")

    doc.set_selection(0, 2 * rate)
    before = doc.samples.copy()
    length = doc.n_frames

    # Cancelling the dialog must leave the audio alone.
    original = dialogs.choose_echo
    dialogs.choose_echo = lambda parent: None
    try:
        act(win, "effect", GLib.Variant("s", "echo"))
    finally:
        dialogs.choose_echo = original
    settle(win)
    check(np.array_equal(doc.samples, before), "cancelling changed nothing")

    # Now with settings: a half-second repeat at half volume.
    asked = []
    dialogs.choose_echo = lambda parent: (
        asked.append(parent) or {"seconds": 0.5, "ratio": 0.5}
    )
    try:
        act(win, "effect", GLib.Variant("s", "echo"))
    finally:
        dialogs.choose_echo = original
    settle(win)

    check(len(asked) == 1, "it asked once, before applying")
    check(doc.n_frames == length, f"the length is untouched: {doc.n_frames}")
    head = int(0.5 * rate)
    check(np.allclose(doc.samples[:head], before[:head], atol=1e-6),
          "before the first repeat lands, the audio is as it was")
    check(not np.allclose(doc.samples[head:2 * rate], before[head:2 * rate], atol=1e-6),
          "after it, the repeat has been added")
    check(np.array_equal(doc.samples[2 * rate:], before[2 * rate:]),
          "and nothing outside the selection was touched")

    act(win, "undo")
    settle(win)
    check(np.array_equal(doc.samples, before), "undo puts it back")
    check(0.05 < ECHO_SECONDS < 1.0 and 0.0 < ECHO_RATIO < 1.0,
          "the defaults are sane enough to use without opening the dialog")
    doc.clear_selection()
    settle(win)


@step("25i-detect-melody")
def _(app, win):
    import numpy as np
    from fflewddur.core.util import note_name

    editor = win.current_editor
    spec = editor.spectrogram
    doc = editor.document
    rate = doc.samplerate

    check(win.lookup_action("detect-melody").get_enabled(), "Detect Melody is live")
    check(not win.lookup_action("clear-melody").get_enabled(),
          "Clear is greyed until there is something to clear")

    # Put the band over the right channel's steady tones and look there.
    spec.set_foi(180.0, 950.0)
    wait_for_analysis(win)
    doc.set_selection(2 * rate, 5 * rate)
    act(win, "detect-melody")
    settle(win)

    melody = editor.melody
    check(melody is not None and len(melody) > 0,
          f"something was found: {melody and len(melody)}")
    check(win.lookup_action("clear-melody").get_enabled(), "Clear is live now")
    check(spec.melody is melody, "and the canvas was given it to draw")

    # The right channel holds 220, 440 and 880 Hz — which is not three notes
    # but one, A3, with its octaves.  Detection is supposed to say so: the
    # partials are penalised for having a plausible root underneath them, and
    # the root is rewarded for having them above it.  The left channel's sweep
    # smears its energy across rows while a steady tone concentrates its own,
    # so the two come out level and the harmonic structure decides.
    names = [note_name(int(round(n))) for _, _, n in melody.notes]
    check(set(names) == {"A3"},
          f"the harmonic stack is heard as the one note it is: {names}")
    longest = max(melody.notes, key=lambda n: n[1] - n[0])
    check(longest[1] - longest[0] > 1.5,
          f"and held, not chopped up: {longest[1] - longest[0]:.2f} s")
    check(all(1.9 <= n[0] and n[1] <= 5.1 for n in melody.notes),
          f"nothing strays outside the selection: {melody.notes[:2]}")

    # The ovals are drawn: compare the canvas with and without them.
    width = spec.get_allocated_width()
    top, height = spec.lane_geometry(1.0)
    spec._image_key = None
    spec.prepare_frame(width, height)
    settle(win)
    shot(win, "25i-melody")

    # --- dragging a note ------------------------------------------------
    import math as _math
    from fflewddur.core.util import A4_HZ, A4_MIDI

    def note_centre(note):
        """Where on screen a detected note sits."""
        start, end, number = note
        top, height = spec.lane_geometry(1.0)
        hz = A4_HZ * 2.0 ** ((number - A4_MIDI) / 12.0)
        x = spec.view.frame_to_x((start + end) / 2 * rate)
        return x, spec._y_of(hz, top, height)

    before = [tuple(n) for n in editor.melody.notes]
    target = max(before, key=lambda n: n[1] - n[0])   # the long held one
    x, y = note_centre(target)
    check(spec._melody_note_at(x, y) is not None, "a note can be taken hold of")
    check(spec._melody_note_at(x, y - 40) is None, "empty air cannot")

    # Drag it up a major third; the pitch snaps to the named one.
    top, height = spec.lane_geometry(1.0)
    up = A4_HZ * 2.0 ** ((target[2] + 4 - A4_MIDI) / 12.0)
    y_up = spec._y_of(up, top, height)
    check(press(spec, x, y), "grabbed it")
    check(spec._melody_drag is not None, "and a drag is under way")
    motion(spec, x, y_up)
    settle(win)
    shot(win, "25j-dragging-a-note")
    moved = spec._dragged_note()
    check(abs(moved[2] - (target[2] + 4)) < 1e-9,
          f"it follows to the named pitch above: {moved[2]} vs {target[2] + 4}")
    check(float(moved[2]).is_integer(), "always a named pitch, never between two")

    press(spec, x, y_up, "release")
    settle(win)
    after = [tuple(n) for n in editor.melody.notes]
    check(len(after) == len(before), f"still {len(before)} notes: {len(after)}")
    check(any(abs(n[2] - (target[2] + 4)) < 1e-9 for n in after),
          f"and one of them moved: {sorted({n[2] for n in after})}")
    check(spec.melody is editor.melody, "the canvas and the tab agree")

    # --- lengthening one by its edge --------------------------------------
    note = max(editor.melody.notes, key=lambda n: n[1] - n[0])
    _, y_edge = note_centre(note)
    left_x = spec.view.frame_to_x(note[0] * rate)
    right_x = spec.view.frame_to_x(note[1] * rate)
    check(right_x - left_x > 15, f"wide enough to have edges: {right_x - left_x:.0f} px")

    # The cursor says which of the two is on offer where.
    check(spec._melody_target(left_x, y_edge)[1] == "start", "the left edge is an edge")
    check(spec._melody_target(right_x, y_edge)[1] == "end", "so is the right one")
    check(spec._melody_target((left_x + right_x) / 2, y_edge)[1] == "move",
          "and the middle of it is not")
    check(spec._melody_target(left_x - 3, y_edge) is not None,
          "an edge can be caught from just outside the note too")

    # And the pointer says so before anything is pressed.  GTK 3 cannot read
    # a named cursor back off the window, so listen to what is asked for.
    asked = []
    real_cursor = spec._set_cursor_name
    spec._set_cursor_name = lambda name: asked.append(name)
    try:
        def cursor_over(x, y):
            asked.clear()
            motion(spec, x, y)
            return asked[-1] if asked else None

        over_edge = cursor_over(right_x, y_edge)
        over_body = cursor_over((left_x + right_x) / 2, y_edge)
        over_nothing = cursor_over((left_x + right_x) / 2, y_edge - 60)
    finally:
        spec._set_cursor_name = real_cursor

    check(over_edge == "col-resize", f"over an edge, offers to resize: {over_edge}")
    check(over_body == "grab", f"over the middle, offers to carry: {over_body}")
    check(over_nothing == "text", f"away from any note, back to normal: {over_nothing}")

    was = float(note[1] - note[0])
    press(spec, right_x, y_edge)
    check(spec._melody_drag is not None and spec._melody_drag[3] == "end",
          "grabbed the right edge")
    motion(spec, right_x + 60, y_edge)
    stretched = spec._dragged_note()
    check(stretched[1] - stretched[0] > was, "dragging it right lengthens the note")
    check(abs(stretched[0] - note[0]) < 1e-9, "and leaves the other end alone")
    check(abs(stretched[2] - note[2]) < 1e-9, "and does not change its pitch")
    settle(win)
    shot(win, "25l-lengthening")
    check(spec._melody_drag[3] == "end", "no bin while resizing")

    press(spec, right_x + 60, y_edge, "release")
    settle(win)
    longest = max(editor.melody.notes, key=lambda n: n[1] - n[0])
    check(longest[1] - longest[0] > was + 0.05,
          f"committed: {was:.2f} s -> {longest[1] - longest[0]:.2f} s")

    # An edge cannot be dragged through the other one.
    note = longest
    _, y_edge = note_centre(note)
    right_x = spec.view.frame_to_x(note[1] * rate)
    press(spec, right_x, y_edge)
    motion(spec, spec.view.frame_to_x(note[0] * rate) - 200, y_edge)
    squashed = spec._dragged_note()
    check(squashed[1] > squashed[0],
          f"a note never turns inside out: {squashed[0]:.2f}-{squashed[1]:.2f}")
    press(spec, spec.view.frame_to_x(note[0] * rate) - 200, y_edge, "release")
    settle(win)
    check(all(n[1] > n[0] for n in editor.melody.notes), "and none of them has")

    # --- dragging one into another merges them ---------------------------
    # Detection on this sample gives one held note, so the pair to merge is
    # put there by hand; the dragging itself still goes through real events.
    from fflewddur.core.midi import MidiOverlay

    editor.zoom_fit()
    settle(win)
    pitch = 57.0  # A3, inside the band and comfortably on screen
    editor.set_melody(MidiOverlay([(1.0, 1.5, pitch), (2.0, 2.5, pitch)]))
    settle(win)
    check(len(editor.melody) == 2, "two notes to work with")

    first, second = (tuple(n) for n in editor.melody.notes)
    x, y = note_centre(first)
    press(spec, x, y)
    # Land it overlapping the second by a couple of tenths, not on top of it,
    # so the union of the two is bigger than either.
    landing = spec.view.frame_to_x(((first[0] + first[1]) / 2 + 0.8) * rate)
    motion(spec, landing, y)
    press(spec, landing, y, "release")
    settle(win)

    check(len(editor.melody) == 1,
          f"carried into its neighbour, they became one: {len(editor.melody)}")
    merged = tuple(editor.melody.notes[0])
    check(abs(merged[0] - 1.8) < 0.05 and abs(merged[1] - 2.5) < 0.05,
          f"the survivor spans both: {merged[0]:.2f}-{merged[1]:.2f}, wanted 1.80-2.50")
    check(merged[2] == pitch, f"at the pitch that was dragged: {merged[2]}")

    # The same by resizing: stretch one across its neighbour.
    editor.set_melody(MidiOverlay([(1.0, 1.5, pitch), (2.0, 2.5, pitch)]))
    settle(win)
    first, second = (tuple(n) for n in editor.melody.notes)
    _, y = note_centre(first)
    right_edge = spec.view.frame_to_x(first[1] * rate)
    press(spec, right_edge, y)
    check(spec._melody_drag[3] == "end", "grabbed the edge, not the body")
    past = spec.view.frame_to_x((second[0] + second[1]) / 2 * rate)
    motion(spec, past, y)
    press(spec, past, y, "release")
    settle(win)
    check(len(editor.melody) == 1,
          f"stretching over a neighbour merges too: {len(editor.melody)}")
    stretched = tuple(editor.melody.notes[0])
    check(abs(stretched[0] - 1.0) < 1e-6 and stretched[1] >= 2.5 - 1e-6,
          f"spanning from one start to the other end: {stretched[0]:.2f}-{stretched[1]:.2f}")
    settle(win)
    shot(win, "25m-merged")

    # Overlapping at a different pitch is two notes, not one.
    editor.set_melody(MidiOverlay([(1.0, 1.6, pitch), (1.4, 2.0, pitch + 5)]))
    settle(win)
    low = tuple(editor.melody.notes[0])
    x, y = note_centre(low)
    press(spec, x, y)
    motion(spec, x, y)           # a drag that changes nothing but re-commits
    press(spec, x, y, "release")
    settle(win)
    check(len(editor.melody) == 2,
          f"two pitches over one moment stay two notes: {len(editor.melody)}")
    check(sorted(round(n[2]) for n in editor.melody.notes) == [int(pitch), int(pitch) + 5],
          f"both pitches survive: {[n[2] for n in editor.melody.notes]}")

    # Notes merely touching are two notes, not one.
    editor.set_melody(MidiOverlay([(1.0, 1.5, pitch), (1.5, 2.0, pitch)]))
    settle(win)
    first = tuple(editor.melody.notes[0])
    x, y = note_centre(first)
    press(spec, x, y)
    motion(spec, x, y)           # put it back exactly where it was
    press(spec, x, y, "release")
    settle(win)
    check(len(editor.melody) == 2, "notes that only touch stay two")

    act(win, "clear-melody")
    doc.set_selection(2 * rate, 5 * rate)
    act(win, "detect-melody")
    settle(win)

    # --- and into the bin ------------------------------------------------
    doomed = max(editor.melody.notes, key=lambda n: n[1] - n[0])
    x, y = note_centre(doomed)
    count = len(editor.melody)
    press(spec, x, y)
    left, tt, tw, th = spec._trash_rect()
    check(spec._melody_drag is not None, "grabbed the one to throw away")
    check(not spec._over_trash(x, y), "not over the bin to start with")
    motion(spec, left + tw / 2, tt + th / 2)
    check(spec._over_trash(spec._melody_x, spec._melody_y), "now over the bin")
    settle(win)
    shot(win, "25k-over-the-bin")
    press(spec, left + tw / 2, tt + th / 2, "release")
    settle(win)
    check(len(editor.melody) == count - 1,
          f"the note was thrown away: {count} -> {len(editor.melody)}")
    check(spec._melody_drag is None, "and the drag is over")

    act(win, "clear-melody")
    settle(win)
    check(editor.melody is None and spec.melody is None, "Clear takes them off")
    check(not win.lookup_action("clear-melody").get_enabled(), "and greys itself")

    # Detecting with no selection reads the whole file.
    doc.clear_selection()
    act(win, "detect-melody")
    settle(win)
    whole = editor.melody
    check(whole is not None and len(whole) >= len(melody),
          f"the whole file gives at least as much: {len(whole)} vs {len(melody)}")
    act(win, "clear-melody")
    settle(win)


@step("25n-draw-notes")
def _(app, win):
    from fflewddur.core.util import A4_HZ, A4_MIDI
    from fflewddur.ui.spectrogram import DRAWN_SECONDS

    editor = win.current_editor
    spec = editor.spectrogram
    doc = editor.document
    rate = doc.samplerate
    editor.zoom_fit()
    if editor.melody is not None:
        act(win, "clear-melody")
    settle(win)

    check(win.lookup_action("draw-notes") is not None, "Draw Notes is in Inspect")
    check(not spec._drawing, "and starts off")

    top, height = spec.lane_geometry(1.0)
    y = spec._y_of(A4_HZ * 2.0 ** ((57 - A4_MIDI) / 12.0), top, height)  # A3
    x = spec.view.frame_to_x(1.0 * rate)

    # Off: clicking bare spectrogram selects, as always.
    press(spec, x, y)
    press(spec, x, y, "release")
    check(editor.melody is None, "with the mode off, clicking makes no note")

    act(win, "draw-notes")
    settle(win)
    check(spec._drawing, "the mode is on")

    # A plain click makes one note, of the default length, at that pitch.
    press(spec, x, y)
    press(spec, x, y, "release")
    settle(win)
    check(editor.melody is not None and len(editor.melody) == 1,
          f"a click drew a note: {editor.melody and len(editor.melody)}")
    drawn = tuple(editor.melody.notes[0])
    check(abs(drawn[0] - 1.0) < 0.05, f"where it was clicked: {drawn[0]:.2f} s")
    check(abs((drawn[1] - drawn[0]) - DRAWN_SECONDS) < 1e-6,
          f"the default length: {drawn[1] - drawn[0]:.2f} s")
    check(drawn[2] == 57.0, f"at the named pitch clicked on: {drawn[2]}")
    check(spec.melody is editor.melody, "canvas and tab agree")

    # Drawing on an existing note picks it up instead of stacking another.
    count = len(editor.melody)
    mid_x = spec.view.frame_to_x((drawn[0] + drawn[1]) / 2 * rate)
    press(spec, mid_x, y)
    check(spec._melody_drag is not None and spec._melody_drag[3] == "move",
          "clicking a note in draw mode still takes hold of it")
    press(spec, mid_x, y, "release")
    settle(win)
    check(len(editor.melody) == count, f"and drew nothing new: {len(editor.melody)}")

    # Drag while drawing to say how long.
    x2 = spec.view.frame_to_x(3.0 * rate)
    press(spec, x2, y)
    motion(spec, spec.view.frame_to_x(3.8 * rate), y)
    press(spec, spec.view.frame_to_x(3.8 * rate), y, "release")
    settle(win)
    longer = max(editor.melody.notes, key=lambda n: n[1] - n[0])
    check(abs((longer[1] - longer[0]) - 0.8) < 0.06,
          f"dragging sized it: {longer[1] - longer[0]:.2f} s, wanted 0.80")
    settle(win)
    shot(win, "25n-drawn-notes")

    # A drawn note that lands on an existing one merges with it.
    count = len(editor.melody)
    onto = spec.view.frame_to_x((longer[0] + 0.1) * rate)
    press(spec, onto, y)
    press(spec, onto, y, "release")
    settle(win)
    check(len(editor.melody) == count,
          f"drawn over a neighbour, they are one: {len(editor.melody)} vs {count}")

    # The two modes cannot both own the drag.
    act(win, "transpose-drag")
    settle(win)
    check(not spec._drawing, "turning on transpose-by-dragging lets go of drawing")
    check(not win.lookup_action("draw-notes").get_state().get_boolean(),
          "and the menu says so")
    act(win, "draw-notes")
    settle(win)
    check(not spec._transpose_mode, "and the other way round")
    act(win, "draw-notes")
    act(win, "clear-melody")
    settle(win)
    check(not spec._drawing and editor.melody is None, "tidied up")


def canvas_pixels(widget):
    """The widget drawn into an array, so a step can measure what it drew."""
    import numpy as np

    alloc = widget.get_allocation()
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, alloc.width, alloc.height)
    widget.draw(cairo.Context(surface))
    surface.flush()
    pixels = np.frombuffer(surface.get_data(), np.uint8)
    return pixels.reshape(alloc.height, surface.get_stride() // 4, 4)[:, : alloc.width]


@step("25n-dragged-note-name")
def _(app, win):
    import numpy as np
    from fflewddur.core.midi import MidiOverlay
    from fflewddur.core.util import A4_HZ, A4_MIDI
    import fflewddur.ui.spectrogram as SPEC

    editor = win.current_editor
    spec = editor.spectrogram
    doc = editor.document
    rate = doc.samplerate
    editor.zoom_fit()
    if editor.melody is not None:
        act(win, "clear-melody")
    if spec._drawing:
        act(win, "draw-notes")
    settle(win)

    editor.set_melody(MidiOverlay([(1.0, 2.0, 57.0)]))  # A3
    settle(win)

    top, height = spec.lane_geometry(1.0)

    def y_of(pitch):
        return spec._y_of(A4_HZ * 2.0 ** ((pitch - A4_MIDI) / 12.0), top, height)

    grab_x = spec.view.frame_to_x(1.5 * rate)
    press(spec, grab_x, y_of(57))
    check(spec._melody_drag is not None, "took hold of the note")

    # Up a fourth and along a little: the name has to follow the pitch the
    # note has snapped to, not the one it started on.
    drop_x = spec.view.frame_to_x(2.0 * rate)
    motion(spec, drop_x, y_of(62))
    settle(win)
    check(round(spec._dragged_note()[2]) == 62, f"dragged to {spec._dragged_note()[2]}")

    # What the name alone puts on the canvas: drawn with it and without it,
    # everything else identical.
    original = SPEC.SpectrogramView._draw_melody_name
    SPEC.SpectrogramView._draw_melody_name = lambda *args: None
    try:
        without = canvas_pixels(spec)
    finally:
        SPEC.SpectrogramView._draw_melody_name = original
    painted = canvas_pixels(spec)

    changed = np.any(painted != without, axis=2)
    check(changed.any(), "the name put something on the canvas")

    # It is drawn per lane, exactly as the ovals are, so measure it inside one
    # lane rather than across the whole tall canvas.
    lane = np.zeros(changed.shape, bool)
    lane[int(top) : int(top + height)] = True
    rows, columns = np.nonzero(changed & lane)
    check(rows.size > 0, "in this channel's lane")
    if rows.size:
        tall = rows.max() - rows.min() + 1
        wide = columns.max() - columns.min() + 1
        check(tall >= 0.6 * SPEC.MELODY_NAME_PX,
              f"and it is big: {tall} px for a {SPEC.MELODY_NAME_PX} px font")
        # Centred on the note, which the drag has moved to 1.5-2.5 s at D4.
        note = spec._dragged_note()
        want_x = spec.view.frame_to_x((note[0] + note[1]) / 2 * rate)
        want_y = y_of(note[2])
        check(abs((columns.min() + columns.max()) / 2 - want_x) <= 3,
              f"centred on the note in time: {(columns.min() + columns.max()) / 2:.0f}"
              f" vs {want_x:.0f}")
        check(abs((rows.min() + rows.max()) / 2 - want_y) <= 3,
              f"and on its pitch: {(rows.min() + rows.max()) / 2:.0f} vs {want_y:.0f}")
        print(f"    (name {wide}x{tall} px at the note's centre)")

    # One per lane: the note itself is drawn in every channel's lane, and the
    # name belongs to the note.
    lanes_with_name = sum(
        bool(changed[int(t) : int(t + h)].any())
        for t, h in (spec.lane_geometry(y) for y in (1.0, top + height + 1.0))
    )
    check(lanes_with_name == doc.n_channels,
          f"one name per lane: {lanes_with_name} of {doc.n_channels}")

    shot(win, "25n-dragged-note-name-mid-drag")
    print("shot 25n-dragged-note-name-mid-drag")

    press(spec, drop_x, y_of(62), "release")
    settle(win)
    check(spec._melody_drag is None, "the drag is over")
    check(round(editor.melody.notes[0][2]) == 62, "and the note landed on D4")

    # Nothing is written when nothing is being dragged.
    still = canvas_pixels(spec)
    SPEC.SpectrogramView._draw_melody_name = lambda *args: None
    try:
        nameless = canvas_pixels(spec)
    finally:
        SPEC.SpectrogramView._draw_melody_name = original
    check(np.array_equal(still, nameless),
          "with no drag in progress the name is not drawn at all")


@step("25n-split-a-note")
def _(app, win):
    from fflewddur.core.midi import MidiOverlay
    from fflewddur.core.util import A4_HZ, A4_MIDI
    from fflewddur.dsp.melody import SPLIT_GAP, SPLIT_MARGIN

    editor = win.current_editor
    spec = editor.spectrogram
    doc = editor.document
    rate = doc.samplerate
    editor.zoom_fit()
    if editor.melody is not None:
        act(win, "clear-melody")
    if spec._drawing:
        act(win, "draw-notes")
    settle(win)

    # A3 is one of the steady tones in the right channel, so there is real
    # sound under this note for the search to read.  Where the split lands is
    # the unit tests' business, against audio with a dip put where it is
    # known; here it is the gesture and its arithmetic that are being checked.
    begins, ends, pitch = 1.0, 4.0, 57.0
    editor.set_melody(MidiOverlay([(begins, ends, pitch)]))
    settle(win)

    top, height = spec.lane_geometry(1.0)
    y = spec._y_of(A4_HZ * 2.0 ** ((pitch - A4_MIDI) / 12.0), top, height)
    middle_x = spec.view.frame_to_x((begins + ends) / 2 * rate)

    check(double_click(spec, middle_x, y), "the double-click was taken")
    settle(win)
    check(len(editor.melody) == 2, f"one note became two: {len(editor.melody)}")
    check(spec.melody is editor.melody, "and the tab heard about it")
    check(spec._melody_drag is None,
          "the drag the second press started was let go of")

    first, second = editor.melody.notes
    length = ends - begins
    check(first[0] == begins and second[1] == ends,
          f"between them they still reach the old ends: {first[0]} to {second[1]}")
    check(first[2] == pitch and second[2] == pitch,
          f"both keep the pitch: {first[2]}, {second[2]}")

    gap = second[0] - first[1]
    check(abs(gap - SPLIT_GAP * length) < 1e-9,
          f"a gap of {gap:.3f} s, wanted {SPLIT_GAP * length:.3f}")
    at = 0.5 * (first[1] + second[0])
    inset = SPLIT_MARGIN * length
    check(begins + inset <= at <= ends - inset,
          f"the split at {at:.2f} s is inside the note's middle four fifths")
    check(first[1] > first[0] and second[1] > second[0],
          f"and neither half was eaten by it: {first}, {second}")
    print(f"    (split at {at:.2f} s of {begins}-{ends}, gap {gap:.3f} s)")

    # Each half is a note like any other, so it splits again.
    half_x = spec.view.frame_to_x((first[0] + first[1]) / 2 * rate)
    double_click(spec, half_x, y)
    settle(win)
    check(len(editor.melody) == 3, f"a half splits again: {len(editor.melody)}")
    check(all(n[2] == pitch for n in editor.melody.notes), "all still A3")
    starts = [n[0] for n in editor.melody.notes]
    check(starts == sorted(starts), f"and they stay in order: {starts}")

    # Bare spectrogram has nothing to divide: the click falls through to the
    # selection, as a click on bare spectrogram always does.
    count = len(editor.melody)
    empty_x = spec.view.frame_to_x(5.5 * rate)
    double_click(spec, empty_x, y)
    settle(win)
    check(len(editor.melody) == count,
          f"double-clicking nothing splits nothing: {len(editor.melody)}")

    # Still just a note: it can be dragged and binned as before.
    note = editor.melody.notes[0]
    body_x = spec.view.frame_to_x((note[0] + note[1]) / 2 * rate)
    press(spec, body_x, y)
    check(spec._melody_drag is not None and spec._melody_drag[3] == "move",
          "a single click still takes hold of a half")
    press(spec, body_x, y, "release")
    settle(win)
    check(len(editor.melody) == count, "and lets go without changing anything")


@step("25n-export-lilypond")
def _(app, win):
    import fflewddur.ui.dialogs as dialogs
    from fflewddur.core.midi import MidiOverlay

    editor = win.current_editor
    if editor.melody is not None:
        act(win, "clear-melody")
    settle(win)
    check(not win.lookup_action("export-lilypond").get_enabled(),
          "Export LilyPond is greyed with no notes to write")

    # Quarters at 0.5 s, one half note, a rest, all in the bass.
    editor.set_melody(MidiOverlay([
        (0.0, 0.50, 45.0), (0.5, 1.00, 47.0), (1.0, 1.50, 48.0),
        (1.5, 2.50, 50.0), (3.0, 3.50, 48.0),
    ]))
    settle(win)
    check(win.lookup_action("export-lilypond").get_enabled(), "and live once there are")

    written = SCRATCH / "exported.ly"
    if written.exists():
        written.unlink()
    original = dialogs.choose_lilypond_path
    dialogs.choose_lilypond_path = lambda parent, document: written
    try:
        act(win, "export-lilypond")
        settle(win)
    finally:
        dialogs.choose_lilypond_path = original

    check(written.exists(), "it wrote the file")
    score = written.read_text()
    check(score.startswith("\\version"), "which starts like a LilyPond file")
    check("a,4 b,4 c4 d2" in score, f"with the tune in it:\n{score}")
    check("r4" in score, "and a rest where the silence was")
    check("\\clef bass" in score, "in the clef the tune sits in")
    check("\\tempo 4 = 120" in score, "with the quarter note it found")
    check("\\score {" in score and score.rstrip().endswith("}"),
          "and a complete score block")

    # A refused dialog writes nothing.
    gone = SCRATCH / "not-written.ly"
    dialogs.choose_lilypond_path = lambda parent, document: None
    try:
        act(win, "export-lilypond")
        settle(win)
    finally:
        dialogs.choose_lilypond_path = original
    check(not gone.exists(), "cancelling the dialog writes nothing")

    act(win, "clear-melody")
    settle(win)
    check(not win.lookup_action("export-lilypond").get_enabled(), "greyed again")


@step("25o-play-notes")
def _(app, win):
    import numpy as np
    from fflewddur.core.midi import MidiOverlay

    editor = win.current_editor
    doc = editor.document
    rate = doc.samplerate
    if editor.melody is not None:
        act(win, "clear-melody")
    doc.clear_selection()
    settle(win)

    def play_notes_from():
        """Where Play Notes starts, in seconds."""
        act(win, "play-notes")
        settle(win)
        where = win.playback.position / rate
        return where

    check(not win.lookup_action("play-notes").get_enabled(),
          "Play Notes is greyed with no notes to play")

    editor.set_melody(MidiOverlay([(1.0, 1.5, 57.0), (2.0, 2.6, 64.0)]))
    settle(win)
    check(win.lookup_action("play-notes").get_enabled(), "and live once there are")

    # With nothing selected it starts at the cursor, like ordinary playback.
    doc.cursor = 0
    where = play_notes_from()
    check(win.playback.is_playing, "it plays")
    check(win.playback.document is doc,
          "against the document, so the playhead belongs to this tab")
    check(abs(where) < 0.2, f"from the cursor at the top: {where:.2f} s")

    # What is being played is tones, not the recording, and they sit at the
    # times the notes do rather than being bunched up at the start.
    played = win.playback._audio
    check(played is not doc.samples, "the audio is a rendering, not the file")
    check(played.shape[1] == doc.n_channels, "with the right channel count")
    check(np.abs(played[: int(0.9 * rate)]).max() < 1e-6,
          "silent up to the first note, so the notes keep their own timing")
    body = played[int(1.1 * rate) : int(1.4 * rate), 0]
    spectrum = np.abs(np.fft.rfft(body * np.hanning(len(body))))
    peak = float(np.fft.rfftfreq(len(body), 1 / rate)[np.argmax(spectrum)])
    check(abs(peak - 220.0) < 8, f"the first note sounds at A3: {peak:.0f} Hz")

    act(win, "stop")
    settle(win)
    check(not win.playback.is_playing, "and Stop stops it")

    # A cursor part-way along picks the tune up from there.
    doc.cursor = int(1.8 * rate)
    where = play_notes_from()
    check(abs(where - 1.8) < 0.2, f"picked up mid-tune: {where:.2f} s")
    act(win, "stop")

    # Past the last note there is nothing left to hear, so play them all --
    # the same courtesy Play does at the end of the file.
    doc.cursor = int(5.0 * rate)
    where = play_notes_from()
    check(abs(where - 1.0) < 0.2,
          f"back to the first note from past the last: {where:.2f} s")
    act(win, "stop")

    # A selection wins over the cursor, again as with ordinary playback.
    doc.cursor = 0
    doc.set_selection(int(2.0 * rate), int(2.6 * rate))
    settle(win)
    where = play_notes_from()
    check(abs(where - 2.0) < 0.2, f"playing the selection: {where:.2f} s")
    check(win.playback._end <= int(2.6 * rate) + 1, "and stopping at its end")
    act(win, "stop")

    # ...unless the cursor is inside it, which is where Pause leaves it.
    doc.set_selection(int(1.0 * rate), int(2.6 * rate))
    doc.cursor = int(2.0 * rate)
    settle(win)
    where = play_notes_from()
    check(abs(where - 2.0) < 0.2,
          f"resuming from the cursor within the selection: {where:.2f} s")
    act(win, "stop")

    # Pause during Play Notes leaves the cursor under the playhead, so
    # Play Notes again carries on rather than starting over.
    doc.clear_selection()
    doc.cursor = int(1.2 * rate)
    act(win, "play-notes")
    settle(win)
    act(win, "pause")
    settle(win)
    paused = doc.cursor
    check(paused >= int(1.2 * rate), f"Pause left the cursor at {paused / rate:.2f} s")
    where = play_notes_from()
    check(abs(where - paused / rate) < 0.2, f"and it carried on: {where:.2f} s")
    act(win, "stop")

    # Ordinary playback still plays the recording.
    doc.clear_selection()
    doc.cursor = 0
    act(win, "play")
    settle(win)
    check(win.playback._audio is doc.samples, "Play still plays the audio itself")
    act(win, "stop")
    act(win, "clear-melody")
    settle(win)
    check(not win.lookup_action("play-notes").get_enabled(), "greyed again")


def menu_labels(model, path=()):
    """Every (path, label) in a menu model, sections flattened into their menu."""
    from gi.repository import Gio

    found = []
    for index in range(model.get_n_items()):
        label = model.get_item_attribute_value(index, "label", None)
        text = label.get_string() if label is not None else None
        section = model.get_item_link(index, Gio.MENU_LINK_SECTION)
        submenu = model.get_item_link(index, Gio.MENU_LINK_SUBMENU)
        if section is not None:
            found += menu_labels(section, path)
        elif submenu is not None:
            found += menu_labels(submenu, path + (text,))
        elif text is not None:
            found.append((path, text))
    return found


@step("25p-notes-saved-and-read-back")
def _(app, win):
    import json
    import fflewddur.ui.dialogs as dialogs
    from fflewddur.core.midi import MidiOverlay

    editor = win.current_editor
    if editor.melody is not None:
        act(win, "clear-melody")
    settle(win)
    check(not win.lookup_action("export-notes").get_enabled(),
          "Export Notes is greyed with no notes to write")
    check(win.lookup_action("import-notes").get_enabled(),
          "but Import Notes is live, being one of the ways notes get there")

    # Both live in the File menu, with first-letter mnemonics nothing else in
    # that menu has claimed.
    in_file = [text for path, text in menu_labels(MENUS.build_menubar())
               if path == ("_File",)]
    check("_Import Notes…" in in_file and "_Export Notes…" in in_file,
          f"both sit in the File menu: {in_file}")
    keys = [text[text.index("_") + 1].lower() for text in in_file if "_" in text]
    check(len(keys) == len(set(keys)), f"File's mnemonics are still unique: {keys}")

    tune = [(0.25, 0.75, 57.0), (1.0, 1.6, 64.0), (2.0, 2.5, 69.0)]
    editor.set_melody(MidiOverlay(tune))
    settle(win)
    check(win.lookup_action("export-notes").get_enabled(), "and live once there are")

    written = SCRATCH / "exported.notes.json"
    if written.exists():
        written.unlink()
    original_save = dialogs.choose_notes_save_path
    dialogs.choose_notes_save_path = lambda parent, document: written
    try:
        act(win, "export-notes")
        settle(win)
    finally:
        dialogs.choose_notes_save_path = original_save

    check(written.exists(), "it wrote the file")
    saved = json.loads(written.read_text())
    check(saved.get("format") == "fflewddur-notes", f"stamped: {saved.get('format')}")
    check(len(saved.get("notes", [])) == len(tune),
          f"with all {len(tune)} notes: {saved.get('notes')}")
    check(saved["notes"][0] == {"start": 0.25, "end": 0.75, "pitch": 57},
          f"spelled out as start, end and pitch: {saved['notes'][0]}")
    check(str(win.current_editor.document.name) in str(saved.get("source", "")),
          f"naming the audio they came off: {saved.get('source')!r}")

    # Now throw them away and read the file: what comes back is what was drawn.
    act(win, "clear-melody")
    settle(win)
    check(editor.melody is None, "notes cleared")

    original_open = dialogs.choose_notes_open_path
    dialogs.choose_notes_open_path = lambda parent: written
    try:
        act(win, "import-notes")
        settle(win)
    finally:
        dialogs.choose_notes_open_path = original_open

    check(editor.melody is not None and len(editor.melody) == len(tune),
          f"reading it back restored {len(tune)} notes")
    if editor.melody is not None and len(editor.melody) == len(tune):
        worst = max(abs(a - b) for note, want in zip(editor.melody.notes, tune)
                    for a, b in zip(note, want))
        check(worst < 1e-6, f"unchanged to the microsecond: off by {worst}")
    check(editor.spectrogram.melody is editor.melody,
          "and the canvas is drawing them")
    check(win.lookup_action("play-notes").get_enabled()
          and win.lookup_action("export-lilypond").get_enabled(),
          "so they can be played and turned into a score like any others")

    # Rubbish is refused, and what is on screen is left alone.
    bad = SCRATCH / "not-notes.json"
    bad.write_text("{ this is not notes at all")
    complaints = []
    original_error = dialogs.show_error
    dialogs.choose_notes_open_path = lambda parent: bad
    dialogs.show_error = lambda parent, primary, secondary="": complaints.append(primary)
    try:
        act(win, "import-notes")
        settle(win)
    finally:
        dialogs.choose_notes_open_path = original_open
        dialogs.show_error = original_error
    check(complaints, f"a file that is not notes says so: {complaints}")
    check(editor.melody is not None and len(editor.melody) == len(tune),
          "and leaves the notes that were already there")

    # A refused chooser writes nothing and changes nothing.
    gone = SCRATCH / "not-written.notes.json"
    dialogs.choose_notes_save_path = lambda parent, document: None
    dialogs.choose_notes_open_path = lambda parent: None
    try:
        act(win, "export-notes")
        act(win, "import-notes")
        settle(win)
    finally:
        dialogs.choose_notes_save_path = original_save
        dialogs.choose_notes_open_path = original_open
    check(not gone.exists(), "cancelling Export writes nothing")
    check(editor.melody is not None and len(editor.melody) == len(tune),
          "and cancelling Import keeps the notes")

    act(win, "clear-melody")
    settle(win)
    check(not win.lookup_action("export-notes").get_enabled(), "greyed again")

    # Read them once more and leave them up, so this step's screenshot shows
    # notes that came off disk rather than an empty lane.
    dialogs.choose_notes_open_path = lambda parent: written
    try:
        act(win, "import-notes")
        settle(win)
    finally:
        dialogs.choose_notes_open_path = original_open
    check(editor.melody is not None and len(editor.melody) == len(tune),
          "and they can be read again")


@step("25q-sharps-or-flats")
def _(app, win):
    from gi.repository import GLib
    import fflewddur.ui.dialogs as dialogs
    from fflewddur.core.midi import MidiOverlay
    from fflewddur.core.util import A4_HZ, A4_MIDI

    editor = win.current_editor
    spec = editor.spectrogram
    doc = editor.document
    rate = doc.samplerate
    editor.zoom_fit()
    if editor.melody is not None:
        act(win, "clear-melody")
    settle(win)

    action = win.lookup_action("flat-names")
    check(action is not None, "View ▸ Flat Note Names is an action")
    check(not action.get_state().get_boolean(), "off — sharps — to begin with")

    # The readout over a black note.
    black = A4_HZ * 2.0 ** ((70 - A4_MIDI) / 12.0)  # A#4 / Bb4
    top, height = spec.lane_geometry(1.0)
    y = spec._y_of(black, top, height)
    x = spec.view.frame_to_x(2.0 * rate)
    motion(spec, x, y)
    settle(win)
    sharp_readout = editor.cursor_label.get_text()
    check("A#4" in sharp_readout, f"the readout names it A#4: {sharp_readout!r}")

    # ...and the name written across a note while it is dragged.
    editor.set_melody(MidiOverlay([(1.0, 2.0, 70.0)]))
    settle(win)
    press(spec, spec.view.frame_to_x(1.5 * rate), y)
    check(spec._melody_drag is not None, "took hold of the note")
    # Spy on the name the canvas actually writes, rather than trusting the
    # flag: the flag is what is being wired up.
    names = []
    original_name = type(spec)._draw_melody_name

    def spy(self, cr, number, nx, ny):
        from fflewddur.core.util import note_name
        names.append(note_name(int(round(number)), self._use_flats))
        return original_name(self, cr, number, nx, ny)

    type(spec)._draw_melody_name = spy
    try:
        settle(win)
        shot(win, "25q-sharps")
        check(names and names[0] == "A#4", f"the dragged note says A#4: {names}")

        # Switch to flats: everything that names a black note follows.
        names.clear()
        act(win, "flat-names")
        settle(win)
        check(action.get_state().get_boolean(), "the action took it")
        check(spec._use_flats and editor.use_flats, "and it reached the tab")
        check(names and names[0] == "Bb4", f"the dragged note now says Bb4: {names}")
    finally:
        type(spec)._draw_melody_name = original_name
    press(spec, spec.view.frame_to_x(1.5 * rate), y, "release")
    settle(win)

    # Clear of the note this time: hovering a note takes the pointer as aimed
    # at the note and leaves the readout where it was.
    empty_x = spec.view.frame_to_x(3.5 * rate)
    motion(spec, empty_x, y)
    settle(win)
    flat_readout = editor.cursor_label.get_text()
    check("Bb4" in flat_readout, f"and so does the readout: {flat_readout!r}")

    # A LilyPond export written now spells them the same way.
    written = SCRATCH / "flats.ly"
    if written.exists():
        written.unlink()
    original_path = dialogs.choose_lilypond_path
    dialogs.choose_lilypond_path = lambda parent, document: written
    try:
        act(win, "export-lilypond")
        settle(win)
    finally:
        dialogs.choose_lilypond_path = original_path
    score = written.read_text() if written.exists() else ""
    check("bes" in score and "ais" not in score,
          f"the score agrees with the screen:\n{score}")

    # A new tab opens with the same choice, as the waveform toggle does.
    app.activate_action("new", None)
    settle(win)
    check(win.current_editor.use_flats, "a new tab inherits the spelling")
    win.close_editor(win.current_editor, force=True)
    settle(win)

    win.change_action_state("flat-names", GLib.Variant("b", False))
    act(win, "clear-melody")
    settle(win)
    check(not win.current_editor.use_flats, "put back for the steps after this")


@step("26-waveform-off")
def _(app, win):
    act(win, "show-waveform")
    settle(win)
    editor = win.current_editor
    check(not editor.waveform_visible, "waveform hidden again")
    check(editor.spectrogram.get_visible(), "spectrogram still there")


@step("27-new-tab-inherits")
def _(app, win):
    act(win, "show-waveform")
    app.activate_action("new", None)
    settle(win)
    check(win.notebook.get_n_pages() == 2, "two tabs open")
    check(win.current_editor.waveform_visible, "new tab opened with the waveform")


def on_activate(app):
    GLib.timeout_add(400, run_steps, app)


import threading
app = FflewddurApplication()
app.connect("activate", on_activate)
code = app.run([])
print("threads at exit:", [t.name for t in threading.enumerate()])
print("exit", code, "| errors:", errors or "none")
sys.exit(1 if errors else 0)
