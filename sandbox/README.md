# Fflewddur

A GTK audio editor in Python, with the audio work done in numpy.

Named for Fflewddur Fflam, the bard of Prydain whose harp strings snapped
whenever he stretched the truth — and for the FFT, which it now leans on: the
spectrogram is what you get when you open a file, and the waveform is the
optional second opinion.

This is the framework, not the finished app: the shell, the document model, the
two canvases and the edit/undo machinery are real and working; the effects are
deliberate placeholders.

## Running

```sh
pip install -r requirements.txt
python3 -m fflewddur [files...]
```

`sounddevice` is optional. Without it (or without an audio device) the app runs
on a silent playback backend — the playhead moves in real time, you just don't
hear anything. Nothing in the window says so; Help ▸ System Information says
which backend is live and why. `scipy` is optional
too: its FFT is several times faster than numpy's, so the spectrogram finishes
analysing sooner.

## What works

- Single window: menu bar, toolbar, one tab per open file. Each tab ends in
  one row of readouts — format, selection, pointer — and, when an overlay is
  loaded, its controls.
- Spectrogram — the main view, always on. Log frequency, one lane per channel,
  scrolling vertically rather than squashing the scale.
- Band of interest — two handles on the frequency axis (125 Hz and 1 kHz to
  begin with). Between them the axis runs at twice the base density, 96 rows
  per octave; outside, at half, 24. Drag a handle and only the handle moves;
  let go and the file is re-analysed against the new axis.
- Inside the band the axis is labelled by ear: the naturals, C3 to B5 and so
  on, with a line across the image at every C. Outside it stays in kHz.
- MIDI overlay (File ▸ Open MIDI Overlay…, Ctrl+M, or the button beside Save) —
  the notes of a MIDI file drawn over the analysis as translucent bars, each a
  quarter tone thick, so they magnify with the band of interest. The tab's
  bottom row names the file and offers snap, show/hide and close.
- Lining the overlay up: take hold of any note bar and drag sideways. The notes
  follow the pointer at a lower opacity, so you can see what is underneath
  while you aim; letting go commits, and the offset is shown beside the name.
- Snap: select the passage to fit and press Snap, which searches for the offset
  where the notes cover the most energy and the least silence. It looks only
  inside the selection — with nothing selected the button is greyed — and will
  not move the overlay by more than one quarter note at the file's opening
  tempo, since a better-looking fit a whole beat away is usually the wrong beat.
- Waveform (View ▸ Show Waveform, Ctrl+Shift+W, off by default) — a strip above
  the spectrogram on a drag-to-resize split: one lane per channel, min/max
  envelope, per-sample view when you zoom past 1:1, clipping markers. Both
  canvases share one time axis, one selection and one playhead.
- Mouse: drag to select, drag a selection edge to adjust it, shift-click to
  extend, wheel to scroll, ctrl-wheel to zoom at the pointer, auto-scroll when
  you drag past the edge.
- Transport: rewind / play / pause / stop on the toolbar; space plays and
  stops, `p` pauses, Home and End jump to either end. Pause leaves the cursor
  under the playhead, so play carries on from there; stop leaves the cursor
  alone, so play repeats what you just heard.
- Editing: cut / copy / delete / trim / insert silence, all undoable.
- Two pastes. **Paste: Replace** (Ctrl+V) swaps the clipboard in for the
  selection, or drops it in at the cursor. **Paste: Combine** (Ctrl+Shift+V)
  adds it to what is already there from the selection start, so both are
  audible; the file grows if the clipboard runs past the end, and sums are
  left unlimited, so two loud things clip and Normalize is the cure.
- Effects menu: gain, normalize, fades, reverse, invert, DC removal, silence.
- Open and save anything libsndfile handles; dirty-state tracking and
  save-before-close prompts.
- Help ▸ System Information: the backend actually in use and why, the output
  devices seen, library versions, and the toolkit — with a Copy button, for
  when "it plays nothing" needs a bug report.

## Layout

```
fflewddur/
  app.py            Gtk.Application: window, playback engine, clipboard
  diagnostics.py    the System Information report
  core/             no GTK below this line, except GObject signals
    document.py     AudioDocument — buffer, selection, cursor, undo stack
    undo.py         ReplaceRegion, the one primitive every edit is built from
    peaks.py        multi-resolution min/max pyramid for drawing
    audio_io.py     libsndfile load/save
    midi.py         Standard MIDI files, reduced to notes on a timeline
    playback.py     engine interface + sounddevice and silent backends
    clipboard.py    the audio clipboard
  dsp/
    effects.py      effects + the registry the Effects menu is built from
    spectrogram.py  decimation pyramid + constant-Q analysis, pure numpy
    align.py        fitting a MIDI overlay to the analysis by shifting it
  ui/
    window.py       menu bar, toolbar, notebook, actions
    editor_view.py  one tab: ruler + canvases + scrollbar + the info row
    canvas.py       TimelineCanvas — the time axis both canvases share
    spectrogram.py  log-frequency lanes, always shown
    waveform.py     amplitude lanes, optional
    colormap.py     intensity -> pixels
    ruler.py        time ruler
    viewstate.py    shared zoom/scroll mapping between frames and pixels
    menus.py        menu model, toolbar layout, accelerators
    icons.py        icons no theme ships, drawn over themed ones
    theme.py        every colour literal
```

Two ideas hold the rest together:

**Every edit is a `ReplaceRegion`.** Swap frames `[start, end)` for a new array,
remember what was there. Cut, paste, delete, trim, insert and every in-place
effect are special cases, so undo/redo works for a feature the moment you add
it. Effects are pure `(samples, samplerate) -> samples` functions and never
touch the document.

**Drawing reads the peak pyramid, not the buffer.** `peaks.py` keeps min/max
decimations at 256× steps, so a redraw costs about one pixel column of work per
pixel column drawn regardless of file length.

**Both canvases are one `TimelineCanvas`.** Selection dragging, zoom, scroll,
the cursor and the playhead live in `ui/canvas.py`; a view supplies
`natural_lane_height` and `draw_lane` and gets all of it. The spectrogram is
the same idea as the peak pyramid applied to frequency: `dsp/spectrogram.py`
decimates the rate by two repeatedly so one 1024-point FFT resolves every row,
instead of one huge FFT that is wrong at both ends.

**The frequency axis is a `FrequencyScale`, not a constant.** Rows per octave
change at the edges of the band of interest, so the mapping is piecewise
linear in log frequency — invertible in closed form, and the only place that
knows the axis is not uniform. Everything downstream works from `row_freqs`
and `row_edges`. Moving the band costs a re-analysis but no extra FFTs: the
STFT per pyramid level is unchanged and only the reduction into rows differs,
so the dense band is paid for out of the thinner rows elsewhere.

**No FFT runs to scroll.** `SpectrogramCache` analyses the whole document once
— when a tab is first looked at, and again after each edit — at the finest time
resolution the display can use, storing intensity as one byte per row per
column. Scrolling and zooming reduce that array; only the audio changing
rebuilds it. Analysing takes seconds on a long file, so it runs on a worker
thread and the lane shows its progress. The cost is memory: about 33 MB for
five minutes of stereo, and past `MAX_CACHE_BYTES` the time grid coarsens by
powers of two rather than the allocation growing.

## Adding things

- **An effect**: write the function in `dsp/effects.py` and add an `Effect(...)`
  to `EFFECTS`. The menu item, the action and undo all follow.
- **A menu item or toolbar button**: add the action in `window.py`
  (`_create_actions`) and reference its name in `ui/menus.py`. Menu and toolbar
  share the action, so enabled state stays in sync in one place —
  `_update_actions`. A button needing an icon the theme lacks goes in
  `ui/icons.py`, which draws a badge over a themed one and is used by name
  like any other icon.

## Known placeholders

- Effects have fixed parameters and no dialog or preview (`Effect.has_settings`
  is the hook for that).
- Paste between different sample rates doesn't resample; it puts up a
  warning dialog and pastes anyway, at the wrong pitch.
- Peaks rebuild in full after an edit — O(n), noticeable on very long files.
  The spectrogram cache is rebuilt in full too: a one-sample change re-analyses
  the document (about 5 s for five minutes of stereo, on a worker thread).
  Neither is incremental, and the spectrogram's ought to be.
- The spectrogram is display-only: no spectral selection, no spectral editing,
  and no control over the dB floor or the colour map.
- No multi-track, no channel-selective editing.

## Tests

```sh
python3 tests/test_core.py          # document, undo, peaks, file I/O
python3 tests/test_spectrogram.py   # decimation pyramid and analysis
python3 tests/test_midi.py          # the MIDI reader
python3 tests/test_align.py         # auto-snap, on synthesised performances
python3 tests/test_diagnostics.py   # the report, and why playback fell back
# or: pytest tests/
```

`test_midi.py` builds its files byte by byte, and cross-checks the reader
against `mido` when `mido` happens to be installed — it is not a dependency,
and the check quietly skips when it is absent.

Core logic is testable without a display. The GTK layer was exercised headlessly
through `broadwayd` by driving the actions and rendering the window to PNG,
which is worth repeating for UI changes:

```sh
broadwayd :5 &
GDK_BACKEND=broadway BROADWAY_DISPLAY=:5 python3 -m fflewddur file.wav
```
