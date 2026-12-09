# Fflewddur

A GTK audio editor in Python, with the audio work done in numpy.

Named for Fflewddur Fflam, the bard of Prydain — and for the FFT, which it
leans on: the spectrogram is what you get when you open a file, and the
waveform is the optional second opinion.

## Running

```sh
pip install -r requirements.txt
python3 -m fflewddur [files...]
```

Or build and install a Debian package:

```sh
packaging/build-deb.sh              # leaves dist/fflewddur_0.1.0-1_all.deb
sudo apt install ./dist/fflewddur_0.1.0-1_all.deb
```

Reading MP3 needs libsndfile 1.1 or newer (bookworm has 1.2; Ubuntu 22.04 has
1.0.31 and will not). That is a libsndfile feature rather than a `soundfile`
one, so it is not expressed as a package version — MP3s just refuse to open,
and nothing else is affected.

That pulls in GTK, numpy and soundfile from the distro, installs a launcher,
a desktop entry and a man page, and byte-compiles the package on install.
Note that Debian has no `sounddevice` package, so an installed Fflewddur is
silent until you `apt install libportaudio2 && pip install --user
sounddevice`. Everything else works without it.

`sounddevice` is optional and is not in Debian; `pip install sounddevice`
after `apt install libportaudio2`. Without it (or without an audio device) the app runs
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
- The axis carries a name and a number the whole way up. One ladder of round
  numbers runs down the far left for the whole height — the octaves of 1 Hz,
  each with a line across the image — and the notes are read against it. Every
  line is a doubling of the one below, so the ladder is the same wherever you
  put the band, and it is labelled by what it means rather than to the digit:
  2¹⁰ Hz reads `1 kHz`, not `1.02 kHz`. Inside the band there is room for
  every natural. Outside there is room for one note an octave, and that is the
  A: `32 Hz`, `A0`, `64 Hz`, `A1`, … `16 kHz`, `A9`. Names and numbers all
  begin at the same left margin, so the axis has one straight edge.

  Those numbers own every horizontal rule on the picture; a note gets a tick
  at the margin and nothing more. There is no room for a second ladder of
  rules: a power of two is 38 cents from the nearest C and 262 cents from the
  nearest A, which outside the band is under a pixel and five pixels
  respectively, so a line per note would either double every rule or fringe
  it. One rule an octave is also all the picture can carry before the grid
  starts competing with what is drawn on it.

  A rather than C outside for the same arithmetic read the other way. A
  frequency is printed above its own line and a note below its own, so at five
  pixels apart the two labels clear each other and can share the margin; at
  one pixel they could not.

  Inside the band they cannot all clear each other — a natural every 8 px
  against a number every 96 means something is always in the way, and a power
  of two lands three pixels under a C — so once an octave a name and a number
  print over one another. That is accepted rather than fixed: a second column
  would straighten out a handful of collisions at the cost of the straight
  edge, which is the worse trade. The names are drawn last and in the brighter
  colour, so where they do collide it is the note that stays readable.

  A rather than C because of where it falls. Every octave of 1 kHz is 221
  cents above the A below it — four pixels of the 24 an octave gets out
  there — and a frequency is printed above its own line while a note is
  printed below its own, so the two clear each other and can share the margin.
  C sits 79 cents from those same lines, under two pixels, and cannot. The
  frequencies keep the gridline; an A gets a tick at the margin instead,
  since a second ladder of full-width rules four pixels off the first reads
  as a stripe rather than a grid.
- MIDI overlay (File ▸ Open MIDI Overlay…, Ctrl+M, or the button beside Save) —
  the notes of a MIDI file drawn over the analysis as translucent bars, each a
  quarter tone thick, so they magnify with the band of interest. The tab's
  bottom row names the file and offers snap, show/hide and close.
- Inspect ▸ Detect Melody (Ctrl+D) — in each 20 ms slice, one row inside the
  band of interest is taken as the note being played, rounded to the nearest
  named pitch, and runs of one pitch are joined into a single note. Not simply
  the loudest row: a sung note often has more energy in its second harmonic
  than its first, so each row is judged on its level, plus how much of its own
  harmonic series sits above it, minus how much it looks like somebody else's
  overtone. Both adjustments are capped, so a row that is much louder still
  wins — a fundamental up to about 18 dB under its own second harmonic is
  recovered, and past that the loud partial is, honestly, what is there.
  Nothing is rounded to a name until the note is over. Vibrato is routinely
  wide enough to cross the line between two names, and a singer does not sit
  exactly on one, so rounding slice by slice turned a held note into twenty
  staccato ones. Instead the pitch track is smoothed over 0.12 s, and a note
  runs until the pitch leaves *its own* centre — not the nearest name — by
  more than two thirds of a semitone and stays away. A voice sitting squarely
  on the line is always near its own centre, so there is no boundary left to
  flicker across. The name then comes from the average of the note's slices,
  trimmed of outliers: vibrato dwells at its extremes, so the track is two
  humps with a hollow between, and a median would land on whichever hump won
  rather than in the middle where the note is.
- Inspect ▸ Export LilyPond… — the detected notes as a score, greyed until
  there are some. Nothing detects a beat, so the commonest time from one
  note's start to the next is taken to be a quarter — a tune is mostly made
  of its ordinary note, and where notes start is steadier than how long they
  last, which staccato, breaths and detection's trimming all shorten — and
  every length is then rounded to the note values a score really uses: the
  powers of two and their dotted forms, nothing divided by three. Rounded by
  ratio rather than by difference, since being an eighth out matters to a
  sixteenth and not to a whole note. Gaps become rests, except gaps too small
  to have been meant, and a note too long to spell is written tied. A dotted
  note followed by a rest a third its length — a dotted quarter and an
  eighth rest — is written as the one longer note, a half: that is a breath
  taken out of the end of the note, not a rhythm. The file
  names the tempo it inferred, carries a treble or bass clef to suit the
  range, and leaves bar lines wherever 4/4 puts them, since no meter was
  detected. Accidentals follow View ▸ Flat Note Names, since the question a
  score asks is the one that menu item answers.
- Detected notes can be corrected by hand. Drag the middle of one and it
  follows the pointer, its pitch snapping to named ones, with the name it has
  snapped to written big and translucent across the middle of it — a note is
  four pixels tall and the frequency axis is a long way to the left, so the
  readout goes where the eye already is. A bin appears at the
  top of the view, and dropping a note in it throws it away. Drag either end
  and only that end moves, so a note can be lengthened or shortened without
  changing its pitch. The pointer says which is on offer — a resize arrow over
  an edge, a hand over the middle. Drag two notes of the same pitch into each
  other, by either route, and they become one — that is how you say "those
  were really one note". Different pitches over the same moment are two things
  observed and stay two; notes that merely touch stay two as well. Detection is a guess, and this is
  how you disagree with it.
- Double-click a note to split it in two — the way to say "that was really two
  notes", and the opposite of dragging two together. Detection joins a run of
  one pitch unless the sound fades and comes back, so a pitch rearticulated
  without much of a dip arrives as one long note. Where it comes apart is the
  recording's business rather than the pointer's: the spectrogram is read
  between a tenth and nine tenths of the way through the note and within fifty
  cents of its own pitch, and the quietest moment in there is the split. The
  margin keeps it off the note's own attack and release, which are quiet for
  reasons that are not a division; the fifty cents keeps a neighbouring
  semitone's dips out of it. Equally quiet moments — common, since the cache
  stores levels as bytes and a steady note ties everywhere — resolve to the
  one nearest the middle, so a featureless note gives halves of a size. The
  two halves keep the pitch and are parted by a sixteenth of the original
  note's length, half of it taken from either side of the split: two notes
  rearticulated are two notes, and the silence between them is what gave the
  division away. The gap cannot reach either end, since the split is at least
  a tenth in and the gap reaches half as far.
- Inspect ▸ Draw Notes (Ctrl+Shift+D) — while it is on, clicking bare
  spectrogram puts a note there at the named pitch you clicked, a quarter of a
  second long; drag instead and it runs from the click to the pointer, either
  direction. Clicking a note that is already there picks it up as usual. It
  and transpose-by-dragging both want the plain drag, so turning one on turns
  the other off. Joined only while the sound is dying away: a slice that comes back
  louder after a fade is the same note struck again, and gets its own. The
  result is drawn as green translucent ovals, a semitone tall. Point the band
  at the register the tune sits in and the accompaniment stops competing.
- Playback ▸ Play Notes (Shift+Space, and the button right of Play on the
  toolbar, greyed until something has been
  detected or drawn) — the notes as sine tones, one per note, briefly faded
  in and out so the starts do not click. It plays over the document's own
  clock, so the playhead runs along the spectrogram where the tones belong
  and you can hear whether the reading matches the recording. It takes the
  cursor and the selection exactly as Play does: a selection is what plays,
  except that a cursor inside one resumes from there, and with nothing
  selected it runs from the cursor to the last note — or, if the cursor is
  already past that, plays them all. So Pause and Play Notes work together
  the way Pause and Play do. Level follows an A-weighting, because equal amplitude is not
  equal loudness — a 150 Hz sine sounds about 10 dB quieter than a 440 Hz
  one, and the bass of a tune otherwise fades out. Below 300 Hz the tone also
  grows overtones, ramped in gradually: small speakers reproduce almost
  nothing down there, and a pure tone gives the ear nothing to reconstruct
  the pitch from.
- Inspect ▸ Round to Key… (greyed until there are notes) — asks for a tonic,
  typed (C, F#, Bb), and a scale: major and minor first, then harmonic and
  melodic minor, the church modes and the two pentatonics. Every note outside
  the key moves to the nearest note inside it. In major or minor that is
  nearly always a tie — C♯ is a semitone from both C and D — so the tie goes
  the way the note was really sung: detection rounded each note to a name and
  threw that lean away, so it is measured again from the analysis. A lean
  too slight to trust (under 10 cents), or none at all, sends it toward the
  note before; with no note before, down. One undoable edit. The key is kept
  with the notes — through later edits, re-detection and Export Notes — and
  the LilyPond export is written in it: its signature on the staff, and every
  note spelled as the key spells it, B♭ in F major and B♯ in C♯ major, with
  any stray black note taking the signature's accidental.
- File ▸ Import Notes… and Export Notes… (Ctrl+I and Ctrl+Shift+I, Export
  greyed until there are notes) — the set of notes as a JSON file of its own,
  so an evening of correcting a detection is not lost when the tab closes. It
  is the data structure spelled out: a start, an end and a pitch per note,
  seconds and MIDI note numbers, and the key they were last rounded to, one note per line so that two takes of the
  same tune can be diffed. Called Import and Export rather than Open and Save
  because the notes are a second file beside the audio and not the document —
  and because Open Notes would want the N that New has. The reader is more
  forgiving than the writer: unknown keys are ignored, a note may be three
  numbers in a row, and a bare list with no wrapper at all is accepted, so a
  file written by a script works. LilyPond export rounds a performance to note
  values, which is what a score is for and the enemy of ever getting the
  performance back; this keeps what was actually there.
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
- View ▸ Flat Note Names (off by default, which is sharps) — a black note has
  two names and nothing here detects a key, which is the one thing that would
  settle which to use (Round to Key gives the LilyPond export one, and then
  the key decides there), so it is your choice rather than a default dressed up
  as an answer. Window-wide, like the waveform toggle, and it reaches
  everything that names a black note: the pointer readout, the name written
  across a note while it is dragged, and the LilyPond export, which would
  otherwise hand you a score disagreeing with the screen it came from. The
  naturals and the frequency axis are spelled the same either way and never
  have to ask.
- Mouse: drag to select, drag a selection edge to adjust it, shift-click to
  extend, wheel to scroll, ctrl-wheel to zoom at the pointer, auto-scroll when
  you drag past the edge.
- Playback: rewind / play / play notes / pause / stop on the toolbar; space plays and
  stops, `p` pauses, Home and End jump to either end. Pause leaves the cursor
  under the playhead, so play carries on from there; stop leaves the cursor
  alone, so play repeats what you just heard.
- Editing: cut / copy / delete / trim / insert silence, all undoable.
- Two pastes. **Paste: Replace** (Ctrl+V) swaps the clipboard in for the
  selection, or drops it in at the cursor. **Paste: Combine** (Ctrl+Shift+V)
  adds it to what is already there from the selection start, so both are
  audible; the file grows if the clipboard runs past the end, and sums are
  left unlimited, so two loud things clip and Normalize is the cure.
- Modify menu: gain, normalize, fades, reverse, invert, DC removal, silence,
  and Echo — repeats every 0.3 s at 40% each by default, or ask it for other
  numbers. Its tail stops at the end of the selection, as every effect's does:
  growing the region would either overwrite what follows or shift it in time.
- Transpose, three ways, all of them duration-preserving and undoable, and all
  applying to the selection or to the whole file when nothing is selected:
  **By Dragging** (Ctrl+Shift+U) moves the picture with the pointer — grab a
  partial, pull it onto the pitch it should have had — so a pixel is worth
  whatever a pixel is worth there: 12.5 cents inside the band of interest,
  50 outside, and a drag across the boundary picks up both. Only the
  selection moves while you drag; the rest of the song stays where it is, to
  line the moving part up against. One transpose per arming: the mode lets go
  afterwards, so the next drag picks a new selection; **Numeric…** (Ctrl+U) asks for semitones and cents; **Snap to
  Tuning** measures how far the passage sits from A=440 equal temperament and
  offers to correct it.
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
    undo.py         ReplaceRegion, the primitive every audio edit is built from
    peaks.py        multi-resolution min/max pyramid for drawing
    audio_io.py     libsndfile load/save
    midi.py         Standard MIDI files, reduced to notes on a timeline
    notes_io.py     a set of notes as JSON, written strictly and read loosely
    keys.py         scales, spelling by key, rounding notes into one
    lilypond.py     the same notes as a score: beats, note values, rests
    playback.py     engine interface + sounddevice and silent backends
    clipboard.py    the audio clipboard
  dsp/
    effects.py      effects + the registry the Modify menu is built from
    spectrogram.py  decimation pyramid + constant-Q analysis, pure numpy
    align.py        fitting a MIDI overlay to the analysis by shifting it
    pitch.py        transposition: phase vocoder, then resample back
    tuning.py       how far a passage sits from equal temperament
    melody.py       one pitch per slice — roots preferred — joined into notes,
                    and the merge and split that let you disagree by hand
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
    icons.py        icons no theme ships, composed over themed ones
    theme.py        every colour literal
```

Two ideas hold the rest together:

**Every edit is a `ReplaceRegion`.** Swap frames `[start, end)` for a new array,
remember what was there. Cut, paste, delete, trim, insert and every in-place
effect are special cases, so undo/redo works for a feature the moment you add
it. Effects are pure `(samples, samplerate) -> samples` functions and never
touch the document. The melody shares the same history through `SetMelody`, so
detecting, drawing, dragging, splitting, binning and clearing notes all undo
in line with the audio edits around them — but it is not saved with the
audio, so those edits never mark the file unsaved.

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

**Dragging follows the frequency axis, anchored where it started.** The shift
is the pitch under the pointer over the pitch first grabbed, so the picture
tracks the cursor and the band of interest buys finer control where it is
pointed. Both ends are converted to pitch before being subtracted, so a drag
that crosses the boundary — or runs off the end of a lane — integrates the
changing rate without being asked to. The anchor keeps the lane it began in:
each lane restarts the axis at the top, so reading the pitch afresh in the
next one down would jump. The preview shifts only the columns the edit would
touch — the selection, or everything when there is no selection — so the rest
of the song stays put as a reference to aim at.

**Transposing keeps the duration.** Pitch and time are one knob in a
recording, so `dsp/pitch.py` stretches with a phase vocoder and resamples back
to the original length. Plain resampling would sound cleaner but change the
length, which would break any alignment the file already has — and aligning is
what this editor is for. `pitch_shift` is the only thing that knows which way
round it is done.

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
  to `EFFECTS`. The menu item, the action and undo all follow. (The menu is
  labelled Modify, to keep off Edit's letter; in the code they stay effects,
  which is what they are.)
- **A menu item or toolbar button**: add the action in `window.py`
  (`_create_actions`) and reference its name in `ui/menus.py`. Menu and toolbar
  share the action, so enabled state stays in sync in one place —
  `_update_actions`. A button needing an icon the theme lacks goes in
  `ui/icons.py`, which composes over a themed one and is used by name like any
  other icon. Paste: Combine badges a plus into the corner of the paste icon.
  Play Notes lays a pair of eighth notes over the ordinary Play triangle, at
  the ordinary size, so the two buttons read as the same thing done to
  different material — the notes carry a pale outline, which is what lets the
  two overlap without either being lost. A badge was tried there first and
  does not work: big enough to show two beamed noteheads, it covers the
  triangle it is badging.

## Known placeholders

- Effects mostly have fixed parameters and none has a preview. Echo is the
  first to use `Effect.has_settings`, which makes the menu add an ellipsis and
  the window ask `EFFECT_SETTINGS` for a dialog before applying.
- Paste between different sample rates doesn't resample; it puts up a
  warning dialog and pastes anyway, at the wrong pitch.
- Peaks rebuild in full after an edit — O(n), noticeable on very long files.
  The spectrogram cache is rebuilt in full too: a one-sample change re-analyses
  the document (about 5 s for five minutes of stereo, on a worker thread).
  Neither is incremental, and the spectrogram's ought to be.
- The spectrogram is display-only: no spectral selection, no spectral editing,
  and no control over the dB floor or the colour map.
- Transposition runs on the main thread: about 0.6 s per ten seconds of
  stereo, so a long selection visibly stops the window. It wants the worker
  thread the spectrogram already has.
- The phase vocoder softens transients — a drum hit stretched and squeezed
  again is not quite what it was. Sustained material is what it is good at.
- A note's ends are trimmed by the analysis window's smear, but never by more
  than a tenth of the note at each end. Down in the bass that window is most
  of a second — longer than the note — and trimming blind took every sung
  note down to the shortest note allowed. The cap is set where a note's
  measured *length* comes out closest to what was played; its start is very
  slightly better trimmed harder, but only by 20 ms, and length is what
  matters here.
- Two notes slurred together with no gap cannot be told apart below about
  0.12 s each — half the pitch smoothing window. With a gap between them the
  limit is the 0.06 s minimum note length, as before.
- A note with wide vibrato is still named up to about 20 cents sharp of what
  was sung. The two humps of the vibrato are not the same size: constant-Q
  analyses the lower one through a longer window, which smears it and costs
  it slices, so the average leans high. Averaging the humps rather than
  taking a median removed most of this, and the rest wants weighting each
  slice by how sharp its peak is.
- The LilyPond export has no meter, and a key only once you have rounded to
  one: neither is detected, so bar lines fall every four quarters, and until
  Round to Key the accidentals follow View ▸ Flat Note Names. The beat is only the commonest time between starts, so a tune whose
  ordinary note is an eighth comes out written in quarters at half the tempo
  — right rhythm, wrong notation. Tuplets are never written, by request, so
  genuinely triplet playing is rounded to the nearest plain value.
- Melody detection hears one note at a time: one row in the band, per slice.
  Detecting again replaces the notes, as one undoable edit. Two notes at once and it reports whichever is louder, so it reads
  a tune, not a chord. It also cannot place a note more precisely than the
  analysis window at that pitch — a third of a second down in the melodic
  register — so the ends of each note are trimmed by half a window to put it
  back where it was played, and short notes are reported as roughly-when.
  Play Notes has one tone per note and no dynamics: it tells you the pitches
  and the timing, not how the phrase was sung. Its loudness correction runs
  out of headroom below about 130 Hz — full compensation at the bottom of
  the piano wants +20 dB — so the lowest octave is still up to 8 dB down.
- No multi-track, no channel-selective editing.

## Tests

```sh
python3 tests/test_core.py          # document, undo, peaks, file I/O
python3 tests/test_spectrogram.py   # decimation pyramid and analysis
python3 tests/test_midi.py          # the MIDI reader
python3 tests/test_align.py         # auto-snap, on synthesised performances
python3 tests/test_diagnostics.py   # the report, and why playback fell back
python3 tests/test_pitch.py         # transposition, measured not assumed
python3 tests/test_tuning.py        # tuning estimation, including the round trip
python3 tests/test_melody.py        # detection, on synthesised playing
python3 tests/test_lilypond.py      # notes to notation
python3 tests/test_notes_io.py      # the notes file, and what it refuses
python3 tests/test_keys.py          # scales, spelling, rounding into a key
# or: pytest tests/
```

`test_midi.py` builds its files byte by byte, and cross-checks the reader
against `mido` when `mido` happens to be installed — it is not a dependency,
and the check quietly skips when it is absent.

Core logic is testable without a display. The GTK layer has its own harness:
`tests/ui/driver.py` runs the real app against `broadwayd`, drives it through
the actions and synthesised pointer events, and renders the window to PNG at
every step — which is how anything visual is checked.

```sh
broadwayd :5 &
GDK_BACKEND=broadway BROADWAY_DISPLAY=:5 python3 tests/ui/driver.py
```

See `tests/ui/README.md`, particularly about `/dev/shm` filling up and
producing crashes that look like application bugs and are not.

## Checking melody detection

The suites say whether detection still does what it did. Whether it is *right*
needs an answer from somewhere else, which is what `tools/melody_check.py` is
for:

```sh
tools/melody_check.py               # doreme.mp3 beside an autocorrelation track
tools/melody_check.py FILE --foi 62,1000
tools/melody_check.py --sweep       # synthetic voices; the parameter trade-off
```

Autocorrelation is a poor melody detector — it octave-errors and knows nothing
about bands of interest — but it is wrong in entirely different ways, so where
the two disagree is worth a look. Every real defect found so far came from that
disagreement rather than from the test suite. `--sweep` sings held notes across
vibrato rate, depth and detuning and prints both sides of the trade: how many
held notes come back as one note, against the shortest slurred note still told
apart from its neighbour.

## Licence

Copyright © 2026 Daniel Speyer.

Fflewddur is free software: you may redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
A PARTICULAR PURPOSE. See [COPYING](COPYING) for the full text.
