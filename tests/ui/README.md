# The UI driver

`driver.py` runs the real application against `broadwayd`, drives it through
the actions and synthesised pointer events, and renders the window to PNG at
each step. It is how anything visual gets checked: the unit suites know
nothing about whether a control appears, a label ellipsizes away, or a preview
shifts the pixels it claims to.

```sh
broadwayd :5 &
GDK_BACKEND=broadway BROADWAY_DISPLAY=:5 python3 tests/ui/driver.py
```

Screenshots and the generated audio land in `out/`, which is disposable —
`fixtures.py` rebuilds `sample.wav` and `sample.mid` deterministically, so two
runs are comparable.

## Reading a run

Judge it by the `ASSERT FAIL` lines and the `errors:` summary, not by the exit
code alone. Two things in this container produce crashes that have nothing to
do with the application:

- **`/dev/shm` fills up.** It is 64 MB here and each killed `broadwayd` leaks
  its ~3 MB framebuffer. About twenty runs is enough. After that every GTK
  broadway client dies of `SIGBUS` at an arbitrary point — sometimes at exit,
  sometimes before the first line runs. `df -h /dev/shm` before blaming a
  change; `rm -f /dev/shm/bdw-*` to fix it.
- **Stale daemons.** Use `pkill -x broadwayd` (plain `-f broadwayd` matches the
  shell command doing the killing) and start a fresh one per run.

## Writing a step

Steps share one document and run in order, so a later one inherits whatever
earlier ones left — a moved band of interest, a selection, an undo stack.
Rather than fighting that, read the state you depend on rather than assuming
it (`spec.foi`, `doc.selection`), and put anything back that the next step
would be surprised by.

Modal dialogs block forever with no one to click them, so stub them:
`dialogs.choose_echo = lambda parent: {...}`. This works because every call
site names the module at the point of use; a dict of function objects captured
at import time would not be patchable, and once wasn't.
