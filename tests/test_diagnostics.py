"""Diagnostics tests.  `pytest`, or `python3 tests/test_diagnostics.py`.

The report runs when things are already broken, so most of this is about it
not falling over and about it naming the reason playback went silent.
"""

import sys
import types
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fflewddur.core.playback import SilentEngine, SoundDeviceEngine, create_engine
from fflewddur.diagnostics import system_report


@contextmanager
def module(name, replacement):
    """Swap a module out (None makes importing it fail) and put it back."""
    had = name in sys.modules
    before = sys.modules.get(name)
    sys.modules[name] = replacement
    try:
        yield
    finally:
        if had:
            sys.modules[name] = before
        else:
            sys.modules.pop(name, None)


def fake_sounddevice(devices, output=None, raises=None):
    fake = types.ModuleType("sounddevice")

    def query_devices(kind=None):
        if raises is not None:
            raise raises
        return output if kind == "output" else devices

    fake.query_devices = query_devices
    fake.OutputStream = object
    fake.CallbackStop = type("CallbackStop", (Exception,), {})
    return fake


# ------------------------------------------------------------- the backend


def test_a_missing_sounddevice_is_explained():
    with module("sounddevice", None):
        engine = create_engine()
    assert isinstance(engine, SilentEngine)
    assert "import" in engine.reason, engine.reason


def test_having_no_devices_is_explained():
    with module("sounddevice", fake_sounddevice(devices=[])):
        engine = create_engine()
    assert isinstance(engine, SilentEngine)
    assert "no audio devices" in engine.reason, engine.reason


def test_a_device_that_will_not_answer_is_explained():
    broken = fake_sounddevice(devices=None, raises=OSError("PortAudio is unwell"))
    with module("sounddevice", broken):
        engine = create_engine()
    assert isinstance(engine, SilentEngine)
    assert "PortAudio is unwell" in engine.reason, engine.reason


def test_a_working_device_is_named():
    working = fake_sounddevice(
        devices=[{"name": "Speakers", "max_output_channels": 2}],
        output={"name": "Speakers", "max_output_channels": 2},
    )
    with module("sounddevice", working):
        engine = create_engine()
    assert isinstance(engine, SoundDeviceEngine)
    assert "Speakers" in engine.reason, engine.reason


# -------------------------------------------------------------- the report


def test_the_report_covers_the_usual_questions():
    report = system_report(SilentEngine("nothing doing"))
    for heading in ("Playback", "Audio files", "Analysis", "Toolkit", "Environment"):
        assert f"{heading}:" in report, heading
    assert "Fflewddur" in report.splitlines()[0]
    assert "silent (no audio device)" in report
    assert "nothing doing" in report, "the reason has to reach the report"
    assert "Python:" in report
    assert report.endswith("\n")


def test_the_report_lists_devices_when_there_are_some():
    working = fake_sounddevice(
        devices=[
            {"name": "Speakers", "max_output_channels": 2, "default_samplerate": 48000},
            {"name": "Microphone", "max_output_channels": 0, "default_samplerate": 44100},
        ],
        output={"name": "Speakers", "max_output_channels": 2},
    )
    with module("sounddevice", working):
        report = system_report(create_engine())
    assert "Speakers" in report
    assert "2 total, 1 with output" in report
    assert "Microphone" not in report, "input-only devices are not the question"


def test_the_report_survives_a_broken_environment():
    """Every library it asks about can be missing at once."""
    with module("soundfile", None), module("numpy", None), module("scipy", None):
        with module("sounddevice", None), module("cairo", None):
            report = system_report(None)
    assert "not available" in report or "unavailable" in report
    for heading in ("Playback", "Audio files", "Analysis", "Environment"):
        assert f"{heading}:" in report, heading
    assert "install scipy" in report, "the speed-up is worth mentioning when absent"


def test_the_report_takes_no_playback_engine_at_all():
    report = system_report()
    assert "none created yet" in report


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
