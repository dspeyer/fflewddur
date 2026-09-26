"""An audio clipboard, shared by every open document.

Deliberately private to the app: the system clipboard has no useful
representation for a few seconds of multichannel float audio, and round-tripping
through one would lose the sample rate.  Exporting to the system clipboard (as
WAV bytes, for other editors) can hang off `put` later.
"""

from __future__ import annotations

import numpy as np

from .util import as_float_frames


class AudioClipboard:
    """Holds one chunk of audio plus the rate it was sampled at."""

    def __init__(self):
        self.samples: np.ndarray | None = None
        self.samplerate: int = 0

    @property
    def is_empty(self) -> bool:
        return self.samples is None or len(self.samples) == 0

    @property
    def n_frames(self) -> int:
        return 0 if self.samples is None else len(self.samples)

    def put(self, samples: np.ndarray, samplerate: int) -> None:
        self.samples = as_float_frames(samples).copy()
        self.samplerate = int(samplerate)

    def get_for(self, samplerate: int) -> np.ndarray | None:
        """Clipboard contents, ready to splice into a document at `samplerate`.

        Rates that do not match are not resampled yet, so the pasted audio
        would change pitch; callers should warn until that lands.
        """
        if self.is_empty:
            return None
        # TODO: resample when self.samplerate != samplerate.
        return self.samples

    def rate_matches(self, samplerate: int) -> bool:
        return self.is_empty or self.samplerate == int(samplerate)

    def clear(self) -> None:
        self.samples = None
        self.samplerate = 0
