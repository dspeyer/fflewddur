\version "2.18.0"

% Written by Fflewddur from a detected melody.
% One quarter note is 0.500 s of the recording.
% Bar lines fall where 4/4 puts them; no meter was detected.

\header {
  title = "sample.wav"
}

\score {
  \new Staff {
    \clef bass
    \tempo 4 = 120
    a,4 b,4 c4 d2 r4 c4
  }
  \layout { }
  \midi { }
}
