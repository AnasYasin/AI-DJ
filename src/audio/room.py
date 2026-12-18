"""How long two tracks can overlap before both of them sing.

`room_bars` tells the mixer how many bars a pair has, from the bars the overlap would start at,
before both tracks sing at once. It is a fact about the pair. The mixer still picks the type, the
length inside the style's range and what it does with the bands (Anas, 2026-12-15: "let them know
that we can go long on the overlap here but let them decide").

Where a track sings comes from its voice line (`src.features.voice`).

Tried and dropped the same day: a second limit on both tracks being busy in the mid band (150 to
2,000 Hz within 6 dB of the track's loud bars). That flag was on for 87 to 100 % of the bars of
every track in a rendered house set, because the band holds the drums too, so it left no room
anywhere. A measure of melody needs the drums taken out first.
"""

from __future__ import annotations

import numpy as np

from src.features.voice import HOP_S, voice_line

SINGS = 0.5  # the voice head's probability from which a bar counts as sung
# ponytail: not measured. The share of an overlap in which both tracks may sing. Set it from the
# real overlaps once the whole library has voice lines (docs/TODO.md, item 5).
VOICE_OK = 0.25


def sung(track: dict) -> np.ndarray | None:
    """Per bar of the track, whether it sings there. None when the track has no voice line."""
    if "sung" not in track:
        line = voice_line(track["name"])
        if line is None:
            track["sung"] = None
        else:
            # the bars are in the stretched audio; the line is in the track's own time
            at = (np.asarray(track["bars"][:-1]) * track.get("rate", 1.0) / HOP_S).astype(int)
            track["sung"] = line[at.clip(0, len(line) - 1)] >= SINGS
    return track["sung"]


def both_sing(a: dict, b: dict, a_bar: int, b_bar: int) -> np.ndarray | None:
    """Per bar from those two on, whether both tracks sing. None when either has no voice line."""
    sa, sb = sung(a), sung(b)
    if sa is None or sb is None:
        return None
    n = min(len(sa) - a_bar, len(sb) - b_bar)
    return sa[a_bar : a_bar + n] & sb[b_bar : b_bar + n]


def room_bars(a: dict, b: dict, a_bar: int, b_bar: int, most: int, phrase: int) -> int:
    """The longest overlap, in whole phrases up to `most` bars, of track `a` from `a_bar` and
    track `b` from `b_bar` in which both sing in at most `VOICE_OK` of the bars. 0 when either
    track has no voice line: nothing is known, so nothing is promised."""
    sa, sb = sung(a), sung(b)
    if sa is None or sb is None:
        return 0
    n = min(len(sa) - a_bar, len(sb) - b_bar, int(most))
    both, room = sa[a_bar : a_bar + n] & sb[b_bar : b_bar + n], 0
    for k in range(phrase, n + 1, phrase):
        if both[:k].mean() <= VOICE_OK:
            room = k
    return room
