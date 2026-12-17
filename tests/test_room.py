"""How much room a pair has for an overlap: bars before both tracks sing."""

import numpy as np

from src.audio import room


def track(sung):
    return {"name": "x", "bars": np.arange(len(sung) + 1.0), "sung": np.array(sung, dtype=bool)}


def test_room_ends_where_both_tracks_sing():
    late, always, never = [0] * 16 + [1] * 16, [1] * 32, [0] * 32
    # both sing from bar 16 on: 16 clean bars, and at 24 a third of the bars would be sung together
    assert room.room_bars(track(late), track(always), 0, 0, 32, 8) == 16
    assert room.room_bars(track(always), track(always), 0, 0, 32, 8) == 0
    # one voice alone takes no room away, and the room never passes what was asked or what is left
    assert room.room_bars(track(always), track(never), 0, 0, 32, 8) == 32
    assert room.room_bars(track(always), track(never), 16, 0, 32, 8) == 16
    # a track with no voice line: nothing is known, so no room is promised
    assert room.room_bars(track(never) | {"sung": None}, track(never), 0, 0, 32, 8) == 0
