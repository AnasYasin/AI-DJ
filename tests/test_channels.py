"""Planned transitions moved channel by channel (src/audio/channels.py, set_plan.real_moves)."""

from pathlib import Path

import numpy as np
import pytest

from src.audio.channels import CLOSED, bass_line, channel_bands

MOVES = {"mid_in": 0.1, "high_in": 0.3, "mid_out": 0.98, "high_out": 0.6}


def starts(spec):
    """The fraction at which an envelope starts to move."""
    return next(a[0] for a, b in zip(spec, spec[1:]) if a[1] != b[1])


def test_each_channel_moves_on_the_line_nearest_to_where_the_dj_moved_it():
    out, into = channel_bands(MOVES | {"mid_in": 0.2}, 32, 4, None)
    assert starts(into["high"]) == 8 / 32  # 9.6 bars, on the 4-bar line
    assert into["mid"] is None, "the first channel is open when the overlap starts"
    assert starts(out["high"]) == 20 / 32 and out["high"][-1][1] == CLOSED["high"]
    assert out["mid"] is None, "a channel that stays to the end leaves with the fader"


def test_mids_that_may_not_be_heard_together_change_hands_at_one_bar():
    out, into = channel_bands(MOVES, 32, 4, 16)
    assert starts(out["mid"]) == starts(into["mid"]) == 0.5
    assert into["high"] is None, "the incoming track is heard by its highs until then"


def test_the_bass_goes_over_only_where_the_incoming_track_has_bass():
    out, late = np.full(32, -15.0), np.r_[np.full(16, -60.0), np.full(16, -16.0)]
    assert bass_line(0.35, out, np.full(32, -16.0), 4) == 12  # 11.2 bars, on the line
    assert bass_line(0.35, out, late, 4) == 16, "it waits for the incoming bass"
    pause = np.full(32, -16.0)
    pause[14:16] = -60.0
    assert bass_line(0.375, out, pause, 4) == 16, "not just before a break of the incoming track"
    assert bass_line(0.35, out, np.linspace(-60, -40, 32), 4) == 28, "none: as late as it can"


@pytest.mark.parametrize("pos", [-0.1, 0.0, 0.5, 1.0, 1.1])
@pytest.mark.parametrize("n_bars", [16, 23, 48])
def test_the_incoming_track_is_whole_at_the_end_wherever_the_dj_moved(pos, n_bars):
    out, into = channel_bands(dict.fromkeys(MOVES, pos), n_bars, 4, None)
    for spec in [*out.values(), *into.values()]:
        if spec:
            x = [k[0] for k in spec]
            assert x == sorted(x) and x[0] == 0 and x[-1] == 1
    assert all(s is None or s[-1][1] == 1 for s in into.values())


@pytest.mark.skipif(
    not any(Path("data/dataset").glob("20*/seams.parquet")), reason="needs the dataset, not in git"
)
def test_a_plan_gives_every_join_but_a_cut_its_own_real_transition():
    from src.models.set_plan import pick_styles, set_plan

    for genre in ("house", "techno", "trance"):
        seams = set_plan(pick_styles(genre, None, ["auto"])[1], 12)
        assert all((s["moves"] is None) == (s["type"] == "cut") for s in seams)
        used = [s["moves"]["seam_id"] for s in seams if s["moves"]]
        assert len(set(used)) == len(used)
        times = np.array([[s["moves"][k] for k in MOVES] for s in seams if s["moves"]])
        assert times.min() >= -0.1 and times.max() <= 1.1
