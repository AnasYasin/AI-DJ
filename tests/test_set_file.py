"""The set file: the mixer's envelopes as lanes in set time (src/audio/set_file.py)."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.audio.audio_mixer import LEAD, RECIPES, _fixed_filter, _lead_envelopes, _snap_bands
from src.audio.set_file import build, filter_knob, said_sections, side_lanes


def at(lane, t):
    return float(np.interp(t, [k[0] for k in lane], [k[1] for k in lane]))


def rise_moves(n_bars=16):
    """The envelopes render_mix builds for a rise of this many bars."""
    recipe = RECIPES["rise"]
    a_vol, b_vol, a_mid, b_mid = _lead_envelopes(n_bars, LEAD["rise"], 4)
    return {
        "a_vol": a_vol,
        "b_vol": b_vol,
        "a_mid": a_mid,
        "b_mid": b_mid,
        "a_bands": _snap_bands(recipe["A_bands"], n_bars, 4),
        "b_bands": _snap_bands(recipe["B_bands"], n_bars, 4),
        "a_sweep": recipe["A_sweep"],
        "b_sweep": recipe["B_sweep"],
    }


def test_filter_knob_ends_and_sign():
    assert filter_knob("highpass", 25) == 0 and filter_knob("highpass", 2000) == pytest.approx(1)
    assert filter_knob("lowpass", 20000) == 0 and filter_knob("lowpass", 200) == pytest.approx(-1)
    assert filter_knob("highpass", 20) == 0  # under the mixer's limit is still off


def test_the_high_pass_knob_rests_exactly_where_the_mixer_does_not_filter():
    """Asked of the mixer itself, so the knob cannot agree with a wrong lane."""
    noise = np.random.default_rng(0).standard_normal(4096)
    ends = [hz for r in RECIPES.values() for s in (r.get("A_sweep"), r.get("B_sweep"))
            if s and s["kind"] == "highpass" for _, hz in s["hz"]]  # fmt: skip
    assert 25 in ends  # the rise ends its high-pass here
    for hz in [*ends, 24, 26, 30]:
        untouched = np.array_equal(_fixed_filter(noise, hz, "highpass"), noise)
        assert (filter_knob("highpass", hz) == 0) == untouched, hz


def test_side_lanes_follow_the_mixer_envelopes():
    moves, t0, t1 = rise_moves(), 600.0, 632.0
    a, b = side_lanes(moves, "a", t0, t1), side_lanes(moves, "b", t0, t1)
    support = 10 ** (LEAD["rise"]["support_db"] / 20)
    # the incoming track sits under the lead until the handover, then leads
    assert at(b["vol"], t0) == 0 and at(b["vol"], t0 + 0.4 * 32) == pytest.approx(
        support, abs=1e-3
    )
    assert at(b["vol"], t1) == 1 and at(a["vol"], t1) == 0
    # the bass swap is one bar on a 4-bar line: bars 12 to 13 of 16
    assert at(a["low"], t0 + 12 / 16 * 32) == 1 and at(a["low"], t0 + 13 / 16 * 32) == 0
    assert at(b["low"], t0 + 12.5 / 16 * 32) == pytest.approx(0.5, abs=1e-3)
    # the supporting track's mids are cut, the highs are not touched
    assert at(b["mid"], t0 + 1) < 1 and b["high"] == [[t0, 1.0]]
    # the filter: high-pass on the incoming track opens, on the outgoing one closes
    assert at(b["filt"], t0) > 0.9 and at(b["filt"], t1) < 0.1 and at(a["filt"], t1) > 0.7


def test_a_named_crossfade_and_no_bands():
    melt = {"a_vol": "xfade_out", "b_vol": "xfade_in", "a_bands": None, "b_bands": None}
    a, b = side_lanes(melt, "a", 0.0, 10.0), side_lanes(melt, "b", 0.0, 10.0)
    assert at(a["vol"], 5) ** 2 + at(b["vol"], 5) ** 2 == pytest.approx(1, abs=5e-3)
    assert a["low"] == [[0.0, 1.0]] and a["filt"] == [[0.0, 0.0]]
    # without bands the mixer applies no mid cut, whatever the lead says
    assert side_lanes({**melt, "a_mid": [(0, 1), (1, 0.1)]}, "a", 0, 10)["mid"] == [[0, 1.0]]


def test_build_places_tracks_and_positions():
    moves = rise_moves()
    plan = {
        "genre": "techno",
        "tracks": [
            {"track_id": f"t{i}", "artist": "a", "title": f"T{i}", "key": "Am"} for i in range(2)
        ],
    }
    report = {
        "duration_s": 400.0,
        "target_bpm": 126.0,
        "lufs": -14.0,
        "tracks": [
            {
                "name": "t0",
                "rate": 1.0,
                "gain_db": 0.5,
                "cue_in_bar": 4,
                "cue_in_s": 8.0,
                "downbeat_confidence": 0.9,
                "sections": [[0.0, "intro"]],
            },
            {
                "name": "t1",
                "rate": 126 / 128,
                "gain_db": -1.0,
                "cue_in_bar": 8,
                "cue_in_s": 16.0,
                "downbeat_confidence": 0.8,
                "sections": [],
            },
        ],
        "transitions": [
            {
                "type": "rise",
                "planned": "end swap",
                "bars": 16,
                "at_s": 200.0,
                "end_s": 230.48,
                "lands_on_drop": False,
                "in_bar": 8,
                "head_start_s": 16.2,
                "seam_shift_total_ms": 200.0,
                "moves": moves,
            },
        ],
    }
    made = build(plan, report, curves_root="/nonexistent")
    json.dumps(made)  # plain values only
    first, second = made["tracks"]
    assert (first["deck"], second["deck"]) == ("A", "B")
    assert (first["start_s"], first["end_s"]) == (0.0, 230.48)
    assert (second["start_s"], second["full_s"], second["end_s"]) == (200.0, 230.48, 400.0)
    # one set second moves a track by its tempo ratio in its own file
    assert second["bpm"] == pytest.approx(128.0)
    assert second["cue_s"] == pytest.approx(16.2 * 126 / 128, abs=1e-3)
    assert at(second["lanes"]["pos"], 300) - second["cue_s"] == pytest.approx(
        100 * 126 / 128, abs=1e-2
    )
    # the first track is at full level until the rise takes it out; the last one stops with the set
    assert at(first["lanes"]["vol"], 100) == 1 and at(first["lanes"]["vol"], 230.48) == 0
    assert at(second["lanes"]["vol"], 399) == 1 and at(second["lanes"]["vol"], 400.2) == 0
    assert made["transitions"][0]["type"] == "rise" and made["events"] == []

    with pytest.raises(ValueError):
        build(plan, {**report, "transitions": []})


def test_the_real_techno_set_says_its_moments_and_rests_its_filter():
    """The render of 2026-12-14 with every gimmick (`tests/set_file_techno.json`: its plan and report)."""
    real = json.loads((Path(__file__).parent / "set_file_techno.json").read_text())
    made = build(real["plan"], real["report"], curves_root="/nonexistent")
    assert made["version"] == 2
    line = made["moments"]
    times = [m["t"] for m in line]
    assert times[0] == 0 and times[-1] == made["duration_s"] and line[-1]["kind"] == "end"
    assert all(b - a >= 1.2 for a, b in zip(times, times[1:-1]))  # nothing flickers
    # the first transition, a wave: deck B comes in under, the bass swaps, then the handover
    first = [(m["kind"], m["deck"]) for m in line if 349 <= m["t"] < 410]
    assert first == [("track_in", "B"), ("filter_out", "A"), ("bass_swap", "B"),
                     ("handover", "B"), ("filter_open", "B")]  # fmt: skip
    # the tension blend takes the bass out and brings the other one in later
    last = [m["kind"] for m in line if 1369 <= m["t"] < 1445]
    assert [k for k in last if "bass" in k] == ["bass_out", "no_bass", "bass_in"]
    # every gimmick is a moment at its own time, on its own deck
    for e in made["events"]:
        assert {"t": e["t"], "kind": e["kind"], "deck": e["deck"]} in line
    # Four4 came in on a rise, whose high-pass ends at 25 Hz: off, so its knob rests until it leaves
    filt = made["tracks"][2]["lanes"]["filt"]
    assert all(at(filt, t) == 0 for t in (638.3, 700, 836))


def test_a_drop_is_said_only_where_the_bass_comes_in_and_for_sixteen_bars():
    sections = [[0.0, "drop"], [40.0, "breakdown"], [60.0, "drop"], [120.0, "buildup"], [140.0, "drop"]]  # fmt: skip
    bass = [90] * 40 + [10] * 20 + [90] * 140  # it comes back at 60 s and stays
    assert said_sections(sections, bass, 2.0) == [
        [0.0, "groove"],  # a track that opens loud has no drop there
        [40.0, "breakdown"],
        [60.0, "drop"],
        [92.0, "groove"],
        [120.0, "buildup"],
        [140.0, "groove"],  # the bass was there all along
    ]
    assert [140.0, "drop"] in said_sections(sections, [], 2.0), "no curve to judge by"
