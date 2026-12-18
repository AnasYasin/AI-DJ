"""A set whose tempo changes: sections of one tempo joined by a cut (src/audio/tempo_sections.py)."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.audio.audio_mixer import SR
from src.audio.set_file import build
from src.audio.tempo_sections import join, sections


def test_tracks_in_a_row_with_one_tempo_are_a_section():
    tempos = [126, 126, 129.7, 133.6, 133.6]
    assert sections([{"tempo": t} for t in tempos]) == [(0, 2), (2, 3), (3, 5)]
    assert sections([{}, {}, {}]) == [(0, 3)]  # a set that never changed tempo is one section


def test_the_old_track_rings_out_on_the_new_tracks_beats():
    bpm = 120.0
    beat = int(60 / bpm * SR)
    before = np.zeros((4 * beat, 2), dtype=np.float32)
    before[-beat:] = (
        0.5 * np.sin(2 * np.pi * 1000 * np.arange(beat) / SR)[:, None]
    )  # its last beat
    after = np.zeros((16 * beat, 2), dtype=np.float32)
    out, echoes = join(before, after, bpm)
    assert echoes == 5 and out.shape == after.shape
    level = [float(np.abs(out[k * beat : (k + 1) * beat]).max()) for k in range(8)]
    # each echo is quieter than the one before, and nothing is left after the last
    assert all(a > b for a, b in zip(level[:5], level[1:6])) and level[0] > 0.2
    assert level[5] == level[6] == 0.0
    # a section shorter than a beat is joined without an echo
    assert join(before[:100], after, bpm)[1] == 0


def test_the_set_file_of_two_sections_is_one_set_with_a_tempo_step():
    fixture = json.loads(Path("tests/set_file_techno.json").read_text())
    plan, part = fixture["plan"], fixture["report"]
    n, length = len(plan["tracks"]), part["duration_s"]
    report = {
        "sections": [part | {"first_track": 0}, part | {"first_track": n, "target_bpm": 134.0}],
        "joins": [{"at_s": length, "echo_beats": 5}],
    }
    made = build(plan | {"tracks": plan["tracks"] * 2}, report, curves_root="nowhere")
    alone = build(plan, part, curves_root="nowhere")
    ring = length + 5 * 60 / 134.0
    assert [t["n"] for t in made["tracks"]] == list(range(1, 2 * n + 1))
    assert [t["deck"] for t in made["tracks"]] == ["A", "B"] * n
    assert made["duration_s"] == pytest.approx(2 * length)
    assert made["tempo"] == [[0.0, 126.0], [length, 126.0], [length, 134.0], [2 * length, 134.0]]
    # the second section is the first one, later
    assert made["tracks"][n + 1]["start_s"] == pytest.approx(
        alone["tracks"][1]["start_s"] + length
    )
    # the join: a cut, the track that leaves rings out while the next one plays
    leaves, comes, cut = made["tracks"][n - 1], made["tracks"][n], made["transitions"][n - 1]
    assert cut["type"] == "cut" and cut["at_s"] == comes["start_s"] == pytest.approx(length)
    assert leaves["end_s"] == comes["full_s"] == cut["end_s"] == pytest.approx(ring, abs=0.001)
    # its fader drops on the cut, as fast as the audio does
    assert leaves["lanes"]["vol"][-1] == [pytest.approx(length + 0.05, abs=0.001), 0.0]
    assert len(made["transitions"]) == 2 * n - 1
    assert {"t": length, "deck": leaves["deck"], "track": n, "kind": "echo", "beats": 5} in made[
        "events"
    ]
    times = [m["t"] for m in made["moments"]]
    assert times == sorted(times) and [m["kind"] for m in made["moments"]].count("end") == 1
    assert (
        made["moments"][-1] == {"t": pytest.approx(2 * length), "kind": "end", "deck": "B"}
        or made["moments"][-1]["kind"] == "end"
    )
    at_join = [m for m in made["moments"] if m["t"] == length]
    assert at_join == [{"t": length, "kind": "echo", "deck": leaves["deck"]}]
