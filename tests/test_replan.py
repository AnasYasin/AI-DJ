"""Changing a running set: a picked track comes next, or a new request takes over (src/models/replan.py)."""

import numpy as np
import pandas as pd
import pytest

from src.models.replan import BRIDGE_PLAY_MIN, add_track, change_request, pair_quality, pick_bridge
from src.models.track_arrays import TrackArrays


def pool(rows):
    """Track arrays from (id, bpm, energy, key, artist, genre) rows."""
    df = pd.DataFrame(rows, columns=["track_id", "bpm", "energy_mean", "key", "artist", "genre"])
    df["loudness_lufs"], df["onset_strength"] = -10.0, 1.5
    df["title"], df["source"], df["source_ref"], df["audio"] = (
        df["track_id"],
        "old",
        df["track_id"],
        "full",
    )
    df["embedding"] = [np.ones(4, dtype=np.float32)] * len(df)
    return TrackArrays(df)


class Flat:
    """A pair model with no opinion, so the rules decide."""

    def score(self, last, before, cand):
        return np.zeros(len(cand))


def entry(A, tid, **more):
    i = A.idx[tid]
    return {"track_id": tid, "artist": A.df["artist"][i], "title": tid, "bpm": float(A.bpm[i]),
            "key": "Am", "energy": 0.2, "target_energy": 0.2, "energy_target01": 0.5} | more  # fmt: skip


def seam(kind, play=5.0):
    return {"group": "techno blend", "type": kind, "play_min": play}


ROWS = [
    ("a", 126, 0.20, "Am", "A", "techno"),
    ("b", 126, 0.20, "Am", "B", "techno"),
    ("c", 127, 0.20, "Am", "C", "techno"),
    ("d", 126, 0.20, "Am", "D", "techno"),
    ("pick", 127, 0.21, "Am", "P", "techno"),
    (
        "fast",
        134,
        0.21,
        "Am",
        "F",
        "techno",
    ),  # 6 % over 126: over the 5 % rule, inside the 8 % stretch
    ("mid", 130, 0.21, "Am", "M", "techno"),  # within 5 % of both 126 and 134
    ("far", 140, 0.21, "Am", "X", "techno"),  # 10.5 % over: the mixer refuses
    ("same", 126, 0.20, "Am", "C", "techno"),  # shares its artist with c
]


@pytest.fixture
def setup():
    A = pool(ROWS)
    plan = {
        "genre": "techno",
        "audio": "full",
        "styles": [{"group": "techno blend", "dj": None, "weight": 1.0}],
        "tracks": [entry(A, "a", start="0:00"), entry(A, "b", start="5:00"), entry(A, "c", start="9:00"), entry(A, "d", start="13:00")],
        "seams": [seam("centre swap"), seam("end swap"), seam("tension")],
        "render": {"target_bpm": 126.0},
    }  # fmt: skip
    return A, plan, [seam("spare one"), seam("spare two")]


def ids(plan):
    return [t["track_id"] for t in plan["tracks"]]


def test_the_picked_track_comes_next_and_the_rest_keeps_its_order(setup):
    A, plan, spare = setup
    new = add_track(plan, "pick", now=1, A=A, scorer=Flat(), spare=spare)
    assert ids(new) == ["a", "b", "pick", "c", "d"] and new["kept_until"] == 2
    # the join into the picked track takes the move the plan had there, the join out of it a spare one
    assert [s["type"] for s in new["seams"]] == ["centre swap", "end swap", "spare one", "tension"]
    assert [t["n"] for t in new["tracks"]] == [1, 2, 3, 4, 5]
    # what has played keeps its render times; what has not yet started loses them
    assert new["tracks"][1]["start"] == "5:00" and "start" not in new["tracks"][3]
    assert new["tracks"][2]["d_bpm"] == pytest.approx(1.0) and "render" not in new


def test_a_track_from_later_in_the_plan_is_moved_not_repeated(setup):
    A, plan, spare = setup
    assert ids(add_track(plan, "d", now=0, A=A, scorer=Flat(), spare=spare)) == [
        "a",
        "d",
        "b",
        "c",
    ]


def test_the_track_after_the_picked_one_has_to_pass_the_rules(setup):
    A, plan, spare = setup
    # "same" is by c's artist, so c cannot follow it: d moves forward, and c follows d
    new = add_track(plan, "same", now=1, A=A, scorer=Flat(), spare=spare)
    assert ids(new) == ["a", "b", "same", "d", "c"]
    assert any("moved D" in c for c in new["changes"])


def test_a_bridge_when_nothing_of_the_plan_can_follow(setup):
    A, plan, spare = setup
    new = add_track(plan, "fast", now=1, A=A, scorer=Flat(), spare=spare)
    assert ids(new) == ["a", "b", "fast", "mid", "c", "d"]
    into_bridge = new["seams"][2]
    assert into_bridge["play_min"] == BRIDGE_PLAY_MIN and any(
        "bridge" in c for c in new["changes"]
    )
    assert any("stretched" in c for c in new["changes"])  # 6 % is past the clean 4 %


def test_refusals(setup):
    A, plan, spare = setup
    with pytest.raises(ValueError, match="more than the mixer can stretch"):
        add_track(plan, "far", now=1, A=A, scorer=Flat(), spare=spare)
    with pytest.raises(ValueError, match="already played"):
        add_track(plan, "a", now=1, A=A, scorer=Flat(), spare=spare)
    with pytest.raises(ValueError, match="not a track"):
        add_track(plan, "nobody", now=1, A=A, scorer=Flat(), spare=spare)


def test_pick_bridge_takes_the_strongest_weaker_side():
    A = pool(
        [
            ("a", 124, 0.10, "Am", "A", "house"),
            ("b", 130, 0.30, "Am", "B", "techno"),
            ("near_a", 124, 0.11, "Am", "N", "house"),
            ("middle", 127, 0.20, "Am", "M", "house"),
            ("by_a", 127, 0.20, "Am", "A", "house"),
        ]  # fmt: skip
    )
    found, weakest = pick_bridge(A, Flat(), A.idx["a"], A.idx["b"], {A.idx["a"], A.idx["b"]}, [])
    assert A.tid[found] == "middle"  # "by_a" is as good and shares an artist with the set
    assert weakest > float(pair_quality(A, A.idx["a"], A.idx["b"])[0])


def test_a_new_request_replans_what_has_not_started(setup):
    A, plan, spare = setup
    A = pool(ROWS + [("h1", 127, 0.45, "Em", "H1", "house"), ("h2", 127, 0.45, "Em", "H2", "house"),
                     ("link", 126, 0.32, "Am", "L", "house")])  # fmt: skip
    seen = {}

    def planner(genre, bpm, n, curve, **kw):
        seen.update(genre=genre, bpm=bpm, n=n, **kw)
        return {"genre": genre, "curve": "level", "styles": [{"group": "house blend"}], "dj": None,
                "bpm_range": list(bpm), "tracks": [entry(A, "h1"), entry(A, "h2")], "seams": [seam("melt")]}  # fmt: skip

    new = change_request(plan, 1, {"genre": "house", "bpm": (140.0, 150.0), "energy": 0.8}, planner=planner, A=A, scorer=Flat(), spare=spare)  # fmt: skip
    # the played tracks stay, one bridge, then the new tail
    assert ids(new) == ["a", "b", "link", "h1", "h2"] and new["genre"] == "house"
    assert [s["type"] for s in new["seams"]] == ["centre swap", "spare one", "spare two", "melt"]
    assert new["seams"][1]["play_min"] == BRIDGE_PLAY_MIN
    # the tail is planned without what has played, and at the tempo the running set can reach
    assert {"a", "b"} <= seen["exclude_ids"] and seen["n"] == 2 and seen["energy"] == 0.8
    assert seen["bpm"][0] == pytest.approx(126.0) and seen["bpm"][1] < 126 * 1.05
    assert any("cannot change tempo" in c for c in new["changes"])


def test_no_bridge_when_the_direct_join_is_a_good_pair(setup):
    A, plan, spare = setup

    def planner(genre, bpm, n, curve, **kw):
        return {"genre": "techno", "curve": "level", "styles": plan["styles"], "dj": None,
                "bpm_range": list(bpm), "tracks": [entry(A, "pick"), entry(A, "d")], "seams": [seam("melt")]}  # fmt: skip

    new = change_request(
        plan, 1, {"energy": 0.9}, planner=planner, A=A, scorer=Flat(), spare=spare
    )
    assert ids(new) == ["a", "b", "pick", "d"] and not any("bridge" in c for c in new["changes"])


def test_a_plain_request_keeps_the_sets_own_style_and_a_played_track_cannot_return(setup):
    A, plan, spare = setup
    seen = []

    def planner(genre, bpm, n, curve, **kw):
        seen.append((n, kw))
        # like the real planner with a named DJ: a played signature track ("a") comes back
        tracks = [entry(A, "a"), entry(A, "pick"), entry(A, "d"), entry(A, "c")][:n]
        return {"genre": "techno", "curve": "level", "styles": plan["styles"], "dj": None,
                "bpm_range": list(bpm), "tracks": tracks,
                "seams": [seam("one"), seam("two"), seam("three")][: n - 1]}  # fmt: skip

    new = change_request(
        plan, 1, {"energy": 0.9}, planner=planner, A=A, scorer=Flat(), spare=spare
    )
    assert seen[0][1]["group"] == ["techno blend"] and seen[0][1]["style"] is None
    assert [n for n, _ in seen] == [2, 3]  # planned one longer until two new tracks are left
    assert ids(new) == ["a", "b", "pick", "d"]
    assert [s["type"] for s in new["seams"]] == ["centre swap", "spare one", "two"]


def test_a_request_the_set_tempo_cannot_serve_says_so(setup):
    A, plan, spare = setup

    def planner(*a, **kw):
        raise ValueError("only 3 candidates")

    with pytest.raises(ValueError, match="at the set's tempo"):
        change_request(plan, 1, {"dj": ["x"]}, planner=planner, A=A, scorer=Flat(), spare=spare)
