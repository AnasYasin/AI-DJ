"""Changing a running set: a picked track comes next, or a new request takes over (src/models/replan.py)."""

import numpy as np
import pandas as pd
import pytest

from src.models.replan import (
    BRIDGE_PLAY_MIN,
    TEMPO_STEP,
    add_track,
    change_request,
    drop_last,
    move_tracks,
    pair_quality,
    pick_bridge,
    reorder_queue,
)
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


def tail_of(A, *tids):
    """A planner that answers with these tracks, and remembers the tempo window it was asked for."""
    seen = {}

    def planner(genre, bpm, n, curve, **kw):
        seen.update(bpm=bpm, n=n, **kw)
        return {"genre": "techno", "curve": "level", "styles": [{"group": "techno blend", "dj": None}],
                "dj": None, "bpm_range": list(bpm), "tracks": [entry(A, t) for t in tids][:n],
                "seams": [seam("melt")] * (min(n, len(tids)) - 1)}  # fmt: skip

    return planner, seen


def test_the_set_follows_the_picked_track(setup):
    A, plan, spare = setup
    planner, seen = tail_of(A, "pick", "mid", "d")
    new = add_track(plan, "pick", now=1, planner=planner, A=A, spare=spare)
    # the picked track comes next, and what follows was planned starting from it
    assert ids(new) == ["a", "b", "pick", "mid", "d"] and new["kept_until"] == 2
    assert seen["seed_track"] == "pick" and seen["n"] == 3 and seen["group"] == ["techno blend"]
    assert {"a", "b"} <= seen["exclude_ids"] and "pick" not in seen["exclude_ids"]
    # the join into the picked track takes the move the plan had there, the tail its own seams
    assert [s["type"] for s in new["seams"]] == ["centre swap", "end swap", "melt", "melt"]
    assert [t["n"] for t in new["tracks"]] == [1, 2, 3, 4, 5] and new["queued"] == ["pick"]
    # what has played keeps its render times, and a set at one tempo carries no tempo on its tracks
    assert new["tracks"][1]["start"] == "5:00" and not any("tempo" in t for t in new["tracks"])
    assert new["tracks"][2]["d_bpm"] == pytest.approx(1.0) and "render" not in new


def test_the_old_plan_stays_when_the_planner_cannot_start_from_the_picked_track(setup):
    A, plan, spare = setup

    def planner(*a, **kw):
        raise KeyError("pick")

    new = add_track(plan, "pick", now=1, planner=planner, A=A, spare=spare)
    assert ids(new) == ["a", "b", "pick", "c", "d"]
    assert [s["type"] for s in new["seams"]] == ["centre swap", "end swap", "spare one", "tension"]
    assert any("stay as planned" in c for c in new["changes"])


def test_a_track_at_a_far_tempo_is_pitched_toward_the_set_and_the_set_goes_on_there(setup):
    A, plan, spare = setup
    A = pool(ROWS + [("x1", 141, 0.2, "Am", "X1", "techno"), ("x2", 139, 0.2, "Am", "X2", "techno")])  # fmt: skip
    planner, seen = tail_of(A, "far", "x1", "x2")
    new = add_track(plan, "far", now=1, planner=planner, A=A, spare=spare)  # 140 BPM in a 126 set
    assert ids(new) == ["a", "b", "far", "x1", "x2"]
    # as far toward the set as a track is pitched: 140 at 7 % slower
    assert [t["tempo"] for t in new["tracks"]] == [126, 126, 130.54, 130.54, 130.54]
    assert seen["bpm"][0] < 130.54 < seen["bpm"][1] and seen["bpm"][0] > 124
    assert new["seams"][1]["type"] == "cut" and any("pitched to 131" in c for c in new["changes"])
    # two far picks of about one tempo are pitched to one tempo and blend (137 then 140 BPM)
    A2 = pool(ROWS + [("far2", 137, 0.2, "Am", "Far2", "techno")])
    two = add_track(plan, "far2", now=1, planner=None, A=A2, spare=spare)
    two = add_track(two, "far", now=1, planner=None, A=A2, spare=spare)
    assert ids(two)[2:4] == ["far2", "far"] and [t["tempo"] for t in two["tracks"][2:4]] == [130.54] * 2  # fmt: skip
    assert two["seams"][1]["type"] == "cut" and two["seams"][2]["type"] != "cut"
    # 3 % away is blended at the set's tempo like any other track
    planner, _ = tail_of(A, "mid", "c", "d")
    assert (
        "tempo"
        not in add_track(plan, "mid", now=1, planner=planner, A=A, spare=spare)["tracks"][2]
    )


def test_a_key_far_from_the_track_before_comes_in_on_a_cut(setup):
    A, plan, spare = setup
    A = pool(ROWS + [("clash", 126, 0.2, "D#m", "K", "techno")])  # Am to D#m: 6 steps on the wheel
    planner, _ = tail_of(A, "clash", "c", "d")
    cut = seam("cut") | {"overlap_high": 5.6}
    new = add_track(plan, "clash", now=1, planner=planner, A=A, spare=spare, cut=cut)
    assert new["seams"][1]["type"] == "cut" and new["seams"][1]["play_min"] == 5.0
    assert any("its key is far" in c for c in new["changes"])
    same_key = add_track(plan, "pick", now=1, planner=planner, A=A, spare=spare, cut=cut)
    assert same_key["seams"][1]["type"] == "end swap"


def test_refusals(setup):
    A, plan, spare = setup
    with pytest.raises(ValueError, match="already played"):
        add_track(plan, "a", now=1, A=A, spare=spare)
    with pytest.raises(ValueError, match="not a track"):
        add_track(plan, "nobody", now=1, A=A, spare=spare)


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
    assert any("faster or slower moves the tempo" in c for c in new["changes"])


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


def test_faster_moves_the_tempo_after_the_current_track_with_a_bridge_half_way(setup):
    A, plan, spare = setup
    A = pool(ROWS + [("f2", 134, 0.21, "Am", "F2", "techno"), ("f3", 133, 0.21, "Am", "F3", "techno")])  # fmt: skip
    planner, seen = tail_of(A, "fast", "f2")
    new = change_request(plan, 1, {"tempo_step": 1, "bpm": (120.0, 124.0)}, planner=planner, A=A, scorer=Flat(), spare=spare)  # fmt: skip
    to = 126 * (1 + TEMPO_STEP)
    # the tail is planned around the new tempo, whatever tempo range the request carries
    assert seen["bpm"][0] < to < seen["bpm"][1] and seen["bpm"][0] > 126
    assert ids(new) == ["a", "b", "mid", "fast", "f2"]
    # what has played keeps the old tempo, the bridge plays half way, the tail at the new tempo
    assert [t["tempo"] for t in new["tracks"]] == pytest.approx(
        [126, 126, (126 * to) ** 0.5, to, to], abs=0.01
    )
    # two tempos are never blended: both joins of the bridge are cuts, the others stay as planned
    assert [s["type"] for s in new["seams"]] == ["centre swap", "cut", "cut", "melt"]
    assert any("from 126 to 134 BPM" in c for c in new["changes"])
    # slower from there goes back down, from the tempo the last track plays at
    planner, seen = tail_of(A, "c", "d")
    back = change_request(new, 3, {"tempo_step": -1}, planner=planner, A=A, scorer=Flat(), spare=spare)  # fmt: skip
    assert back["tracks"][-1]["tempo"] == pytest.approx(to / (1 + TEMPO_STEP), abs=0.01)
    assert back["tracks"][3]["tempo"] == pytest.approx(to, abs=0.01)
    # a track picked before the new tempo is reached plays at it, and so does what follows
    planner, seen = tail_of(A, "f3", "fast", "f2")
    queued = add_track(new, "f3", now=1, planner=planner, A=A, spare=spare + spare)
    assert ids(queued)[:3] == ["a", "b", "f3"]
    assert [t["tempo"] for t in queued["tracks"]] == pytest.approx([126, 126] + [to] * 3, abs=0.01)
    assert seen["bpm"][0] < to < seen["bpm"][1]


def test_picked_tracks_queue_in_the_order_they_were_picked_and_can_be_reordered(setup):
    A, plan, spare = setup
    A = pool(ROWS + [("pick2", 126, 0.2, "Am", "P2", "techno")])
    planner, seen = tail_of(A, "pick", "b", "c", "d")
    one = add_track(plan, "pick", now=0, planner=planner, A=A, spare=spare)
    planner, seen = tail_of(A, "pick2", "c", "d", "b")
    two = add_track(one, "pick2", now=0, planner=planner, A=A, spare=spare + spare)
    # the second pick goes behind the first, and the set is planned on from the last pick
    assert ids(two) == ["a", "pick", "pick2", "c", "d", "b"] and two["queued"] == ["pick", "pick2"]
    assert seen["seed_track"] == "pick2" and "pick" in seen["exclude_ids"]
    assert two["kept_until"] == 1 and len(two["seams"]) == 5
    with pytest.raises(ValueError, match="already queued"):
        add_track(two, "pick", now=0, planner=planner, A=A, spare=spare)
    # a new order: the set is planned on from the track that is now last in the queue
    planner, seen = tail_of(A, "pick", "d", "c", "b")
    turned = reorder_queue(
        two, ["pick2", "pick"], now=0, planner=planner, A=A, spare=spare + spare
    )
    assert ids(turned) == ["a", "pick2", "pick", "d", "c", "b"] and seen["seed_track"] == "pick"
    assert turned["queued"] == ["pick2", "pick"]
    with pytest.raises(ValueError, match="exactly the queued tracks"):
        reorder_queue(two, ["pick2"], now=0, planner=planner, A=A, spare=spare)
    # without a planner a pick is only put in: the tracks to come stay
    put = add_track(plan, "pick", now=0, planner=None, A=A, spare=spare)
    assert ids(put) == ["a", "pick"] + ids(plan)[1:]
    # a pick moved freely among the tracks to come: the tracks stay, only their places change
    freely = move_tracks(two, ["c", "pick2", "d", "pick", "b"], now=0, A=A, spare=spare + spare)
    assert ids(freely) == ["a", "c", "pick2", "d", "pick", "b"] and len(freely["seams"]) == 5
    with pytest.raises(ValueError, match="have not started"):
        move_tracks(two, ["a", "c"], now=0, A=A, spare=spare)
    # a new request keeps what the listener picked and replans what comes after it
    planner, _ = tail_of(A, "d", "c")
    new = change_request(two, 0, {"energy": 0.9}, n_tail=2, planner=planner, A=A, scorer=Flat(), spare=spare)  # fmt: skip
    assert ids(new)[:3] == ["a", "pick", "pick2"] and set(ids(new)[3:]) == {"c", "d"}
    assert any("queued tracks stay next" in c for c in new["changes"])
    # once a queued track plays, only the ones still waiting are the queue
    planner, _ = tail_of(A, "mid", "c")
    later = add_track(two, "mid", now=1, planner=planner, A=A, spare=spare + spare)
    assert ids(later)[:4] == ["a", "pick", "pick2", "mid"] and later["queued"] == ["pick2", "mid"]


def test_a_shorter_set_loses_tracks_from_the_end_and_never_a_started_or_picked_one():
    plan = {
        "tracks": [{"track_id": x} for x in "abcdef"],
        "seams": [{"type": "blend"}] * 5,
        "render": {"target_bpm": 128},
    }
    out = drop_last(plan, 2, 0)
    assert [t["track_id"] for t in out["tracks"]] == list("abcd") and len(out["seams"]) == 3
    assert "render" not in out and len(plan["tracks"]) == 6  # the old plan is not touched
    # the playing track and the one after it stay, however much is asked
    assert len(drop_last(plan, 9, 3)["tracks"]) == 5
    assert len(drop_last(plan, 2, 5)["tracks"]) == 6
    # a picked track stays, and so does everything before it
    assert len(drop_last(plan | {"queued": ["e"]}, 3, 0)["tracks"]) == 5


def test_a_tail_of_one_track_keeps_the_seams_and_an_ending_does_not_grow_by_its_bridge(setup):
    A, plan, spare = setup
    one, _ = tail_of(A, "pick")
    # seen 2026-12-15: one new track at the end left the plan without seams, and the render crashed
    new = change_request(plan, 3, {}, 1, planner=one, A=A, scorer=Flat(), spare=spare)
    assert ids(new) == ["a", "b", "c", "d", "pick"] and len(new["seams"]) == 4
    # the real planner gives no seams at all for one track
    bare = lambda *a, **kw: one(*a, **kw) | {"seams": None}  # noqa: E731
    new = change_request(plan, 3, {}, 1, planner=bare, A=A, scorer=Flat(), spare=spare)
    assert len(new["seams"]) == 4

    B = pool(ROWS + [("h1", 127, 0.45, "Em", "H1", "house"), ("h2", 127, 0.45, "Em", "H2", "house"),
                     ("link", 126, 0.32, "Am", "L", "house")])  # fmt: skip

    def house(genre, bpm, n, curve, **kw):
        return {"genre": "house", "curve": "level", "styles": [{"group": "house blend"}], "dj": None,
                "bpm_range": list(bpm), "tracks": [entry(B, "h1"), entry(B, "h2")], "seams": [seam("melt")]}  # fmt: skip

    ask = {"genre": "house"}
    kw = dict(planner=house, A=B, scorer=Flat(), spare=spare)
    assert ids(change_request(plan, 1, ask, **kw)) == ["a", "b", "link", "h1", "h2"]
    new = change_request(plan, 1, ask, grow=False, **kw)  # the bridge takes the last slot
    assert ids(new) == ["a", "b", "link", "h1"] and len(new["seams"]) == 3


def test_a_picked_track_dragged_down_the_list_survives_a_new_request(setup):
    A, plan, spare = setup
    plan = plan | {"queued": ["d"]}  # picked, then dragged to the end of the list
    new_tail, _ = tail_of(A, "pick")
    # seen 2026-12-15: "harder" after a reorder planned the picked track away
    new = change_request(plan, 0, {}, 1, planner=new_tail, A=A, scorer=Flat(), spare=spare)
    assert ids(new) == ["a", "d", "pick"] and len(new["seams"]) == 2


def test_an_ending_that_is_all_picked_tracks_stays_and_the_set_does_not_grow(setup):
    A, plan, spare = setup
    plan = plan | {"queued": ["c", "d"]}
    never = lambda *a, **kw: 1 / 0  # noqa: E731
    new = change_request(plan, 1, {}, planner=never, A=A, scorer=Flat(), spare=spare, grow=False)
    assert ids(new) == ["a", "b", "c", "d"] and len(new["seams"]) == 3
