"""Where a change to a playing set lands (`src.api.app.where`) and which parts it makes again."""

from datetime import date
import os
import threading
import time
from types import SimpleNamespace
import uuid

from fastapi.testclient import TestClient
import pytest

import src.api.app as app
from src.api.app import NEAR_S, SR, recipe, where


def part(start_s: float, at: float, end_s: float, **more) -> dict:
    tr = [{"at_s": at - start_s}] if at < end_s else []
    return {"zero_n": start_s * SR, "end_n": end_s * SR, "report": {"transitions": tr}} | more


SOLO = part(0, 100, 100)
PARTS = [SOLO, part(100, 400, 460), part(460, 700, 760)]  # tracks 0, 0 into 1, 1 into 2


def test_a_change_comes_after_the_playing_track_when_its_transition_is_far():
    assert where(PARTS, 400 - NEAR_S - 1) == (0, False)
    assert where(PARTS, 700 - NEAR_S - 1) == (1, False)


def test_a_change_close_to_a_transition_comes_after_the_next_track():
    assert where(PARTS, 400 - NEAR_S + 1) == (1, True)
    assert where(PARTS, 430) == (1, True)  # inside the transition


def test_before_the_next_part_is_rendered_the_end_of_the_audio_counts():
    assert where([], 0) == (0, False)
    assert where([SOLO], 100 - NEAR_S - 1) == (0, False)
    assert where([SOLO], 100 - NEAR_S + 1) == (1, True)
    assert where(PARTS[:2] + [PARTS[2] | {"stale": True}], 500) == (2, True)


def test_only_the_parts_after_the_change_have_a_new_recipe():
    t = [{"track_id": x} for x in "abcd"]
    old = {"tracks": t, "seams": [{"type": "blend"}] * 3}
    new = {"tracks": t[:2] + [{"track_id": "x"}] + t[2:], "seams": [{"type": "blend"}] * 4}
    assert recipe(new, 1) == recipe(old, 1)
    assert recipe(new, 2) != recipe(old, 2)
    short = old | {"tracks": [t[0], t[1] | {"short": True}, *t[2:]]}
    assert recipe(short, 1) == recipe(old, 1)  # the part a short track comes in with stays
    assert recipe(short, 2) != recipe(old, 2)
    later = old | {"tracks": [t[0], t[1] | {"min_end": 80}, *t[2:]]}  # leaves at another bar
    assert recipe(later, 1) == recipe(old, 1) and recipe(later, 2) != recipe(old, 2)


def test_tracks_a_change_brings_in_get_gimmicks_and_the_others_keep_theirs(monkeypatch):
    cut = [{"kind": "bass_cut", "at_bar": 64, "bars": 8}]
    monkeypatch.setattr(app, "place", lambda paths, *rest: [cut for _ in paths])
    had = [{"kind": "skip", "at_bar": 40, "bars": 8}]
    plan = {
        "tracks": [{"gimmicks": []}, {"gimmicks": []}, {"gimmicks": had}, {"tempo": 126.0}],
        "seams": [{"type": "cut"}, {"type": "tension"}, {"type": "cut"}],
    }
    app.fill_gimmicks(plan, list("abcd"), 1)
    assert [t["gimmicks"] for t in plan["tracks"]] == [[], [], had, cut]
    assert [s.get("echo") for s in plan["seams"]] == [None, None, True]  # a new cut rings out too
    one_left = {"tracks": [{"gimmicks": []}], "seams": None}
    app.fill_gimmicks(one_left, ["a"], 0)  # nothing to come, no seams: nothing to do
    assert one_left == {"tracks": [{"gimmicks": []}], "seams": None}


# ── several listeners ────────────────────────────────────────────────────────


class Fake:
    """A set without its render threads."""

    def __init__(self, request=None, args=None, summary=""):
        self.id, self.summary, self.stopped = uuid.uuid4().hex[:12], summary, False
        self.seen, self.wake, self.over = time.monotonic(), threading.Event(), None
        self.status = "rendering"
        (app.ROOT / self.id).mkdir(parents=True)
        (app.ROOT / self.id / "0.flac").write_bytes(b"audio")

    here = app.Live.here


@pytest.fixture
def page(monkeypatch, tmp_path):
    """The API with empty sets, a planner that answers at once and no paid call."""
    turn = SimpleNamespace(action="build", request=None, summary="A set.")
    monkeypatch.setattr(app, "ROOT", tmp_path)
    monkeypatch.setattr(app, "SETS", {})
    monkeypatch.setattr(app, "ASKED", {"day": date.min, "n": 0})
    monkeypatch.setattr(app, "Live", Fake)
    monkeypatch.setattr(app, "next_turn", lambda messages: turn)
    monkeypatch.setattr(app, "resolve", lambda request: ({}, []))
    return TestClient(app.app)


def start(page, **more):
    return page.post("/api/sets", json={"messages": [{"role": "user", "content": "x"}]} | more)


def test_a_new_set_leaves_the_other_listeners_alone_and_replaces_only_its_own(page):
    one, two = start(page).json()["id"], start(page).json()["id"]
    assert set(app.SETS) == {one, two} and not app.SETS[one].stopped
    mine = app.SETS[one]
    three = start(page, replaces=one).json()["id"]
    assert set(app.SETS) == {two, three} and mine.stopped
    assert not (app.ROOT / one).exists() and (app.ROOT / two / "0.flac").exists()


def test_a_full_server_says_so_and_a_listener_who_left_makes_room(page, monkeypatch):
    monkeypatch.setattr(app, "SETS_AT_ONCE", 2)
    one, two = start(page).json()["id"], start(page).json()["id"]
    full = start(page)
    assert full.status_code == 503 and "booked out" in full.json()["detail"]
    assert app.ASKED["n"] == 2  # the model was not paid for the one refused
    assert start(page, replaces=two).status_code == 200  # their own place
    app.SETS[one].seen -= app.AWAY_S + 1
    assert start(page).status_code == 200


def test_audio_nobody_came_back_to_is_deleted_and_the_rest_stays(page):
    one, two = start(page).json()["id"], start(page).json()["id"]
    app.SETS[one].seen -= app.KEPT_S + 1
    lost, fresh = app.ROOT / "from_before_a_restart", app.ROOT / "just_made"
    for folder in (lost, fresh):
        folder.mkdir()
    old = time.time() - app.KEPT_S - 60
    os.utime(lost, (old, old))
    app.tidy()
    assert set(app.SETS) == {two}
    assert {p.name for p in app.ROOT.iterdir()} == {two, "just_made"}


def test_a_set_played_to_its_end_leaves_memory_though_the_page_stays_open(page):
    one, two = start(page).json()["id"], start(page).json()["id"]
    app.SETS[one].over = time.monotonic() - app.OVER_S - 1  # and its page still asks every second
    app.SETS[two].over = time.monotonic() - 30
    app.tidy()
    assert set(app.SETS) == {two} and not (app.ROOT / one).exists()


def test_a_set_is_over_at_its_end_and_not_after_going_back_in_it():
    one = app.Live.__new__(app.Live)
    one.id, one.v, one.status, one.note, one.summary = "x", 0, "done", "", ""
    one.lock, one.plan, one.total_s, one.over = threading.RLock(), None, 100.0, None
    one.parts, one.asked, one.new, one.heard = [], set(), set(), 0.0
    one.parts = [SOLO | {"start_n": 0, "tempo": 120.0, "last": True, "rev": 0, "file": "0.flac"}]
    one.state(0, 40.0)
    assert one.over is None
    one.state(0, 99.0)
    since = one.over
    one.state(0, 130.0)
    assert since and one.over == since  # counted from the first time
    one.state(0, 10.0)
    assert one.over is None


def test_a_listener_never_reads_why_something_failed_inside(page):
    class Set(Fake):
        plan, changing = {"tracks": []}, threading.Lock()
        log: list = []
        now = lambda self, shorten: (0, {}, "")  # noqa: E731

        def say(self, event, **data):
            self.log.append(data)

    def refuse(why):
        def replan(plan, now):
            raise ValueError(why)

        with pytest.raises(app.HTTPException) as e:
            app.change(Set(), 0.0, replan)
        return e.value.detail

    assert refuse("only 3 candidates for house (120, 124) — widen the range") == app.NO_CHANGE
    assert refuse("that track is already queued") == "That track is already queued."
    assert "widen" in str(Set.log)  # the reason is in the set's log


def test_the_day_has_a_limit_and_the_next_day_starts_again(page, monkeypatch):
    monkeypatch.setattr(app, "ASKS_A_DAY", 1)
    assert start(page).status_code == 200
    assert start(page).status_code == 429
    app.ASKED["day"] = date(2000, 1, 1)
    assert start(page).status_code == 200


def test_the_password_guards_everything_when_there_is_one(page, monkeypatch):
    monkeypatch.setattr(app, "WRONG", [])
    assert page.get("/api/door").status_code == 200  # none set: a laptop
    monkeypatch.setattr(app, "PASSWORD", "open sesame")
    for path in ("/api/door", "/api/tracks?q=", "/api/sets/x", "/api/sets/x/audio/0/0"):
        assert page.get(path).status_code == 401
    assert start(page).status_code == 401
    assert page.post("/api/door", json={"password": "wrong"}).status_code == 401
    assert page.get("/api/tracks?q=").status_code == 401
    came_in = page.post("/api/door", json={"password": "open sesame"})
    assert came_in.status_code == 200 and "HttpOnly" in came_in.headers["set-cookie"]
    assert "sesame" not in came_in.headers["set-cookie"]  # the browser keeps no password
    assert page.get("/api/door").status_code == page.get("/api/tracks?q=").status_code == 200
    monkeypatch.setattr(app, "PASSWORD", "another one")
    assert page.get("/api/door").status_code == 401  # a new password sends everybody back


def test_guessing_the_password_has_a_limit(page, monkeypatch):
    monkeypatch.setattr(app, "PASSWORD", "open sesame")
    monkeypatch.setattr(app, "WRONG", [])
    tries = [page.post("/api/door", json={"password": str(n)}).status_code for n in range(21)]
    assert tries == [401] * 20 + [429]
    assert page.post("/api/door", json={"password": "open sesame"}).status_code == 429


def test_the_listener_who_runs_out_first_is_rendered_first():
    turns, order = app.Turns(1), []
    turns.take(0)  # the only place is taken

    def render(due):
        turns.take(due)
        order.append(due)
        turns.give_back()

    threads = [threading.Thread(target=render, args=(due,)) for due in (300, 20, 100)]
    for t in threads:
        t.start()
    while len(turns.waiting) < 3:
        time.sleep(0.001)
    turns.give_back()
    for t in threads:
        t.join(5)
    assert order == [20, 100, 300] and turns.free == 1


def test_the_deploy_can_ask_how_the_server_is(page, monkeypatch):
    monkeypatch.setattr(app, "PASSWORD", "open sesame")  # it has no browser and no ticket
    monkeypatch.setattr(app, "library", lambda: ["a", "b", "c"])
    monkeypatch.setattr(app, "gone", lambda: frozenset("a"))
    assert page.get("/api/health").json() == {"tracks": 2, "listening": 0}
    monkeypatch.setattr(app, "gone", lambda: frozenset("abc"))
    assert page.get("/api/health").status_code == 503


def test_only_a_conversation_reaches_the_model(page):
    def ask(*roles, text="x"):
        talk = [{"role": r, "content": text} for r in roles]
        return page.post("/api/sets", json={"messages": talk}).status_code

    assert ask("user") == ask("user", "assistant", "user") == 200
    assert (
        ask("system") == ask("assistant") == ask("user", "assistant") == ask("user", "user") == 422
    )
    assert ask("user", text="x" * 2001) == 422
    assert app.ASKED["n"] == 2  # nothing refused was paid


def test_the_log_takes_no_big_message(page):
    one = start(page).json()["id"]
    url = f"/api/sets/{one}/log"
    assert page.post(url, json={"event": "e", "data": {"a": "x" * 3000}}).status_code == 422


def test_the_server_stretches_fast_and_importing_it_changes_nothing(monkeypatch):
    """Importing the app once made every render of the process use the fast engine (2026-12-17)."""
    for name in app.FAST_STRETCH:
        monkeypatch.setattr(app.audio_mixer, name, getattr(app.audio_mixer, name))
    assert "-3" in app.audio_mixer.STRETCH_ENGINE_ARGS
    app.fast_stretch()
    assert "-2" in app.audio_mixer.STRETCH_ENGINE_ARGS and app.audio_mixer.STRETCH_HEADROOM == 0.25


def test_the_slices_of_a_segment_are_its_samples_and_the_browser_may_keep_them(page):
    import io

    import numpy as np
    import soundfile as sf

    one = start(page).json()["id"]
    folder = app.ROOT / one / "r0"
    folder.mkdir(parents=True, exist_ok=True)
    whole = (np.random.default_rng(0).uniform(-0.5, 0.5, (int(app.SLICE_S * 2.5 * SR), 2))).astype(
        "float32"
    )
    sf.write(str(folder / "0.flac"), whole, SR)
    written = sf.read(str(folder / "0.flac"), dtype="int16")[0]
    got = [page.get(f"/api/sets/{one}/audio/0/0?part={i}") for i in range(4)]
    assert [r.status_code for r in got] == [200, 200, 200, 404]
    assert "immutable" in got[0].headers["cache-control"]
    joined = np.concatenate([sf.read(io.BytesIO(r.content), dtype="int16")[0] for r in got[:3]])
    assert np.array_equal(joined, written)


def test_a_set_that_ended_in_an_error_gives_its_place_to_the_next_listener(page, monkeypatch):
    monkeypatch.setattr(app, "SETS_AT_ONCE", 1)
    one = start(page).json()["id"]
    assert start(page).status_code == 503
    app.SETS[one].status = "error"  # three failed sets kept two listeners out on 2026-12-18
    assert start(page).status_code == 200


def test_a_track_whose_beat_grid_and_tempo_disagree_is_not_offered(monkeypatch, tmp_path):
    import pandas as pd

    for name in ("fits", "half", "unmeasured"):
        (tmp_path / f"{name}.m4a").write_bytes(b"audio")
    rows = pd.DataFrame(
        {
            "track_id": ["a", "b", "c"], "artist": "x", "title": "y", "bpm": [170.0, 165.0, 128.0],
            "key": "Am", "genre": "house", "source": "s", "source_ref": ["fits", "half", "unmeasured"],
            "audio": "full",
        }
    )  # fmt: skip
    bars = pd.DataFrame({"track_id": ["a", "b"], "bar_s": [240 / 166.7, 240 / 123.0]})
    monkeypatch.setattr(app, "load_tracks", lambda **kw: rows.copy())
    monkeypatch.setattr(app, "load_structure", lambda: bars)
    monkeypatch.setattr(app, "HELD", {"s": (tmp_path, "")})
    held = app.library.__wrapped__()["path"]
    assert held.notna().to_dict() == {"a": True, "b": False, "c": False}


def test_a_track_whose_part_does_not_render_leaves_the_set_for_another(monkeypatch, tmp_path):
    """Anas, 2026-12-18: one track that fails does not end the set. Asked of `Live.replace`."""
    tracks = [{"track_id": x, "title": x} for x in "abcd"]
    one = SimpleNamespace(
        id="s", bad=set(), changing=threading.Lock(), request=None, said=[], took=[],
        plan={"tracks": tracks, "queued": ["c"]},
    )  # fmt: skip
    one.say = lambda event, **data: one.said.append(event)
    one.adopt = lambda plan, now: one.took.append((plan, now))

    def replan(plan, now, asked, planner, gone, grow):
        assert "c" in gone and "c" not in plan["queued"] and not grow
        return {"tracks": plan["tracks"][: now + 1] + [{"track_id": "e", "title": "e"}]}

    monkeypatch.setattr(app, "resolve", lambda request: ({}, []))
    monkeypatch.setattr(app, "gone", lambda: frozenset())
    monkeypatch.setattr(app, "change_request", replan)
    assert app.Live.replace(one, 2)  # part 2 brings in track c
    ((plan, now),) = one.took
    assert [t["track_id"] for t in plan["tracks"]] == ["a", "b", "e"] and now == 1
    assert one.bad == {"c"} and one.said == ["track replaced"]
    # the first track failed: the set is planned again without it
    one.planned = lambda: one.said.append("planned") or True
    assert app.Live.replace(one, 0) and one.bad == {"a", "c"} and one.said[-1] == "planned"
    # no end to it is not a set: after `SWAPS` tracks the set ends in its error
    one.bad |= {"x"}
    assert len(one.bad) == app.SWAPS and not app.Live.replace(one, 1)
    # and no other track in the pool ends it too
    one.bad = set()
    monkeypatch.setattr(app, "change_request", lambda *a, **k: 1 / 0)
    assert not app.Live.replace(one, 1)
