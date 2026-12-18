"""The planner places the gimmicks before the render (src/models/gimmick_plan.py)."""

from src.audio.audio_mixer import _bar_after_jump
import src.models.gimmick_plan as gp


def one_drop(n_bars=200, build_from=None):
    """A track that is one long drop, with a build-up before bar 96 when asked."""
    parts = [("drop", 0, n_bars)]
    if build_from is not None:
        parts = [("drop", 0, build_from), ("buildup", build_from, 96), ("drop", 96, n_bars)]
    return {
        "bpm": 126.0,
        "bars": [1.9 * i for i in range(n_bars + 1)],
        "phrase_offset": 0,
        "sections": [{"label": name, "bars": [a, b]} for name, a, b in parts],
    }


def placed(monkeypatch, infos, windows, play_min=5.0, genre="house"):
    """`place` on tracks whose segment files and windows are given: (cue-in bar, cue-out bar)."""
    seam = {"type": "centre swap", "overlap_low": 16, "overlap_high": 16, "enters_low": 0,
            "enters_high": 16, "play_min": play_min}  # fmt: skip
    monkeypatch.setattr(gp, "segment", lambda path: infos[path])
    monkeypatch.setattr(
        gp,
        "_choose_planned_window",
        lambda info, *rest: next(w for x, w in zip(infos, windows) if x is info),
    )
    return gp.place(
        list(range(len(infos))), [dict(seam) for _ in infos[1:]], genre, target_bpm=126.0
    )


def test_the_repeat_goes_to_the_track_shortest_against_its_play_time(monkeypatch):
    # 5 minutes at 126 BPM is 157 bars heard, 136 after the next overlap. House gives 4 tracks 3 repeats.
    infos = [one_drop() for _ in range(6)]
    windows = [(0, 136), (0, 120), (0, 64), (0, 96), (0, 136), (0, 100)]
    got = placed(monkeypatch, infos, windows)
    kinds = [[g["kind"] for g in track if g["kind"] != "fader_cut"] for track in got]
    assert kinds[0] == []  # never the opener
    assert kinds[2] == ["repeat"] and kinds[3] == ["repeat"]  # 72 and 40 bars short
    assert kinds[4] == []  # plays its time
    assert kinds[5] == []  # the last track, 36 bars short: the set's total decides where it stops
    # a set with one repeat to give gives it to the shortest track, not the first that is short
    one = placed(monkeypatch, infos[:3], windows[:3], genre="techno")
    # techno, 2 plays: 0.19 * 2 is no repeat
    assert all(g["kind"] not in ("repeat", "skip") for t in one for g in t)
    assert got[2][0]["bars"] == 32 and got[2][0]["at_bar"] % 8 == 0


def test_a_long_track_skips_but_never_the_last_one(monkeypatch):
    infos = [one_drop(400) for _ in range(5)]
    windows = [(0, 136), (0, 200), (0, 136), (0, 136), (0, 220)]
    got = placed(monkeypatch, infos, windows)  # house: 0.28 * 4 plays is one skip
    assert got[1][0]["kind"] == "skip" and got[4] == []


def test_bass_cuts_go_to_the_longest_build_ups_never_two_tracks_in_a_row_nor_the_last(monkeypatch):
    infos = [
        one_drop(build_from=b) for b in (88, 80, 80, 88, 80)
    ]  # 8, 16, 16, 8, 16 bars of build-up
    got = placed(monkeypatch, infos, [(0, 136)] * 5)
    cuts = [[(g["at_bar"], g["bars"]) for g in t if g["kind"] == "bass_cut"] for t in got]
    assert cuts[1] == [(88, 8)]  # a 16-bar build-up loses its last 8 bars of bass
    assert cuts[2] == []  # the track after one with a cut
    assert cuts[3] == [(92, 4)] and cuts[0] == []  # two a set
    assert cuts[4] == []  # the last track: the set's length decides where it stops


def test_every_track_that_plays_alone_for_a_while_gets_a_fader_cut_the_styles_in_turn(monkeypatch):
    infos = [one_drop(build_from=80 if i == 1 else None) for i in range(5)]
    windows = [(0, 136)] * 3 + [(0, 30), (0, 136)]
    got = placed(monkeypatch, infos, windows, genre="techno", play_min=5.0)
    faders = [[(g["at_bar"], g["style"]) for g in t if g["kind"] == "fader_cut"] for t in got]
    # bar 71 and 79 are the last of the phrase nearest the middle of what the track plays alone
    assert faders[0] == [(71, "hand")] and faders[2] == [(79, "hand")]
    # bass cut on bars 88 to 96 before the drop: the fader cut keeps 16 bars away from it
    assert faders[1] == [(71, "echo")]
    assert faders[3] == faders[4] == []  # alone too short, and never the last track
    monkeypatch.setattr(gp, "FADER_STYLES", ())
    off = placed(monkeypatch, infos, windows, genre="techno")
    assert all(g["kind"] != "fader_cut" for t in off for g in t)


def test_every_planned_cut_gets_an_echo():
    seams = [{"type": "cut"}, {"type": "tension"}]
    gp.place_echoes(seams)
    assert seams == [{"type": "cut", "echo": True}, {"type": "tension"}]


def test_a_planned_bar_moves_with_the_jump_before_it():
    repeat = {"kind": "repeat", "at_bar": 100, "bars": 8}
    skip = {"kind": "skip", "at_bar": 100, "bars": 8}
    assert _bar_after_jump(90, repeat) == 90 and _bar_after_jump(120, repeat) == 128
    assert _bar_after_jump(120, skip) == 112 and _bar_after_jump(104, skip) is None
    assert _bar_after_jump(120, None) == 120
