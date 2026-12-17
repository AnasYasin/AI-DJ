"""What a DJ does to a track while it plays: repeat, skip, bass cut, echo (src/audio/gimmicks.py)."""

import numpy as np
import pytest

from src.audio.audio_mixer import SR as MIX_SR
from src.audio.audio_mixer import _bands, _fixed_filter, _kicks_late
from src.audio.gimmicks import (
    ECHO_GAIN,
    JOIN_FADE_S,
    add_echo,
    budget,
    even_grid,
    plan_bass_cut,
    plan_fader_cut,
    plan_repeat,
    plan_skip,
    with_bass_cut,
    with_fader_cut,
    with_jump,
)
from src.audio.set_file import build

BEAT = frozenset({"drop", "groove"})
SR = 8000
BAR = 2.0  # seconds: 120 BPM


def sections(*parts):
    """(label, first bar, bar after the last) triples as the segmenter gives them."""
    return [
        {"label": name, "bars": [a, b], "start": a * BAR, "end": b * BAR} for name, a, b in parts
    ]


SEC = sections(("intro", 0, 16), ("drop", 16, 64), ("breakdown", 64, 80), ("drop", 80, 120), ("outro", 120, 136))  # fmt: skip


def repeat_at(short_by, cue_in=8, cue_out=112, in_overlap=16, sec=SEC, offset=0):
    return plan_repeat(sec, 136, cue_in, cue_out, short_by, 8, offset, in_overlap, BEAT)


def skip_at(long_by, cue_in=8, cue_out=112, in_overlap=16, sec=SEC, min_body=24):
    return plan_skip(sec, 136, cue_in, cue_out, long_by, 8, 0, in_overlap, BEAT, min_body)


# ── how many ───────────────────────────────────────────────────────────────────


def test_the_budget_follows_the_genres_djs():
    assert budget("house", 11) == {"repeat": 10, "skip": 3}  # Fred again repeats most
    assert budget("techno", 7) == {
        "repeat": 1,
        "skip": 2,
    }  # Amelie Lens skips more than she repeats
    assert budget("trance", 7) == {"repeat": 3, "skip": 1}  # no DJ of ours: all seven together
    assert budget("techno", 1) == {"repeat": 0, "skip": 0}


# ── repeat ─────────────────────────────────────────────────────────────────────


def test_repeat_takes_the_largest_size_that_fits_what_the_track_is_short_by():
    assert repeat_at(7) is None  # under one phrase: nothing
    assert repeat_at(8)[1] == 8 and repeat_at(20)[1] == 16 and repeat_at(40)[1] == 32


def test_repeat_on_the_latest_phrase_line_inside_one_part_with_a_kick():
    assert repeat_at(16) == (
        104,
        16,
    )  # bars 88 to 104 of the second drop, a phrase before the cue-out
    assert repeat_at(16, offset=4) == (100, 16)  # the track's phrase lines sit at 4, 12, 20, ...


def test_repeat_never_across_two_parts_nor_in_the_overlap_that_brings_the_track_in():
    # the jump has to sit a phrase before the cue-out at 112, and 32 bars back from any line in
    # reach of the second drop would cross into the breakdown: the 32 bars are taken in the first drop
    assert repeat_at(32) == (64, 32)
    # the track comes in over bars 8 to 48: nothing played again starts before bar 48
    jump, back = repeat_at(8, in_overlap=40)
    assert jump - back >= 48


def test_repeat_in_a_part_without_a_kick_only_when_there_is_no_other_and_never_the_outro():
    calm = sections(("intro", 0, 8), ("breakdown", 8, 100), ("outro", 100, 136))
    assert repeat_at(8, cue_in=8, cue_out=96, in_overlap=8, sec=calm) == (88, 8)
    late = sections(("intro", 0, 100), ("outro", 100, 136))
    assert repeat_at(8, cue_in=96, cue_out=136, in_overlap=0, sec=late) is None
    assert repeat_at(8, cue_in=8, cue_out=40, in_overlap=32) is None  # no room


# ── skip ───────────────────────────────────────────────────────────────────────


def test_skip_stays_inside_one_part_with_a_kick():
    assert skip_at(7) is None
    jump, ahead = skip_at(16)
    assert (jump, ahead) == (88, 16)  # bars 88 to 104 of the second drop left out, landing in it
    # 8 bars: the latest line that still lands a phrase before the cue-out
    assert skip_at(8) == (96, 8)


def test_skip_never_from_or_into_a_part_without_a_kick_and_keeps_a_body():
    calm = sections(("intro", 0, 8), ("breakdown", 8, 100), ("outro", 100, 136))
    assert skip_at(16, cue_out=96, in_overlap=8, sec=calm) is None
    assert (
        skip_at(16, min_body=100) is None
    )  # 104 bars of play less 16 is under the body asked for


# ── only where the bar lines can be trusted ─────────────────────────────────────


def test_no_gimmick_where_the_bar_lines_are_not_even():
    bars = np.arange(137) * BAR
    assert even_grid(bars, 80, 110) and even_grid(None, 0, 5)
    broken = bars.copy()
    broken[96:] -= BAR / 2  # one half bar at bar 95, as when a tracker puts two bar lines in a bar
    assert not even_grid(broken, 90, 100) and even_grid(broken, 60, 90)
    # the repeat that sat at bar 104 cannot stay in the second drop (bars 80 to 96 are too few for
    # 16 bars and a clear grid), so it goes to the first drop; the skip does the same
    assert plan_repeat(SEC, 136, 8, 112, 16, 8, 0, 16, BEAT, broken) == (64, 16)
    assert plan_skip(SEC, 136, 8, 112, 16, 8, 0, 16, BEAT, 24, broken) == (40, 16)
    assert plan_bass_cut(BUILD, 100, 0, 96, 0, 8, bars[:101]) == (32, 8)
    odd = bars[:101].copy()
    odd[36:] += 0.4
    assert plan_bass_cut(BUILD, 100, 0, 96, 0, 8, odd) == (72, 4)  # the first drop's bars are off


def test_a_landing_that_has_to_move_too_far_is_no_jump():
    t = click_track()
    heard = iter(
        [0.215, 0.0]
    )  # the measure wants 215 ms, almost half a beat, then says all is well
    assert with_jump(t, 24, -8, SR, measure=lambda tail, head: next(heard)) is None


# ── the jump itself, on a click track ──────────────────────────────────────────


def click_track(n_bars=40):
    """Stereo audio with one click per beat, louder with every bar, so every bar is told apart."""
    audio = np.zeros((int(n_bars * BAR * SR), 2), dtype=np.float32)
    for bar in range(n_bars):
        for beat in range(4):
            audio[int((bar * BAR + beat * BAR / 4) * SR)] = 0.1 + 0.02 * bar
    return {
        "name": "clicks", "audio": audio, "bars": np.arange(n_bars + 1) * BAR,
        "beat_times": np.arange(n_bars * 4) * BAR / 4, "cue_in_bar": 4, "cue_out_bar": 32, "drop_bar": 8,
        "sections": sections(("intro", 0, 8), ("drop", 8, 36), ("outro", 36, 40)),
    }  # fmt: skip


def test_a_repeat_makes_the_track_longer_by_exactly_the_bars_played_again():
    t = click_track()
    longer = with_jump(t, 24, -8, SR)
    assert len(longer["audio"]) == len(t["audio"]) + int(8 * BAR * SR)
    assert longer["cue_out_bar"] == 40 and len(longer["bars"]) == len(t["bars"]) + 8
    # the bar grid stays even across the jump, so every later bar line is on the beat
    assert np.allclose(np.diff(longer["bars"]), BAR) and np.allclose(
        np.diff(longer["beat_times"]), BAR / 4
    )
    assert longer["jump"] == {"kind": "repeat", "at_bar": 24, "bars": 8, "at_s": 48.0, "back_s": 16.0,
                              "moved_ms": 0.0, "offset_ms": 0.0}  # fmt: skip


def test_after_a_repeat_the_audio_is_the_audio_eight_bars_earlier():
    t = click_track()
    longer = with_jump(t, 24, -8, SR)
    at, fade = int(24 * BAR * SR), int(JOIN_FADE_S * SR)
    assert np.array_equal(
        longer["audio"][: at - fade], t["audio"][: at - fade]
    )  # untouched before
    # from the bar line on, sample for sample the eight bars before it, then the track goes on
    assert np.array_equal(
        longer["audio"][at : at + int(8 * BAR * SR)], t["audio"][int(16 * BAR * SR) : at]
    )
    assert np.array_equal(longer["audio"][at + int(8 * BAR * SR) :], t["audio"][at:])
    # the first beat after the jump is the whole first beat of bar 16, on the bar line
    assert longer["audio"][at, 0] == pytest.approx(0.1 + 0.02 * 16, abs=1e-6)


def test_a_skip_makes_the_track_shorter_and_lands_on_the_later_bar():
    t = click_track()
    shorter = with_jump(t, 16, 8, SR)
    at = int(16 * BAR * SR)
    assert len(shorter["audio"]) == len(t["audio"]) - int(8 * BAR * SR)
    assert shorter["cue_out_bar"] == 24 and np.allclose(np.diff(shorter["bars"]), BAR)
    # from the bar line on, sample for sample the file from bar 24
    assert np.array_equal(shorter["audio"][at:], t["audio"][int(24 * BAR * SR) :])
    assert shorter["audio"][at, 0] == pytest.approx(0.1 + 0.02 * 24, abs=1e-6)
    assert shorter["jump"]["kind"] == "skip" and shorter["jump"]["back_s"] == -16.0
    assert [(s["label"], *s["bars"]) for s in shorter["sections"]] == [("intro", 0, 8), ("drop", 8, 28), ("outro", 28, 32)]  # fmt: skip


def test_the_landing_point_moves_until_the_kicks_agree():
    t = click_track()
    heard = iter([0.010, 0.001])  # 10 ms apart, then 1 ms after one move
    longer = with_jump(t, 24, -8, SR, measure=lambda tail, head: next(heard))
    assert longer["jump"]["moved_ms"] == 10.0 and longer["jump"]["offset_ms"] == 1.0
    # the landing point is 10 ms later in the file, so the track is 10 ms shorter than a grid jump
    assert len(longer["audio"]) == len(t["audio"]) + int(8 * BAR * SR) - int(0.010 * SR)
    # bar lines after the jump follow the audio: the file's grid sat 10 ms early at the landing point
    assert longer["bars"][24] == pytest.approx(48.0 - 0.010)
    # a jump that stays off the beat is not made
    assert with_jump(t, 24, -8, SR, measure=lambda tail, head: 0.030) is None


def test_sections_follow_the_longer_track_and_the_files_own_are_kept():
    t = click_track()
    longer = with_jump(t, 24, -8, SR)
    assert [(s["label"], *s["bars"]) for s in longer["sections"]] == [("intro", 0, 8), ("drop", 8, 44), ("outro", 44, 48)]  # fmt: skip
    assert longer["file_sections"] == t["sections"] and longer["drop_bar"] == 8


# ── bass cut ───────────────────────────────────────────────────────────────────

BUILD = sections(("intro", 0, 8), ("drop", 8, 24), ("buildup", 24, 40), ("drop", 40, 72), ("buildup", 72, 76), ("drop", 76, 100))  # fmt: skip


def test_the_bass_cut_sits_on_the_last_bars_of_a_build_up_before_a_drop():
    # the drop at bar 8 has no build-up before it; the one at 40 has 16 bars of it: 8 bars cut
    assert plan_bass_cut(BUILD, 100, 0, 96, 0, 8) == (32, 8)
    # coming in over bars 0 to 48 rules that drop out; the next build-up is 4 bars long: 4 bars cut
    assert plan_bass_cut(BUILD, 100, 0, 96, 48, 8) == (72, 4)
    assert plan_bass_cut(BUILD, 100, 0, 30, 0, 8) is None  # the drop is past the cue-out
    assert plan_bass_cut(sections(("drop", 0, 100)), 100, 0, 96, 0, 8) is None


def tone_track(bass_in_build=1.0):
    """16 bars at the mixer's sample rate: a 60 Hz and a 4 kHz tone, with a build-up over bars 4 to 8."""
    bar = 0.5
    t = np.arange(int(16 * bar * MIX_SR)) / MIX_SR
    low, high = 0.4 * np.sin(2 * np.pi * 60 * t), 0.1 * np.sin(2 * np.pi * 4000 * t)
    low[int(4 * bar * MIX_SR) : int(8 * bar * MIX_SR)] *= bass_in_build
    audio = np.stack([low + high, low + high], axis=1).astype(np.float32)
    return {"audio": audio, "bars": np.arange(17) * bar}, bar


def band_db(x, which):
    return 10 * np.log10(float(np.mean(np.square(_bands(x)[which]))) + 1e-12)


def test_a_bass_cut_takes_the_low_band_out_and_nothing_else():
    t, bar = tone_track()
    cut = with_bass_cut(t, 4, 4, MIX_SR, _bands)
    a, b = int(4.5 * bar * MIX_SR), int(7.5 * bar * MIX_SR)  # inside the cut, clear of its edges
    assert band_db(cut["audio"][a:b], 0) < band_db(t["audio"][a:b], 0) - 40  # the bass is gone
    assert (
        abs(band_db(cut["audio"][a:b], 2) - band_db(t["audio"][a:b], 2)) < 0.1
    )  # the highs are not
    # before the cut and from the drop's bar line on, sample for sample the track it was
    assert np.array_equal(
        cut["audio"][: int(4 * bar * MIX_SR)], t["audio"][: int(4 * bar * MIX_SR)]
    )
    assert np.array_equal(
        cut["audio"][int(8 * bar * MIX_SR) :], t["audio"][int(8 * bar * MIX_SR) :]
    )
    assert cut["bass_cut"]["at_bar"] == 4 and cut["bass_cut"]["bars"] == 4
    assert cut["bass_cut"]["at_s"] == 2.0 and cut["bass_cut"]["end_s"] == 4.0


def test_no_bass_cut_where_the_build_up_has_no_bass_to_cut():
    t, _ = tone_track(bass_in_build=0.1)  # the build-up's bass is 20 dB under the drop's
    assert with_bass_cut(t, 4, 4, MIX_SR, _bands) is None


# ── echo ───────────────────────────────────────────────────────────────────────


def test_an_echo_brings_the_last_beat_back_fading_and_without_bass():
    beat, n = 1000, 8000
    tail = np.zeros(n)
    tail[3000:4000] = 0.5 * np.sin(
        2 * np.pi * 2000 * np.arange(1000) / MIX_SR
    )  # the beat before the cut
    out, echoes = add_echo(np.zeros(n, dtype=np.float32), tail, 4000, beat, lambda x: x)
    assert echoes == 4  # four beats of room after the cut
    peak = [float(np.abs(out[4000 + k * beat : 5000 + k * beat]).max()) for k in range(4)]
    assert peak[0] == pytest.approx(0.5 * ECHO_GAIN, rel=0.02)
    assert all(q == pytest.approx(p * ECHO_GAIN, rel=0.02) for p, q in zip(peak, peak[1:]))
    assert not out[:4000].any()  # nothing before the cut

    # with the mixer's high-pass the echo of a bass tone is far under the tone
    bass = np.zeros(MIX_SR * 2)
    bass[MIX_SR // 2 : MIX_SR] = 0.5 * np.sin(2 * np.pi * 60 * np.arange(MIX_SR // 2) / MIX_SR)
    out, _ = add_echo(np.zeros(MIX_SR * 2, dtype=np.float32), bass, MIX_SR, MIX_SR // 2, lambda x: _fixed_filter(x, 300.0, "highpass"))  # fmt: skip
    assert np.abs(out).max() < 0.5 * ECHO_GAIN * 0.1
    # no room for a beat: the overlap is left as it is
    assert add_echo(np.zeros(100, dtype=np.float32), np.ones(100), 50, 80, lambda x: x)[1] == 0


# ── the set file ───────────────────────────────────────────────────────────────


def test_the_set_file_carries_every_gimmick():
    moves = {
        "a_vol": [(0, 1), (1, 0)],
        "b_vol": [(0, 0), (1, 1)],
        "a_bands": None,
        "b_bands": None,
    }
    plan = {"genre": "techno", "tracks": [{"track_id": f"t{i}", "artist": "a", "title": "T", "key": "Am"} for i in range(2)]}  # fmt: skip
    track = {"name": "t", "rate": 1.0, "gain_db": 0.0, "cue_in_bar": 4, "cue_in_s": 8.0,
             "downbeat_confidence": 0.9, "sections": []}  # fmt: skip
    jump = {"kind": "repeat", "at_bar": 24, "bars": 8, "at_s": 48.0, "back_s": 16.0}
    report = {
        "duration_s": 300.0, "target_bpm": 120.0,
        "tracks": [track | {"bass_cut": {"at_bar": 20, "bars": 4, "at_s": 40.0, "end_s": 48.0}},
                   track | {"jump": jump}],
        "transitions": [{"type": "slam", "bars": 8, "at_s": 100.0, "end_s": 116.0, "lands_on_drop": False,
                         "in_bar": 4, "head_start_s": 8.0, "moves": moves, "echo": {"at_s": 108.0, "beats": 6}}],
    }  # fmt: skip
    made = build(plan, report, curves_root="/nonexistent")
    first, second = made["tracks"]
    # in at 100 s from second 8 of the file; 40 s later it is at second 48 and steps back to 32
    assert second["lanes"]["pos"] == [[100.0, 8.0], [140.0, 48.0], [140.0, 32.0], [300.0, 192.0]]
    assert first["lanes"]["pos"] == [[0.0, 8.0], [116.0, 124.0]]
    # the first track's bass is out from 32 s to 40 s of the set, and back whole on the drop
    low = first["lanes"]["low"]
    assert [32.0, 1.0] in low and [40.0, 1.0] in low and float(np.interp(36, *zip(*low))) == 0
    assert made["events"] == [
        {"t": 32.0, "deck": "A", "track": 1, "kind": "bass_cut", "bars": 4},
        {"t": 108.0, "deck": "A", "track": 1, "kind": "echo", "beats": 6},
        {"t": 140.0, "deck": "B", "track": 2, "kind": "repeat", "bars": 8},
    ]


STEADY = sections(("intro", 0, 8), ("drop", 8, 72), ("breakdown", 72, 88), ("drop", 88, 100))


def fader_at(cue_in=0, cue_out=96, in_overlap=0, sec=STEADY, bar_times=None, busy=()):
    return plan_fader_cut(sec, 100, cue_in, cue_out, 8, 0, in_overlap, {"drop", "groove"}, bar_times, busy)  # fmt: skip


def test_the_fader_cut_sits_on_the_last_bar_of_a_phrase_in_a_steady_part():
    # the drop runs from bar 8 to 72: 16 bars of it before the cut and a phrase after leave the
    # phrase lines 24 to 64, and the one nearest the middle of the play (bar 48) is taken
    assert fader_at() == 47
    assert fader_at(in_overlap=40) == 63  # still coming in until bar 40: 16 steady bars after that
    assert fader_at(cue_out=30) is None  # no phrase of the same part left after the cut
    assert fader_at(sec=sections(("breakdown", 0, 100))) is None  # no kick to cut
    assert fader_at(sec=sections(("drop", 0, 20), ("groove", 20, 100)), cue_out=40) is None
    assert fader_at(busy=[(40, 48)]) == 63  # 16 bars clear of a bass cut on the same track
    uneven = np.arange(101) * BAR
    uneven[46:] += 0.3  # the tracker lost the bar line just before the cut
    assert fader_at(bar_times=uneven) != 47


def faded(style, late=0.0):
    track = click_track() | {"audio": np.ones((int(40 * BAR * SR), 2), dtype=np.float32)}
    made = with_fader_cut(track, 20, SR, style, late, lambda x: x)
    assert np.all(track["audio"] == 1)  # the track it was made from is untouched
    a = made["audio"]
    assert np.all(a[: int((20 * BAR + late) * SR)] == 1)  # and so is everything before the cut
    level = lambda beats: float(a[int((20 * BAR + late + beats * BAR / 4) * SR) + 1, 0])  # noqa: E731
    return made, level


def test_the_fader_moved_by_hand_dips_three_times_and_never_reaches_silence():
    made, level = faded("hand")
    for k in range(3):
        assert level(k + 0.1) == 1 and abs(level(k + 0.7) - 0.12) < 1e-3
    # whole again on every beat, and for a hit that comes 18 ms before it
    assert all(level(b - early) == 1 for b in (1, 2, 3, 3.5, 4) for early in (0, 0.036))
    assert made["audio"].min() > 0.11


def test_the_hard_cut_has_an_echo_in_its_gaps_that_dies_out():
    _, level = faded("echo")
    assert 0.1 < level(0.75) < 1 and 0.1 < level(2.75) < 1  # not silent where the fader is down
    assert level(7) == 1  # the last echo is gone within two beats of the bar


def test_the_fader_follows_the_kicks_not_the_bar_line():
    made, level = faded("hand", late=0.03)
    assert level(1) == 1 and abs(level(0.7) - 0.12) < 1e-3  # timed from 30 ms after the bar line
    assert made["fader_cut"]["at_s"] == 20 * BAR + 0.03


def test_no_fader_cut_where_the_kicks_are_off_the_grid():
    n = int(40 * BAR * MIX_SR)
    t = np.arange(int(0.08 * MIX_SR)) / MIX_SR
    kick = np.sin(2 * np.pi * 60 * t) * np.exp(-t * 40)
    for late, ok in ((0.02, True), (0.18, False)):  # 180 ms: Midnight Stroll, 2026-12-16
        y = np.zeros(n + MIX_SR)
        for k in range(160):
            s = int((k * BAR / 4 + late) * MIX_SR)
            y[s : s + len(kick)] += kick
        got = _kicks_late(
            {"audio": np.stack([y, y], 1), "bars": np.arange(41) * BAR}, 20, 240 / BAR
        )
        assert (got is not None and abs(got - late) < 0.003) if ok else got is None


def test_the_set_file_moves_the_fader_where_the_audio_does():
    plan = {"genre": "techno", "tracks": [{"track_id": "t0", "artist": "a", "title": "T", "key": "Am"}]}  # fmt: skip
    track = {"name": "t", "rate": 1.0, "gain_db": 0.0, "cue_in_bar": 4, "cue_in_s": 8.0, "downbeat_confidence": 0.9,
             "sections": [], "fader_cut": {"at_bar": 24, "at_s": 48.0, "end_s": 50.0, "style": "echo"}}  # fmt: skip
    made = build(plan, {"duration_s": 300.0, "target_bpm": 120.0, "tracks": [track], "transitions": []}, curves_root="/nonexistent")  # fmt: skip
    vol = made["tracks"][0]["lanes"]["vol"]
    level = lambda t: float(np.interp(t, *zip(*vol)))  # noqa: E731
    # second 48 of the file is second 40 of the set; a beat is half a second
    assert [level(40 + k * 0.5 + 0.1) for k in range(4)] == [1, 1, 1, 1]
    assert [level(40 + k * 0.5 + 0.4) for k in range(4)] == [0, 0, 0, 1]
    assert made["events"] == [{"t": 40.0, "deck": "A", "track": 1, "kind": "fader_cut", "bars": 1}]
