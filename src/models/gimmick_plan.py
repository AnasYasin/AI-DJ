"""
The planner's part of the gimmicks: which track of a planned set gets a repeat, a skip, a bass
cut or a fader cut, and at which bar, before anything is rendered.

    place(paths, seam_plan, genre)  ->  per track, a list of {"kind", "at_bar", "bars"}

Until 2026-12-14 the mixer decided them while it rendered, track by track, so the first tracks
that qualified took the set's budget and nothing was known before the render. Here every track's
window is worked out first, with the mixer's own window search on the same segment files, so the
bars are the ones the mixer will find. Then the budget goes to the tracks that need it most: a
repeat to the tracks shortest against their play time, a skip to the longest, a bass cut to the
longest build-ups. Where a gimmick may sit is still `src.audio.gimmicks` (`plan_repeat`,
`plan_skip`, `plan_bass_cut`). The mixer makes each one at the planned bar and keeps the two
checks that need audio: the kicks across a jump, and bass to cut.

An echo belongs to a cut, so `place_echoes` marks the plan's cut seams.
"""

import numpy as np

from src.audio.audio_mixer import (
    BEAT_SECTIONS,
    MIN_BODY_BARS,
    _choose_planned_window,
    _planned_slot,
    _set_grid,
)
from src.audio.gimmicks import (
    ALL,
    BASS_CUTS_A_SET,
    FADER_STYLES,
    budget,
    plan_bass_cut,
    plan_fader_cut,
    plan_repeat,
    plan_skip,
)
from src.data.audio_segmenter import segment


def place(
    track_paths: list,
    seam_plan: list[dict],
    genre: str | None,
    kinds=ALL,
    slot_curve: list[float] | None = None,
    target_bpm: float | None = None,
) -> list[list[dict]]:
    """Per track of a planned set, the gimmicks it gets. Bars are bars of the track's own file."""
    _, max_tail, _, bar_dur_t, phrase, _, target_bars = _set_grid(
        track_paths, genre, target_bpm, None
    )
    n, jumps, cuts, faders = len(track_paths), [], [], []
    for i, p in enumerate(track_paths):
        info = segment(p)
        want, planned = _planned_slot(i, seam_plan, slot_curve, bar_dur_t, phrase)
        want = want or target_bars
        cue_in, cue_out = _choose_planned_window(info, want, max_tail, phrase, planned)
        in_overlap = int(np.ceil(seam_plan[i - 1]["overlap_high"])) if i else 0
        short = want - (cue_out - cue_in) if i else 0  # never the opener
        where = (info["sections"], len(info["bars"]), cue_in, cue_out)
        grid = (phrase, int(info.get("phrase_offset", 0)), in_overlap, BEAT_SECTIONS)
        # Nothing on the last track: the set's total decides where it stops. On the techno sets of
        # 2026-12-14 its build-up sat at bar 184 where the set ended near bar 90, and a repeat
        # given to it lay past the end, so the set's one repeat was never heard.
        if i == n - 1:
            continue
        spot = None
        if short >= 8:
            kind, spot = "repeat", plan_repeat(*where, short, *grid, info["bars"])
        elif -short >= 8:
            kind, spot = "skip", plan_skip(*where, -short, *grid, MIN_BODY_BARS, info["bars"])
        if spot and kind in kinds:
            jumps.append((abs(short), i, kind, spot))
        cut = plan_bass_cut(*where, in_overlap, phrase, info["bars"])
        if cut and "bass_cut" in kinds:
            cuts.append((cut[1], i, cut))
        faders.append((i, where, grid, info["bars"]))
    out: list[list[dict]] = [[] for _ in range(n)]
    left = budget(genre, n)
    for _, i, kind, (at, bars) in sorted(jumps, key=lambda j: -j[0]):  # the furthest off first
        if left[kind]:
            left[kind] -= 1
            out[i].append({"kind": kind, "at_bar": int(at), "bars": int(bars)})
    taken: list[int] = []
    for _, i, (at, bars) in sorted(cuts, key=lambda c: (-c[0], c[1])):  # the longest build-ups
        if len(taken) < BASS_CUTS_A_SET and all(abs(i - j) > 1 for j in taken):
            taken.append(i)
            out[i].append({"kind": "bass_cut", "at_bar": int(at), "bars": int(bars)})
    # A fader cut on every track with a stretch where it plays alone and nothing else is done to it,
    # the styles in turn.
    made = 0
    for i, where, grid, bars in faders:
        busy = [(g["at_bar"], g["at_bar"] + g["bars"]) for g in out[i]]
        bar = plan_fader_cut(*where, *grid, bars, busy)
        if bar is not None and "fader_cut" in kinds and FADER_STYLES:
            style = FADER_STYLES[made % len(FADER_STYLES)]
            out[i].append({"kind": "fader_cut", "at_bar": int(bar), "bars": 1, "style": style})
            made += 1
    return out


def place_echoes(seam_plan: list[dict]) -> None:
    """Every planned cut rings out: the mixer echoes the outgoing track's last beat."""
    for seam in seam_plan:
        if seam["type"] == "cut":
            seam["echo"] = True
