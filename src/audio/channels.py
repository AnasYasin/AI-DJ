"""A planned transition moved channel by channel, at the times a real DJ moved each channel.

`src.models.set_plan` draws one measured transition of the style for every join (`real_moves`). It
says where in the overlap, 0 to 1, each channel of the incoming track was first heard and each
channel of the outgoing one last. `channel_bands` turns that into EQ moves on the musical lines.

The data says when a channel is heard, not how far the knob was turned: the levels here are ours,
untuned, for the ear (Anas, 2026-12-17: most transitions sounded like one track ending and the
next coming up, because fade, melt and wave all swapped everything inside 8 bars).
"""

from __future__ import annotations

import numpy as np

REAL_MOVES = True  # False brings back the one fixed recipe per type
TYPES = frozenset({"fade", "melt", "wave", "blend", "tension", "rise"})
SWAPS = frozenset({"fade", "melt", "wave", "blend"})  # the bass goes over where the DJ's did
MIN_BARS = 16  # under this there is no room to move one channel after the other
BED_DB = -4.5  # the incoming track until it leads: real ones enter at a median -4.4 dB
CLOSED = {"mid": 0.126, "high": 0.15}  # a closed channel: the mids at -18 dB, as `VOICE_DIP_DB`
MOVE_BARS = {"mid": 4, "high": 2}
MAX_BOTH_SING = 2  # bars in which both tracks sing that are let through: the voice head is a hint
BASS_UNDER_DB = 6.0  # the incoming bass counts as there from this far under the outgoing one
A_HOLDS = (
    0.85  # the outgoing track stays at its bed level to here, so its channels are heard leaving
)


def bass_line(pos: float, out_db, in_db, grid: int) -> int:
    """The bar the bass goes over at: the musical line nearest to the DJ's where the incoming track
    has bass of its own. `out_db` and `in_db` are the two tracks' bass levels per bar of the
    overlap. Copied without this, a swap fell where the incoming bass had not started, and the mix
    dropped 9 dB for two bars (2026-12-17)."""
    n = min(len(out_db), len(in_db))
    lines = list(range(grid, n - grid + 1, grid)) or [n // 2]
    # over the 8 bars after it, one of which may be a fill: a 2-bar break there left a 7 dB hole
    there = {k: np.percentile(in_db[k : k + 2 * grid], 20) for k in lines}
    full = np.median(out_db) - BASS_UNDER_DB
    ready = [k for k in lines if there[k] >= full] or [max(lines, key=there.get)]
    return min(ready, key=lambda k: (abs(k - pos * n), -k))


def channel_bands(moves: dict, n_bars: int, grid: int, swap_mids_at: int | None) -> tuple:
    """({"mid", "high"} of the outgoing track, the same of the incoming one) as envelopes.

    `swap_mids_at`: the bar both tracks' mids change hands at, when they may not be heard
    together; None leaves them where the DJ had them."""
    line = lambda pos: round(pos * n_bars / grid) * grid  # noqa: E731
    into = {band: line(moves[f"{band}_in"]) for band in ("mid", "high")}
    out = {band: line(moves[f"{band}_out"]) for band in ("mid", "high")}
    if swap_mids_at is not None:
        into["mid"] = out["mid"] = swap_mids_at
        into["high"] = 0  # or nothing of the incoming track is heard until then
    if min(into.values()) > 0:  # the overlap starts with the first channel that is heard
        into[min(into, key=into.get)] = 0

    def step(at: int, band: str, opens: bool):
        g0, g1 = (CLOSED[band], 1.0) if opens else (1.0, CLOSED[band])
        if at <= 0 and opens:
            return None  # open all the way
        if at >= n_bars and not opens:
            return None  # it leaves with the fader
        at = min(max(at, 1), n_bars - MOVE_BARS[band])
        end = (at + MOVE_BARS[band]) / n_bars
        return [(0.0, g0), (at / n_bars, g0), (end, g1), (1.0, g1)]

    return (
        {band: step(at, band, False) for band, at in out.items()},
        {band: step(at, band, True) for band, at in into.items()},
    )
