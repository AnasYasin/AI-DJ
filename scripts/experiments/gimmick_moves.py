"""
Repeats and skips inside a track, counted in the DJ sets we hold.

    python -m scripts.experiments.gimmick_moves        # prints the tables, writes the moves

`data/djdata/djs/out/presence.csv` says, for every 10 s window of a set in which a track is heard,
where in the track's own file the audio is (`record_at_s`). A track that plays straight keeps one
offset between set time and file time. A change of that offset that holds is a move: back is a part
played again, ahead is a part left out.

A window's best offset can be a wrong match, since dance music repeats itself. So an offset counts
only when it holds for 30 s, and a change that later returns to an earlier offset is thrown out.
What is left is checked against one thing that needs no fingerprint: a track heard for longer than
it is long must have repeated. Numbers of 2026-12-14 are in docs/WEB_APP.md.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/djdata/djs/out")
SEGMENTS = Path("data/djdata/djs/segments")
MOVES = Path("data/interim/gimmick_moves_djs.csv")
SAME_S = 2.6  # two windows are at one offset within this (positions are known to about 5 s)
HOLD_WINDOWS = 3  # an offset has to hold this many 10 s windows
MIN_WINDOWS = 12  # a play is counted from two minutes heard


def find_moves() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(moves, plays): every held change of offset, and the confident plays they were looked for in."""
    presence = pd.read_csv(OUT / "presence.csv")
    plays = pd.read_csv(OUT / "plays.csv", low_memory=False)
    plays = plays[(plays.is_control == 0) & (plays.confidence == "confident")]
    cols = ["mix_id", "track_id", "rate", "dj", "genre", "track_len_s", "played_bpm"]
    cols += ["first_heard_s", "last_heard_s", "played_from_s", "played_to_s"]
    m = presence.merge(plays[cols], on=["mix_id", "track_id"])
    m = m[m.state == "present"].sort_values(["mix_id", "track_id", "window_start_s"])
    m["off"] = m.record_at_s - m.rate * m.window_start_s
    rows, counted = [], []
    for (mix, track), g in m.groupby(["mix_id", "track_id"]):
        if len(g) < MIN_WINDOWS:
            continue
        r, off, w = g.iloc[0], g.off.to_numpy(), g.window_start_s.to_numpy()
        counted.append((mix, track))
        runs, s = [], 0
        for i in range(1, len(off) + 1):
            if i == len(off) or abs(off[i] - off[s]) > SAME_S or w[i] - w[i - 1] > 20:
                runs.append((s, i - 1, float(np.median(off[s:i]))))
                s = i
        held = []
        for run in (x for x in runs if x[1] - x[0] + 1 >= HOLD_WINDOWS):
            if held and abs(run[2] - held[-1][2]) <= SAME_S:
                held[-1] = (held[-1][0], run[1], held[-1][2])
            else:
                held.append(run)
        seen = [held[0][2]] if held else []
        for a, b in zip(held, held[1:]):
            if any(abs(b[2] - o) <= SAME_S for o in seen[:-1]):
                continue  # back at an earlier offset: a wrong match, not a move
            seen.append(b[2])
            bpm = r.played_bpm if r.played_bpm == r.played_bpm and r.played_bpm > 0 else 125
            rows.append(
                {
                    "dj": r.dj, "genre": r.genre, "mix_id": mix, "track_id": track,
                    "jump_s": b[2] - a[2], "bars": (b[2] - a[2]) / (240 / bpm),
                    "to_end_s": r.last_heard_s - w[b[0]],
                    "pos_before": float(g.record_at_s.iloc[a[1]]),
                    "pos_after": float(g.record_at_s.iloc[b[0]]),
                }
            )  # fmt: skip
    counted = pd.DataFrame(counted, columns=["mix_id", "track_id"]).merge(
        plays, on=["mix_id", "track_id"]
    )
    return pd.DataFrame(rows), counted


def section(track_id: str, pos: float) -> str:
    path = SEGMENTS / f"{track_id}.json"
    if not path.is_file():
        return "no file"
    for s in json.loads(path.read_text())["sections"]:
        if s["start"] <= pos < s["end"]:
            return s["label"]
    return "outside"


if __name__ == "__main__":
    moves, plays = find_moves()
    MOVES.parent.mkdir(parents=True, exist_ok=True)
    moves.to_csv(MOVES, index=False)
    back, ahead = moves[moves.jump_s < 0], moves[moves.jump_s > 0]
    print(f"{len(plays)} plays, {len(back)} repeats, {len(ahead)} skips -> {MOVES}")
    for by in ("dj", "genre"):
        n = plays.groupby(by).size()
        table = pd.DataFrame(
            {"plays": n, "repeats": back.groupby(by).size(), "skips": ahead.groupby(by).size()}
        )
        table = table.fillna(0).astype(int)
        table["repeats per play"] = (table.repeats / table.plays).round(2)
        table["skips per play"] = (table.skips / table.plays).round(2)
        print(f"\n{table.to_string()}")
    for name, d in (("repeat", back), ("skip", ahead)):
        b = d.bars.abs()
        on8 = ((b % 8 < 1) | (b % 8 > 7)).mean()
        print(f"\n{name}: bars at the quartiles {b.quantile([0.25, 0.5, 0.75]).round(0).tolist()}, "
              f"within a bar of a multiple of 8: {on8:.0%} (chance 25 %), "
              f"in the last 90 s of the play: {(d.to_end_s < 90).mean():.0%}")  # fmt: skip
        to = pd.Series([section(t, p) for t, p in zip(d.track_id, d.pos_after)])
        left = pd.Series([section(t, p) for t, p in zip(d.track_id, d.pos_before)])
        print("  goes to:", (to.value_counts(normalize=True).head(6) * 100).round(0).to_dict())
        print(
            "  leaves -> goes to:",
            ((left + " -> " + to).value_counts(normalize=True).head(4) * 100).round(0).to_dict(),
        )
    # the check without a fingerprint: heard for longer than the track is long
    k = back.groupby(["mix_id", "track_id"]).size().rename("n").reset_index()
    p = plays.merge(k, on=["mix_id", "track_id"], how="left").fillna({"n": 0})
    over = (p.last_heard_s - p.first_heard_s) - p.track_len_s / p.rate > 10
    for label, rows in (
        ("no repeat found", p.n == 0),
        ("one", p.n == 1),
        ("two or more", p.n >= 2),
    ):
        print(
            f"heard longer than the whole track, {label}: {over[rows].mean():.0%} of {rows.sum()} plays"
        )
