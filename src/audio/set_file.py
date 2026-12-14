"""
The set file: one JSON that says what a rendered set did, for a page that shows it.

    python -m src.audio.set_file plan.json report.json set.json

`build` turns a plan and the mixer's render report into tracks with lanes. A lane is a list of
[set second, value] keyframes, linear between them and held at both ends:

    pos    second inside the track's own audio file
    vol    channel fader, 0 to 1
    low, mid, high   EQ gain, 0 to 1
    filt   filter knob, -1 low-pass fully closed, 0 off, +1 high-pass fully up

The values are the envelopes the mixer rendered with (`moves` in the report), so a page that reads
this file cannot disagree with the audio. `events` is empty until the mixer has moves outside a
transition (`src.audio.gimmicks`): repeat, skip, bass_cut, echo.
"""

import json
from pathlib import Path
import sys

import numpy as np

SET_FILE_VERSION = 1
REST = {"vol": 1.0, "low": 1.0, "mid": 1.0, "high": 1.0, "filt": 0.0}
XFADE_POINTS = 13  # an equal-power fade as straight pieces; the largest gap to the curve is 0.002
LEVEL_FLOOR_DB = (
    20.0  # the level curve runs from this far under the track's loudest second up to it
)


def filter_knob(kind: str, hz: float) -> float:
    """A cutoff as a knob position, linear in octaves like the render: 20 Hz to 2 kHz is the
    high-pass half, 20 kHz down to 200 Hz the low-pass half."""
    if kind == "highpass":
        return float(np.clip(np.log(hz / 20.0) / np.log(100.0), 0.0, 1.0))
    return -float(np.clip(np.log(20000.0 / hz) / np.log(100.0), 0.0, 1.0))


def _keys(spec, side: str) -> list[list[float]]:
    """A mixer envelope spec as [fraction, gain] pairs. A name is the equal-power crossfade."""
    if spec is None:
        return []
    if isinstance(spec, str):
        f = np.linspace(0.0, 1.0, XFADE_POINTS)
        g = np.cos(f * np.pi / 2) if side == "a" else np.sin(f * np.pi / 2)
        return [[float(x), float(y)] for x, y in zip(f, g)]
    return [[float(x), float(y)] for x, y in spec]


def _times(keys: list, t0: float, t1: float) -> list[list[float]]:
    return [[round(t0 + f * (t1 - t0), 3), round(v, 4)] for f, v in keys]


def _product(a: list, b: list) -> list[list[float]]:
    """Two envelopes multiplied, as the mixer does with a band's own curve and the lead's mid cut.
    Sampled where either one bends and halfway between, since the product of two ramps curves."""
    if not a or not b:
        return a or b
    xs = sorted({x for x, _ in a} | {x for x, _ in b})
    xs = sorted(set(xs) | {(p + q) / 2 for p, q in zip(xs, xs[1:])})
    at = lambda keys, x: float(np.interp(x, [k[0] for k in keys], [k[1] for k in keys]))  # noqa: E731
    return [[x, at(a, x) * at(b, x)] for x in xs]


def side_lanes(moves: dict, side: str, t0: float, t1: float) -> dict[str, list]:
    """The lanes of one track in one overlap. `side` is "a" for the outgoing track, "b" for the
    incoming one. A control the overlap does not touch gets one keyframe at its rest value."""
    bands = moves.get(f"{side}_bands")
    out = {"vol": _keys(moves.get(f"{side}_vol"), side)}
    for band in ("low", "mid", "high"):
        out[band] = _keys((bands or {}).get(band), side)
    if bands is not None:  # the mixer applies the lead's mid cut only where the recipe has bands
        out["mid"] = _product(out["mid"], _keys(moves.get(f"{side}_mid"), side))
    sweep = moves.get(f"{side}_sweep")
    out["filt"] = [[f, filter_knob(sweep["kind"], hz)] for f, hz in sweep["hz"]] if sweep else []
    return {
        name: _times(keys, t0, t1) if keys else [[round(t0, 3), REST[name]]]
        for name, keys in out.items()
    }


def level_curves(source: str, source_ref: str, root: Path) -> dict:
    """Level and bass of a track per second of its file, 0 to 99, from the measured curves."""
    path = root / source / "curves" / f"{source_ref}.npz"
    if not path.is_file():
        return {}
    z = np.load(path)

    def per_second(x):
        n = len(x) // 4  # the curves are on a 0.25 s grid
        x = x[: n * 4].reshape(n, 4).mean(axis=1)
        top = np.percentile(x, 99)
        return [int(v) for v in np.clip((x - top + LEVEL_FLOOR_DB) / LEVEL_FLOOR_DB, 0.04, 1) * 99]

    return {"level": per_second(z["rms_db"]), "bass": per_second(z["low_db"])}


def build(plan: dict, report: dict, curves_root: str | Path = "data/djdata") -> dict:
    """The set file for a plan and the report of its render."""
    planned, rendered, joins = plan["tracks"], report["tracks"], report["transitions"]
    if not len(planned) == len(rendered) == len(joins) + 1:
        raise ValueError(
            f"plan has {len(planned)} tracks, the render {len(rendered)} and {len(joins)} joins"
        )
    total = float(report["duration_s"])
    tracks, events = [], []
    for i, (p, r) in enumerate(zip(planned, rendered)):
        came, goes = (joins[i - 1] if i else None), (joins[i] if i < len(joins) else None)
        start = came["at_s"] if came else 0.0
        full = came["end_s"] if came else 0.0  # from here the track plays alone
        end = goes["end_s"] if goes else total
        rate = r["rate"]  # stretched seconds times this is seconds in the track's own file
        head = came["head_start_s"] if came else r["cue_in_s"]
        pos = [[start, round(head * rate, 3)], [end, round((head + end - start) * rate, 3)]]
        jump = r.get("jump")
        if jump and head < jump["at_s"] < head + end - start:
            # the position runs to the jump, steps back (a repeat) or ahead (a skip), and runs on:
            # two keyframes at one moment
            at = round(start + jump["at_s"] - head, 3)
            back = jump["back_s"]
            pos = [
                pos[0],
                [at, round(jump["at_s"] * rate, 3)],
                [at, round((jump["at_s"] - back) * rate, 3)],
                [end, round((head + end - start - back) * rate, 3)],
            ]
            events.append(
                {
                    "t": at,
                    "deck": "AB"[i % 2],
                    "track": i + 1,
                    "kind": jump["kind"],
                    "bars": jump["bars"],
                }
            )
        lanes = {"pos": pos}
        into = side_lanes(came["moves"], "b", start, full) if came else None
        out_of = side_lanes(goes["moves"], "a", goes["at_s"], goes["end_s"]) if goes else None
        for name, rest in REST.items():
            lanes[name] = (into[name] if into else [[0.0, rest]]) + (
                out_of[name] if out_of else []
            )
        cut = r.get("bass_cut")
        if cut:
            t0, t1 = round(start + cut["at_s"] - head, 3), round(start + cut["end_s"] - head, 3)
            events.append(
                {
                    "t": t0,
                    "deck": "AB"[i % 2],
                    "track": i + 1,
                    "kind": "bass_cut",
                    "bars": cut["bars"],
                }
            )
            if full <= t0 and t1 <= (
                goes["at_s"] if goes else total
            ):  # where the track plays alone
                down = [
                    [t0, 1.0],
                    [round(t0 + 0.03, 3), 0.0],
                    [round(t1 - 0.005, 3), 0.0],
                    [t1, 1.0],
                ]
                lanes["low"] = sorted(lanes["low"] + down, key=lambda k: k[0])
        if goes and goes.get("echo"):
            events.append(
                {
                    "t": goes["echo"]["at_s"],
                    "deck": "AB"[i % 2],
                    "track": i + 1,
                    "kind": "echo",
                    "beats": goes["echo"]["beats"],
                }
            )
        if not goes:  # the last track stops with the set
            lanes["vol"] += [[total, lanes["vol"][-1][1]], [round(total + 0.1, 3), 0.0]]
        tracks.append(
            {
                "n": i + 1,
                "deck": "AB"[i % 2],
                "track_id": p["track_id"],
                "artist": p["artist"],
                "title": p["title"],
                "key": p["key"],
                "bpm": round(report["target_bpm"] / rate, 2),  # the tempo the mixer measured
                "gain_db": r["gain_db"],
                "shift_ms": came.get("seam_shift_total_ms", 0.0) if came else 0.0,
                "start_s": start,
                "full_s": full,
                "end_s": end,
                "cue_s": lanes["pos"][0][1],
                "cue_bar": came["in_bar"] if came else r["cue_in_bar"],
                "grid_confidence": r["downbeat_confidence"],
                "sections": r["sections"],
                "lanes": lanes,
                **level_curves(p.get("source", ""), p.get("source_ref", ""), Path(curves_root)),
            }
        )
    return {
        "version": SET_FILE_VERSION,
        "genre": plan.get("genre"),
        "bpm": report["target_bpm"],
        "duration_s": total,
        "lufs": report.get("lufs"),
        "tracks": tracks,
        "transitions": [
            {
                "n": k + 1,
                "type": j["type"],
                "planned": j.get("planned"),
                "bars": j["bars"],
                "at_s": j["at_s"],
                "end_s": j["end_s"],
                "lands_on_drop": j["lands_on_drop"],
            }
            for k, j in enumerate(joins)
        ],
        "events": sorted(events, key=lambda e: e["t"]),
    }


if __name__ == "__main__":
    plan_path, report_path, out_path = sys.argv[1:4]
    made = build(
        json.loads(Path(plan_path).read_text()), json.loads(Path(report_path).read_text())
    )
    Path(out_path).write_text(json.dumps(made, separators=(",", ":")))
    print(f"{out_path}: {len(made['tracks'])} tracks, {made['duration_s'] / 60:.1f} min")
