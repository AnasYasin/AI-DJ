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

`moments` says what the DJ is doing, for a page's headline: a list of {t, kind, deck} that covers
the set from 0 with no two at once, so a page takes the last one before now and maps its kind to
words. The times are the breakpoints of the same envelopes the lanes are made of. Kinds:

    from a transition   track_in, handover, fade_out, bass_swap, bass_out, no_bass, bass_in,
                        filter_out, filter_open, cut_coming, cut, two_tracks
    from a gimmick      bass_cut, repeat, skip, echo, fader_cut
    between them        the section the playing track is in (intro, buildup, drop, breakdown,
                        groove, outro), or "playing" where it has none; "end" closes the set

A set whose tempo changes (`src.audio.tempo_sections`) carries `tempo`, the set's tempo as a lane.
"""

import json
from pathlib import Path
import sys

import numpy as np

from src.audio.gimmicks import fader_keys

SET_FILE_VERSION = 2  # 2: `moments`, and the high-pass knob rests at 25 Hz
CUT_FADER_S = 0.05  # how long a fader takes to drop on a cut at a tempo change
MIN_MOMENT_S = 1.2  # a moment shorter than this would only flicker on a page
SECTIONS = ("intro", "buildup", "drop", "breakdown", "groove", "outro")
REST = {"vol": 1.0, "low": 1.0, "mid": 1.0, "high": 1.0, "filt": 0.0}
# The segmenter calls every loud part with a kick a drop, which is half of a track. On 500 tracks
# the bass step in the middle of such a part is 2.4 dB or less 95 times in 100 (2026-12-17).
DROP_STEP_DB = 3.0  # the bass comes in by this much where a drop is said
DROP_BARS = 16  # and it is said for this long: after it the part just plays on
XFADE_POINTS = 13  # an equal-power fade as straight pieces; the largest gap to the curve is 0.002
LEVEL_FLOOR_DB = (
    20.0  # the level curve runs from this far under the track's loudest second up to it
)


HIGHPASS_OFF_HZ = 25.0  # at and under this the mixer does not filter (`_fixed_filter`)


def filter_knob(kind: str, hz: float) -> float:
    """A cutoff as a knob position, linear in octaves like the render: 25 Hz to 2 kHz is the
    high-pass half, 20 kHz down to 200 Hz the low-pass half. The high-pass half starts where the
    mixer stops filtering, so the knob is at rest exactly when the filter is off. Counted from
    20 Hz, the 25 Hz a rise ends on read 0.0485 and a page lit FILTER for three minutes."""
    if kind == "highpass":
        span = np.log(2000.0 / HIGHPASS_OFF_HZ)
        return float(np.clip(np.log(hz / HIGHPASS_OFF_HZ) / span, 0.0, 1.0))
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


def _moving(keys: list) -> list[tuple[float, float]]:
    """The (from, to) fractions over which an envelope changes value."""
    return [(a[0], b[0]) for a, b in zip(keys, keys[1:]) if a[1] != b[1]]


def transition_spans(join: dict, a: str, b: str) -> list[tuple]:
    """What happens inside one overlap as (from s, to s, weight, kind, deck). `a` is the deck of
    the outgoing track, `b` of the incoming one. Where two overlap, the heavier one is shown."""
    moves, t0, t1 = join["moves"], join["at_s"], join["end_s"]
    at = lambda f: t0 + f * (t1 - t0)  # noqa: E731
    spans = [(0.0, 1.0, 1, "two_tracks", b)]
    b_vol = moves.get("b_vol")
    if join["type"] == "slam":
        cut = _moving(_keys(b_vol, "b"))[0][0]  # the incoming fader jumps up here
        spans += [(0.0, cut, 2, "cut_coming", b), (cut, 1.0, 5, "cut", b)]
    elif not isinstance(b_vol, str) and len(b_vol) == 5:  # the lead: in under, hold, hand over
        spans += [
            (0.0, b_vol[1][0], 4, "track_in", b),
            (b_vol[2][0], b_vol[3][0], 4, "handover", b),
            (b_vol[3][0], 1.0, 2, "fade_out", a),
        ]
    out = _moving(_keys((moves.get("a_bands") or {}).get("low"), "a"))
    inn = _moving(_keys((moves.get("b_bands") or {}).get("low"), "b"))
    if len(out) == len(inn) == 1:  # each low EQ moves once
        if out[0][0] == inn[0][0]:
            spans.append((*out[0], 5, "bass_swap", b))
        else:
            spans += [
                (*out[0], 5, "bass_out", a),
                (out[0][1], inn[0][0], 3, "no_bass", b),
                (*inn[0], 5, "bass_in", b),
            ]
    for side, kind, deck in (("a", "filter_out", a), ("b", "filter_open", b)):
        sweep = moves.get(f"{side}_sweep")
        knob = [[f, filter_knob(sweep["kind"], hz)] for f, hz in sweep["hz"]] if sweep else []
        spans += [(f0, f1, 3, kind, deck) for f0, f1 in _moving(knob)]
    return [(at(f0), at(f1), w, kind, deck) for f0, f1, w, kind, deck in spans]


def said_sections(sections: list, bass: list, bar: float) -> list:
    """The sections as a page names them: a drop only where the bass comes in, for its first bars.
    `bass` is the curve of `level_curves`; a track without one keeps its drops. `bar` in seconds."""
    said, n = [], round(4 * bar)
    for i, (start, label) in enumerate(sections):
        if label != "drop":
            said.append([start, label])
            continue
        at = round(start)
        before, after = bass[max(0, at - n) : at], bass[at : at + n]
        step = np.median(after) - np.median(before) if before and after else 99 * (not bass)
        if i and step * LEVEL_FLOOR_DB / 99 >= DROP_STEP_DB:
            said.append([start, "drop"])
            start += DROP_BARS * bar
        if i + 1 == len(sections) or start < sections[i + 1][0]:
            said.append([start, "groove"])
    return said


def section_spans(track: dict, alone_from: float, alone_to: float) -> list[tuple]:
    """The sections of a track while it plays alone, on the set's clock. The position lane says
    which second of the file plays when, a repeat or a skip included."""
    starts = [x for x, _ in track["sections"]] + [float("inf")]
    spans = []
    for (x0, y0), (x1, y1) in zip(track["lanes"]["pos"], track["lanes"]["pos"][1:]):
        if x1 <= x0:
            continue  # the two keyframes of a jump
        when = lambda y: x0 + (np.clip(y, y0, y1) - y0) / (y1 - y0) * (x1 - x0)  # noqa: E731
        for (start, label), end in zip(track["sections"], starts[1:]):
            lo, hi = max(when(start), alone_from), min(when(end), alone_to)
            if hi > lo:
                kind = label if label in SECTIONS else "playing"
                spans.append((float(lo), float(hi), 0, kind, track["deck"]))
    return spans


def moments(spans: list[tuple], total: float) -> list[dict]:
    """One line of moments from spans that may overlap: at every instant the heaviest span, the
    one that started last among equals, and "playing" on the deck before where nothing is said."""
    cuts = sorted({0.0, total} | {round(t, 3) for s in spans for t in s[:2] if 0 <= t <= total})
    line = []
    for t0, t1 in zip(cuts, cuts[1:]):
        mid = (t0 + t1) / 2
        on = [s for s in spans if s[0] <= mid < s[1]]
        top = max(on, key=lambda s: (s[2], s[0]), default=None)
        kind, deck = top[3:] if top else ("playing", line[-1]["deck"] if line else "A")
        long_enough = t1 - t0 >= MIN_MOMENT_S or not line
        if long_enough and (not line or (line[-1]["kind"], line[-1]["deck"]) != (kind, deck)):
            line.append({"t": t0, "kind": kind, "deck": deck})
    return line + [{"t": round(total, 3), "kind": "end", "deck": line[-1]["deck"]}]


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
    if "sections" in report:  # a set whose tempo changes (`src.audio.tempo_sections`)
        return _joined(plan, report, curves_root)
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
        fader = r.get("fader_cut")
        if fader:
            t0, t1 = (
                round(start + fader["at_s"] - head, 3),
                round(start + fader["end_s"] - head, 3),
            )
            events.append(
                {"t": t0, "deck": "AB"[i % 2], "track": i + 1, "kind": "fader_cut", "bars": 1}
            )
            if full <= t0 and t1 <= (goes["at_s"] if goes else total):  # where it plays alone
                down = [[round(a, 3), v] for a, v in fader_keys(t0, t1, fader["style"])]
                lanes["vol"] = sorted(lanes["vol"] + down, key=lambda k: k[0])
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
    bar = 240.0 / report["target_bpm"]
    spans = [
        s
        for k, j in enumerate(joins)
        for s in transition_spans(j, tracks[k]["deck"], tracks[k + 1]["deck"])
    ]
    for t in tracks:
        said = said_sections(t["sections"], t.get("bass", []), 240.0 / t["bpm"])
        spans += section_spans(t | {"sections": said}, t["full_s"], t["end_s"])
    for e in events:  # a gimmick is on the headline for as long as it is heard
        lasts = e["beats"] * bar / 4 if e["kind"] == "echo" else e["bars"] * bar
        spans.append((e["t"], e["t"] + lasts, 6, e["kind"], e["deck"]))
    made = {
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
        "moments": moments(spans, total),
    }
    return made


def _retime(made: dict, clock) -> dict:
    """Every set second of a set file put through `clock`."""
    for t in made["tracks"]:
        t["lanes"] = {name: [[clock(x), v] for x, v in lane] for name, lane in t["lanes"].items()}
        t.update({k: clock(t[k]) for k in ("start_s", "full_s", "end_s")})
    for j in made["transitions"]:
        j.update({k: clock(j[k]) for k in ("at_s", "end_s")})
    for e in made["events"] + made["moments"]:
        e["t"] = clock(e["t"])
    made["duration_s"] = clock(made["duration_s"])
    return made


def _joined(plan: dict, report: dict, curves_root) -> dict:
    """One set file from the sections of a set whose tempo changes. Each section is a set file of
    its own, moved to where it starts. At a join the track that leaves rings out as an echo for a
    few beats of the new tempo while the next one already plays, and the tempo steps (`tempo`)."""
    made, flip = None, {"A": "B", "B": "A"}
    for k, part in enumerate(report["sections"]):
        first, n = part["first_track"], len(part["tracks"])
        sub = plan | {"tracks": plan["tracks"][first : first + n]}
        one = build(sub, part, curves_root)
        tempo = part["target_bpm"]
        if made is None:
            made = one | {"tempo": [[0.0, tempo]]}
            continue
        at = round(made["duration_s"], 3)
        _retime(one, lambda s: round(s + at, 3))
        for x in one["tracks"] + one["transitions"]:
            x["n"] += first
        for e in one["events"]:
            e["track"] += first
        if first % 2:  # the decks go on taking turns over the join
            for x in one["tracks"] + one["events"] + one["moments"]:
                x["deck"] = flip[x["deck"]]
        leaves, comes = made["tracks"][-1], one["tracks"][0]
        beats = report["joins"][k - 1]["echo_beats"]
        ring = round(at + beats * 60.0 / tempo, 3)
        leaves["end_s"] = comes["full_s"] = ring
        # In place of the two keys that stop a set's last track. The track itself stops on the
        # cut, so its fader drops at once (Anas, 2026-12-15); only its echo rings until `ring`.
        leaves["lanes"]["vol"][-2:] = [
            [at, leaves["lanes"]["vol"][-2][1]],
            [round(at + CUT_FADER_S, 3), 0.0],
        ]
        echo = {"t": at, "deck": leaves["deck"], "track": first, "kind": "echo", "beats": beats}
        cut = {"n": first, "type": "cut", "planned": "cut", "bars": 0, "at_s": at, "end_s": ring,
               "lands_on_drop": False, "tempo_bpm": tempo}  # fmt: skip
        after = [m for m in one["moments"] if m["t"] > ring]
        made["moments"] = (
            made["moments"][:-1]  # without its "end"
            + ([{"t": at, "kind": "echo", "deck": leaves["deck"]}] if beats else [])
            + [one["moments"][len(one["moments"]) - len(after) - 1] | {"t": ring if beats else at}]
            + after
        )
        made["tracks"] += one["tracks"]
        made["transitions"] += [cut] + one["transitions"]
        made["events"] += ([echo] if beats else []) + one["events"]
        made["tempo"] += [[at, made["tempo"][-1][1]], [at, tempo]]
        made["duration_s"] = one["duration_s"]
    made["tempo"].append([made["duration_s"], made["tempo"][-1][1]])
    return made


if __name__ == "__main__":
    plan_path, report_path, out_path = sys.argv[1:4]
    made = build(
        json.loads(Path(plan_path).read_text()), json.loads(Path(report_path).read_text())
    )
    Path(out_path).write_text(json.dumps(made, separators=(",", ":")))
    print(f"{out_path}: {len(made['tracks'])} tracks, {made['duration_s'] / 60:.1f} min")
