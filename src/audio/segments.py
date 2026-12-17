"""
A set rendered in segments, so it starts playing before it is finished and can change while it plays.

Segment k is track k from where it plays alone to the end of its join with track k + 1. It is one
`render_mix` of those two tracks, cut where their transition ends, so the rest of the set can
wait. Before segment 0 comes the opener alone (`solo`), which needs one track prepared, so a set
has sound a few seconds after it is planned. Laid end to end the segments are the set: the
next one starts on the very sample of track k + 1 the last one stopped on (`body_n` in the mixer's
report). Two renders give the track they share the same audio because every window is pinned to
what one render of the whole set would choose (`window`) and every track is matched to one level
(`TRACK_LUFS`).

Every track of the plan carries `tempo`. Where it steps (`src.audio.tempo_sections`) the segment is
the one track that leaves, and the next segment starts with its echo.

    window(plan, paths, i)                          (cue-in bar, cue-out bar) of track i
    render_segment(plan, paths, wins, k, before, out_dir, total_s)
                                                    writes <out_dir>/<k>.flac, returns the part
    report(parts)                                   the parts as one report for `set_file.build`

ponytail: the limiter runs per render, so where it works right at a cut the two sides differ by
its gain there (measured below 0.1 dB on the techno set). One limiter over the stream if it is heard.
"""

from pathlib import Path

import soundfile as sf

from src.audio.audio_mixer import (
    MIN_BODY_BARS,
    MIX_TARGET_LUFS,
    SR,
    _choose_planned_window,
    _choose_window,
    _planned_slot,
    _set_grid,
    _whole_phrases,
    render_mix,
)
from src.audio.tempo_sections import join, sections
from src.data.audio_segmenter import segment

TRACK_LUFS = MIX_TARGET_LUFS  # each track at the set's loudness, so the mix is near it too
SOLO_LEAVES_BARS = 8  # the opener alone stops this far before its window ends
SHORT_ALONE_MIN = 1.5  # a track that plays short is alone this long at most. Untuned, for the ear
ECHO_FROM_S = 2.0  # what a segment after a tempo change reads of the one before, for the echo


def window(plan: dict, paths: list, i: int, started: tuple | None = None) -> tuple[int, int]:
    """(cue-in bar, cue-out bar) of track `i`: what `render_mix` chooses when it renders the plan
    section by section. Only this track's own file is read. A track marked `short` leaves at the
    first end the mixer accepts: its transition in, then `SHORT_ALONE_MIN` alone at most. `started`
    is the window the track already has, when it is chosen again: the cue-in stays. A track with
    `min_end` (a bar) is playing and got a new next track: its end is chosen again for that join,
    no earlier than that bar."""
    tracks, seams = plan["tracks"], plan["seams"]
    first, past = next(s for s in sections(tracks) if s[0] <= i < s[1])
    play_min = seams[first - 1]["play_min"] if first else None
    _, max_tail, _, bar, phrase, _, target = _set_grid(
        [], plan.get("genre"), tracks[first]["tempo"], play_min
    )
    info, mine = segment(paths[i]), seams[first : past - 1]
    if not mine:  # a section of one track is rendered without a plan
        return _choose_window(info, target, max_tail, None, phrase, False)
    curve = [t.get("curve01", 0.5) for t in tracks[first:past]]
    want, planned = _planned_slot(i - first, mine, curve, bar, phrase)
    if first:  # only a set's first track is an opener
        planned = planned | {"max_bars": None}
    if tracks[i].get("short"):
        came = seams[i - 1] if i else None
        over = (came["overlap_low"] + came["overlap_high"]) / 2 if came else 0
        alone = _whole_phrases(int(SHORT_ALONE_MIN * 60 / bar), phrase)
        planned = planned | {"max_bars": max(alone, MIN_BODY_BARS) + int(over)}
        # a track that leaves at a tempo change has no transition out: its length is the target
        want = min(want or target, planned["max_bars"])
    if started:
        planned = planned | {"start_range": (started[0], started[0])}
        planned = planned | {"min_end": tracks[i].get("min_end")}
    s, e = _choose_planned_window(info, want or target, max_tail, phrase, planned)
    return (started[0], max(e, started[0] + 1)) if started else (s, e)


def render_segment(
    plan: dict,
    paths: list,
    wins: dict[int, tuple[int, int]],
    k: int,
    before: dict | None,
    out_dir: str | Path,
    total_s: float | None = None,
    solo: bool = False,
) -> dict:
    """Render segment `k` of the plan to `<out_dir>/<k>.flac`, or with `solo` the opener alone up
    to `SOLO_LEAVES_BARS` before its window ends, to `<out_dir>/solo.flac`. `before` is the part of segment
    k - 1, None for the first, and `wins` the window of each of its tracks by index (`window`). A
    track that is already playing must keep the window it started with. The part says where the segment sits in the set (`start_n` and
    `end_n`, in samples), which tracks it holds and whether it is the set's last (`last`)."""
    tracks, out_dir = plan["tracks"], Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tempo = tracks[k]["tempo"]
    blend = k + 1 < len(tracks) and tracks[k + 1]["tempo"] == tempo and not solo  # a transition
    ids = [k, k + 1] if blend else [k]
    last = ids[-1] == len(tracks) - 1 and not solo
    carries = before is not None and before["body_n"] is not None  # track k is already playing
    start_n = before["end_n"] if before else 0
    more = {
        "seam_plan": [plan["seams"][k]] if blend else [],
        "slot_curve": [tracks[i].get("curve01", 0.5) for i in ids],
    }
    if any("gimmicks" in tracks[i] for i in ids):
        more["gimmick_plan"] = [tracks[i].get("gimmicks", []) for i in ids]
    if blend and last and total_s:
        # the render starts where track k came in: about one overlap before this segment
        came = (before["report"]["transitions"] or [None])[0] if carries else None
        lead = came["end_s"] - came["at_s"] if came else 0.0
        more["total_minutes"] = max((total_s - start_n / SR + lead) / 60, 1.0)
    name = "solo" if solo else str(k)
    wav = out_dir / f"{name}.wav"
    rep = render_mix(
        [paths[i] for i in ids],
        wav,
        genre=plan.get("genre"),
        curve=plan.get("curve"),
        target_bpm=tempo,
        cue_overrides=[wins[i] for i in ids],
        track_lufs=TRACK_LUFS,
        levels=False,
        **more,
    )
    audio, _ = sf.read(wav, dtype="float32", always_2d=True)
    wav.unlink()
    skip = before["body_n"] - rep["tracks"][0]["cue_in_n"] if carries else 0
    if skip < 0:
        raise ValueError(
            f"segment {k}: track {k + 1} would start {-skip} samples before its window"
        )
    end = len(audio) if last or not blend else rep["transitions"][0]["end_n"]
    if solo:  # the join may start a few bars before the window ends (a cut does)
        end = max(len(audio) - int(SOLO_LEAVES_BARS * 240.0 / tempo * SR), 0)
    audio, echoes = audio[skip:end], None
    if before is not None and not carries:  # the tempo stepped: the last beat before rings out
        tail, _ = sf.read(
            before["file"], dtype="float32", always_2d=True, start=-int(ECHO_FROM_S * SR)
        )
        audio, echoes = join(tail, audio, tempo)
    file = out_dir / f"{name}.flac"
    body_n = rep["transitions"][0]["body_n"] if blend and not last else None
    if solo:
        body_n = rep["tracks"][0]["cue_in_n"] + end
    sf.write(str(file), audio, SR)
    return {
        "k": k,
        "tracks": ids,
        "file": str(file),
        "start_n": start_n,
        "end_n": start_n + len(audio),
        "zero_n": start_n - skip,  # where the render's own second 0 sits in the set
        "body_n": body_n,  # where track k + 1 (after `solo`, track k) goes on, None after a cut
        "last": last,
        "tempo": tempo,
        "echo_beats": echoes,
        "entries": [tracks[i] for i in ids],  # the plan's tracks, for the set file
        "report": rep,
    }


def report(parts: list[dict]) -> dict:
    """The parts so far as the report of a set in tempo sections (`tempo_sections.render_sections`),
    which `src.audio.set_file.build` turns into the set file, with `plan_tracks`, the plan's
    entries of the tracks in it. Its last track ends where the rendered audio ends."""
    made, joins, entries = [], [], []
    for part in parts:
        rep = part["report"]
        if part["echo_beats"] is not None or not made:
            if made:
                joins.append({"at_s": part["start_n"] / SR, "echo_beats": part["echo_beats"]})
            made.append(
                {
                    "first_track": part["k"],
                    "target_bpm": rep["target_bpm"],
                    "lufs": rep["lufs"],
                    "start_n": part["start_n"],
                    "tracks": [],
                    "transitions": [],
                }
            )
        sec = made[-1]
        shift = (part["zero_n"] - sec["start_n"]) / SR
        sec["tracks"][part["k"] - sec["first_track"] :] = rep["tracks"]
        entries[part["k"] :] = part["entries"]
        for tr in rep["transitions"]:
            moved = {key: round(tr[key] + shift, 3) for key in ("at_s", "end_s")}
            if tr.get("echo"):
                moved["echo"] = tr["echo"] | {"at_s": round(tr["echo"]["at_s"] + shift, 3)}
            sec["transitions"].append(tr | moved)
        sec["duration_s"] = round((part["end_n"] - sec["start_n"]) / SR, 3)
    total = round(parts[-1]["end_n"] / SR, 3)
    return {"sections": made, "joins": joins, "duration_s": total, "plan_tracks": entries}
