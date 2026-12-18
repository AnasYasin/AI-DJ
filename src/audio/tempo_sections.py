"""
A set whose tempo changes while it plays.

The mixer renders a set at one tempo. After "faster" or "slower" (`src.models.replan`) every track
of the plan carries `tempo`, the BPM it plays at. Tracks in a row with one tempo are a section, and
each section is rendered by the mixer as a set of its own, at its tempo. Two sections are joined
the way a DJ changes tempo by a clear step: the track that plays ends on its bar line, the next
one starts on its first beat at the new tempo, and the last beat of the old track rings out over
it as an echo. Nothing is stretched past its own section's tempo, and the mixer is not touched.

    sections(tracks)                               [(first, past the last), ...] by tempo
    render_sections(plan_path, tracks_dir, out)    the report: {"sections": [...], "joins": [...]}

`src.audio.set_file.build` turns that report into one set file.

ponytail: a section's first track starts where an opening track would, and a cut is the only join.
A blend across a tempo change needs a tempo curve per track inside the mixer (rubberband
`--timemap` on the track that plays, and a bar length per transition).
"""

import json
import logging
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf

from src.audio.audio_mixer import SR, _fixed_filter, _true_peak_limiter, render_mix
from src.audio.gimmicks import ECHO_HIGHPASS_HZ, add_echo

log = logging.getLogger(__name__)

ECHO_ROOM_BEATS = 8  # the echo is under -30 dB after 6 beats (`ECHO_GAIN`)


def sections(tracks: list[dict]) -> list[tuple[int, int]]:
    """The runs of tracks that play at one tempo, as (first, past the last)."""
    starts = [0] + [
        i for i in range(1, len(tracks)) if tracks[i].get("tempo") != tracks[i - 1].get("tempo")
    ]
    return list(zip(starts, starts[1:] + [len(tracks)]))


def join(before: np.ndarray, after: np.ndarray, bpm: float) -> tuple[np.ndarray, int]:
    """(`after` with the last beat of `before` echoed over its start, echoes added). A beat is one
    of `after`'s, so the echoes fall on the new track's beats."""
    beat = int(round(60.0 / bpm * SR))
    room = min(ECHO_ROOM_BEATS * beat, len(after))
    if len(before) < beat or room < beat:
        return after, 0
    lead = np.zeros_like(after[:beat])
    head, n = add_echo(
        np.concatenate([lead, after[:room]]),
        np.concatenate([before[-beat:], np.zeros_like(after[:room])]),
        beat,
        beat,
        lambda x: _fixed_filter(x, ECHO_HIGHPASS_HZ, "highpass"),
    )
    head, _ = _true_peak_limiter(
        head[beat:]
    )  # the echo sits on top of a section already at its ceiling
    return np.concatenate([head.astype(np.float32), after[room:]]), n


def render_sections(
    plan_path: str | Path,
    tracks_dir: str | Path,
    out_path: str | Path,
    total_minutes: float | None = None,
    **kwargs,
) -> dict:
    """Render a plan whose tracks carry `tempo`, section by section, into one lossless file.

    `total_minutes` is the length of the whole set: the last section plays until it is reached.
    Other arguments go to `render_mix` for every section.
    """
    plan, tracks_dir, out_path = (
        json.loads(Path(plan_path).read_text()),
        Path(tracks_dir),
        Path(out_path),
    )
    if out_path.suffix.lower() not in (".wav", ".flac"):
        raise ValueError("a set in tempo sections is written as .flac or .wav")
    tracks, seams = plan["tracks"], plan.get("seams")
    runs, parts, reports, joins = sections(tracks), [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for first, past in runs:
            part = tracks[first:past]
            paths = [sorted(tracks_dir.glob(f"{t['track_id']}.*")) for t in part]
            if not all(paths):
                gone = [t["title"] for t, p in zip(part, paths) if not p]
                raise ValueError(f"no audio for {gone}")
            played = sum(len(p) for p in parts) / SR
            more = {}
            if seams:  # the planned set's own path, as `render_plan` takes it
                more = {
                    "seam_plan": seams[first : past - 1],
                    "slot_curve": [t.get("curve01", 0.5) for t in part],
                }
                if first:  # its first track plays as long as the seam into it says
                    more["play_minutes"] = seams[first - 1]["play_min"]
                if any("gimmicks" in t for t in part):
                    more["gimmick_plan"] = [t.get("gimmicks", []) for t in part]
            if past == len(tracks) and total_minutes:
                more["total_minutes"] = max(total_minutes - played / 60, 1.0)
            wav = Path(tmp) / f"{first}.wav"
            report = render_mix(
                [p[0] for p in paths],
                wav,
                genre=plan.get("genre"),
                curve=plan.get("curve"),
                target_bpm=part[0].get("tempo"),
                **more,
                **kwargs,
            )
            audio, _ = sf.read(wav, dtype="float32", always_2d=True)
            if parts:
                audio, echoes = join(parts[-1], audio, report["target_bpm"])
                joins.append({"at_s": round(played, 3), "echo_beats": echoes})
                log.info(
                    "tempo change at %.1f s: %.1f to %.1f BPM, %d echoes",
                    played, reports[-1]["target_bpm"], report["target_bpm"], echoes,
                )  # fmt: skip
            parts.append(audio)
            # the report rounds its length; the set file needs where the next section starts
            reports.append(report | {"duration_s": len(audio) / SR, "first_track": first})
    mix = np.concatenate(parts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), mix, SR)
    return {
        "out": str(out_path),
        "duration_s": round(len(mix) / SR, 3),
        "target_bpm": reports[0]["target_bpm"],
        "n_tracks": len(tracks),
        "sections": reports,
        "joins": joins,
    }
