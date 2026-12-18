"""
What a DJ does to a track while it plays: repeat a part, skip a part, cut the bass before a drop,
echo a track out on a cut, cut the fader on the beat. Used only by a planned render that asks for them (`gimmicks=` in
`render_mix`, `--gimmicks` in `make_mix`). A render without them is untouched.

Repeat and skip are measured (`scripts/experiments/gimmick_moves.py`). In 3,153 plays of seven DJs (`data/djdata/djs/out/presence.csv`,
2026-12-14) a track's position jumps back or ahead inside a play: 16 bars back and 12 ahead at the
median, on a multiple of 8 bars 41 % of the time against 25 % by chance, into the kind of part it
left (drop to drop 37 % and 41 %), almost never into an outro or, for a skip, an intro. How often
differs by DJ, so `RATES` holds jumps per play by genre and a set gets a budget from it. Which
track gets one is decided by length: a style's play time is measured first heard to last heard, so
a track shorter than it repeats and a track longer than it skips.

Bass cut and echo are rules, not measurements: nothing we hold shows them. One bass cut over the
last bars of a build-up that still has bass, so the drop hits; an echo of the last beat when a
track leaves on a cut, so it does not stop dead. Both are untuned, for the ear.
"""

import numpy as np

# (repeats, skips) per play, by the genre of the set. Seven DJs: afro house is Black Coffee, house
# is Fred again, melodic house Sultan + Shepard, tech house Solomun, DJ Tennis and Roman Flügel,
# techno Amelie Lens. The rates say who does it more; some jumps in the count are wrong matches.
RATES = {
    "afro house": (0.46, 0.13),
    "house": (0.96, 0.28),
    "melodic house": (0.56, 0.06),
    "tech house": (0.49, 0.18),
    "techno": (0.19, 0.27),
}
DEFAULT_RATES = (0.47, 0.19)  # all seven together
REPEAT_SIZES = (32, 16, 8)  # bars jumped back, the largest that fits what the track is short by
SKIP_SIZES = (16, 8)  # bars jumped over, the largest that fits what the track is long by
JOIN_FADE_S = 0.02  # a jump is instant on the bar line; this only keeps the join from clicking
ALIGN_BARS = 4  # the kicks are lined up over this many bars after a jump
ALIGN_PASSES = 4
ALIGN_TOLERANCE_S = 0.004  # under this a beat offset is not heard (the mixer's SEAM_TOLERANCE_S)
ALIGN_GIVE_UP_S = 0.010  # a jump that cannot be brought under this is not made
# A track's bar lines are only as good as its tracker. On Eu Octa 7 8 14bounce bars 148 to 165 read
# 0.85 to 1.17 s where a bar is 1.90 s (two bar lines to a bar), a skip of "16 bars" was placed there
# and the kicks had to be moved 215 ms, almost half a beat (2026-12-14). So a gimmick only goes where
# the bars around it are even, and a jump whose landing has to move further than a grid can be wrong
# by is not made.
GRID_TOLERANCE = (
    0.04  # a bar this far from the track's usual bar length is not a bar line to cut on
)
MAX_MOVE_S = (
    0.060  # 16 bars apart a good grid read 19 ms off its kicks; three times that is no grid
)
BASS_CUTS_A_SET = 2  # like the two cuts a set may have. Untuned, for the ear
BASS_CUT_NEEDS_DB = (
    -10.0
)  # the build-up's bass against the drop's: quieter than this, nothing to cut
BASS_OUT_S, BASS_IN_S = 0.03, 0.005  # the low EQ goes out fast and is back whole on the drop
ECHO_GAIN = 0.55  # each echo against the one before
ECHO_HIGHPASS_HZ = 300.0  # the echo carries no bass, so the track that came in keeps the low end
# The fader cut (Anas, 2026-12-16): where one track has run steady for a while, the fader drops on
# three beats of the last bar of a phrase and the fourth beat is back at full volume. A hard cut to
# silence sounded like a technical fault to him. He picked these two (2026-12-17): moved by hand, so
# it slides and never reaches silence, and cut hard with an echo in the gaps. () switches it off.
FADER_STYLES = ("hand", "echo")  # in turn over the set
FADER_STEADY_BARS = 16  # the track has been in the same part with a kick this long before the cut
FADER_APART_BARS = 16  # from anything else done to the same track
FADER_CUT_BEATS = 3  # of the bar's four; the last one plays whole
# style: (share of the beat heard before the fader moves, s down, s up, level it goes down to)
FADER_MOVES = {"hand": (0.3, 0.12, 0.05, 0.12), "echo": (0.5, 0.01, 0.005, 0.0)}
# The fader is open again this long before the beat. On H&E the kick measure read 23 ms early where
# the hits sit 45 ms early: without it the start of the next beat was shaved off (2026-12-17).
FADER_EARLY_S = 0.02
FADER_ECHO = (
    0.6,
    4,
    0.8,
)  # each echo against the one before, how many, their level. Half a beat apart
ALL = frozenset({"repeat", "skip", "bass_cut", "echo", "fader_cut"})


def budget(genre: str | None, n_tracks: int) -> dict[str, int]:
    """How many repeats and skips a set of this genre and length gets."""
    repeat, skip = RATES.get(genre or "", DEFAULT_RATES)
    plays = max(n_tracks - 1, 0)  # the opener is never jumped
    return {"repeat": round(repeat * plays), "skip": round(skip * plays)}


def even_grid(bar_times, first: int, last: int) -> bool:
    """Are the bars from `first` to `last` all the track's usual bar length? True without bar times,
    so the rules can be asked on their own."""
    if bar_times is None:
        return True
    b = np.asarray(bar_times, dtype=np.float64)
    first, last = max(first, 0), min(last, len(b) - 1)
    if last - first < 1:
        return False
    usual = float(np.median(np.diff(b)))
    return bool(np.all(np.abs(np.diff(b[first : last + 1]) - usual) <= GRID_TOLERANCE * usual))


def _labels(sections: list, n_bars: int) -> list:
    """The section label of every bar."""
    out = [None] * n_bars
    for s in sections:
        for i in range(max(s["bars"][0], 0), min(s["bars"][1], n_bars)):
            out[i] = s["label"]
    return out


def plan_repeat(
    sections: list,
    n_bars: int,
    cue_in: int,
    cue_out: int,
    short_by: int,
    phrase: int,
    phrase_offset: int,
    in_overlap: int,
    beat_sections: frozenset,
    bar_times=None,
) -> tuple[int, int] | None:
    """(bar the track jumps at, bars it jumps back), or None when no spot is right.

    The jump is on a phrase line of the track. The bars played again lie in one part of the track,
    so it lands in the kind of part it leaves, and never in an outro. They start after the overlap
    that brings the track in (`in_overlap` bars from the cue-in) and the jump is at least a phrase
    before the cue-out, where the next overlap starts. A part with a kick is taken before one
    without, and the latest spot before an earlier one, so the start of the track is left alone.
    """
    label = _labels(sections, n_bars)
    for back in REPEAT_SIZES:
        if back > short_by:
            continue
        first = cue_in + in_overlap + back
        lines = [
            j for j in range(first, cue_out - phrase + 1) if (j - phrase_offset) % phrase == 0
        ]
        lines = [j for j in lines if even_grid(bar_times, j - back - 1, j + ALIGN_BARS)]
        whole = [
            j for j in lines if len(set(label[j - back : j])) == 1 and label[j - 1] != "outro"
        ]
        with_kick = [j for j in whole if label[j - 1] in beat_sections]
        if with_kick or whole:
            return (with_kick or whole)[-1], back
    return None


def plan_skip(
    sections: list,
    n_bars: int,
    cue_in: int,
    cue_out: int,
    long_by: int,
    phrase: int,
    phrase_offset: int,
    in_overlap: int,
    beat_sections: frozenset,
    min_body: int,
    bar_times=None,
) -> tuple[int, int] | None:
    """(bar the track jumps at, bars it jumps over), or None when no spot is right.

    The mirror of `plan_repeat`. The bars left out lie in one part with a kick and the track lands
    in that same part, the commonest real skip (drop to drop). The jump is after the overlap that
    brings the track in, the landing at least a phrase before the cue-out, and the track keeps
    `min_body` bars of play.
    """
    label = _labels(sections, n_bars)
    for ahead in SKIP_SIZES:
        if ahead > long_by or cue_out - cue_in - ahead < min_body:
            continue
        first = cue_in + in_overlap + phrase
        last = cue_out - phrase - ahead
        lines = [j for j in range(first, last + 1) if (j - phrase_offset) % phrase == 0]
        good = [
            j
            for j in lines
            if len(set(label[j - 1 : j + ahead + 1])) == 1
            and label[j] in beat_sections
            and even_grid(bar_times, j - 1, j + ahead + ALIGN_BARS)
        ]
        if good:
            return good[-1], ahead
    return None


def with_jump(track: dict, jump_bar: int, by: int, sr: int, measure=None) -> dict | None:
    """The prepared track with a jump at `jump_bar`: `by` bars back (negative, the bars before the
    jump play again) or ahead (positive, the bars after it are left out).

    Its audio, bar times, beat times and sections are those of the changed track and the cue-out
    moves with it. `file_sections` keeps the sections of the file, for the set file. `jump` says
    where, in seconds of the track's own (stretched) audio: `back_s` is how far the position steps
    back, negative for a skip.

    `measure(tail, head)` gives how far the kicks of `head` sit from those of `tail` in seconds
    (the mixer's `measure_seam_offset`). Bar lines are only known to about 23 ms, and 16 bars apart
    a track's grid read 19 ms off its own kicks (2026-12-14). So the audio the track lands on is
    laid over the audio that would have come and moved until the kicks agree, as the mixer does at
    every seam. None when they cannot be brought within `ALIGN_GIVE_UP_S`.
    """
    bars, audio = np.asarray(track["bars"], dtype=np.float64), track["audio"]
    land = jump_bar + by
    at, to = float(bars[jump_bar]), float(bars[land])
    a, b, fade = int(at * sr), int(to * sr), int(JOIN_FADE_S * sr)
    off = 0.0
    if measure is not None:
        n = (
            int((bars[jump_bar + ALIGN_BARS] - at) * sr)
            if jump_bar + ALIGN_BARS < len(bars)
            else 0
        )
        n = min(n, len(audio) - max(a, b) - abs(int(ALIGN_GIVE_UP_S * 4 * sr)))
        for _ in range(ALIGN_PASSES):
            off = float(measure(audio[a : a + n], audio[b : b + n])) if n > 0 else 0.0
            if abs(off) <= ALIGN_TOLERANCE_S or b + round(off * sr) < fade:
                break
            b += int(round(off * sr))
        else:
            off = float(measure(audio[a : a + n], audio[b : b + n]))
        if abs(off) > ALIGN_GIVE_UP_S or abs(b / sr - to) > MAX_MOVE_S:
            return None
    moved, to = b / sr - to, b / sr
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    ramp = ramp if audio.ndim == 1 else ramp[:, None]
    # The fade ends on the bar line: the last 20 ms before the jump fade into the 20 ms before the
    # landing point, so the first beat after the jump is whole. Fading after the line played the
    # kick of the wrong bar (caught by the click-track test, 2026-12-14).
    join = audio[a - fade : a] * (1 - ramp) + audio[b - fade : b] * ramp
    changed = np.concatenate([audio[: a - fade], join, audio[b:]]).astype(np.float32)
    shift = at - to
    beats = np.asarray(track["beat_times"], dtype=np.float64)
    label = _labels(track["sections"], len(bars))
    label = label[:jump_bar] + label[land:]
    new_bars = np.concatenate([bars[:jump_bar], bars[land:] + shift])
    sections, start = [], 0
    for i in range(1, len(label) + 1):
        if i == len(label) or label[i] != label[start]:
            if label[start] is not None:
                end = min(i, len(new_bars) - 1)
                sections.append(
                    {
                        "label": label[start],
                        "bars": [start, i],
                        "start": float(new_bars[start]),
                        "end": float(new_bars[end]),
                    }
                )
            start = i
    drop = next(
        (
            s["bars"][0]
            for s in sections
            if s["label"] == "drop" and s["bars"][0] >= track["cue_in_bar"]
        ),
        None,
    )
    return track | {
        "audio": changed,
        "bars": new_bars,
        "beat_times": np.concatenate([beats[beats < at], beats[beats >= to] + shift]),
        "sections": sections,
        "file_sections": track.get("file_sections", track["sections"]),
        "cue_out_bar": track["cue_out_bar"] - by,
        "drop_bar": drop,
        "jump": {
            "kind": "repeat" if by < 0 else "skip",
            "at_bar": int(jump_bar),
            "bars": int(abs(by)),
            "at_s": round(at, 3),
            "back_s": round(shift, 3),
            "moved_ms": round(
                moved * 1000, 1
            ),  # how far the landing point moved to line the kicks up
            "offset_ms": round(off * 1000, 1),  # what is left between the kicks
        },
    }


def plan_bass_cut(
    sections: list,
    n_bars: int,
    cue_in: int,
    cue_out: int,
    in_overlap: int,
    phrase: int,
    bar_times=None,
) -> tuple[int, int] | None:
    """(first bar without bass, bars) for the last bars of a build-up that runs into a drop, or
    None. 8 bars of a build-up of 16 or more, else 4. The drop is inside the track's own play: after
    the overlap that brings the track in and a phrase before the cue-out. The first such drop, the
    one the listener has waited for."""
    label = _labels(sections, n_bars)
    for s in sections:
        d = s["bars"][0]
        if s["label"] != "drop" or not cue_in + in_overlap + 4 <= d <= cue_out - phrase:
            continue
        run = 0
        while d - run - 1 >= 0 and label[d - run - 1] == "buildup":
            run += 1
        bars = 8 if run >= 16 else 4 if run >= 4 else 0
        if bars and d - bars >= cue_in + in_overlap and even_grid(bar_times, d - bars - 1, d + 1):
            return d - bars, bars
    return None


def with_bass_cut(track: dict, first_bar: int, bars: int, sr: int, split) -> dict | None:
    """The prepared track with its low band taken out over `bars` bars from `first_bar` and back
    whole on the next bar line. `split(audio)` gives (low, mid, high), the mixer's `_bands`.

    Only the low band is touched: the audio is the track minus its low band times how far the EQ is
    turned down, so a sample outside the cut is the sample it was. None when the bars have too
    little bass against the four bars after them for a cut to be heard (`BASS_CUT_NEEDS_DB`).
    """
    b, audio = np.asarray(track["bars"], dtype=np.float64), track["audio"]
    s, e = int(b[first_bar] * sr), int(b[first_bar + bars] * sr)
    after = int(b[min(first_bar + bars + 4, len(b) - 1)] * sr)
    pad = sr  # room for the filter to settle on both sides
    lo, hi = max(s - pad, 0), min(after + pad, len(audio))
    low = split(audio[lo:hi])[0]
    level = lambda x: 10 * np.log10(float(np.mean(np.square(x))) + 1e-12)  # noqa: E731
    have = level(low[s - lo : e - lo]) - level(low[e - lo : after - lo])
    if have < BASS_CUT_NEEDS_DB:
        return None
    turned = np.zeros(hi - lo, dtype=np.float64)  # 1 where the low EQ is fully down
    n_out, n_in = int(BASS_OUT_S * sr), int(BASS_IN_S * sr)
    turned[s - lo : e - lo] = 1.0
    turned[s - lo : s - lo + n_out] = np.linspace(0.0, 1.0, n_out)
    turned[e - lo - n_in : e - lo] = np.linspace(1.0, 0.0, n_in)  # whole again on the bar line
    turned = turned if audio.ndim == 1 else turned[:, None]
    out = audio.copy()
    out[lo:hi] = (audio[lo:hi] - low * turned).astype(np.float32)
    cut = {
        "at_bar": int(first_bar),
        "bars": int(bars),
        "at_s": round(float(b[first_bar]), 3),
        "end_s": round(float(b[first_bar + bars]), 3),
        "bass_db": round(have, 1),  # the build-up's bass against the drop's, before the cut
    }
    return track | {"audio": out, "bass_cut": cut}


def plan_fader_cut(
    sections: list,
    n_bars: int,
    cue_in: int,
    cue_out: int,
    phrase: int,
    offset: int,
    in_overlap: int,
    beat_sections,
    bar_times=None,
    busy=(),
) -> int | None:
    """The bar a fader cut goes on, or None: the last bar of a phrase, where the track has been in
    one part with a kick for `FADER_STEADY_BARS` and stays in it for a phrase more, while it plays
    alone, `FADER_APART_BARS` from every (first bar, last bar) in `busy`. Of the bars that qualify,
    the one nearest the middle of that stretch."""
    label = _labels(sections, n_bars)
    alone, found = (cue_in + in_overlap, cue_out), []
    for line in range(offset % phrase, n_bars, phrase):  # the phrase line the cut leads into
        first, last = line - FADER_STEADY_BARS, line + phrase
        if first < alone[0] or last > alone[1] or last > n_bars:
            continue
        if any(a - FADER_APART_BARS < line < b + FADER_APART_BARS for a, b in busy):
            continue
        part = set(label[first:last])
        if (
            len(part) == 1
            and part <= set(beat_sections)
            and even_grid(bar_times, line - 3, line + 2)
        ):
            found.append(line - 1)
    return min(found, key=lambda b: abs(b - sum(alone) / 2)) if found else None


def fader_keys(start_s: float, end_s: float, style: str) -> list[list[float]]:
    """[second, level] of the fader over the bar from `start_s` to `end_s`: down inside each of the
    first `FADER_CUT_BEATS` beats and back up `FADER_EARLY_S` before the next one."""
    beat, (wait, down, up, floor) = (end_s - start_s) / 4, FADER_MOVES[style]
    keys = []
    for k in range(FADER_CUT_BEATS):
        a, b = start_s + (k + wait) * beat, start_s + (k + 1) * beat - FADER_EARLY_S
        keys += [[a, 1.0], [a + down, floor], [b - up, floor], [b, 1.0]]
    return keys


def with_fader_cut(track: dict, bar: int, sr: int, style: str, late_s: float, highpass) -> dict:
    """The prepared track with a fader cut on `bar`. `late_s` is how far the kicks there sit after
    the bar lines, and the fader follows the kicks. `highpass(audio)` takes the bass out of the echo."""
    b = np.asarray(track["bars"], dtype=np.float64)
    t0, t1 = float(b[bar]) + late_s, float(b[bar + 1]) + late_s
    s, e = int(t0 * sr), int(t1 * sr)
    floor = FADER_MOVES[style][3]
    gain = np.interp(np.arange(s, e) / sr, *zip(*fader_keys(t0, t1, style)))
    # a hand starts and stops softly: the straight line between two levels becomes half a cosine
    gain = floor + (1 - floor) * (0.5 - 0.5 * np.cos(np.pi * (gain - floor) / (1 - floor)))
    out = track["audio"].copy()
    shape = gain if out.ndim == 1 else gain[:, None]
    out[s:e] = out[s:e] * shape
    if style == "echo":
        fall, times, level = FADER_ECHO
        send, gap = np.asarray(highpass(out[s:e])), (e - s) // 8
        for n in range(1, times + 1):
            a = s + n * gap
            part = send[: max(len(out) - a, 0)]
            out[a : a + len(part)] += (level * fall**n * part).astype(out.dtype)
    cut = {"at_bar": int(bar), "at_s": round(t0, 3), "end_s": round(t1, 3), "style": style, "late_ms": round(late_s * 1000, 1)}  # fmt: skip
    return track | {"audio": out, "fader_cut": cut}


def add_echo(overlap: np.ndarray, tail: np.ndarray, cut: int, beat: int, highpass) -> tuple:
    """(the overlap with the outgoing track's last beat echoed after the cut, echoes added).

    `tail` is the outgoing track over the overlap, `cut` the sample where it stops and `beat` the
    samples in one beat. The beat before the cut comes again every beat, each time `ECHO_GAIN` of
    the last, with its bass taken out (`highpass(audio)`), until the overlap ends or it is under
    -30 dB.
    """
    if cut < beat or cut + beat > len(overlap):
        return overlap, 0
    last = np.asarray(highpass(tail[cut - beat : cut]), dtype=np.float64)
    edge = max(int(0.005 * beat / 0.5), 8)  # short fades so the piece does not click
    shape = np.ones(len(last))
    shape[:edge], shape[-edge:] = np.linspace(0, 1, edge), np.linspace(1, 0, edge)
    last = last * (shape if last.ndim == 1 else shape[:, None])
    out, k = overlap.astype(np.float64), 0
    while cut + (k + 1) * beat <= len(out) and ECHO_GAIN ** (k + 1) > 10 ** (-30 / 20):
        out[cut + k * beat : cut + (k + 1) * beat] += last * ECHO_GAIN ** (k + 1)
        k += 1
    return out.astype(np.float32), k
