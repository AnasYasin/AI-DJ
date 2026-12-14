"""
Changing a set that is already playing.

    add_track(plan, track_id, now)     a track the listener picked comes next
    change_request(plan, now, asked)   a new request takes over after the current track

`now` is the index of the last track that has started. It and everything before it stay as they
are; only what has not started is replanned. Both return a new plan in the planner's format, with
`changes` saying in words what was done.

The tempo of a running set cannot change: the mixer stretches every track to one set tempo and
refuses more than 8 % (`STRETCH_MAX`). So a picked track further than that from the set tempo is
refused, and "faster from now on" gives tracks made faster, played at the set's tempo. A tempo that
moves inside a set needs a tempo ramp in the mixer, which does not exist.

A bridge is one track placed between two that would not sit well together (a change of genre, a
far tempo, a weak pair). It plays short. It is only placed when its weaker side is a better pair
than the direct join.
"""

import logging

import numpy as np

from src.audio.audio_mixer import STRETCH_MAX, STRETCH_WARN
from src.data.dataset import load_tracks
from src.data.preprocess_tracklist import is_unidentified
from src.features.compatibility import COMPAT_TIERS, compatibility
from src.models.predict_model import (
    MAX_BPM_LOG_RATIO,
    _link,
    _plan_entry,
    _z,
    plan_mix,
    split_artists,
)
from src.models.set_plan import set_plan
from src.models.track_arrays import TrackArrays, camelot_distance

log = logging.getLogger(__name__)

ORDINARY_PAIR = COMPAT_TIERS[2][0]  # p40 of real pairs: under this a direct join is a weak one
BRIDGE_PLAY_MIN = 2.5  # a bridge is heard this long, first note to last. Untuned, for the ear
RENDER_FIELDS = ("start", "transition", "bars", "fully_in", "seam_shift_ms", "seam_decided_by")


def set_tempo(plan: dict) -> float:
    """The tempo the set plays at: the render's when it has one, else the planned tracks' median."""
    rendered = (plan.get("render") or {}).get("target_bpm")
    return float(rendered or np.median([t["bpm"] for t in plan["tracks"]]))


def load_pool(plan: dict, genres: set[str], keep_ids: set[str]) -> TrackArrays:
    """Every track of `genres` the mixer stretches cleanly to the set tempo, plus `keep_ids`."""
    f = load_tracks().dropna(subset=["bpm"])
    if plan.get("audio"):
        f = f[f["audio"] == plan["audio"]]
    bpm = set_tempo(plan)
    near = f["genre"].isin(genres) & (np.abs(np.log(bpm / f["bpm"])) <= STRETCH_WARN)
    named = ~f.apply(lambda r: is_unidentified(r["artist"], r["title"]), axis=1)
    keep = f["track_id"].isin(keep_ids)
    return TrackArrays(f[(near & named) | keep].drop_duplicates("track_id"))


def _gap(A: TrackArrays, i: int, j) -> np.ndarray:
    return np.abs(np.log(A.bpm[i] / A.bpm[j]))


def pair_quality(A: TrackArrays, i: int, j) -> np.ndarray:
    """0 to 1, how well track i and track(s) j sit together: the mixer's own measure."""
    j = np.atleast_1d(j)
    cam = camelot_distance(A.cam_pos[i], A.cam_mode[i], A.cam_pos[j], A.cam_mode[j])
    return compatibility(
        cam, np.abs(A.energy[i] - A.energy[j]), np.abs(A.loud[i] - A.loud[j]), _gap(A, i, j) * 100
    )


def _artists(A: TrackArrays, i: int) -> frozenset:
    return split_artists(str(A.df["artist"].iloc[i]))


def pick_bridge(A: TrackArrays, scorer, a: int, b: int, used: set[int], before: list[int]):
    """The track to place between a and b, or None. It has to pass the tempo rule to both sides and
    share no artist with a track of the set; among those, the one whose weaker side is strongest,
    with the pair model's view of it after `a` as the second term."""
    taken = frozenset().union(*(_artists(A, i) for i in used)) if used else frozenset()
    ok = (_gap(A, a, np.arange(len(A.tid))) <= MAX_BPM_LOG_RATIO) & (
        _gap(A, b, np.arange(len(A.tid))) <= MAX_BPM_LOG_RATIO
    )
    ok[list(used)] = False
    cand = np.array([i for i in np.flatnonzero(ok) if not (_artists(A, i) & taken)], dtype=int)
    if len(cand) == 0:
        return None, 0.0
    weakest = np.minimum(pair_quality(A, a, cand), pair_quality(A, b, cand))
    total = _z(weakest) + (_z(scorer.score(a, before, cand)) if len(cand) > 1 else 0.0)
    best = int(np.argmax(total))
    return int(cand[best]), float(weakest[best])


def _entry(A: TrackArrays, i: int, like: dict) -> dict:
    """A plan entry for track i in the slot of `like`: that slot's energy targets, this track."""
    meta = A.df.set_index("track_id")
    entry = _plan_entry(
        A, meta, i, 0, like.get("target_energy", 0.0), like.get("energy_target01", 0.5)
    )
    return entry | {"curve01": like.get("curve01", 0.5)}


def _finish(
    plan: dict, A: TrackArrays, tracks: list[dict], seams, now: int, changes: list[str]
) -> dict:
    """Number the tracks, refresh the links of every join after `now`, drop render times that no
    longer hold."""
    for n, t in enumerate(tracks):
        t["n"] = n + 1
        if n > now:
            for field in RENDER_FIELDS:
                t.pop(field, None)
            if tracks[n - 1]["track_id"] in A.idx and t["track_id"] in A.idx:
                t.update(_link(A, A.idx[tracks[n - 1]["track_id"]], A.idx[t["track_id"]]))
    out = {k: v for k, v in plan.items() if k != "render"} | {"tracks": tracks, "seams": seams}
    return out | {"changes": changes, "kept_until": now + 1}


def _seams(plan: dict, old: list[dict], new: list[dict], now: int, spare: list[dict], short: set):
    """A seam for every join of `new`. A join the old plan had keeps its seam. The first new join
    after the current track takes the seam the old plan had at that point, since it is the move the
    style planned there. Any other new join takes the next spare seam. A bridge plays short."""
    if not plan.get("seams"):
        return None
    had = {(a["track_id"], b["track_id"]): s for a, b, s in zip(old, old[1:], plan["seams"])}
    spare, here = iter(spare), plan["seams"][now] if now < len(plan["seams"]) else None
    out = []
    for k, (a, b) in enumerate(zip(new, new[1:])):
        seam = had.get((a["track_id"], b["track_id"]))
        if (
            seam is None
            and k == now
            and here is not None
            and not (now == 0 and here["type"] == "cut")
        ):
            seam = here
        if seam is None:
            seam = next(spare)
        if b["track_id"] in short:
            seam = seam | {"play_min": min(seam["play_min"], BRIDGE_PLAY_MIN)}
        out.append(seam)
    return out


def spare_seams(styles: list[dict], n: int = 6, seed: int = 0) -> list[dict]:
    """Seams of the styles for joins the plan did not have, never a cut: where a cut goes is the
    planner's decision for a whole set (`MAX_CUTS`, never first)."""
    drawn = [s for s in set_plan(styles, n + 4, seed) if s["type"] != "cut"]
    if not drawn:
        raise ValueError("the styles have no transition type other than a cut")
    return (drawn * n)[:n]


def add_track(plan: dict, track_id: str, now: int, A=None, scorer=None, spare=None) -> dict:
    """The plan with `track_id` right after the current track (`tracks[now]`).

    What follows keeps the old plan's order where it can. The track after the picked one has to pass
    the planner's hard rules against it (tempo within 5 %, no shared artist): the first of the old
    plan's remaining tracks that does comes next, and the same rule orders the rest. When none of
    them passes, one bridge is placed between the picked track and the rest.

    `A`, `scorer` and `spare` are for tests; left out, the pool, the pair model and the spare seams
    are loaded.
    """
    old = plan["tracks"]
    fixed, rest = old[: now + 1], [t for t in old[now + 1 :] if t["track_id"] != track_id]
    if any(t["track_id"] == track_id for t in fixed):
        raise ValueError("that track has already played in this set")
    if A is None:
        A = load_pool(plan, {plan["genre"]}, {t["track_id"] for t in old} | {track_id})
    if track_id not in A.idx:
        raise ValueError(f"{track_id} is not a track with full audio in the library")
    if scorer is None:
        from src.models.pair_model import PairScorer

        scorer = PairScorer(A)
    u, bpm = A.idx[track_id], set_tempo(plan)
    off = abs(float(np.log(bpm / A.bpm[u])))
    if off > STRETCH_MAX:
        raise ValueError(
            f"that track is at {A.bpm[u]:.0f} BPM and the set plays at {bpm:.0f}: "
            f"{off * 100:.0f} % apart, more than the mixer can stretch ({STRETCH_MAX * 100:.0f} %)"
        )
    picked = _entry(A, u, rest[0] if rest else fixed[-1])
    changes = [f"added {picked['artist']} – {picked['title']} after track {now + 1}"]
    if off > STRETCH_WARN:
        changes.append(
            f"it is stretched {off * 100:.0f} %, more than the {STRETCH_WARN * 100:.0f} % that stays clean"
        )

    def follows(a: int, t: dict) -> bool:
        i = A.idx.get(t["track_id"])
        return (
            i is not None
            and _gap(A, a, i) <= MAX_BPM_LOG_RATIO
            and not (_artists(A, a) & _artists(A, i))
        )

    # the old order, except that each next track has to pass the hard rules against the one before
    ordered, last, left = [], u, list(rest)
    while left:
        nxt = next((t for t in left if follows(last, t)), None)
        if nxt is None:
            break
        if nxt is not left[0]:
            changes.append(
                f"moved {nxt['artist']} – {nxt['title']} forward: it fits after the track before it"
            )
        ordered.append(nxt)
        left.remove(nxt)
        last = A.idx[nxt["track_id"]]
    short, bridge = set(), []
    if left and not ordered:  # nothing of the old plan can follow the picked track
        ids = [A.idx[t["track_id"]] for t in fixed + rest if t["track_id"] in A.idx] + [u]
        b = A.idx.get(left[0]["track_id"])
        found, _ = (
            pick_bridge(A, scorer, u, b, set(ids), ids[-16:]) if b is not None else (None, 0)
        )
        if found is not None:
            bridge = [_entry(A, found, left[0])]
            short.add(bridge[0]["track_id"])
            changes.append(
                f"bridge {bridge[0]['artist']} – {bridge[0]['title']} between the picked track and the rest"
            )
        else:
            changes.append(
                "no track of the old plan fits after the picked one and no bridge was found"
            )
    if left and ordered:
        changes.append(
            f"{len(left)} of the old plan's tracks no longer pass the tempo rule in a row"
        )
    new = fixed + [picked] + bridge + ordered + left
    seams = None
    if plan.get("seams"):
        spare = spare if spare is not None else spare_seams(plan["styles"], seed=len(new))
        seams = _seams(plan, old, new, now, spare, short)
    return _finish(plan, A, new, seams, now, changes)


def change_request(
    plan: dict,
    now: int,
    asked: dict,
    n_tail: int | None = None,
    planner=plan_mix,
    A=None,
    scorer=None,
    spare=None,
) -> dict:
    """The plan with everything after the current track replanned for a new request.

    `asked` holds the planner's arguments for the new request, as `src.intent.request.resolve` gives
    them (genre, bpm, curve, dj, style, energy). The tail is planned by the planner itself, from
    tracks the mixer stretches cleanly to the running set's tempo, without the tracks and artists
    already played. `n_tail` tracks, the number the old plan had left when not given.

    One bridge goes between the current track and the new tail when the genre changes or the direct
    join is a weak pair, and a track exists whose weaker side is a better pair than that join.
    """
    old = plan["tracks"]
    fixed = old[: now + 1]
    n_tail = n_tail or max(len(old) - len(fixed), 1)
    bpm, changes = set_tempo(plan), []
    window = (bpm * float(np.exp(-STRETCH_WARN)), bpm * float(np.exp(STRETCH_WARN)))
    want = asked.get("bpm")
    if want:  # the part of the asked range the running set can reach
        low, high = max(window[0], want[0]), min(window[1], want[1])
        if low >= high:  # asked for a tempo the set cannot move to: the nearest half of its reach
            low, high = (bpm, window[1]) if want[0] >= bpm else (window[0], bpm)
            changes.append(f"the set stays at {bpm:.0f} BPM: a running set cannot change tempo")
        window = (low, high)
    played = frozenset().union(*(split_artists(t["artist"]) for t in fixed))
    every = (
        load_tracks(columns=["track_id", "artist"]) if A is None else A.df[["track_id", "artist"]]
    )
    out = {t for t, a in zip(every["track_id"], every["artist"]) if split_artists(str(a)) & played}
    # A request that names no style keeps the styles the set is mixed in, so "harder" stays the
    # same kind of set. A named DJ brings their own genre, as in a fresh request.
    same_kind = not asked.get("style") and not asked.get("dj")
    same_kind = same_kind and asked.get("genre") in (None, plan["genre"]) and plan.get("styles")
    genre = asked.get("genre") or (None if asked.get("dj") else plan["genre"])
    played_ids = {t["track_id"] for t in fixed}
    kwargs = dict(
        exclude_ids=out | played_ids,
        audio=plan.get("audio"),
        dj=asked.get("dj")
        or ([s["dj"] for s in plan["styles"] if s["dj"]] if same_kind else None)
        or None,
        group=[s["group"] for s in plan["styles"]] if same_kind else None,
        style=asked.get("style"),
        energy=asked.get("energy"),
    )
    try:
        # The planner lets a named DJ's signature tracks back in whatever is excluded, so one that
        # has played can return. Those are taken out, and the tail planned longer until it is full.
        for extra in range(4):
            tail = planner(genre, window, n_tail + extra, asked.get("curve"), **kwargs)
            keep = [i for i, t in enumerate(tail["tracks"]) if t["track_id"] not in played_ids]
            if len(keep) >= n_tail or len(keep) == len(tail["tracks"]):
                break
    except ValueError as e:
        raise ValueError(
            f"not enough tracks for that at the set's tempo ({window[0]:.0f} to {window[1]:.0f} BPM): {e}"
        ) from e
    keep = keep[:n_tail]
    if tail.get("seams"):  # a kept track keeps the seam that brought it in
        tail["seams"] = [tail["seams"][i - 1] for i in keep[1:]]
    tail["tracks"] = [tail["tracks"][i] for i in keep]
    genres = {plan["genre"], tail["genre"]}
    if A is None:
        A = load_pool(plan, genres, {t["track_id"] for t in fixed + tail["tracks"]})
    if scorer is None:
        from src.models.pair_model import PairScorer

        scorer = PairScorer(A)
    changes.append(
        f"replanned {len(tail['tracks'])} tracks after track {now + 1} as {tail['genre']}"
    )
    c, first = A.idx.get(fixed[-1]["track_id"]), A.idx.get(tail["tracks"][0]["track_id"])
    bridge, short = [], set()
    if c is not None and first is not None:
        direct = float(pair_quality(A, c, first)[0])
        weak = len(genres) > 1 or direct < ORDINARY_PAIR or _gap(A, c, first) > MAX_BPM_LOG_RATIO
        if weak:
            ids = [A.idx[t["track_id"]] for t in fixed + tail["tracks"] if t["track_id"] in A.idx]
            found, weakest = pick_bridge(A, scorer, c, first, set(ids), ids[: len(fixed)][-16:])
            if found is not None and weakest > direct:
                bridge = [_entry(A, found, tail["tracks"][0])]
                short.add(bridge[0]["track_id"])
                changes.append(
                    f"bridge {bridge[0]['artist']} – {bridge[0]['title']}: its weaker side scores "
                    f"{weakest:.2f}, the direct join {direct:.2f}"
                )
            else:
                changes.append(f"no bridge beats the direct join ({direct:.2f})")
    new = fixed + bridge + tail["tracks"]
    seams = None
    if plan.get("seams") and tail.get("seams"):
        spare = spare if spare is not None else spare_seams(tail["styles"], seed=len(new))
        # the old seams up to the current track, new ones into the tail, then the tail's own
        seams = plan["seams"][:now] + _seams(
            {"seams": tail["seams"]},
            tail["tracks"],
            [fixed[-1]] + bridge + tail["tracks"],
            -1,
            spare,
            short,
        )
    merged = plan | {
        k: tail[k] for k in ("genre", "curve", "styles", "dj", "bpm_range") if k in tail
    }
    return _finish(merged, A, new, seams, now, changes)
