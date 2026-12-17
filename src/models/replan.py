"""
Changing a set that is already playing.

    add_track(plan, track_id, now)     a track the listener picked is queued, the set follows it
    reorder_queue(plan, order, now)    the queued tracks in a new order
    change_request(plan, now, asked)   a new request takes over after the current track

`now` is the index of the last track that has started. It and everything before it stay as they
are; only what has not started is replanned. Both return a new plan in the planner's format, with
`changes` saying in words what was done.

Tempo. The mixer stretches every track of a render to one tempo and refuses more than 8 %
(`STRETCH_MAX` in the mixer). A picked track more than 4 % (`STRETCH_WARN`) from the tempo before it plays at
its own tempo, and the set stays there.
"Faster" and "slower" (`asked["tempo_step"]`, +1 or -1) move the tempo by `TEMPO_STEP` after the
current track. Every track then carries `tempo`, the BPM it plays at, and the set is rendered in
sections of one tempo joined by a cut (`src.audio.tempo_sections`). A bridge at a tempo change plays
at the tempo half way, so the step is taken in two.

The queue. A picked track is `queued`. The next pick goes after the queued tracks, and what comes
after the queue is planned again starting from its last track, so the set goes on in the vibe of
what the listener picked. A new request replans what comes after the queue: what the listener
picked by name is never replanned away.

A bridge is one track placed between two that would not sit well together (a change of genre, a
far tempo, a weak pair). It plays short. It is only placed when its weaker side is a better pair
than the direct join.
"""

import logging

import numpy as np

from src.audio.audio_mixer import STRETCH_WARN
from src.data.dataset import load_tracks
from src.data.preprocess_tracklist import is_unidentified
from src.features.compatibility import COMPAT_TIERS, compatibility
from src.features.transition_labeler import HARM_CLASH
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
TEMPO_STEP = 0.06  # one "faster" or "slower": 126 to 134 BPM. Clearly heard, untuned, for the ear
# A picked track is pitched this far (log ratio, 7.3 %) to play at the set's tempo, shown on its
# deck's tempo fader. The mixer refuses over 8 %. Untuned, for the ear.
PICK_STRETCH = 0.07
BRIDGE_PLAY_MIN = 2.5  # a bridge is heard this long, first note to last. Untuned, for the ear
RENDER_FIELDS = ("start", "transition", "bars", "fully_in", "seam_shift_ms", "seam_decided_by")


def set_tempo(plan: dict, at: int = -1) -> float:
    """The tempo track `at` plays at: its own after a tempo change, else the render's when the set
    has one, else the planned tracks' median."""
    if plan["tracks"][at].get("tempo"):
        return float(plan["tracks"][at]["tempo"])
    rendered = (plan.get("render") or {}).get("target_bpm")
    return float(rendered or np.median([t["bpm"] for t in plan["tracks"]]))


def after_queue(plan: dict, now: int) -> int:
    """`now`, moved past the tracks the listener queued right after it."""
    queued, tracks = set(plan.get("queued", [])), plan["tracks"]
    while now + 1 < len(tracks) and tracks[now + 1]["track_id"] in queued:
        now += 1
    return now


def load_pool(
    plan: dict, genres: set[str], keep_ids: set[str], bpm: float, gone=frozenset()
) -> TrackArrays:
    """Every track of `genres` the mixer stretches cleanly to `bpm`, without the ids in `gone`,
    plus `keep_ids`."""
    f = load_tracks().dropna(subset=["bpm"])
    if plan.get("audio"):
        f = f[f["audio"] == plan["audio"]]
    near = f["genre"].isin(genres) & (np.abs(np.log(bpm / f["bpm"])) <= STRETCH_WARN)
    near &= ~f["track_id"].isin(gone)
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
    if seams:  # two tempos cannot be blended: the join at a tempo change is a cut
        seams = [
            s | {"type": "cut"} if a.get("tempo") != b.get("tempo") else s
            for a, b, s in zip(tracks, tracks[1:], seams)
        ]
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


def cut_seam(styles: list[dict], seed: int = 0) -> dict | None:
    """A cut as the styles do it, None when none of them cuts."""
    return next((s for s in set_plan(styles, 40, seed) if s["type"] == "cut"), None)


def _not_again(tracks: list[dict], every) -> set[str]:
    """The ids of every track by an artist of `tracks`, and of `tracks` themselves."""
    played = frozenset().union(*(split_artists(t["artist"]) for t in tracks))
    by_them = {
        t for t, a in zip(every["track_id"], every["artist"]) if split_artists(str(a)) & played
    }
    return by_them | {t["track_id"] for t in tracks}


def _requeue(plan, now, queue, changes, planner, A, spare, cut) -> dict:
    """The plan with the tracks `queue` (ids, in order) after the current track, and what follows
    planned again from the last of them, so the set goes on in the vibe of what the listener picked.

    A queued track more than `STRETCH_WARN` from the tempo before it plays at its own tempo, and
    the set stays there. A queued track whose key clashes with the track before it comes in on a
    cut, when the styles have one. Where in the track it starts is the mixer's choice.
    """
    old = plan["tracks"]
    fixed, known = old[: now + 1], {t["track_id"]: t for t in old}
    rest = [t for t in old[now + 1 :] if t["track_id"] not in queue]
    before = set_tempo(plan, now)
    # "faster" asked earlier and not reached yet still holds: the queue plays at that tempo
    bpm, far = float(plan.get("tempo_asked") or before), False
    every = (
        load_tracks(columns=["track_id", "artist"]) if A is None else A.df[["track_id", "artist"]]
    )
    if A is None:
        A = load_pool(plan, {plan["genre"]}, set(known) | set(queue), bpm)
    lost = [q for q in queue if q not in A.idx]
    if lost:
        raise ValueError(f"{lost[0]} is not a track with full audio in the library")
    picked, clash = [], set()
    for q in queue:
        u, last = A.idx[q], (picked or fixed)[-1]
        gap = float(np.log(A.bpm[u] / bpm))
        if abs(gap) > PICK_STRETCH:
            # too far to beat-match: pitched toward the set as far as it goes, and joined by a cut
            was, bpm, far = bpm, float(A.bpm[u] * np.exp(-np.sign(gap) * PICK_STRETCH)), True
            changes.append(
                f"{A.df['title'].iloc[u]} is at {A.bpm[u]:.0f} BPM and the set at {was:.0f}: it "
                f"is pitched to {bpm:.0f}, joined by a cut, and the set goes on there"
            )
            # The picks before it that can be pitched there too come along, so two picks of
            # about the same tempo blend into each other (Anas, 2026-12-15: 100 and 98 BPM picks
            # were pitched to 107 and 105 and joined by a cut).
            for t in reversed(picked):  # only picks that came in on a cut themselves
                if t["tempo"] != round(was, 2) or t["tempo"] == round(before, 2):
                    break
                if abs(float(np.log(bpm / t["bpm"]))) > PICK_STRETCH:
                    break
                t["tempo"] = round(bpm, 2)
                changes.append(f"{t['title']} is pitched to {bpm:.0f} too, and they blend")
        elif last["track_id"] in A.idx:
            if abs(gap) > STRETCH_WARN:
                changes.append(
                    f"{A.df['title'].iloc[u]} is pitched from {A.bpm[u]:.0f} to {bpm:.0f} BPM"
                )
            v = A.idx[last["track_id"]]
            dist = camelot_distance(A.cam_pos[v], A.cam_mode[v], A.cam_pos[u], A.cam_mode[u])
            if dist >= HARM_CLASH:
                clash.add(q)
        like = known.get(q) or (rest[0] if rest else fixed[-1])
        picked.append(_entry(A, u, like) | {"tempo": round(bpm, 2)})
    # The tracks to come follow a pick to its tempo when every one of them can be pitched there,
    # so the set blends on. Else they keep theirs, and the pick goes out on a cut as it came in.
    follow = far and all(abs(float(np.log(bpm / t["bpm"]))) <= PICK_STRETCH for t in rest)
    tail, tail_seams, merged = (
        [
            t | {"tempo": round(bpm, 2) if follow else t.get("tempo", round(before, 2))}
            for t in rest
        ],
        None,
        plan,
    )
    if rest and planner:  # without a planner the tracks to come stay as they are
        u = A.idx[queue[-1]]
        genre = str(A.df["genre"].iloc[u])
        mine = plan.get("styles") or []
        # The pool the set is planned from, narrowest first: the set's own styles, every style of
        # the picked track's genre, then the whole genre. A picked track is often one the styles'
        # DJs never played, and the planner can only start from a track that is in its pool.
        pools = [
            {
                "dj": [x["dj"] for x in mine if x["dj"]] or None,
                "group": [x["group"] for x in mine],
            },
            {"style": ["auto"]},
            {},
        ][0 if mine and genre == plan["genre"] else 1 if mine else 2 :]
        why = None
        for k, pool in enumerate(pools):
            try:
                planned = planner(
                    genre,
                    (bpm * float(np.exp(-STRETCH_WARN)), bpm * float(np.exp(STRETCH_WARN))),
                    len(rest) + 1,
                    plan.get("curve"),
                    seed_track=queue[-1],
                    exclude_ids=_not_again(fixed + picked[:-1], every) - {queue[-1]},
                    audio=plan.get("audio"),
                    **pool,
                )
            except (ValueError, KeyError) as e:
                why = e
                continue
            tail = [t | {"tempo": round(bpm, 2)} for t in planned["tracks"][1:]]
            tail_seams = planned.get("seams")
            if tail_seams:
                merged = plan | {k: planned[k] for k in ("genre", "styles", "dj") if k in planned}
            wide = ("", ", from every style of the genre", ", from the whole genre")[
                k + 3 - len(pools)
            ]
            changes.append(
                f"planned {len(tail)} tracks after {picked[-1]['title']}, starting from it{wide}"
            )
            break
        else:
            changes.append(f"the tracks after {picked[-1]['title']} stay as planned ({why})")
    moved = bpm != before or any("tempo" in t for t in old)
    if not moved:  # a set at one tempo carries no tempo on its tracks
        picked, tail = (
            [{k: v for k, v in t.items() if k != "tempo"} for t in x] for x in (picked, tail)
        )
    else:
        fixed = [t | {"tempo": t.get("tempo", round(before, 2))} for t in fixed]
    new, seams = fixed + picked + tail, None
    if plan.get("seams"):
        spare = (
            spare if spare is not None else spare_seams(plan["styles"], len(new), seed=len(new))
        )
        head = new if tail_seams is None else fixed + picked
        seams = _seams(plan, old, head, now, spare, set()) + (tail_seams or [])
        cut = cut if cut is not None else (cut_seam(plan["styles"]) if clash else None)
        for k, t in enumerate(new[1:]):
            if t["track_id"] in clash and cut:
                seams[k] = cut | {"play_min": seams[k]["play_min"]}
                changes.append(
                    f"{t['title']} comes in on a cut: its key is far from the track before"
                )
    # a track at its own tempo takes the set there, so the tempo asked before it is over
    asked = None if far else plan.get("tempo_asked")
    return _finish(merged, A, new, seams, now, changes) | {
        "queued": list(queue),
        "tempo_asked": asked,
    }


def _waiting(plan: dict, now: int) -> list[str]:
    """The queued tracks that have not started, in order."""
    return [t["track_id"] for t in plan["tracks"][now + 1 : after_queue(plan, now) + 1]]


def add_track(
    plan: dict,
    track_id: str,
    now: int,
    planner=plan_mix,
    A=None,
    spare=None,
    cut=None,
) -> dict:
    """The plan with `track_id` queued: after the current track (`tracks[now]`) and the tracks
    queued before it. What follows is planned again from it (`_requeue`).

    `planner`, `A`, `spare` and `cut` are for tests; left out, the planner, the pool and
    the seams of the plan's styles are used.
    """
    waiting = _waiting(plan, now)
    if track_id in waiting:
        raise ValueError("that track is already queued")
    if any(t["track_id"] == track_id for t in plan["tracks"][: now + 1]):
        raise ValueError("that track has already played in this set")
    changes = [f"queued after track {now + 1 + len(waiting)}"]
    return _requeue(plan, now, waiting + [track_id], changes, planner, A, spare, cut)


def reorder_queue(
    plan: dict,
    order: list[str],
    now: int,
    planner=plan_mix,
    A=None,
    spare=None,
    cut=None,
) -> dict:
    """The plan with the queued tracks that have not started in the order `order` (their ids)."""
    if sorted(order) != sorted(_waiting(plan, now)):
        raise ValueError(
            "the new order has to hold exactly the queued tracks that have not started"
        )
    return _requeue(
        plan,
        now,
        list(order),
        ["the queue was put in a new order"],
        planner,
        A,
        spare,
        cut,
    )


def move_tracks(plan: dict, order: list[str], now: int, A=None, spare=None) -> dict:
    """The plan with the tracks after the current one in the order `order` (their ids). The
    tracks stay and only their places change. A join the old plan did not have takes a spare seam."""
    old = plan["tracks"]
    rest = {t["track_id"]: t for t in old[now + 1 :]}
    if sorted(order) != sorted(rest):
        raise ValueError("the new order has to hold exactly the tracks that have not started")
    new, seams = old[: now + 1] + [rest[x] for x in order], None
    if A is None:
        A = load_pool(plan, {plan["genre"]}, {t["track_id"] for t in old}, set_tempo(plan, now))
    if plan.get("seams"):
        spare = spare if spare is not None else spare_seams(plan["styles"], len(new), len(new))
        seams = _seams(plan, old, new, now, spare, set())
    return _finish(plan, A, new, seams, now, ["the tracks to come were put in a new order"])


def drop_last(plan: dict, n: int, now: int) -> dict:
    """The plan without its last `n` tracks, for a shorter set. A track that has started, a queued
    one and the track after them always stay, so fewer are dropped when the set is nearly over."""
    n = max(0, min(n, len(plan["tracks"]) - after_queue(plan, now) - 2))
    picked = set(plan.get("queued", []))  # a track the listener picked is never dropped
    n = next((k for k in range(n) if plan["tracks"][-1 - k]["track_id"] in picked), n)
    if not n:
        return plan | {"changes": ["nothing left to drop"], "kept_until": len(plan["tracks"])}
    out = {k: v for k, v in plan.items() if k != "render"}
    out |= {"tracks": plan["tracks"][:-n], "seams": plan["seams"] and plan["seams"][:-n]}
    return out | {
        "changes": [f"the last {n} tracks are dropped"],
        "kept_until": len(out["tracks"]),
    }


def change_request(
    plan: dict,
    now: int,
    asked: dict,
    n_tail: int | None = None,
    planner=plan_mix,
    A=None,
    scorer=None,
    spare=None,
    gone=frozenset(),
    grow=True,
) -> dict:
    """The plan with everything after the current track replanned for a new request. With `grow`
    False a bridge takes the place of the tail's last track, so the set keeps its number of tracks
    (an ending that is planned again after every change would grow by a bridge each time). `gone` are
    track ids that cannot be played here (their audio is not on the machine): never in the new
    tail and never the bridge.

    `asked` holds the planner's arguments for the new request, as `src.intent.request.resolve` gives
    them (genre, bpm, curve, dj, style, energy), and `tempo_step` (+1 faster, -1 slower) when the
    listener asked for a new tempo. The tail is planned by the planner itself, from tracks the mixer
    stretches cleanly to the tempo the tail plays at, without the tracks and artists already
    played. `n_tail` tracks, the number the old plan had left when not given. Queued tracks stay.

    One bridge goes between the current track and the new tail when the genre changes or the direct
    join is a weak pair, and a track exists whose weaker side is a better pair than that join.
    """
    # A track the listener picked is never planned away. One that was dragged further down the
    # list comes back next to the others, right after the current track, and the change follows.
    # ponytail: it loses the place it was dragged to; keeping the place needs a tail planned
    # around fixed slots.
    rest = [t["track_id"] for t in plan["tracks"][now + 1 :]]
    picked = [x for x in rest if x in set(plan.get("queued", []))]
    if picked and rest[: len(picked)] != picked:
        order = picked + [x for x in rest if x not in picked]
        plan = move_tracks(plan, order, now, A, spare) | {"render": plan.get("render")}
    old, playing, changes = plan["tracks"], now, []
    now = after_queue(plan, now)
    if now > playing:
        changes.append(f"the {now - playing} queued tracks stay next, the change comes after them")
    fixed = old[: now + 1]
    if not grow and len(fixed) == len(old):  # picked tracks fill the rest: nothing to plan again
        return plan | {
            "changes": ["the picked tracks fill the ending, it stays"],
            "kept_until": len(old),
        }
    n_tail = n_tail or max(len(old) - len(fixed), 1)
    before = bpm = set_tempo(plan, now)
    step = asked.get("tempo_step")
    if step:
        bpm = before * (1 + TEMPO_STEP) ** step
        changes.append(f"the tempo goes from {before:.0f} to {bpm:.0f} BPM after track {now + 1}")
    window = (bpm * float(np.exp(-STRETCH_WARN)), bpm * float(np.exp(STRETCH_WARN)))
    want = None if step else asked.get("bpm")
    if want:  # the part of the asked range the running set can reach
        low, high = max(window[0], want[0]), min(window[1], want[1])
        if low >= high:  # asked for a tempo the set is not at: the nearest half of its reach
            low, high = (bpm, window[1]) if want[0] >= bpm else (window[0], bpm)
            changes.append(f"the set stays at {bpm:.0f} BPM: faster or slower moves the tempo")
        window = (low, high)
    every = (
        load_tracks(columns=["track_id", "artist"]) if A is None else A.df[["track_id", "artist"]]
    )
    played_ids = {t["track_id"] for t in fixed} | set(gone)
    out = _not_again(fixed, every)
    # A request that names no style keeps the styles the set is mixed in, so "harder" stays the
    # same kind of set. A named DJ brings their own genre, as in a fresh request.
    same_kind = not asked.get("style") and not asked.get("dj")
    same_kind = same_kind and asked.get("genre") in (None, plan["genre"]) and plan.get("styles")
    genre = asked.get("genre") or (None if asked.get("dj") else plan["genre"])
    kwargs = dict(
        exclude_ids=out,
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
    # a styled tail of one track comes back without seams: the styles say it is a styled one
    styled = tail.get("seams") is not None or bool(tail.get("styles"))
    if tail.get("seams"):  # a kept track keeps the seam that brought it in
        tail["seams"] = [tail["seams"][i - 1] for i in keep[1:]]
    tail["tracks"] = [tail["tracks"][i] for i in keep]
    genres = {plan["genre"], tail["genre"]}
    if A is None:
        A = load_pool(plan, genres, {t["track_id"] for t in fixed + tail["tracks"]}, bpm, gone)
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
                if not grow and len(tail["tracks"]) > 1:
                    tail["tracks"] = tail["tracks"][:-1]
                    tail["seams"] = tail["seams"] and tail["seams"][:-1]
                short.add(bridge[0]["track_id"])
                changes.append(
                    f"bridge {bridge[0]['artist']} – {bridge[0]['title']}: its weaker side scores "
                    f"{weakest:.2f}, the direct join {direct:.2f}"
                )
            else:
                changes.append(f"no bridge beats the direct join ({direct:.2f})")
    # Too few tracks at the set's tempo and the planner went wider (the live API widens its range):
    # the set moves to the tempo of what it found, joined by a cut. Seen 2026-12-15: after a pick
    # at 140 BPM a house tail at 125 was given 140, and its render stopped at 11 % stretch.
    if max(abs(float(np.log(bpm / t["bpm"]))) for t in tail["tracks"]) > STRETCH_WARN:
        bpm = float(np.median([t["bpm"] for t in tail["tracks"]]))
        changes.append(f"the set moves to {bpm:.0f} BPM, where the new tracks are")
    if (
        step or bpm != before or fixed[-1].get("tempo")
    ):  # a tempo change: every track says its tempo
        fixed = [t | {"tempo": t.get("tempo", round(before, 2))} for t in fixed]
        tail["tracks"] = [t | {"tempo": round(bpm, 2)} for t in tail["tracks"]]
        # a bridge at a tempo change plays half way, so the step is taken in two
        bridge = [t | {"tempo": round(float(np.sqrt(before * bpm)), 2)} for t in bridge]
    new = fixed + bridge + tail["tracks"]
    seams = None
    if plan.get("seams") and styled:
        spare = spare if spare is not None else spare_seams(tail["styles"], seed=len(new))
        # the old seams up to the current track, new ones into the tail, then the tail's own
        seams = plan["seams"][:now] + _seams(
            {"seams": tail["seams"] or spare[:1]},  # one track: its join takes a spare seam
            tail["tracks"],
            [fixed[-1]] + bridge + tail["tracks"],
            -1,
            spare,
            short,
        )
    merged = plan | {
        k: tail[k] for k in ("genre", "curve", "styles", "dj", "bpm_range") if k in tail
    }
    if step:
        merged["tempo_asked"] = round(bpm, 2)  # a track queued before it is reached keeps it
    return _finish(merged, A, new, seams, playing, changes)
