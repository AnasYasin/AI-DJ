"""
The web app's API: a sentence becomes a set that plays while it is rendered and changes while it plays.

    POST /api/sets                    {messages}       a question, or a new set: {id, summary, notes}
    GET  /api/sets/{id}?v=            the set's state: status, tracklist, segments, set file
    GET  /api/sets/{id}/audio/{rev}/{name}             one segment, FLAC
    POST /api/sets/{id}/chat          {text, t}        the DJ's answer, and what changed
    GET  /api/health                  how many tracks are here and how many people listen, for the deploy
    GET  /api/tracks?q=               up to 8 tracks to add
    POST /api/sets/{id}/queue         {track_id, t}    a track goes after the playing one
    POST /api/sets/{id}/log           {event, t, data} what the page did with the audio, for the log
    PUT  /api/sets/{id}/queue         {order, t}       the tracks to come in a new order

`t` is the set second the listener hears. A set is rendered in segments by one thread
(`src.audio.segments`), and the page plays what is there. A change replans what comes after the
playing track (`src.models.replan`), and the transition out of that track is rendered again: a
track sounds the same up to its transition whatever follows it, so the page swaps the new audio
in under it, and repeats the track's last bars when the render is late. A change that arrives
close to a transition comes after the next track, which then plays short (`where`).

Run:  uvicorn src.api.app:app --port 8000

Many listeners at once. Every set has an id nobody can guess, a folder of its own for its audio
(`ROOT/<id>`) and a log of its own (`LOGS/<time>_<id>.jsonl`), and lives in memory. The renders of
all sets share `RENDERS` places, the listener who runs out of music first goes first (`Turns`). A
set that played to its end, or that nobody has listened to for `KEPT_S`, is taken out of memory and
its audio deleted (`tidy`, every minute). Its log stays.
ponytail: one process and no database, so a restart ends every set. A store when that hurts.
ponytail: plans only from audio that is on this machine (`library`), so a set never waits on S3.
"""

from datetime import date, datetime
from functools import lru_cache, partial
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import threading
import time
import traceback
from typing import Literal
import uuid

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator
import soundfile as sf

from src.audio import audio_mixer
from src.audio.audio_mixer import SR, load_audio
from src.audio.gimmicks import ALL as GIMMICKS
from src.audio.segments import render_segment, report, window
from src.audio.set_file import build
from src.data.audio_segmenter import CACHE_DIR, _cache_key, segment
from src.data.dataset import load_structure, load_tracks
from src.data.track_fetcher import HELD
from src.intent.live import ending_from, respond
from src.intent.request import MAX_INPUT_CHARS, MixRequest, next_turn, resolve
from src.models.gimmick_plan import place, place_echoes
from src.models.predict_model import plan_mix
from src.models.replan import add_track, change_request, move_tracks

log = logging.getLogger(__name__)

# The app stretches with R2 in one thread, `make_mix` keeps R3. Measured 2026-12-17 on 4 min parts
# with headroom (`audio_mixer.STRETCH_HEADROOM`): R2 4.7 to 6.5 CPU s, R3 16.5 to 24.8. Against the
# original R2 was also closer: tone off by 0.6 to 1.0 dB (R3 1.3 to 2.1), stereo up to 2.3 dB wider
# (R3 up to 5.6). Anas heard almost no difference. Whole tracks: stretching only the bars that play
# saved nothing (76 against 77 CPU s for two parts), and R2 gives other audio when the end moves, so
# a playing track made longer would jump. The stretch cache is keyed on the engine.
FAST_STRETCH = {"STRETCH_ENGINE_ARGS": {"-2": "", "--no-threads": ""}, "STRETCH_HEADROOM": 0.25}
OFF_GRID = 0.04  # a track's beat grid and its tempo in the dataset this far apart: not offered
SWAPS = 3  # tracks a set may lose to a failed render before it ends in an error
STRETCH_FAR = 0.07  # a track this far from the opener's tempo: the set takes the median tempo

ROOT = Path("data/interim/live")
# a tracklist's time stamp that the scrape left in front of some artists: "[35:30] Jovonn"
STAMP = r"^\[[\d:]+\]\s*"
# The next segment is rendered when the listener is this close to the end of what is rendered.
# Measured 2026-12-15 in the log of a played set: a segment took 50 to 124 s to render. Rendering
# this early has the next transition decoded in the page well before it is due (Anas,
# 2026-12-15: the sound broke up when it landed at the last moment). A change makes it again.
LEAD_S = 400.0
# A change this close to the playing track's transition comes after the next track: the time one
# track alone takes to render: 9 to 18 s in the logs of 2026-12-15, 28 s with another render beside it.
NEAR_S = 40.0
# When the next track of the playing track changes, the playing track's end is chosen again for
# the new join (Anas, 2026-12-15), no earlier than this far ahead of the listener. Measured
# 2026-12-15 with a real-time listener: a blend of two tracks took 32 s to render alone with every
# stretch cached, and landed 62 and 100 s after the change with a second render beside it. The
# playing track alone (9 to 18 s) is rendered first, so the listener hears it go on meanwhile:
# `NEAR_S` covers that one, `HEAD_S` the blend.
HEAD_S = 100.0
ROOM_BARS = 24  # bars a playing track needs after its new end, or the change comes one track later
# One file per set, a JSON line per event: the request, the plan, every render, every change with
# the tracklist before and after, every error. Local time. For reading what a set did afterwards.
LOGS, LOGS_KEPT_DAYS = Path("logs/live"), 30
LOGS.mkdir(parents=True, exist_ok=True)
for _old in LOGS.glob("*.jsonl"):
    if time.time() - _old.stat().st_mtime > LOGS_KEPT_DAYS * 86400:
        _old.unlink()
# What a server takes on, set by its environment: the size differs from machine to machine.
RENDERS = int(os.environ.get("AIDJ_RENDERS", 2))  # parts rendered at once, all sets together
SETS_AT_ONCE = int(os.environ.get("AIDJ_SETS", 6))  # people listening at once. Not load tested yet
ASKS_A_DAY = int(os.environ.get("AIDJ_ASKS_A_DAY", 500))  # requests and chat lines: each is paid
PASSWORD = os.environ.get("AIDJ_PASSWORD", "")  # one for everybody, none on a laptop
CHAT_KEPT = 19  # lines of the chat the model reads: every one is paid again on every turn
TRIES_A_MINUTE = 20  # wrong passwords, all visitors together
SLICE_S = (
    30  # seconds of a segment in one download; `SLICE` in the page's audio.ts is the same number
)
KEEP = {"Cache-Control": "private, max-age=86400, immutable"}  # the browser keeps audio it has
AWAY_S = 150.0  # a page asks every second, a hidden one every minute: after this nobody is there
KEPT_S = 2 * 3600.0  # a listener who comes back within this finds the set where it was
OVER_S = 600.0  # a set played to its end is kept this long, for a listener who goes back in it

# What a listener reads when something fails. The reason is in the set's log.
NO_SET = "Try another DJ, genre or mood."
NO_PART = "Something went wrong with the next part. Ask for a change, or start a new set."
NO_CHANGE = "That does not fit this set. Try something else."
# the planner's refusals a listener can do something with; every other one becomes `NO_CHANGE`
TOLD = ("that track is already queued", "that track has already played in this set")

SETS: dict[str, "Live"] = {}
DOOR = threading.Lock()  # over who comes in: `SETS` and `ASKED`
ASKED = {"day": date.min, "n": 0}
WRONG: list[float] = []  # when a wrong password was tried, the last minute


class Turns:
    """The places to render in. With all of them taken, the next free one goes to whoever runs out
    of music first."""

    def __init__(self, places: int):
        self.free, self.waiting, self.door = places, [], threading.Condition()

    def take(self, due: float) -> None:
        """Wait for a place. `due` is the second (`time.monotonic`) the music runs out."""
        me = (due, uuid.uuid4().hex)
        with self.door:
            self.waiting.append(me)
            self.door.wait_for(lambda: self.free > 0 and min(self.waiting) == me)
            self.waiting.remove(me)
            self.free -= 1
            self.door.notify_all()  # there may be a place for the next one too

    def give_back(self) -> None:
        with self.door:
            self.free += 1
            self.door.notify_all()


TURNS = Turns(RENDERS)


def names(plan: dict | None) -> list[str]:
    """A plan's tracklist, for the log."""
    return [
        f"{t['artist']} – {t['title']} ({t['bpm']:.0f})" for t in (plan or {}).get("tracks", [])
    ]


app = FastAPI(title="AI DJ")


def ticket() -> str:
    """What the browser keeps once the password was right. Another password makes it worthless."""
    return hashlib.sha256(f"aidj {PASSWORD}".encode()).hexdigest()


@app.middleware("http")
async def locked(request, call_next):
    """Everything of the API needs the ticket. The page itself is open, it lies blurred behind its
    password form and holds nothing secret."""
    path = request.url.path
    if (
        PASSWORD
        and path.startswith("/api/")
        and path != "/api/health"
        and not (path == "/api/door" and request.method == "POST")
    ):
        if not secrets.compare_digest(request.cookies.get("door", "").encode(), ticket().encode()):
            return JSONResponse({"detail": "Enter the password first."}, status_code=401)
    return await call_next(request)


class Knock(BaseModel):
    password: str = Field(max_length=200)


@app.get("/api/health")
def health() -> dict:
    """For `deploy/update.sh`: a server without its music is not well, and a listener is waited for."""
    here = len(library()) - len(gone())
    if not here:
        raise HTTPException(503, "no music on this machine")
    return {"tracks": here, "listening": sum(one.here() for one in list(SETS.values()))}


@app.get("/api/door")
def door() -> dict:
    """Whether this browser may come in: `locked` answers for it when not."""
    return {"open": True}


@app.post("/api/door")
def knock(k: Knock, request: Request, response: Response) -> dict:
    # ponytail: one count for everybody, so somebody guessing keeps new listeners out for a minute.
    # Who is in stays in. Count by address when it happens.
    with DOOR:
        WRONG[:] = [at for at in WRONG if time.monotonic() - at < 60]
        if len(WRONG) >= TRIES_A_MINUTE:
            raise HTTPException(429, "Too many tries. Wait a minute.")
        if not secrets.compare_digest(k.password.encode(), PASSWORD.encode()):
            WRONG.append(time.monotonic())
            raise HTTPException(401, "That is not the password.")
    secure = request.url.scheme == "https"
    response.set_cookie("door", ticket(), 30 * 86400, httponly=True, samesite="lax", secure=secure)
    return {"open": True}


@lru_cache(maxsize=1)
def library() -> pd.DataFrame:
    """The tracks whose full audio is on this machine, by track id, with `path`."""
    cols = ["track_id", "artist", "title", "bpm", "key", "genre", "source", "source_ref", "audio"]
    df = load_tracks(audio="full", columns=cols)
    files = {s: {p.stem: p for p in folder.glob("*")} for s, (folder, _) in HELD.items()}
    df["path"] = [files.get(s, {}).get(r) for s, r in zip(df["source"], df["source_ref"])]
    df["artist"] = df["artist"].str.replace(STAMP, "", regex=True)
    # The mixer takes a track's tempo from its beat grid and refuses a stretch over 8 %. Where the
    # grid and the dataset's tempo are further apart than `OFF_GRID` (606 of 12,153 tracks on
    # 2026-12-18) the planner promises what the mixer refuses, and the set ended in an error.
    # ponytail: left out, since it is not known which of the two is right. Measure them again.
    grid = df["track_id"].map(240.0 / load_structure().set_index("track_id")["bar_s"])
    df.loc[~(np.log(grid / df["bpm"]).abs() <= OFF_GRID), "path"] = None
    return df.set_index("track_id")


@lru_cache(maxsize=1)
def gone() -> frozenset:
    """The ids of the tracks whose audio is not here."""
    lib = library()
    return frozenset(lib.index[lib["path"].isna()])


def planner(genre, bpm, *args, exclude_ids=None, **kwargs) -> dict:
    """`plan_mix` without the tracks whose audio is not here. Few tracks are on this machine:
    the tempo range is widened before giving up, for a new set and for a change alike."""
    # ponytail: the range is read from the planner's message, because the planner picks it from
    # the styles when the request has none. A field on the error when this grows.
    why = None
    for _ in range(4):
        try:
            return plan_mix(
                genre, bpm, *args, exclude_ids=set(exclude_ids or ()) | gone(), **kwargs
            )
        except ValueError as e:
            why, got = e, re.search(r"\(([\d.]+), ([\d.]+)\) — widen", str(e))
            if not got:
                raise
            bpm = (float(got[1]) * 0.96, float(got[2]) * 1.04)
    raise why


def audio_of(track: dict) -> Path:
    """The held file of a planned track, with the segmenter's cache filled from the measured
    segments of the held tracks (`data/djdata/<source>/segments`, the same analysis), so a track
    is not analysed again."""
    lib = library()
    path = lib["path"].get(track["track_id"])
    if not isinstance(path, Path):
        raise ValueError(
            f"the audio of {track['artist']} – {track['title']} is not on this machine"
        )
    known = path.parent.parent / "segments" / f"{path.stem}.json"
    cached = CACHE_DIR / f"{_cache_key(path)}.json"
    if known.exists() and not cached.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(known, cached)
    return path


def at_s(part: dict) -> float:
    """The set second a part's transition starts, its end when it has none."""
    tr = part["report"]["transitions"]
    return part["zero_n"] / SR + tr[0]["at_s"] if tr else part["end_n"] / SR


def where(parts: list[dict], heard: float) -> tuple[int, bool]:
    """(the track a change comes after, whether that track is still to come). Part q is tracks
    q - 1 and q, and q here the part whose transition the listener hears next. With time to render
    it again (`NEAR_S`) the change comes after the playing track q - 1. Else after track q."""
    q = next((j for j, p in enumerate(parts) if j and heard < p["end_n"] / SR), max(len(parts), 1))
    if q < len(parts):
        far = not parts[q].get("stale") and heard < at_s(parts[q]) - NEAR_S
    else:
        # not rendered yet: its transition starts soon after the rendered audio ends
        far = not parts or parts[-1]["end_n"] / SR - heard > NEAR_S
    return (q - 1, False) if far else (q, True)


def recipe(plan: dict, j: int):
    """What part `j` is rendered from. A part whose recipe changed is rendered again."""
    if not j:
        return None  # the opener alone
    tracks = plan["tracks"][j - 1 : j + 1]
    return (
        [(t["track_id"], t.get("tempo")) for t in tracks],
        tracks[0].get("short"),
        tracks[0].get("min_end"),
        (plan.get("seams") or [])[j - 1 : j],
        j >= len(plan["tracks"]) - 1,
    )


def fill_gimmicks(plan: dict, paths: list, now: int) -> None:
    """Gimmicks for the tracks a change brought in, which no plan has given any. A track that has
    its own keeps them: it may be rendered already, and its two parts must agree.
    ponytail: a new track does not know what its kept neighbour does, so two bass cuts in a row can
    happen; hand `place` the kept ones if it is heard."""
    tracks = plan["tracks"]
    if not plan.get("seams") or all("gimmicks" in t for t in tracks[now + 1 :]):
        return
    curve = [t.get("curve01", 0.5) for t in tracks[now:]]
    tempo = tracks[-1].get("tempo")
    placed = place(paths[now:], plan["seams"][now:], plan.get("genre"), GIMMICKS, curve, tempo)
    for i, mine in enumerate(placed[1:], now + 1):
        if "gimmicks" not in tracks[i]:
            tracks[i] = tracks[i] | {"gimmicks": mine}
    place_echoes(plan["seams"][now:])


class Live:
    """One set: its plan, the segments rendered so far and the thread that renders them."""

    def __init__(self, request: MixRequest, args: dict, summary: str):
        self.id = uuid.uuid4().hex[:12]
        self.request, self.args, self.summary = request, args, summary
        self.log_file = LOGS / f"{datetime.now():%Y-%m-%d_%H%M%S}_{self.id}.jsonl"
        self.heard = 0.0
        self.say("request", summary=summary, args=args)
        self.messages: list[dict] = []  # the chat while the set plays
        self.may_ask = True
        # what the listener asked for the ending, kept when a later wish replans the set
        self.ending: dict | None = None
        self.status, self.note = "planning", ""
        self.seen = time.monotonic()  # when the page last asked for the set
        self.over: float | None = None  # since when the listener is at the set's end
        self.plan: dict | None = None
        self.paths: list[Path] = []
        # (track id, plays short) -> its window. The cue-in is the one the track was first given.
        self.wins: dict[tuple, tuple[int, int]] = {}
        self.asked: set[str] = set()  # the first track of each change the listener asked for
        self.new: set[str] = set()  # the tracks the last change brought into the set
        self.parts: list[dict] = []  # the segments the page plays
        # (part, recipe) of each render that runs. Two workers: a change does not wait for the
        # render it made useless, which cannot be stopped.
        self.flying: list[tuple] = []
        self.failed: tuple | None = None  # the (part, recipe) whose render raised
        self.bad: set[str] = set()  # the tracks whose part did not render: never planned again
        self.heard = 0.0  # the set second the listener is at, from the page's poll
        self.total_s = args["minutes"] * 60.0  # the set's length as asked, for the page's bar
        self.rev = self.v = 0  # the plan's revision, and the version of the state
        self.set_file: dict | None = None
        self.stopped = False
        # one change at a time: two picks a second apart each read the plan, and the second lost the first
        self.changing = threading.Lock()
        self.lock, self.wake = threading.RLock(), threading.Event()  # `state` asks `now` under it
        threading.Thread(target=self.run, daemon=True).start()

    def here(self) -> bool:
        # a set that ended in an error has nothing more to play: its place is free at once
        return (
            not self.stopped and self.status != "error" and time.monotonic() - self.seen < AWAY_S
        )

    def run(self) -> None:
        if self.planned():
            threading.Thread(target=self.render, daemon=True).start()
            self.render()

    def planned(self) -> bool:
        """Plan the set from its request, without the tracks that did not render (`replace`)."""
        try:
            a = self.args
            plan = planner(
                a["genre"], a["bpm"], a["n_tracks"], a["curve"],
                audio="full", dj=a["dj"], style=a["style"], energy=a["energy"],
                exclude_ids=self.bad,
            )  # fmt: skip
            paths = [audio_of(t) for t in plan["tracks"]]
            # The set plays at the first track's own tempo (Anas, 2026-12-15): it is not
            # stretched, so the first sound does not wait on a stretch.
            tempo = round(audio_mixer._precise_bpm(segment(paths[0]), load_audio(paths[0])), 2)
            if max(abs(np.log(tempo / t["bpm"])) for t in plan["tracks"]) > STRETCH_FAR:
                tempo = round(float(np.median([t["bpm"] for t in plan["tracks"]])), 2)
            for t in plan["tracks"]:
                t["tempo"] = tempo  # one section; "faster" adds the next (`src.models.replan`)
            curve = [t.get("curve01", 0.5) for t in plan["tracks"]]
            placed = place(paths, plan["seams"], plan.get("genre"), GIMMICKS, curve, tempo)
            for t, mine in zip(plan["tracks"], placed):
                t["gimmicks"] = mine
            place_echoes(plan["seams"])
            with self.lock:
                self.plan, self.paths, self.status = plan, paths, "rendering"
                self.v += 1
            self.say("plan", tempo=tempo, tracks=names(plan))
            return True
        except Exception:  # the page shows it
            log.exception("set %s", self.id)
            self.say("error", where="planning", error=traceback.format_exc())
            self.status, self.note = "error", NO_SET
            self.v += 1
            return False

    def say(self, event: str, **data) -> None:
        """One line in the set's log: when, where the listener is, what happened."""
        line = {
            "at": f"{datetime.now():%H:%M:%S}",
            "heard_s": round(self.heard, 1),
            "event": event,
        }
        with open(self.log_file, "a") as f:
            f.write(json.dumps(line | data, default=str, ensure_ascii=False) + "\n")

    def render(self) -> None:
        """One render worker: the next part the plan needs, until the set is stopped."""
        try:
            while not self.stopped:
                # not while a change is replanning: the part would be of the plan it replaces
                with self.changing, self.lock:
                    # part 0 is the opener alone, part j the segment of tracks j - 1 and j
                    # a part of a plan that changed (`adopt`) is made again before any new one
                    stale = next((i for i, p in enumerate(self.parts) if p.get("stale")), None)
                    j = len(self.parts) if stale is None else stale
                    rev, plan, paths = self.rev, self.plan, self.paths
                    before, k = (self.parts[j - 1] if j else None), max(j - 1, 0)
                    done = j >= len(plan["tracks"])
                    due = j < 2 or stale is not None or before["end_n"] / SR - self.heard <= LEAD_S
                    due = due and self.here()
                    # the second the music stops without this part: who comes first in `TURNS`
                    stops = (
                        at_s(self.parts[j])
                        if stale is not None
                        else before["end_n"] / SR
                        if j
                        else 0.0
                    )
                    stops += time.monotonic() - self.heard
                    # (part, recipe, quick). Quick: the playing track alone, up to the end it now
                    # has. One track renders in a fraction of a blend's time, so the track plays
                    # on past its old transition while the new blend is rendered beside it.
                    mine = (j, recipe(plan, j), False)
                    quick = stale is not None and not self.parts[j].get("quick")
                    quick = quick and plan["tracks"][k].get("min_end") is not None
                    if quick and (j, mine[1], True) not in self.flying:
                        mine = (j, mine[1], True)
                    # a part that failed is not tried again: a change of plan gives it a new recipe
                    broken = mine == self.failed and not done
                    self.status = "error" if broken else "done" if done else "rendering"
                    if (
                        not due or done or broken or mine in self.flying
                    ):  # or the other worker has it
                        mine = None
                    else:
                        self.flying.append(mine)
                if mine is None:
                    self.wake.wait(1.0)
                    self.wake.clear()
                    continue
                TURNS.take(stops)
                began = time.monotonic()
                try:
                    with self.lock:  # the plan may have changed, or the listener left, meanwhile
                        if self.stopped or recipe(self.plan, j) != mine[1]:
                            continue
                    ids = range(k, min(k + 2, len(paths)))
                    wins = {i: self.window(plan, paths, i) for i in ids}
                    part = render_segment(
                        plan, paths, wins, k, before, ROOT / self.id / f"r{rev}", self.total_s,
                        j == 0 or mine[2],
                    )  # fmt: skip
                except Exception:  # the page shows it; the worker lives for the next plan
                    log.exception("set %s part %d", self.id, j)
                    self.say("error", where=f"render of part {j}", error=traceback.format_exc())
                    if not self.replace(j):
                        with self.lock:
                            self.failed, self.note = mine, NO_PART
                            self.v += 1
                    continue
                finally:
                    TURNS.give_back()
                    with self.lock:
                        self.flying.remove(mine)
                took = round(time.monotonic() - began, 1)
                log.info("set %s part %d rendered in %.0f s", self.id, j, took)
                kept = False
                with self.lock:
                    # the plan changed while this was rendered: only a part it still holds is kept
                    stale = any(p.get("stale") for p in self.parts[:j])
                    ok = recipe(self.plan, j) == mine[1] and j <= len(self.parts) and not stale
                    more = {"rev": rev, "recipe": mine[1]}
                    if mine[2]:  # only in place of the old audio, never of the finished blend
                        old = self.parts[j] if j < len(self.parts) else {}
                        ok = ok and bool(old.get("stale")) and not old.get("quick")
                        more |= {"stale": True, "quick": True}
                    if ok:
                        self.parts[j : j + 1] = [part | more]
                        self.publish()
                        kept = True
                self.say(
                    ("rendered, the playing track alone" if mine[2] else "rendered")
                    if kept
                    else "render dropped, the plan changed",
                    part=j, tracks=[t["title"] for t in part["entries"]], took_s=took,
                    start_s=round(part["start_n"] / SR, 1), transition_s=round(at_s(part), 1),
                    end_s=round(part["end_n"] / SR, 1),
                )  # fmt: skip
        except Exception:  # the page shows it; the set that already plays goes on
            log.exception("set %s", self.id)
            self.say("error", where="render", error=traceback.format_exc())
            self.status, self.note = "error", NO_PART
            self.v += 1

    def replace(self, j: int) -> bool:
        """Part `j` did not render: the track it brings in leaves the set, and the tracks after
        the one before it are planned again without it (Anas, 2026-12-18). False: the set ends."""
        # ponytail: the incoming track is blamed, because the one before it rendered in the part
        # before, and the whole rest is planned again. One track swapped in its place when a
        # listener minds, and a set whose first track fails is planned again from the start.
        try:
            with self.changing:
                plan = self.plan
                if j >= len(plan["tracks"]) or len(self.bad) >= SWAPS:
                    return False
                bad = plan["tracks"][j]
                self.bad.add(bad["track_id"])
                if j == 0:
                    return self.planned()
                # a picked track that cannot be rendered is not kept as the picked ones are
                plan = plan | {"queued": [x for x in plan.get("queued", []) if x not in self.bad]}
                new = change_request(
                    plan, j - 1, resolve(self.request)[0] | {"tempo_step": 0},
                    planner=planner, gone=gone() | self.bad, grow=False,
                )  # fmt: skip
                self.adopt(new, j - 1)
            self.say("track replaced", part=j, track=bad["title"], track_id=bad["track_id"])
            return True
        except Exception:
            log.exception("set %s: no other track for part %d", self.id, j)
            self.say(
                "error", where=f"replacing the track of part {j}", error=traceback.format_exc()
            )
            return False

    def publish(self) -> None:
        """The set file of the parts as they are now. Under the lock."""
        made = report(self.parts)
        self.set_file = build({"genre": self.plan["genre"], "tracks": made["plan_tracks"]}, made)
        self.v += 1

    def window(self, plan: dict, paths: list, i: int) -> tuple[int, int]:
        t = plan["tracks"][i]
        key = (t["track_id"], bool(t.get("short")), t.get("min_end"))
        if key not in self.wins:
            self.wins[key] = window(plan, paths, i, self.wins.get((t["track_id"], False, None)))
        return self.wins[key]

    def now(self, shorten: bool = True) -> tuple[int, dict, str]:
        """(the track a change comes after, the plan to change, a line that says where it comes).
        After the playing track, or after the next one when its transition is close (`where`).
        Then that next track plays short, so what was asked for comes early (Anas, 2026-12-15)."""
        with self.lock:
            plan = self.plan
            tracks, n = plan["tracks"], len(self.parts)
            now, coming = where(self.parts, self.heard)
            now = min(now, len(tracks) - 1)
            # ponytail: the set's last part runs to the end of its track, so it has no transition
            # to swap. Rendering the last track as any other and its tail apart would lift this.
            if now == len(tracks) - 1 and (now < n or any(j == now for j, _ in self.flying)):
                raise HTTPException(
                    409, "The last track is already being mixed in. Start a new set."
                )
            more = None
            if shorten and coming and now and tracks[now]["track_id"] not in self.asked:
                more = {"short": True}
            elif not coming:
                # the playing track leaves where it suits its new next track: the bar it is at
                # `HEAD_S` from now, counted from where it came in, is the first it may end on
                came = at_s(self.parts[now]) if 0 < now < n else 0.0
                first = self.wins.get((tracks[now]["track_id"], False, None))
                if first and now < n:
                    bars = (self.heard + HEAD_S - came) / (240.0 / self.parts[now]["tempo"])
                    end = first[0] + int(np.ceil(bars))
                    room = len(segment(self.paths[now])["bars"]) - 1 - end
                    if room >= ROOM_BARS:
                        more = {"min_end": end}
                    elif shorten and now + 1 < len(tracks) - 1:
                        # the playing track ends too soon for a new transition: after the next
                        now += 1
                        if tracks[now]["track_id"] not in self.asked:
                            more = {"short": True}
            if more:
                tracks = [t | more if i == now else t for i, t in enumerate(tracks)]
                plan = plan | {"tracks": tracks}
        return now, plan, f"It plays after {tracks[now]['title']}."

    def fixed(self) -> int:
        """How many tracks keep their place if the listener changed the set now."""
        try:
            return self.now()[0] + 1
        except HTTPException:  # the last track is being mixed in: nothing can move
            return len(self.plan["tracks"])

    def adopt(self, plan: dict, now: int) -> None:
        """Take a replanned plan. It is the old one up to the track `now`."""
        paths = [audio_of(t) for t in plan["tracks"]]
        fill_gimmicks(plan, paths, now)
        before = names(self.plan)
        # the track after this one stayed (a change further on): this one leaves as it was going to
        was, is_ = self.plan["tracks"][now : now + 2], plan["tracks"][now : now + 2]
        if [t["track_id"] for t in was] == [t["track_id"] for t in is_]:
            keep = {"min_end": was[0].get("min_end"), "short": was[0].get("short")}
            plan["tracks"][now] = is_[0] | keep
        with self.lock:
            kept = {t["track_id"] for t in plan["tracks"][: now + 1]}
            self.wins = {key: w for key, w in self.wins.items() if key[0] in kept}
            had = {t["track_id"] for t in self.plan["tracks"]}
            new = [t["track_id"] for t in plan["tracks"][now + 1 :] if t["track_id"] not in had]
            self.asked |= set(new[:1])  # where the change starts, for the page
            # the page marks the tracks of the last chat change. A pick has its own mark.
            fresh = set(new) - set(plan.get("queued", []))
            if fresh:
                self.new = fresh
            # a set grows by a track's share of its length for each track more
            more = len(plan["tracks"]) - len(self.plan["tracks"])
            self.total_s += more * self.args["minutes"] * 60.0 / self.args["n_tracks"]
            self.plan, self.paths = plan, paths
            self.rev += 1
            # The first part the new plan renders otherwise plays on until its new audio lands
            # (the page swaps it under the playing track). What follows it is gone.
            for j in range(1, len(self.parts)):
                if recipe(plan, j) != self.parts[j]["recipe"]:
                    self.parts[j] |= {"stale": True, "quick": False}
                    del self.parts[j + 1 :]
                    break
            self.publish()
            again = [j for j, p in enumerate(self.parts) if p.get("stale")]
        self.say(
            "plan changed", after_track=now + 1, before=before, after=names(plan),
            changes=plan.get("changes", []), parts_made_again=again,
        )  # fmt: skip
        self.wake.set()

    def state(self, v: int | None, t: float | None = None) -> dict:
        with self.lock:
            self.seen = time.monotonic()
            if t is not None:
                self.heard = t
            plan = self.plan
            rendered = self.parts[-1]["end_n"] / SR if self.parts else 0.0
            at_end = self.status == "done" and self.heard >= rendered - 5
            self.over = (self.over or self.seen) if at_end else None
            queued = set((plan or {}).get("queued", []))
            out = {
                "id": self.id,
                "v": self.v,
                "status": self.status,
                "note": self.note,
                "summary": self.summary,
                "heard_s": self.heard,  # a page that was reloaded goes on from here
                # the length of the whole set: as asked until it is rendered to its end
                "total_s": rendered if self.status == "done" else max(self.total_s, rendered),
                # how many tracks keep their place: a pick or a move comes after them (`where`)
                "fixed": self.fixed() if plan else 1,
                "tracks": [
                    {
                        "n": i + 1,
                        "track_id": t["track_id"],
                        "artist": re.sub(STAMP, "", t["artist"]),
                        "title": t["title"],
                        "bpm": t["bpm"],
                        "key": t["key"],
                        "queued": t["track_id"] in queued,
                        "asked": t["track_id"] in self.asked,
                        "new": t["track_id"] in self.new,
                    }
                    for i, t in enumerate((plan or {}).get("tracks", []))
                ],
                "segments": [
                    {
                        "k": j,
                        "start_s": p["start_n"] / SR,
                        "end_s": p["end_n"] / SR,
                        # the page plays a part up to here, and repeats the bars before it while
                        # what follows is not there: a part being made again stops at its transition
                        "until_s": at_s(p) if p.get("stale") else p["end_n"] / SR,
                        "at_s": at_s(p),
                        "bar_s": 240.0 / p["tempo"],
                        "last": p["last"] and not p.get("stale"),
                        "url": f"/api/sets/{self.id}/audio/{p['rev']}/{Path(p['file']).stem}",
                    }
                    for j, p in enumerate(self.parts)
                ],
            }
            if v != self.v:  # the set file is the large part: only when something changed
                out["set"] = self.set_file
            return out


def forget(set_id: str) -> None:
    """Stop a set and delete its audio. Its log stays."""
    one = SETS.pop(set_id, None)
    if one:
        one.stopped = True
        one.wake.set()
        shutil.rmtree(ROOT / one.id, ignore_errors=True)


def tidy() -> None:
    """Forget the sets that are over and those nobody came back to, and delete audio whose set is
    gone (a restart)."""
    now = time.monotonic()
    for one in list(SETS.values()):
        if now - one.seen > KEPT_S or (one.over and now - one.over > OVER_S):
            forget(one.id)
    for folder in ROOT.glob("*/"):
        if folder.name not in SETS and time.time() - folder.stat().st_mtime > KEPT_S:
            shutil.rmtree(folder, ignore_errors=True)


@app.on_event("startup")
def fast_stretch() -> None:
    """When the server starts and not on import, or the mixer is changed for whoever imports this."""
    for name, value in FAST_STRETCH.items():
        setattr(audio_mixer, name, value)


@app.on_event("startup")
def keep_tidy() -> None:
    def every_minute() -> None:
        while True:
            try:
                tidy()
            except Exception:  # a folder that cannot be read: the next minute tries again
                log.exception("tidy")
            time.sleep(60)

    threading.Thread(target=every_minute, daemon=True).start()


def count_ask() -> None:
    """Every request and every chat line is a paid call to the model: a limit on the day."""
    with DOOR:
        if ASKED["day"] != date.today():
            ASKED.update(day=date.today(), n=0)
        if ASKED["n"] >= ASKS_A_DAY:
            raise HTTPException(429, "The DJ has answered all it can today. Come back tomorrow.")
        ASKED["n"] += 1


def check_room(but: str | None) -> None:
    """Refuse a new set when the server plays as many as it can. `but` is the set it replaces."""
    if sum(one.here() for one in list(SETS.values()) if one.id != but) >= SETS_AT_ONCE:
        raise HTTPException(503, "The DJ is booked out right now. Try again in a few minutes.")


def live(set_id: str) -> Live:
    if set_id not in SETS:
        raise HTTPException(404, "no such set")
    return SETS[set_id]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(
        max_length=2000
    )  # a question of the DJ is longer than what a user may type


class Ask(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=2 * 3)  # a request and its answers
    replaces: str | None = None  # the set this page played before

    @field_validator("messages")
    @classmethod
    def in_turn(cls, messages: list[Message]) -> list[Message]:
        """The listener speaks first and last, or the model's API refuses the call."""
        if [m.role for m in messages] != (["user", "assistant"] * 3)[: len(messages)]:
            raise ValueError("not a conversation")
        if messages[-1].role != "user":
            raise ValueError("not a conversation")
        return messages


class Say(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_INPUT_CHARS)
    t: float = 0.0


class Pick(BaseModel):
    track_id: str
    t: float = 0.0


class Order(BaseModel):
    order: list[str]
    t: float = 0.0


@app.post("/api/sets")
def new_set(ask: Ask) -> dict:
    check_room(ask.replaces)  # before the model is paid
    count_ask()
    turn = next_turn([m.model_dump() for m in ask.messages])
    if turn.action == "ask":
        return {"question": turn.question, "options": turn.options}
    args, notes = resolve(turn.request)
    with DOOR:
        check_room(ask.replaces)
        if ask.replaces:
            forget(ask.replaces)
        made = Live(turn.request, args, turn.summary or "Building your set.")
        SETS[made.id] = made
    return {"id": made.id, "summary": made.summary, "notes": notes}


@app.get("/api/sets/{set_id}")
def get_set(set_id: str, v: int | None = None, t: float | None = None) -> dict:
    return live(set_id).state(v, t)


@app.get("/api/sets/{set_id}/audio/{rev}/{name}")
def audio(set_id: str, rev: int, name: str, part: int | None = Query(None, ge=0)) -> Response:
    """A segment, or with `part` its `SLICE_S` seconds number `part`: the same samples, so the page
    plays a segment while the rest of it is still on the way. The audio of an address never changes."""
    if not (name.isdigit() or name == "solo"):
        raise HTTPException(404, "no such segment")
    file = ROOT / live(set_id).id / f"r{rev}" / f"{name}.flac"
    if not file.exists():
        raise HTTPException(404, "no such segment")
    if part is None:
        return FileResponse(file, media_type="audio/flac", headers=KEEP)
    with sf.SoundFile(file) as f:
        if part * SLICE_S * f.samplerate >= f.frames:
            raise HTTPException(404, "no such segment")
        f.seek(part * SLICE_S * f.samplerate)
        # the mixer writes 16 bits (`sf.write` in segments.py), so 16 bits read and written lose nothing
        samples, out = f.read(SLICE_S * f.samplerate, dtype="int16"), io.BytesIO()
        sf.write(out, samples, f.samplerate, format="FLAC", subtype="PCM_16")
    return Response(out.getvalue(), media_type="audio/flac", headers=KEEP)


def change(one: Live, t: float, replan, shorten: bool = True, asked: str = "") -> dict:
    """Run `replan(plan, now)` on the set and take its plan. What changed, for the page."""
    if one.plan is None:
        raise HTTPException(409, "the set is still being planned")
    with one.changing:
        try:
            now, plan, note = one.now(shorten)
            one.say("asked", what=asked, note=note)
            plan = replan(plan, now)
            one.adopt(plan, now)
        except ValueError as e:
            one.say("refused", what=asked, why=str(e))
            why = str(e)
            raise HTTPException(422, f"T{why[1:]}." if why in TOLD else NO_CHANGE) from e
        except HTTPException as e:
            one.say("refused", what=asked, why=e.detail)
            raise
    return {"changes": plan.get("changes", []), "note": note}


@app.post("/api/sets/{set_id}/chat")
def chat(set_id: str, say: Say) -> dict:
    one = live(set_id)
    if one.plan is None:
        raise HTTPException(409, "the set is still being planned")
    count_ask()
    with one.changing:
        now, plan, note = one.now()
        one.messages.append({"role": "user", "content": say.text})
        del one.messages[:-CHAT_KEPT]
        while one.messages[0]["role"] != "user":  # the model's API wants the listener first
            del one.messages[0]
        out = respond(
            plan, one.request, one.messages, now, say.t, one.may_ask,
            replan=partial(change_request, planner=planner, gone=gone()),
        )  # fmt: skip
        one.say(
            "chat",
            said=say.text,
            answer=out["text"],
            action=out["action"],
            note=note,
            scope=out.get("scope"),
        )
        if out["text"].startswith("I can't do that in this set:"):  # the reason is in the log
            out["text"] = "I don't have enough tracks for that here. Try another direction."
        one.messages.append({"role": "assistant", "content": out["text"]})
        one.may_ask = out["action"] != "ask"
        changes = []
        if out["plan"]:
            new = out["plan"]
            note = f"It plays after {new['tracks'][out['after']]['title']}."
            if out["scope"] == "ending":
                # an ending is not the set's request: "more energy" later starts from the set's
                # its shape and its own level, in the genre of whatever plays then
                one.ending = {k: out["asked"].get(k) for k in ("curve", "energy")}
            else:
                one.request = out["request"]
                if one.ending:  # the ending asked for earlier is planned again on the new set
                    try:
                        # the last part of the set as it is now, in the genre and energy of now
                        new = change_request(
                            new, ending_from(new, now), out["asked"] | one.ending | {"tempo_step": 0},
                            planner=planner, gone=gone(), grow=False,
                        )  # fmt: skip
                    except ValueError as e:
                        one.say("the ending could not be kept", why=str(e))
            try:
                one.adopt(new, now)
            except ValueError as e:
                one.say("refused", what=say.text, why=str(e))
                return {"text": NO_CHANGE, "options": [], "changes": []}
            changes = new.get("changes", [])
    return {
        "text": out["text"],
        "options": out["options"],
        "changes": changes,
        "note": note if changes else "",
    }


class Seen(BaseModel):
    event: str = Field(max_length=60)
    t: float = 0.0
    data: dict = Field(default_factory=dict, max_length=8)

    @field_validator("data")
    @classmethod
    def small(cls, data: dict) -> dict:
        if len(json.dumps(data)) > 2000:
            raise ValueError("too much for the log")
        return data


@app.post("/api/sets/{set_id}/log")
def page_log(set_id: str, seen: Seen) -> dict:
    """What the page did with the audio (bars repeated, a part swapped), into the set's log."""
    live(set_id).say(f"page: {seen.event}", page_s=round(seen.t, 1), **seen.data)
    return {}


@app.get("/api/tracks")
def tracks(q: str = "") -> list[dict]:
    """Up to 8 tracks for what was typed: titles that start with it, that hold it, then artists."""
    q = q.strip().casefold()
    if len(q) < 2:
        return []
    lib = library()
    lib = lib[lib["path"].notna()]
    title, artist = lib["title"].str.casefold(), lib["artist"].str.casefold()
    rank = np.select(
        [
            title.str.startswith(q),
            title.str.contains(q, regex=False),
            artist.str.contains(q, regex=False),
        ],
        [0, 1, 2],
        9,
    )
    found = lib.assign(rank=rank)[rank < 9].sort_values(["rank", "title"]).head(8)
    return [
        {
            "track_id": i,
            "title": r.title,
            "artist": r.artist,
            "bpm": round(float(r.bpm)),
            "key": r.key,
            "genre": r.genre,
        }
        for i, r in found.iterrows()
    ]


@app.post("/api/sets/{set_id}/queue")
def queue(set_id: str, pick: Pick) -> dict:
    return change(
        live(set_id),
        pick.t,
        # the tracks to come stay: one pick does not change the rest of the set (Anas, 2026-12-15)
        lambda plan, now: add_track(plan, pick.track_id, now, planner=None),
        asked=f"add {pick.track_id}",
    )


@app.put("/api/sets/{set_id}/queue")
def reorder(set_id: str, to: Order) -> dict:
    """The tracks to come in the order the page gives. A track that is playing or already being
    mixed in keeps its place."""

    def replan(plan: dict, now: int) -> dict:
        rest = [t["track_id"] for t in plan["tracks"][now + 1 :]]
        asked = [x for x in to.order if x in rest]
        return move_tracks(plan, asked + [x for x in rest if x not in asked], now)

    return change(live(set_id), to.t, replan, shorten=False, asked=f"order {to.order}")


# The built page (`npm run build`), so a server needs nothing beside this program. Last: it takes
# every address that is not the API's.
PAGE = Path("web/app/dist")
if PAGE.is_dir():
    app.mount("/", StaticFiles(directory=PAGE, html=True))
