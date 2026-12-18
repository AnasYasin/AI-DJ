# The web app (2026-12-17)

A listener writes a request, the music starts while the set is still being rendered, and the page shows a DJ
controller that follows the mix. The set can be changed while it plays. It runs on the laptop. The deployment plan
is in `docs/TODO.md`.

```bash
uvicorn src.api.app:app --port 8000                    # the API, and the built page
cd web/app && npm run dev                              # the page while working on it, port 5173
cd web/app && npm run build                            # TypeScript check and build into dist/
web/app/check.sh 380                                   # headless check and a screenshot at second 380
```

## The server (`src/api/app.py`)

One process, no database. The routes and their rules are in the module's docstring.

- **Sets live in memory.** Each has an id nobody can guess, its own audio folder and its own log
  (`logs/live/<time>_<id>.jsonl`, kept 30 days). A restart ends every set. A set nobody listened to for two hours is
  deleted.
- **Many listeners.** All sets share the render places. The listener who runs out of music first goes first.
- **Settings by environment**: `AIDJ_RENDERS` (2), `AIDJ_SETS` (6 listeners), `AIDJ_ASKS_A_DAY` (500 paid requests and
  chat lines), `AIDJ_PASSWORD` (empty means no password page). The password is never written in the repository.
- **Errors.** The listener reads a short generic line. The reason is in the set's log.
- It plans only from audio on its own disk, so a set never waits for a download.

Load test on the laptop, December 2026: three people at once had first sound after 17, 19 and 43 s, five people after 21
to 30 s.

## Live rendering (`src/audio/segments.py`)

A segment is one track from where it plays alone to the end of its transition into the next. The opener alone comes
first, so there is sound soon. Laid end to end the segments are the whole set. The next segment is rendered 400 s
before it is needed. A change renders the running transition again under the listener, or comes after the next track
when the transition is under 40 s away.

The app stretches with rubberband R2, `make_mix` with R3. R2 takes 4.7 to 6.5 CPU seconds a part against 16.5 to 24.8,
was closer to the original in tone, and Anas heard almost no difference. Comparing them again is planned after the
deployment.

## Changing a running set (`src/models/replan.py`)

- **A picked track** goes after the playing one, or after the tracks already queued. What follows is planned again from
  it. Nothing the listener picked is planned away.
- **A new request** takes over after the playing track and the queue. A short bridge track goes between two that do not fit,
  only when its weaker side is a better pair than the direct join. It plays 2.5 minutes (untuned).
- **Faster or slower** moves the tempo 6 % after the playing track. The change is a cut with an echo
  (`src/audio/tempo_sections.py`). A blend over a tempo change needs a ramp in the mixer, not built.
- A picked track more than 4 % from the set's tempo plays at its own tempo and the set stays there.

20 real picks on a Solomun plan (2026-12-14): 13 kept the order, 5 moved one track forward, 2 were refused.
The chat itself is in `docs/REQUEST_PARSER.md`.

## The set file (`src/audio/set_file.py`)

One JSON with what the mixer did: per track the lanes of position, fader, EQ and filter, `events` for the gimmicks and
`moments` for the line above the controller. The values are the envelopes the mixer rendered with, so the page cannot
disagree with the sound. "Drop" is said only where the bass comes in by 3 dB, for 16 bars (2026-12-17). Before that it
covered 52 % of a track.

## The page (`web/app/`, React, Vite, TypeScript, Tailwind)

| file | what it does |
|---|---|
| `App.tsx` | the phases, tracklist, chat, play bar |
| `Home.tsx`, `Door.tsx` | the start page, the password page |
| `controller.ts` | draws the controller from the set time, every light true to the mix |
| `set.ts` | the state at a moment, the words for each move, the disk |
| `audio.ts`, `api.ts` | plays the segments, talks to the server |
| `harness.ts` | the headless check (`?test`) |

Decided by Anas:

- Tracklist left, controller in the middle, chat right, play bar at the bottom. Charcoal with pink.
- **The look of the controller does not change.** A redesign was tried and went back.
- Buttons only for things the system does. MIC, MIX, PHONES, MASTER, DEPTH and LOOP are unlit decoration.
- No text about the inside of the system. "Keeping it steady" where nothing special happens.
- After a change to the drawing, run `check.sh` and look at a screenshot of a transition. Numbers alone let a fault
  through on 2026-12-12.

The other home page designs are in a private Claude artifact, "AI DJ home page variations". Design 7a is built.

## Gimmicks (`src/audio/gimmicks.py`, placed by `src/models/gimmick_plan.py`)

`data/djdata/djs/out/presence.csv` holds, for 285 sets of seven DJs, where each track's audio is
in its own file every 10 s. A track that plays straight keeps one offset. A change of offset that
holds for 30 s is a move: back is a part played again, ahead is a part left out. A change that
returns to an earlier offset is a wrong match and is thrown out.

| DJ | plays | repeats per play | skips per play |
|---|---|---|---|
| Fred again | 251 | 0.96 | 0.28 |
| Sultan + Shepard | 433 | 0.56 | 0.06 |
| DJ Tennis | 407 | 0.50 | 0.16 |
| Solomun | 1,036 | 0.49 | 0.20 |
| Black Coffee | 241 | 0.46 | 0.13 |
| Roman Flügel | 105 | 0.39 | 0.10 |
| Amelie Lens | 680 | 0.19 | 0.27 |

- A repeat goes back 16 bars at the median (middle half 8 to 51), a skip ahead 12 (4 to 32).
- Both sit within a bar of a multiple of 8 bars 41 % and 40 % of the time, against 25 % by chance.
- The part of the track does not decide. A repeat lands in a drop 50 % of the time and a drop is
  53 % of a track. The commonest case is drop to drop (37 % of repeats, 41 % of skips). A repeat
  almost never lands in an outro, a skip never in an intro or an outro.
- So a repeat is mostly a way to keep a track playing longer, not an effect on a special moment.

Is it real: a track heard for longer than it is long must have repeated. That holds for 70 % of the
plays with two or more repeats found, 34 % with one and 14 % with none. The rates say who does it
more. They are not exact: dance music repeats itself and some moves are wrong matches. My first
count gave Fred again 1.18 and house 1.58; that had a doubled merge.

| gimmick | when | how many |
|---|---|---|
| repeat | the track is shorter than its style's play time, 8, 16 or 32 bars back on a phrase line | the genre's measured rate |
| skip | the track is longer, 8 or 16 bars ahead inside a part with a kick | the genre's measured rate |
| bass cut | the last bars of a build-up that still has bass, before a drop | 2 a set |
| echo | a cut, the last beat again without bass | every cut |
| fader cut | on the beat in a steady part, by hand or with an echo (Anas liked both) | from the plan |

Repeat and skip are measured. The other three are rules, untuned, for the ear. Two guards came from real faults. A jump
is moved until the kicks agree and is dropped when they stay over 10 ms apart. No gimmick goes where the bars are uneven by
more than 4 %. To check a jump, lay the two pieces over each other with `seam_decision`. Comparing pieces cut on
bar lines measures the bar lines, which wander by up to 20 ms.

In `make_mix` they are behind `--gimmicks`, off by default.

## Open

1. Anas's verdict on the channel-by-channel transitions (`docs/TRANSITION_EXPERIMENTS.md`, the last section).
2. Beats drift about 52 ms inside some transitions, in the old and the new way alike. Not looked at.
3. "Building up" can show with no drop after it.
4. A wish or a picked track from before the music starts is held and sent later. Not tested with a real set.
5. A tempo ramp in the mixer. A short loop. Scratch is not planned.
