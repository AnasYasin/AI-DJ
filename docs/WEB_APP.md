# The web app: a page that shows the set while it plays (2026-12-14)

One page. The listener writes a request, the system builds a set, and the page shows a DJ
controller that follows the mix. This file holds the page prototype, the set file the page reads,
the two ways a running set can change, and the gimmicks. The chat while a set plays is in
`docs/REQUEST_PARSER.md`.

Nothing here has sound in the browser yet, and no API serves it. See "Open" at the end.

## The page prototype (`web/prototype/`)

One HTML file, no framework. `deck.src.html` is the source, `python build.py` writes `deck.html`
(the page) and `test.html` (the page plus a test harness). It plays one fixed set, the Free Music
Archive techno set of 2026-11-28, from data copied into the page.

Three states: home (a headline, the chat box, sample requests, an idle controller), building (the
chat moves to the right column, the tracklist fills, deck A loads and finds its cue) and playing.
The build steps are timed by hand, since nothing is generated.

Decisions (Anas, 2026-12-11 and 2026-12-12):

- Layout: tracklist left, the controller in the middle, the chat right, a play bar fixed to the
  bottom of the window.
- Colours: charcoal with a pink accent (#FF4D8D). The controller keeps its own colours whatever the
  page uses: a charcoal base, white lights, orange buttons, red number readouts.
- The controller is one base for both decks and the mixer. Each deck has a record with a round
  display in its middle, no tonearm. No 3D tilt: it made the text unreadable.
- The headline says what the DJ is doing right now, with a countdown to the next move above it.
  No track name there: it is already in the tracklist and on the deck screen.
- The controller must be correct. Every light is true to the mix. Buttons for things the system
  does not do were replaced: where a real controller has loop and effect buttons, ours has SYNC,
  KEY LOCK, LOW CUT A and B, and FILTER. The knobs MIC, MIX, PHONES, MASTER and DEPTH and the keys
  LOOP, SHIFT, SELECT and BEAT are unlit decoration.

How the page is driven. Every deck is a function of the set time. It reads lanes per track
(keyframes of the position in the file and of each control) and events (a kind, a deck, a time).
A new DJ move is one entry in the page's move table.

How the page is checked. `test.html` in a headless browser walks the whole set and prints one JSON:
the parts that never change, every headline line against the deck state (90 lines, all right),
every light against the state it stands for (0 wrong over 1,670 moments), and the track search.
A check on numbers alone let a fault through on 2026-12-12: a note at the end of a line switched
off four knob moves. So a screenshot of a transition is looked at after any change to the drawing.

What is not real in the prototype: every request plays the same set, adding a track only queues a
row, a message in the chat prints "not built yet", and the section names in the headline ("In the
drop") come from the segmenter and have not been checked by ear.

## The set file (`src/audio/set_file.py`)

What a page needs to show a rendered set, in one JSON. `make_mix` writes `set.json` and
`report.json` beside `plan.json`. Per track: times, the tempo the mixer measured, the loudness gain,
the kick shift, sections, level curves, and lanes. A lane is a list of [set second, value]:
`pos` (second inside the track's file), `vol`, `low`, `mid`, `high`, `filt`. The values are the
envelopes the mixer rendered with, which the render report now carries as `moves` per transition.
`events` lists the gimmicks.

Checked on the techno set, 2026-12-14. A re-render with the new report fields is the 2026-11-28
audio sample for sample (0 of 66,439,778 differ). The page's own rules give the same curves as the
mixer at every point of all five overlaps. The page's inputs were off in three places: its times
were whole seconds (up to 0.9 s out), two tracks are at 127 BPM and not 126, and the planned cut
starts two bars before the incoming track's window. No transition of that set lands on a drop.

The page does not read `set.json` yet.

## Changing a running set (`src/models/replan.py`)

`now` is the index of the last track that has started. It and everything before it stay.

**A picked track** (`add_track`). Anas's rule, 2026-12-14: the picked track is mixed with the
track that is playing, so it comes next. What follows keeps the old plan's order, and the track
after the picked one has to be compatible with it. In code: each next track has to pass the
planner's hard rules against the one before (tempo within 5 %, no shared artist), so the first of
the old plan's remaining tracks that does comes next. When none does, one bridge goes between the
picked track and the rest. A track further than 8 % from the set's tempo is refused, since the
mixer cannot stretch it.

20 real picks on the Solomun plan (tech house, 122 BPM): 13 kept the order, 5 moved one track
forward, 2 were refused (153 and 138 BPM), 0 broke a rule, 0.8 s each.

**A new request** (`change_request`). Anas's rule: the plan changes after the track that is
playing, and one short track bridges to the new tracks when needed, so a change of genre is smooth.
In code: the planner plans the tail itself, from tracks the mixer stretches cleanly to the running
tempo, without the tracks and artists already played. A request that names no style keeps the
set's own. A bridge is placed when the genre changes or the direct join is a weak pair (under the
40th percentile of real pairs), and only when the bridge's weaker side is a better pair than the
direct join. It plays 2.5 minutes (untuned, for the ear). On the Solomun plan a switch to house got
a bridge at 0.80 against 0.65 for the direct join, a switch to techno 0.72 against 0.68.

**A running set cannot change tempo.** The mixer stretches every track to one set tempo and
refuses more than 8 %. "Faster from now on" gives tracks made faster, played at the set's tempo,
and the replan says so. A tempo that moves inside a set needs a tempo ramp in the mixer.

An asked energy moves the new tracks only a little: mean energy 0.31, 0.33 and 0.34 for low, medium
and peak on a techno plan. That is the planner's energy setting, not the replan.

Not heard: no set has been rendered from a replanned plan.

## Gimmicks (`src/audio/gimmicks.py`)

What a DJ does to a track while it plays. Behind `--gimmicks` in `make_mix`, off by default, so a
set rendered before 2026-12-14 renders the same. The mixer decides them at render time, track by
track. The planner does not know them.

### What the data shows (`python -m scripts.experiments.gimmick_moves`)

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

Not in the data we hold: a loop under about 30 s, a bass cut inside a track (bass was measured at
the seams only; inside a track needs the full set audio, about 420 hours, on S3), echo, scratch.

### The rules

| gimmick | when | where | how many |
|---|---|---|---|
| repeat | the track is 8 bars or more shorter than its style's play time | back 8, 16 or 32 bars on a phrase line, the bars played again in one part, never the outro | repeats per play of the genre's DJs times the tracks |
| skip | the track is 8 bars or more longer | ahead 8 or 16 bars, inside one part with a kick, never the last track | skips per play, the same way |
| bass cut | a build-up that still has bass runs into a drop | the last 8 bars of a build-up of 16 or more, else 4 | 2 a set, never two tracks in a row |
| echo | a planned cut | the outgoing track's last beat again, each time 0.55 of the last, no bass under 300 Hz | every cut |

A style's play time is measured first heard to last heard, so it already holds the DJs' repeats.
That is why length decides which track gets a repeat or a skip. Bass cut and echo are rules, not
measurements, and both are untuned, for the ear.

Two guards, both from faults found on 2026-12-14. A jump is laid over the audio that would have
come and moved until the kicks agree (the mixer's own seam measure), and is not made when it cannot
get within 10 ms or the landing would move more than 60 ms. And no gimmick goes where the bars
around it are uneven by more than 4 %: on Eu Octa 7 8 14bounce the tracker put two bar lines in a
bar over bars 148 to 165, and a skip placed there was half a beat off.

How not to check a jump: comparing two pieces cut on bar lines measures the bar lines, which wander
by up to 20 ms. Lay the pieces over each other with `seam_decision`.

### Measured on the techno set

`data/interim/mixes/techno_repeat/gimmicks.flac` against `plain.flac` (the same set without).

| time | gimmick | measured |
|---|---|---|
| 1:09 | bass cut, 4 bars, Ice | low band -16.8 dB before, -40.6 dB in the cut, -17.2 dB after |
| 12:26 | repeat, 8 bars, Four4 | kicks 0.0 ms apart across the jump, the two pieces match at 0.95 |
| 17:29 | skip, 8 bars, That's Why | landing moved 5.9 ms, kicks 0.1 ms apart, read on the kick band |
| 18:53 | bass cut, 8 bars, That's Why | -16.6 dB, -38.7 dB, -16.9 dB |
| 19:31 | echo, 5 beats, on the cut | first echo 6 dB under the incoming track, about 5 dB less a beat, low band -53 dB (measured on the render before the guards) |

Eu Octa got no skip: it has no spot with even bars. With the switch off the render is the
2026-11-28 audio sample for sample. Anas was given the times on 2026-12-14 and answered "sounds good".
Whether that was after a listen was not asked, so it is not recorded as a verdict by ear.

## Open

1. An API: the chat, the plan, a picked track, the set file.
2. The page reads `set.json` and the real plan.
3. Sound in the browser: a render that streams, so a set can start before it is rendered and change
   while it plays.
4. A tempo ramp in the mixer.
5. The planner could budget and place the gimmicks, as it does transition types. Today the first
   tracks that qualify take the budget, and nothing is known before the render. Not needed for the
   page to be right.
6. The page rebuilt in React, Vite, TypeScript and Tailwind, as planned on 2026-12-11.
7. By ear: a set with a picked track, a set with a bridge, the section names in the headline.
8. Scratch is not built: no data and little value.
