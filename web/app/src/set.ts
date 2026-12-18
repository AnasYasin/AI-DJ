// The set file the mixer writes (src/audio/set_file.py), and what a deck does at a set second.
// Nothing here works a curve out: lanes and moments are read, the page only adds how a track is
// loaded before it starts, which the mixer has no times for.

export type Key = [number, number]; // [set second, value]
export type Lane = "pos" | "vol" | "low" | "mid" | "high" | "filt";
export type Side = "A" | "B";

export interface Track {
  n: number;
  track_id: string;
  deck: Side;
  artist: string;
  title: string;
  key: string;
  bpm: number;
  gain_db: number;
  shift_ms: number;
  start_s: number; // first heard
  full_s: number; // plays alone from here
  end_s: number;
  cue_s: number;
  cue_bar: number;
  lanes: Record<Lane, Key[]>;
  level?: number[]; // per second of the file, 0 to 99
  waiting?: boolean; // planned and on its deck, not rendered yet: a name and no audio
  bass?: number[];
}
export interface Moment {
  t: number;
  kind: string;
  deck: Side;
}
export interface SetFile {
  version: number;
  genre: string;
  bpm: number;
  duration_s: number;
  lufs: number;
  tracks: Track[];
  transitions: { n: number; type: string; bars: number; at_s: number; end_s: number }[];
  events: { t: number; kind: string; deck: Side; bars?: number; beats?: number }[];
  moments: Moment[];
  tempo?: Key[]; // only when the set's tempo moves
}

export const VERSION = 2;
// How a track gets onto a deck, in seconds: it is loaded LOAD before it starts, its name shows
// for NAME, the disk runs to the cue point for SEEK, and the kick nudge takes NUDGE.
export const LOAD = 25, NAME = 2, SEEK = 1.2, CUED = 6, NUDGE = 1.5;
const REWIND = 1.5, REWIND_TURNS = 3; // the disk runs back (or on) to where a repeat (or a skip) lands, in seconds
export const PLAY_SPEED = 200, FAST_SPEED = 1000; // platter degrees a second: 33 1/3 turns a minute, and the search

export const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
export const clamp = (x: number) => Math.max(0, Math.min(1, x));
export const smooth = (x: number) => x * x * (3 - 2 * x);

export function interp(keys: Key[], x: number): number {
  if (x <= keys[0][0]) return keys[0][1];
  for (let i = 1; i < keys.length; i++)
    if (x <= keys[i][0]) {
      const [x0, y0] = keys[i - 1], [x1, y1] = keys[i];
      return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0);
    }
  return keys[keys.length - 1][1];
}

export const tempoAt = (set: SetFile, t: number) => (set.tempo ? interp(set.tempo, t) : set.bpm);
// The first two tracks are on their decks from the start, so no deck is empty. One definition: the deck,
// the lights and the line above the controller all read it (the SYNC light and the line once did not).
export const loadAt = (k: Track) => (k.n > 2 ? k.start_s - LOAD : -LOAD);
export const fileSeconds = (k: Track) => k.level?.length || k.lanes.pos[k.lanes.pos.length - 1][1];
export const nudged = (k: Track) => k.n > 1 && Math.abs(k.shift_ms) > 20;

const GIMMICKS: Record<string, string> = { bass_cut: "BASS CUT", repeat: "REPEAT", skip: "SKIP", echo: "ECHO", fader_cut: "FADER CUT" };

export function momentAt(set: SetFile, t: number): Moment {
  let j = 0;
  while (set.moments[j + 1] && set.moments[j + 1].t <= t) j++;
  return set.moments[j];
}

export interface DeckState {
  k: Track;
  state: string;
  named: boolean; // a track is on the deck
  live: boolean; // it is heard
  pos: number;
  angle: number;
  vol: number;
  low: number;
  mid: number;
  high: number;
  filt: number;
}

// What an empty deck holds: a set that is still being rendered has one track before it has two.
export const NONE: Track = {
  n: 2, track_id: "", deck: "B", artist: "", title: "", key: "", bpm: 0, gain_db: 0, shift_ms: 0, start_s: Infinity, full_s: Infinity,
  end_s: Infinity, cue_s: 0, cue_bar: 0, lanes: { pos: [[0, 0]], vol: [[0, 0]], low: [[0, 1]], mid: [[0, 1]], high: [[0, 1]], filt: [[0, 0]] },
};

// Deck 0 plays the odd tracks and deck 1 the even ones. A deck holds a track from the moment it
// is loaded until the next one for that deck is loaded.
export function deck(set: SetFile, d: number, t: number): DeckState {
  let i = d;
  while (set.tracks[i + 2] && t >= loadAt(set.tracks[i + 2])) i += 2;
  const k = set.tracks[i] ?? NONE, at = loadAt(k), found = at + NAME + SEEK;
  const named = t >= at || !!k.waiting, live = t >= k.start_s && t < k.end_s, gone = t >= k.end_s;
  const lane = (name: Lane, rest: number) => (named ? interp(k.lanes[name], t) : rest);
  // before it starts, the disk runs from the start of the file to the cue point and waits there
  let pos = t >= k.start_s ? lane("pos", 0) : k.cue_s * clamp((t - at - NAME) / SEEK);
  let angle = t < found ? k.cue_s * PLAY_SPEED - FAST_SPEED * (found - Math.max(t, at + NAME)) : pos * PLAY_SPEED;
  let state = !named ? "WAITING" : k.waiting ? "LOADED" : t < at + NAME ? "LOADED" : t < found ? "FINDING CUE" : t < k.start_s ? "CUED"
    : t >= k.end_s ? "STOPPED" : k.n > 1 && t < k.full_s ? "MIXING IN" : set.tracks[i + 1] && t >= set.tracks[i + 1].start_s ? "MIXING OUT" : "PLAYING";
  if (nudged(k) && t >= k.start_s) {
    // the push that lines the kicks up, in the first moments of the track
    angle += (k.shift_ms / 1000) * PLAY_SPEED * smooth(clamp((t - k.start_s) / NUDGE));
    if (t - k.start_s < NUDGE) state = `NUDGE ${k.shift_ms > 0 ? "+" : "-"}${Math.round(Math.abs(k.shift_ms))} MS`;
  }
  // a repeat or a skip: two keys at one moment. The sound is there at once, the disk runs after it.
  const jump = k.lanes.pos.findIndex(([x], j, keys) => j > 0 && x === keys[j - 1][0] && t >= x && t < x + REWIND);
  if (live && jump > 0) {
    const [x, to] = k.lanes.pos[jump], from = k.lanes.pos[jump - 1][1], left = 1 - smooth((t - x) / REWIND), way = Math.sign(from - to);
    pos += (from - to) * left;
    // it ends as the jump ends, and starts where the disk was: the rest of a turn, and whole ones
    angle += way * (((Math.abs(from - to) * PLAY_SPEED) % 360) + 360 * REWIND_TURNS) * left;
  }
  const now = momentAt(set, t);
  if (live && now.deck === k.deck && GIMMICKS[now.kind]) state = GIMMICKS[now.kind];
  return {
    k, state, named, live, pos, angle,
    vol: live ? lane("vol", 0) : 0,
    // a track that has left: its knobs go back to rest
    low: gone ? 1 : lane("low", 1), mid: gone ? 1 : lane("mid", 1), high: gone ? 1 : lane("high", 1), filt: gone ? 0 : lane("filt", 0),
  };
}

// ── the headline: a moment's kind in words ───────────────────────────────────
// $ is the moment's deck, % the bars of a repeat or a skip.
const WORDS: Record<string, string> = {
  track_in: "Bringing in deck $", handover: "Handing over to deck $", fade_out: "Fading out deck $",
  bass_swap: "Swapping the bass", bass_out: "Cutting the bass on deck $", no_bass: "No bass, holding the tension",
  bass_in: "Bass in on deck $", filter_out: "Filtering out deck $", filter_open: "Opening the filter on deck $",
  cut_coming: "Cut coming on the bar line", cut: "Cut to deck $", two_tracks: "Blending two tracks",
  bass_cut: "Cutting the bass", repeat: "Playing % bars again", skip: "Skipping % bars", echo: "Echo out", fader_cut: "Cutting the fader on the beat",
  intro: "Playing the intro", buildup: "Building up", drop: "In the drop", breakdown: "Breakdown",
  groove: "Keeping it steady", outro: "Playing the outro", playing: "Letting it play", end: "End of the set",
};
const CALM = ["intro", "buildup", "drop", "breakdown", "groove", "outro", "playing"]; // nothing else is going on

export function words(set: SetFile, m: Moment): string {
  const bars = set.events.find((e) => Math.abs(e.t - m.t) < 0.01 && e.kind === m.kind)?.bars;
  return (WORDS[m.kind] ?? "Letting it play").replace("$", m.deck).replace("%", String(bars ?? ""));
}

// What the page adds to the mixer's moments: [from, to, text] for loading each next track.
function loadSteps(set: SetFile): [number, number, string][] {
  return set.tracks.slice(1).flatMap((k): [number, number, string][] => {
    const at = loadAt(k), found = at + NAME + SEEK;
    return [
      [at, at + NAME, `Loading deck ${k.deck}`],
      [at + NAME, found, `Finding the cue on deck ${k.deck}`],
      [found, found + CUED, `Deck ${k.deck} is cued and waiting`],
    ];
  });
}

// [what the DJ is doing now, what comes next and when]
export function headline(set: SetFile, t: number): [string, string] {
  const m = momentAt(set, t), steps = loadSteps(set);
  const lining = set.tracks.some((k) => nudged(k) && t >= k.start_s && t < k.start_s + NUDGE);
  const step = CALM.includes(m.kind) ? steps.find(([a, b]) => a <= t && t < b) : undefined;
  const now = lining ? "Lining up the kicks" : step ? step[2] : words(set, m);
  const after = set.moments[set.moments.indexOf(m) + 1];
  const ahead: [number, string][] = steps.filter(([a]) => a > t).map(([a, , text]) => [a, text]);
  if (after) ahead.push([after.t, words(set, after)]);
  const next = ahead.sort((x, y) => x[0] - y[0])[0];
  if (!next) return [now, ""];
  const left = next[0] - t, bars = Math.ceil(left / (240 / tempoAt(set, t)));
  return [now, `Next · ${next[1]} ${bars <= 16 ? `in ${bars} bar${bars > 1 ? "s" : ""}` : `in ${mmss(left)}`}`];
}
