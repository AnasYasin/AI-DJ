// The page's checks, run by check.sh in a headless browser on /?test. They walk the whole set and
// print one JSON: every headline line against what the decks do at that moment, every light
// against the state it stands for, the parts of the controller that never move, and the search.
import { suggest } from "./AddTrack";
import { draw, mount } from "./controller";
import { type DeckState, type SetFile, LOAD, NAME, deck, headline, loadAt, mmss, momentAt } from "./set";

const moving = (x: number) => x > 0 && x < 1;
// What the two decks must be doing while a kind of moment is on the headline.
const AGREES: Record<string, (ds: DeckState[], mine: DeckState) => boolean> = {
  bass_swap: (ds) => ds.every((s) => moving(s.low)),
  handover: (ds) => ds.every((s) => s.live && moving(s.vol)),
  bass_out: (ds) => ds.some((s) => moving(s.low)),
  bass_in: (ds) => ds.some((s) => moving(s.low)),
  no_bass: (ds) => ds.every((s) => s.low === 0),
  bass_cut: (_, mine) => mine.live && mine.low === 0,
  repeat: (_, mine) => mine.state === "REPEAT",
  skip: (_, mine) => mine.state === "SKIP",
  echo: (ds) => ds.some((s) => s.state === "ECHO"),
  end: () => true,
};
const TOGETHER = ["track_in", "two_tracks", "fade_out", "filter_out", "filter_open", "cut_coming", "cut"];

export function run(set: SetFile) {
  const errors: string[] = [];
  window.onerror = (m) => errors.push(String(m));
  const stage = document.body.appendChild(Object.assign(document.createElement("div"), { id: "stage" }));
  mount(stage);
  const decks = (t: number) => [deck(set, 0, t), deck(set, 1, t)];
  const total = set.duration_s;

  // 1. the headline: every moment of the set file, and every loading step the page adds
  const wrong: string[] = [];
  set.moments.forEach((m, j) => {
    const next = set.moments[j + 1];
    if (!next) return;
    const mid = (m.t + next.t) / 2, ds = decks(mid), live = ds.filter((s) => s.live).length;
    const mine = ds[m.deck === "A" ? 0 : 1];
    const ok = AGREES[m.kind] ? AGREES[m.kind](ds, mine) : TOGETHER.includes(m.kind) ? live === 2 : live === 1;
    if (!ok) wrong.push(`${mmss(m.t)} ${m.kind} [${ds.map((s) => s.state).join("/")}]`);
  });
  set.tracks.slice(1).forEach((k) => {
    const at = loadAt(k), d = k.deck === "A" ? 0 : 1;
    const steps: [number, string, string][] = [[at + 1, "Loading", "LOADED"], [at + NAME + 0.5, "Finding the cue", "FINDING CUE"], [at + NAME + 3, "cued and waiting", "CUED"]];
    for (const [t, says, state] of steps) {
      const calm = !AGREES[momentAt(set, t).kind] && !TOGETHER.includes(momentAt(set, t).kind);
      if (decks(t)[d].state !== state || (calm && !headline(set, t)[0].includes(says))) wrong.push(`${mmss(t)} ${says} [${decks(t)[d].state}] "${headline(set, t)[0]}"`);
    }
  });

  // 2. the lights, and 3. the parts that never move, over the whole set
  const on = (id: string) => document.getElementById(id)!.getAttribute("fill") === "var(--pad)";
  const snap = (el: Element) => ["transform", "fill", "stroke-dasharray", "width", "opacity", "filter"].map((a) => el.getAttribute(a)).join("|") + (el.children.length ? el.innerHTML : el.textContent);
  const parts = [...stage.querySelectorAll("[id]:not([id=''], defs *)")], first = new Map<Element, string>(), moved = new Set<string>(), broken = new Set<string>();
  const badLights: string[] = [], share: Record<string, number> = {};
  let steps = 0, filterAlone = 0;
  for (let t = -LOAD; t < total; t += 0.9, steps++) {
    draw(set, t);
    const ds = decks(t), want: Record<string, boolean> = { mfx: ds.some((s) => s.live && s.filt !== 0) };
    ds.forEach((s, d) => {
      want[`mcut${d}`] = s.live && s.low < 0.5;
      want[`d${d}sync`] = !["WAITING", "LOADED", "FINDING CUE", "STOPPED"].includes(s.state);
      want[`d${d}key`] = !["WAITING", "STOPPED"].includes(s.state);
    });
    for (const id in want) {
      if (on(id)) share[id] = (share[id] ?? 0) + 1;
      if (on(id) !== want[id]) badLights.push(`${id}@${mmss(t)}`);
    }
    const live = ds.filter((s) => s.live).length;
    if (live && on("d0master") === on("d1master")) badLights.push(`master@${mmss(t)}`); // one deck is in front
    if (live === 1 && on("mfx")) filterAlone++; // a filter only works inside a transition
    for (const el of parts) {
      const q = snap(el);
      if (/NaN|undefined|Infinity/.test(q)) broken.add(`${el.id}@${mmss(t)}`);
      if (!first.has(el)) first.set(el, q);
      else if (first.get(el) !== q) moved.add(el.id);
    }
  }
  for (const id in share) share[id] = Math.round((100 * share[id]) / steps);

  const out = {
    set: { version: set.version, minutes: +(total / 60).toFixed(2), tracks: set.tracks.length, moments: set.moments.length, tempo: set.tempo ?? set.bpm },
    headline: { moments: set.moments.length, wrong, sample: [350, 380, 392, 746, 1049, 1172].map((t) => `${mmss(t)} ${headline(set, t).join(" | ")}`) },
    lights: { moments: steps, wrong: badLights.length, first: badLights.slice(0, 8), byLight: badLights.reduce((n: Record<string, number>, b) => ((n[b.split("@")[0]] = (n[b.split("@")[0]] ?? 0) + 1), n), {}), filterLitWhileOneTrackPlaysAlone: filterAlone, percentOfSetLit: share },
    parts: { withAnId: parts.length, neverMove: parts.map((e) => e.id).filter((id) => !moved.has(id)), broken: [...broken].slice(0, 10) },
    search: { oneLetter: suggest("g").length, go: suggest("go").map((k) => k.title), noMatch: suggest("zzzz").length },
    errors,
  };
  document.body.appendChild(Object.assign(document.createElement("pre"), { id: "out", textContent: `RESULT${JSON.stringify(out)}END` }));
}
