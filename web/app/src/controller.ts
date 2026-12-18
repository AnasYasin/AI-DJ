// The controller: one base for both decks and the mixer, drawn once as SVG and moved every frame
// from the deck states. Ported from web/prototype/deck.src.html (design 5, Anas 2026-12-11/12).
// Every light is true to the mix. The knobs MIC, MIX, PHONES, MASTER and DEPTH and the keys LOOP,
// SHIFT, SELECT and BEAT are decoration: nothing in a set moves them.
import { type DeckState, type SetFile, NAME, SEEK, deck, fileSeconds, interp, loadAt, mmss, tempoAt } from "./set";

const $ = (id: string) => document.getElementById(id) as unknown as SVGElement & HTMLElement;
// Only what changed is written: a value written again makes the browser lay the part out and
// paint it again, 60 times a second, and a phone does not keep up with that (2026-12-18).
const set = (id: string, k: string, v: string | number) => { const e = $(id); if (e.getAttribute(k) !== String(v)) e.setAttribute(k, String(v)); };
const text = (id: string, v: string) => { const e = $(id); if (e.textContent !== v) e.textContent = v; };
const lit = (el: SVGElement & HTMLElement, on: boolean, c: string) => {
  el.setAttribute("fill", on ? c : el.dataset.off || "var(--line)");
  el.classList.toggle("lit", on);
};
const times = <T,>(n: number, f: (j: number) => T) => Array.from({ length: n }, (_, j) => f(j));
const DECK = "var(--deck)", INK = "#0B0D0C";

const DEFS = `<defs>
    <radialGradient id="gKnob" cx=".35" cy=".28" r=".85"><stop offset="0" stop-color="#47504A"/><stop offset=".6" stop-color="#1C211E"/><stop offset="1" stop-color="#0C0E0D"/></radialGradient>
    <radialGradient id="gVinyl"><stop offset=".38" stop-color="#040505"/><stop offset=".7" stop-color="#161A17"/><stop offset="1" stop-color="#040505"/></radialGradient>
    <radialGradient id="gPlat"><stop offset=".9" stop-color="#2B322D"/><stop offset=".97" stop-color="#59625B"/><stop offset="1" stop-color="#1A1F1C"/></radialGradient>
    <linearGradient id="gBase" x2="0" y2="1"><stop offset="0" stop-color="#303134"/><stop offset="1" stop-color="#1D1E20"/></linearGradient>
    <filter id="dropS" x="-30%" y="-40%" width="160%" height="200%"><feDropShadow dx=".8" dy="1.8" stdDeviation="1.1" flood-color="#000" flood-opacity=".45"/></filter>
    <filter id="glow" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="3.5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
    <filter id="drop" x="-30%" y="-30%" width="160%" height="180%"><feDropShadow dx="2" dy="5" stdDeviation="3" flood-color="#000" flood-opacity=".7"/></filter>
  </defs>`;

// ── parts ────────────────────────────────────────────────────────────────────
const knob = (id: string, x: number, y: number, r: number) => `<g transform="translate(${x} ${y})">
  ${times(11, (j) => `<path d="M0 ${-r - 3.5}v${j % 5 ? -2.5 : -5}" stroke="var(--${j % 5 ? "line" : "muted"})" transform="rotate(${-135 + j * 27})"/>`).join("")}
  <circle r="${r}" fill="var(--well)"/><circle r="${r - 1}" fill="url(#gKnob)" stroke="#000" filter="url(#drop)"/>
  <circle r="${r - 2.5}" fill="none" stroke="#000" stroke-width="1.8" stroke-dasharray="1.6 1.6" opacity=".6"/><circle r="${r * 0.62}" fill="#1E1F21" stroke="#3A3B3D" stroke-width=".7"/>
  <g id="${id}"><path d="M0 ${-r + 2}V${-r * 0.3}" stroke="#fff" stroke-width="2.6" stroke-linecap="round"/></g></g>`;
// the ribbed fader cap, centred on 0 0
const cap = (w: number, h: number) => `<g filter="url(#drop)"><rect x="${-w / 2}" y="${-h / 2 - 2}" width="${w}" height="${h + 4}" rx="2.5" fill="url(#gKnob)" stroke="#000"/>${[-2, -1, 1, 2]
  .map((j) => `<path d="M${-w / 2 + 2} ${j * 3.6}h${w - 4}" stroke="#000" stroke-width="1.6"/><path d="M${-w / 2 + 2} ${j * 3.6 + 1.2}h${w - 4}" stroke="#59625B" stroke-width=".6"/>`)
  .join("")}<path d="M${-w / 2 + 1} 0h${w - 2}" stroke="currentColor" stroke-width="2.4"/></g>`;
const tempoFader = (id: string, x: number, y: number) => `<text x="${x}" y="${y - 8}" text-anchor="middle" font-size="9" letter-spacing="1">TEMPO</text>
  ${times(9, (j) => `<path d="M${x - 16} ${y + 6 + j * 12}h${j === 4 ? 9 : 5}" stroke="var(--${j === 4 ? "muted" : "line"})"/>`).join("")}
  <rect x="${x - 2.5}" y="${y}" width="5" height="108" rx="2.5" fill="var(--well)" stroke="var(--line)"/>
  <g id="${id}pitch"><g transform="translate(${x} ${y + 54})">${cap(26, 16)}</g></g>
  <text x="${x}" y="${y + 124}" text-anchor="middle" font-size="10" id="${id}pct"></text>`;
const screen = (id: string) => `<rect x="22" y="18" width="356" height="132" rx="5" fill="var(--well)" stroke="var(--line)"/>
  <foreignObject x="32" y="24" width="270" height="66"><div xmlns="http://www.w3.org/1999/xhtml" class="screen">
    <div class="state" id="${id}state" style="color:${DECK}"></div><div class="title" id="${id}title"></div><div class="meta" id="${id}meta"></div></div></foreignObject>
  <text x="368" y="42" text-anchor="end" font-size="16" font-weight="700" id="${id}bpm" style="fill:var(--text)"></text><text x="368" y="54" text-anchor="end" font-size="9">BPM</text>
  <g id="${id}wave" transform="translate(32 96)"></g>
  <rect id="${id}played" x="32" y="96" height="32" fill="var(--well)" opacity=".6"/>
  <g id="${id}marks"></g><path id="${id}head" d="M0 93v38" stroke="#fff" stroke-width="2"/>
  <text x="32" y="144" font-size="10" id="${id}bar"></text><text x="368" y="144" text-anchor="end" font-size="10" id="${id}left"></text>`;
// a record with a round display in its middle, no tonearm
const disk = (id: string, x: number, y: number) => `<g transform="translate(${x} ${y})">
      <circle r="128" fill="var(--well)"/><circle r="126" fill="var(--raised)" stroke="var(--line)"/>
      <circle id="${id}ring" r="121" fill="none" stroke="currentColor" stroke-width="4" pathLength="100" stroke-dasharray="0 100" transform="rotate(-90)" filter="url(#glow)"/>
      <g id="${id}plat">
        <circle r="116" fill="url(#gPlat)"/><circle r="113" fill="none" stroke="var(--muted)" stroke-width="3" stroke-dasharray="1.6 4.4" opacity=".55"/>
        <circle r="108" fill="url(#gVinyl)" stroke="#000"/>
        ${[103, 97, 91, 85, 79, 73, 67, 62].map((r, j) => `<circle r="${r}" fill="none" stroke="#${j % 3 ? "1B201D" : "262D28"}" stroke-width="${j % 3 ? 0.8 : 1.4}"/>`).join("")}
        <path d="M0 -104v14" stroke="#C9CDCA" stroke-width="2.5" stroke-linecap="round" opacity=".8"/>
      </g>
      <path d="M0 0L-62 -88A108 108 0 0 1 -34 -102zM0 0L62 88A108 108 0 0 1 34 102z" fill="#fff" opacity=".045"/>
      <circle r="56" fill="var(--well)" stroke="var(--line)" stroke-width="2"/>
      <circle id="${id}inner" r="50" fill="none" stroke="currentColor" stroke-width="2" pathLength="100" stroke-dasharray="0 100" transform="rotate(-90)" opacity=".7"/>
      <text id="${id}num" y="-6" text-anchor="middle" font-size="30" font-weight="700" style="fill:currentColor"></text>
      <text id="${id}jogt" y="16" text-anchor="middle" font-size="12" style="fill:var(--text)"></text>
      <text id="${id}jogs" y="32" text-anchor="middle" font-size="8" letter-spacing="1"></text>
    </g>`;
// A round lamp with a label, and a small silicone key. With an id the system lights it; without, it is decoration.
const KEY_OFF = (orange: boolean) => (orange ? "#6E4A2C" : "#A4A8A5"), KEY_INK = (orange: boolean) => (orange ? "#F0D6BC" : INK);
const lampSvg = (x: number, y: number, r: number, label: string, id: string) => `<circle id="${id}" data-off="#5C3410" cx="${x}" cy="${y}" r="${r}" fill="var(--pad)" stroke="#000" stroke-opacity=".3" stroke-width=".6" filter="url(#glow)"/><circle cx="${x - r * 0.25}" cy="${y - r * 0.3}" r="${r * 0.45}" fill="#fff" opacity=".18"/>
    <text x="${x}" y="${y + r + 11}" text-anchor="middle" font-size="7">${label}</text>`;
const keySvg = (x: number, y: number, w: number, label: string, orange = false, id = "") => `<rect x="${x - 0.6}" y="${y - 0.6}" width="${w + 1.2}" height="15.2" rx="3" fill="#050506"/>
    <rect ${id && `id="${id}" data-off="${KEY_OFF(orange)}"`} x="${x}" y="${y}" width="${w}" height="14" rx="2.5" fill="${KEY_OFF(orange)}" stroke="#000" stroke-width=".3" filter="url(#dropS)"/><rect x="${x + 1.5}" y="${y + 1}" width="${w - 3}" height="1.2" rx=".6" fill="#fff" opacity=".4"/>
    <text ${id && `id="${id}t"`} x="${x + w / 2}" y="${y + 9.6}" text-anchor="middle" font-size="7" font-weight="700" style="fill:${KEY_INK(orange)}">${label}</text>`;
const dummyKnob = (x: number, y: number, r: number, label: string) => `${knob("", x, y, r)}<text x="${x}" y="${y - r - 9}" text-anchor="middle" font-size="7">${label}</text>`;

// ── the three panels ─────────────────────────────────────────────────────────
const BASE = `<rect x=".5" y="-15.5" width="1079" height="469" rx="16" fill="url(#gBase)" stroke="#000"/><rect x="4" y="-12" width="1072" height="462" rx="13" fill="none" stroke="#fff" opacity=".06"/>
    <path d="M405 0V438M675 0V438" stroke="#000" stroke-width="2"/><path d="M406.5 0V438M676.5 0V438" stroke="#fff" opacity=".05"/>`;

function deckSvg(d: number) {
  const id = "d" + d;
  return `<g transform="translate(${d ? 680 : 0} 0)" style="color:${DECK}">
    ${screen(id)}${disk(id, 192, 298)}
    ${lampSvg(334, 176, 8, "SYNC", id + "sync")}${lampSvg(366, 176, 8, "KEY LOCK", id + "key")}
    ${keySvg(16, 170, 22, "◀")}${keySvg(42, 170, 22, "▶")}<text x="40" y="195" text-anchor="middle" font-size="7">LOOP</text>${lampSvg(88, 176, 8, "MASTER", id + "master")}
    ${keySvg(14, 292, 26, "SHIFT")}
    ${tempoFader(id, 364, 236)}
    ${[["cue", 350], ["play", 404]].map(([k, y]) => `<circle cx="34" cy="${y}" r="24" fill="#0B0B0C"/><circle cx="34" cy="${y}" r="21" fill="none" stroke="var(--metal)" stroke-width="2" opacity=".8"/>
      <circle id="${id}${k}" data-off="#1A1B1D" cx="34" cy="${y}" r="18" fill="#1A1B1D" stroke="#000"/><text id="${id}${k}t" x="34" y="${+y + 4}" text-anchor="middle" font-size="10">${String(k).toUpperCase()}</text>`).join("")}
  </g>`;
}

function mixerSvg() {
  const channel = (d: number) => {
    const x = d ? 164 : 96, id = "m" + d;
    return `<g style="color:${DECK}">${knob(id + "gain", x, 62, 12)}${knob(id + "high", x, 112, 14)}${knob(id + "mid", x, 162, 14)}${knob(id + "low", x, 212, 14)}${knob(id + "filt", x, 268, 19)}
      ${times(6, (j) => `<path d="M${x - 22} ${312 + j * 16}h6M${x + 16} ${312 + j * 16}h6" stroke="var(--line)"/>`).join("")}
      <rect x="${x - 2.5}" y="306" width="5" height="92" rx="2.5" fill="var(--well)" stroke="var(--line)"/>
      <g id="${id}fader"><g transform="translate(${x} 0)">${cap(32, 18)}</g></g>
      <g id="${id}meter" transform="translate(${d ? 134 : 119} 306)">${times(12, (j) => `<rect y="${(11 - j) * 7.7}" width="7" height="5.6" rx="1" fill="var(--line)"/>`).join("")}</g>
      <text x="${x}" y="36" text-anchor="middle" font-size="11" letter-spacing="2" style="fill:currentColor">${"AB"[d]}</text></g>`;
  };
  return `<g transform="translate(410 0)">
    ${[["GAIN", 66], ["HIGH", 116], ["MID", 166], ["LOW", 216], ["FILTER", 244]].map(([l, y]) => `<text x="130" y="${y}" text-anchor="middle" font-size="7.5">${l}</text>`).join("")}
    ${keySvg(82, 6, 30, "LOAD", false, "d0load")}${keySvg(148, 6, 30, "LOAD", false, "d1load")}<circle cx="130" cy="13" r="10" fill="url(#gKnob)" stroke="#000" filter="url(#drop)"/><circle cx="130" cy="13" r="5" fill="none" stroke="#4A4B4D"/>
    ${dummyKnob(36, 108, 11, "MIC")}${lampSvg(36, 160, 8, "LOW CUT A", "mcut0")}${dummyKnob(36, 222, 11, "MIX")}${dummyKnob(36, 276, 11, "PHONES")}${lampSvg(36, 326, 8, "LOW CUT B", "mcut1")}
    ${keySvg(21, 360, 30, "CUE A", true, "d0pfl")}${keySvg(21, 380, 30, "CUE B", true, "d1pfl")}
    ${dummyKnob(224, 72, 12, "MASTER")}${keySvg(209, 96, 30, "CUE", true)}
    <text x="224" y="136" text-anchor="middle" font-size="7">BEAT FX</text><rect x="208" y="144" width="32" height="12" rx="3" fill="#0B0B0C" stroke="#4A4B4D"/><rect x="219" y="145.5" width="10" height="9" rx="2" fill="var(--metal)"/>
    <text x="224" y="170" text-anchor="middle" font-size="6">1 · 2 · 1&amp;2</text>
    ${keySvg(209, 184, 30, "SELECT")}${keySvg(207, 214, 15, "◀")}${keySvg(226, 214, 15, "▶")}<text x="224" y="210" text-anchor="middle" font-size="6.5">BEAT</text>
    ${dummyKnob(224, 276, 12, "DEPTH")}${lampSvg(224, 326, 8, "FILTER", "mfx")}
    ${channel(0)}${channel(1)}
    <rect x="62" y="417.5" width="136" height="5" rx="2.5" fill="var(--well)" stroke="var(--line)"/>
    <g id="xf"><g transform="translate(0 420) rotate(90)" style="color:var(--text)">${cap(26, 18)}</g></g>
  </g>`;
}

// ── drawing a moment of the set ──────────────────────────────────────────────
let shown = ["?", "?"]; // the track each deck's screen was last filled for

export function mount(stage: HTMLElement) {
  shown = ["?", "?"];
  stage.innerHTML = `<svg viewBox="0 -16 1080 470" role="img" aria-label="Two decks and a mixer that follow the set">${DEFS}${BASE}${deckSvg(0)}${mixerSvg()}${deckSvg(1)}</svg>`;
}

// A round lamp glows only while its state is on, as on real equipment.
const lamp = (id: string, on: boolean) => { lit($(id), on, "var(--pad)"); set(id, "filter", on ? "url(#glow)" : ""); };
const key = (id: string, on: boolean, c: string, orange: boolean) => { lit($(id), on, c); $(id + "t").style.fill = on ? INK : KEY_INK(orange); };

// What changes once when a new track lands on a deck: its text, its level curve and its marks.
function fillScreen(id: string, s: DeckState, file: SetFile) {
  const k = s.k, dur = fileSeconds(k), x = (p: number) => 32 + (336 * p) / dur;
  const level = k.level ?? [], bars = times(90, (j) => (level[Math.floor((j * level.length) / 90)] ?? 0) / 99);
  const out = interp(k.lanes.pos, file.tracks[k.n]?.start_s ?? k.end_s); // where the next track comes in
  text(id + "title", s.named ? k.title : "No track");
  text(id + "num", s.named ? String(k.n) : "");
  text(id + "meta", s.named && k.artist ? `${k.artist} · ${k.key}` : "");
  text(id + "bpm", s.named ? String(Math.round(k.bpm)) : "");
  $(id + "wave").innerHTML = s.named ? bars.map((v, j) => `<rect x="${j * 3.733}" y="${16 - v * 16}" width="2.5" height="${v * 32}" fill="${DECK}" opacity=".85"/>`).join("") : "";
  $(id + "marks").innerHTML = s.named && !k.waiting ? `<path d="M${x(k.cue_s) - 5} 91h10l-5 6z" fill="#fff"/><path d="M${x(k.cue_s)} 96v32" stroke="#fff" opacity=".6"/>
    <path d="M${x(out)} 92v38" stroke="var(--warn)" stroke-width="1.5" stroke-dasharray="3 2"/>` : "";
}

export function draw(file: SetFile, t: number) {
  const bpm = tempoAt(file, t), pulse = Math.exp(-4 * (((t * bpm) / 60) % 1));
  const ds = [deck(file, 0, t), deck(file, 1, t)];
  const lead = ds[1].vol > ds[0].vol || (ds[1].vol === ds[0].vol && !ds[0].live) ? 1 : 0;
  ds.forEach((s, d) => {
    const id = "d" + d, m = "m" + d, k = s.k, dur = fileSeconds(k), at = loadAt(k);
    // drawn again when the plan puts another track there, and when a waiting track is rendered
    const what = s.named ? `${k.n}|${k.title}|${!!k.waiting}` : "";
    if (shown[d] !== what) { shown[d] = what; fillScreen(id, s, file); }
    // the screen
    const hx = 32 + 336 * (s.named && dur > 0 ? Math.min(Math.max(s.pos / dur, 0), 1) : 0), beats = (s.pos - k.cue_s) / (60 / k.bpm);
    text(id + "state", s.state);
    set(id + "played", "width", hx - 32); set(id + "head", "transform", `translate(${hx} 0)`); set(id + "head", "opacity", +(s.named && !k.waiting && dur > 0)); // no playhead on a track that has no audio yet, or no length: it stood left of the screen as a white line
    text(id + "bar", s.named && s.pos >= k.cue_s ? `BAR ${k.cue_bar + Math.floor(beats / 4)}` : s.named ? `${mmss(s.pos)} TO CUE ${mmss(k.cue_s)}` : "");
    text(id + "left", s.live ? `-${mmss(k.end_s - t)}` : "");
    // the tempo fader: how far the set's tempo is from the track's own
    const pct = k.waiting ? 0 : (bpm / k.bpm - 1) * 100;
    // 8 % is the end of the slot, and the cap stays inside it
    set(id + "pitch", "transform", `translate(0 ${s.named ? Math.max(-44, Math.min(44, -pct * 5.5)) : 0})`);
    text(id + "pct", s.named ? `${pct > 0 ? "+" : ""}${pct.toFixed(1)} %` : "");
    // the disk: one turn of the inner ring is one bar
    set(id + "plat", "transform", `rotate(${s.angle % 360})`);
    set(id + "ring", "stroke-dasharray", `${s.named ? (100 * s.pos) / dur : 0} 100`);
    set(id + "inner", "stroke-dasharray", `${s.live ? 100 * ((beats / 4) % 1) : 0} 100`);
    text(id + "jogt", s.named ? mmss(s.pos) : "");
    text(id + "jogs", s.state === "CUED" ? "AT CUE" : "");
    // the buttons
    lit($(id + "play"), s.live, DECK); set(id + "play", "filter", s.live ? "url(#glow)" : ""); $(id + "playt").style.fill = s.live ? INK : "";
    lit($(id + "cue"), s.state === "CUED", "var(--pad)"); $(id + "cuet").style.fill = s.state === "CUED" ? INK : "";
    lamp(id + "master", d === lead && s.live); // the deck in front
    // SYNC: the track is stretched to the set tempo and its kicks are lined up, from the cue point on.
    // KEY LOCK: the stretch keeps the pitch, so it is on for as long as the track is on the deck.
    lamp(id + "sync", s.named && t >= at + NAME + SEEK && t < k.end_s);
    lamp(id + "key", s.named && t < k.end_s);
    lamp("mcut" + d, s.live && s.low < 0.5); // this deck's bass is cut
    key(id + "pfl", s.named && t < k.start_s, "var(--pad)", true); // loaded and waiting: the deck in the headphones
    key(id + "load", s.state === "LOADED" || s.state === "FINDING CUE", "#fff", false);
    // the mixer channel. 12 dB is the full turn of the gain knob
    const turn = (name: string, a: number) => set(m + name, "transform", `rotate(${a})`);
    turn("gain", s.named ? (135 * k.gain_db) / 12 : 0); turn("high", -135 * (1 - s.high)); turn("mid", -135 * (1 - s.mid)); turn("low", -135 * (1 - s.low)); turn("filt", 135 * s.filt);
    set(m + "fader", "transform", `translate(0 ${390 - 76 * s.vol})`);
    // the meter: the measured level and bass of this second of the track
    const q = Math.floor(s.pos), level = k.level?.[q] ?? 0, bass = k.bass?.[q] ?? 0;
    const n = s.live ? Math.round(((12 * s.vol * (0.7 * level + 0.3 * bass * s.low)) / 99) * (0.85 + 0.15 * pulse)) : 0;
    [...$(m + "meter").children].forEach((r, j) => lit(r as SVGElement & HTMLElement, j < n, j > 9 ? "var(--warn)" : DECK));
  });
  lamp("mfx", ds.some((s) => s.live && s.filt !== 0)); // a filter is working
  const sum = ds[0].vol + ds[1].vol;
  set("xf", "transform", `translate(${62 + 136 * (sum ? ds[1].vol / sum : 0.5)} 0)`);
}
