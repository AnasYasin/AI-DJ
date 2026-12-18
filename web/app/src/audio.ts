// Plays a set that arrives in segments. The audio clock is the set's clock: segment k starts at
// `origin` plus its own start, so two segments meet on the sample. A segment that is rendered
// again (the plan changed) takes over from the old one at the same set second: a track sounds the
// same up to its transition whatever follows it. While the audio that follows is not there, the
// last bars before it go round, so the set never falls silent.
// A segment comes in slices of `SLICE` seconds, the same samples (the server cuts them), one
// download at a time and the nearest first: a segment plays while the rest of it is on the way,
// and a slow line only has to be faster than the music. What is downloaded stays in the
// browser's cache, so going back does not download again.
import type { Segment } from "./api";

const RATE = 44100; // the mixer's rate, so a segment's samples are the clock's samples
const AHEAD = 0.05; // seconds a start is scheduled ahead of now
const ROUND = 8; // bars that repeat while the next audio is awaited
const SLICE = 30; // seconds in one download; `SLICE_S` in src/api/app.py is the same number
const DECODED = 300; // seconds after the clock kept decoded, about 10 MB a slice; further on only downloaded
const BACK = 60; // and before it, for the bars that go round

interface Slice { url: string; i: number; from: number; to: number } // from and to in set seconds
interface On { url: string; nodes: Map<number, AudioBufferSourceNode>; bufs: Map<number, AudioBuffer> } // by slice

const slices = (s: Segment): Slice[] =>
  Array.from({ length: Math.ceil((s.end_s - s.start_s) / SLICE - 1e-6) }, (_, i) =>
    ({ url: `${s.url}?part=${i}`, i, from: s.start_s + i * SLICE, to: Math.min(s.start_s + (i + 1) * SLICE, s.end_s) }));

// Ten seconds of nothing, playing while the set does: a phone keeps a page that plays media
// awake in the background, and the Web Audio clock alone does not count as that.
// ponytail: not verified on an iPhone. If it stops there, the set goes out as one HLS stream.
function nothing(): string {
  const n = 80000, wav = new DataView(new ArrayBuffer(44 + n));
  [0x52494646, 0, 0x57415645, 0x666d7420].forEach((x, j) => wav.setUint32(j * 4, x));
  wav.setUint32(4, 36 + n, true); wav.setUint32(16, 16, true); wav.setUint16(20, 1, true); wav.setUint16(22, 1, true);
  wav.setUint32(24, 8000, true); wav.setUint32(28, 8000, true); wav.setUint16(32, 1, true); wav.setUint16(34, 8, true);
  wav.setUint32(36, 0x64617461); wav.setUint32(40, n, true);
  new Uint8Array(wav.buffer, 44).fill(128);
  return URL.createObjectURL(new Blob([wav.buffer], { type: "audio/wav" }));
}

export class Player {
  private ctx = new AudioContext({ sampleRate: RATE });
  private origin = 0; // the clock's time at set second 0
  private segs: Segment[] = [];
  private held = new Map<string, AudioBuffer>(); // decoded slices, by url
  private got = new Set<string>(); // downloaded slices: the browser's cache has them
  private busy: { far: boolean; stop: AbortController } | null = null; // the one download
  private live = new Map<number, On>(); // scheduled, by segment
  private held_until = 0; // the clock's time the bars now going round end
  private rounds = 0; // how many times in a row bars have gone round
  private out = new GainNode(this.ctx); // the listener's volume
  private awake = new Audio(); // what the phone sees playing, so the set goes on in the background
  private hidden = window.setInterval(() => document.hidden && this.tick(), 250); // no frames in the background
  private was = false; // the slice under the clock was there at the last look
  wanted = true; // the listener has not paused
  seen = (_event: string, _data: object) => {}; // what the player did, for the server's log
  asked = (_on: boolean) => {}; // play or pause from the phone's lock screen

  constructor() {
    void this.ctx.suspend();
    // A phone stops an audio context when the browser leaves the screen, and goes on playing an
    // audio element. So on a phone the set's sound goes out through the element, as the samples
    // the context makes. A laptop plays the context as before, with a silent element beside it.
    if (matchMedia("(pointer: coarse)").matches) {
      const to = this.ctx.createMediaStreamDestination();
      this.out.connect(to);
      this.awake.srcObject = to.stream;
    } else {
      this.out.connect(this.ctx.destination);
      Object.assign(this.awake, { src: nothing(), loop: true });
    }
    this.origin = this.ctx.currentTime + AHEAD;
    if ("mediaSession" in navigator) {
      navigator.mediaSession.metadata = new MediaMetadata({ title: "AI DJ", artist: "A set mixed for you" });
      navigator.mediaSession.setActionHandler("play", () => this.asked(true));
      navigator.mediaSession.setActionHandler("pause", () => this.asked(false));
    }
  }
  time = () => this.ctx.currentTime - this.origin;
  holding = () => this.ctx.currentTime < this.held_until; // bars are going round
  stuck = () => this.holding() && this.rounds > 1; // and not for the first time: the next audio is late
  // 0 to 1 as the listener sets it. Squared, so half way sounds about half as loud.
  volume(v: number) { this.out.gain.setTargetAtTime(v * v, this.ctx.currentTime, 0.02); }
  // Play or pause, from a click: a browser starts an audio element only then.
  want(on: boolean) {
    this.wanted = on;
    if (on) void this.awake.play().catch(() => {}); else this.awake.pause();
    if ("mediaSession" in navigator) navigator.mediaSession.playbackState = on ? "playing" : "paused";
  }
  private at = (t: number) => this.segs.find((s) => t >= s.start_s && t < s.end_s);
  private all = () => this.segs.flatMap(slices);
  // The set second up to which the audio after the clock is in the browser.
  loaded() {
    let to = Math.max(this.time(), 0);
    for (const c of this.all()) if (c.to > to) { if (!this.got.has(c.url) || c.from > to + 0.01) break; to = c.to; }
    return to;
  }

  // The segments the server has now.
  sync(segs: Segment[]) {
    this.segs = segs;
    this.schedule();
    this.pump();
  }

  // One download at a time: the first slice after the clock that is not decoded, and when those
  // are, the first one further on that is not downloaded.
  private pump() {
    const t = Math.max(this.time(), 0), all = this.all();
    const near = (c: Slice) => c.to > t - BACK && c.from < t + DECODED;
    for (const url of this.held.keys()) if (!all.some((c) => c.url === url && near(c))) this.held.delete(url);
    const first = all.find((c) => c.to > t && near(c) && !this.held.has(c.url));
    if (this.busy?.far && first) this.busy.stop.abort(); // what plays next goes before what plays later
    if (this.busy) return;
    const c = first ?? all.find((c) => c.to > t && !this.got.has(c.url));
    if (!c) return;
    const mine = (this.busy = { far: !first, stop: new AbortController() });
    fetch(c.url, { signal: mine.stop.signal })
      .then((r) => { if (!r.ok) throw new Error(`${r.status}`); return r.arrayBuffer(); })
      .then(async (raw) => {
        this.got.add(c.url);
        if (!mine.far) { this.held.set(c.url, await this.ctx.decodeAudioData(raw)); this.schedule(); }
      })
      .catch(async (e) => {
        if (mine.stop.signal.aborted) return;
        console.error(`${c.url}: ${e.message}`);
        this.seen("part failed to load", { part: c.url.split("/audio/")[1], error: String(e.message) });
        await new Promise((again) => setTimeout(again, 2000));
      })
      .finally(() => { if (this.busy === mine) this.busy = null; this.pump(); });
  }

  private start(on: On, from_s: number, i: number, buffer: AudioBuffer, when: number) {
    const start = this.origin + from_s;
    if (start + buffer.duration <= when) return;
    const node = new AudioBufferSourceNode(this.ctx, { buffer });
    node.connect(this.out);
    const from = Math.max(start, when);
    node.start(from, from - start);
    node.onended = () => { if (on.nodes.get(i) === node) on.nodes.delete(i); };
    on.nodes.set(i, node);
    on.bufs.set(i, buffer);
  }

  private schedule(at?: number) {
    const when = at ?? this.ctx.currentTime + AHEAD;
    for (const [k, on] of this.live) if (!this.segs.some((s) => s.k === k)) { on.nodes.forEach((n) => n.stop()); this.live.delete(k); }
    for (const s of this.segs) {
      const parts = slices(s);
      let on = this.live.get(s.k);
      if (on && on.url !== s.url) {
        // made again: the old audio plays on until the new slice under the clock is here. If its
        // transition has already begun under the clock, the clock goes back by whole bars.
        const late = when - this.origin - s.at_s, back = late > 0 ? Math.ceil(late / s.bar_s) : 0;
        const t = Math.max(when - this.origin - back * s.bar_s, s.start_s);
        if (!parts.some((c) => t >= c.from && t < c.to && this.held.has(c.url))) continue;
        this.origin += back * s.bar_s;
        this.seen("part swapped", { part: s.k, back_bars: back });
        const from = Math.max(this.origin + s.start_s, when);
        on.nodes.forEach((n) => n.stop(from)); // the same segment of the old plan stops where this one starts
        on = undefined;
      }
      if (!on) this.live.set(s.k, (on = { url: s.url, nodes: new Map(), bufs: new Map() }));
      for (const c of parts) {
        const buffer = this.held.get(c.url);
        if (buffer && !on.nodes.has(c.i)) this.start(on, c.from, c.i, buffer, when);
      }
    }
  }

  // Every frame: the clock runs only while the listener wants it and the slice under it is loaded.
  tick() {
    const t = Math.max(this.time(), 0), s = this.at(t), on = s && this.live.get(s.k);
    const i = s ? Math.floor((t - s.start_s) / SLICE) : 0;
    const ready = !!on && on.nodes.has(i);
    if (on) for (const j of on.bufs.keys()) if (j < i - 1) on.bufs.delete(j);
    // What follows is not there yet: the bars before go round once more. The clock goes back with them.
    const follows = s && s.until_s === s.end_s && this.live.get(s.k + 1)?.nodes.has(0);
    const bars = s ? Math.min(ROUND, Math.floor((s.until_s - s.start_s) / s.bar_s)) : 0;
    if (s && on && ready && !s.last && !follows && bars > 0 && t >= s.until_s - AHEAD) {
      const when = Math.max(this.origin + s.until_s, this.ctx.currentTime);
      this.origin += bars * s.bar_s;
      on.nodes.forEach((n) => n.stop(when));
      on.nodes.clear();
      for (const [j, buffer] of on.bufs) this.start(on, s.start_s + j * SLICE, j, buffer, when);
      this.rounds = when - this.held_until < 0.5 ? this.rounds + 1 : 1;
      this.held_until = when + bars * s.bar_s;
      this.seen("bars repeated", { part: s.k, bars, waiting_for: s.until_s < s.end_s ? "its new transition" : "the next part" });
    }
    // the clock stops for audio that is not here: into the server's log, with what the player holds
    if (this.was && !ready && this.wanted) this.seen("waiting for audio", { part: s?.k, slice: i, downloading: !!this.busy, decoded: this.held.size, scheduled: on ? [...on.nodes.keys()].join(" ") : "none" });
    this.was = ready;
    if (this.wanted && ready && this.ctx.state === "suspended") void this.ctx.resume();
    if ((!this.wanted || !ready) && this.ctx.state === "running") void this.ctx.suspend();
    return ready;
  }

  seek(to: number) {
    for (const on of this.live.values()) on.nodes.forEach((n) => n.stop());
    this.live.clear();
    this.busy?.stop.abort();
    this.origin = this.ctx.currentTime + AHEAD - to;
    this.sync(this.segs);
  }
  close = () => { clearInterval(this.hidden); this.awake.pause(); void this.ctx.close(); };
}
