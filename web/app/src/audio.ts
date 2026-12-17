// Plays a set that arrives in segments. The audio clock is the set's clock: segment k starts at
// `origin` plus its own start, so two segments meet on the sample. A segment that is rendered
// again (the plan changed) takes over from the old one at the same set second: a track sounds the
// same up to its transition whatever follows it. While the audio that follows is not there, the
// last bars before it go round, so the set never falls silent.
import type { Segment } from "./api";

const RATE = 44100; // the mixer's rate, so a segment's samples are the clock's samples
const AHEAD = 0.05; // seconds a start is scheduled ahead of now
const ROUND = 8; // bars that repeat while the next audio is awaited

export class Player {
  private ctx = new AudioContext({ sampleRate: RATE });
  private origin = 0; // the clock's time at set second 0
  private segs: Segment[] = [];
  private held = new Map<string, AudioBuffer>(); // decoded, by url
  private loading = new Set<string>();
  private live = new Map<number, { url: string; node: AudioBufferSourceNode }>(); // scheduled, by segment
  private held_until = 0; // the clock's time the bars now going round end
  private rounds = 0; // how many times in a row bars have gone round
  private out = new GainNode(this.ctx); // the listener's volume
  wanted = true; // the listener has not paused
  seen = (_event: string, _data: object) => {}; // what the player did, for the server's log

  constructor() {
    void this.ctx.suspend();
    this.out.connect(this.ctx.destination);
    this.origin = this.ctx.currentTime + AHEAD;
  }
  time = () => this.ctx.currentTime - this.origin;
  holding = () => this.ctx.currentTime < this.held_until; // bars are going round
  stuck = () => this.holding() && this.rounds > 1; // and not for the first time: the next audio is late
  // 0 to 1 as the listener sets it. Squared, so half way sounds about half as loud.
  volume(v: number) { this.out.gain.setTargetAtTime(v * v, this.ctx.currentTime, 0.02); }
  private at = (t: number) => this.segs.find((s) => t >= s.start_s && t < s.end_s);

  // The segments the server has now. Loads the one that plays and the one after it.
  sync(segs: Segment[]) {
    this.segs = segs;
    const now = this.at(Math.max(this.time(), 0)) ?? segs[0];
    const keep = segs.filter((s) => now && (s.k === now.k || s.k === now.k + 1));
    for (const url of this.held.keys()) if (!keep.some((s) => s.url === url)) this.held.delete(url);
    for (const s of keep) {
      if (this.held.has(s.url) || this.loading.has(s.url)) continue;
      this.loading.add(s.url);
      fetch(s.url).then((r) => r.arrayBuffer()).then((raw) => this.ctx.decodeAudioData(raw))
        .then((buffer) => { this.held.set(s.url, buffer); this.schedule(); })
        .catch((e) => { console.error(`segment ${s.k}: ${e.message}`); this.seen("part failed to load", { part: s.k, error: String(e.message) }); })
        .finally(() => this.loading.delete(s.url));
    }
    this.schedule();
  }

  private schedule() {
    const when = this.ctx.currentTime + AHEAD;
    for (const [k, on] of this.live) if (!this.segs.some((s) => s.k === k)) { on.node.stop(); this.live.delete(k); }
    for (const s of this.segs) {
      const buffer = this.held.get(s.url), on = this.live.get(s.k);
      if (!buffer || on?.url === s.url) continue;
      // made again, and its transition has already begun under the clock: back by whole bars
      const late = on ? when - this.origin - s.at_s : 0;
      if (late > 0) this.origin += Math.ceil(late / s.bar_s) * s.bar_s;
      if (on) this.seen("part swapped", { part: s.k, back_bars: late > 0 ? Math.ceil(late / s.bar_s) : 0 });
      const start = this.origin + s.start_s;
      if (start + buffer.duration <= when) continue;
      const node = new AudioBufferSourceNode(this.ctx, { buffer });
      node.connect(this.out);
      const from = Math.max(start, when);
      node.start(from, from - start);
      on?.node.stop(from); // the same segment of the old plan stops where this one starts
      this.live.set(s.k, { url: s.url, node });
    }
  }

  // Every frame: the clock runs only while the listener wants it and the segment under it is loaded.
  tick() {
    const t = Math.max(this.time(), 0), s = this.at(t), on = s && this.live.get(s.k);
    // What follows is not there yet: the bars before go round once more. The clock goes back with them.
    const follows = s && s.until_s === s.end_s && this.live.has(s.k + 1);
    const bars = s ? Math.min(ROUND, Math.floor((s.until_s - s.start_s) / s.bar_s)) : 0;
    if (s && on && !s.last && !follows && bars > 0 && t >= s.until_s - AHEAD) {
      const when = Math.max(this.origin + s.until_s, this.ctx.currentTime);
      this.origin += bars * s.bar_s;
      const node = new AudioBufferSourceNode(this.ctx, { buffer: on.node.buffer });
      node.connect(this.out);
      node.start(when, when - this.origin - s.start_s);
      on.node.stop(when);
      this.live.set(s.k, { url: on.url, node });
      this.rounds = when - this.held_until < 0.5 ? this.rounds + 1 : 1;
      this.held_until = when + bars * s.bar_s;
      this.seen("bars repeated", { part: s.k, bars, waiting_for: s.until_s < s.end_s ? "its new transition" : "the next part" });
    }
    // a segment being rendered again plays on from its old audio until the new one is loaded
    const ready = !!s && this.live.has(s.k);
    if (this.wanted && ready && this.ctx.state === "suspended") void this.ctx.resume();
    if ((!this.wanted || !ready) && this.ctx.state === "running") void this.ctx.suspend();
    return ready;
  }

  seek(to: number) {
    for (const on of this.live.values()) on.node.stop();
    this.live.clear();
    this.origin = this.ctx.currentTime + AHEAD - to;
    this.sync(this.segs);
  }
  close = () => void this.ctx.close();
}
