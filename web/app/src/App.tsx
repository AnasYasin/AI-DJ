import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import AddTrack, { type Pick } from "./AddTrack";
import { type Message, type State, call } from "./api";
import { Player } from "./audio";
import Chat, { type Line } from "./Chat";
import Controller, { type Clock } from "./Controller";
import Home, { GitHub } from "./Home";
import { NONE, type SetFile, type Track, VERSION, headline, mmss } from "./set";

// The page has three states. Home: the request box on a record's label (Home.tsx). Building:
// the chat and the tracklist arrive while the set is planned and its first segment rendered.
// Playing: the set runs, from the segments rendered so far, and the chat and the search change it.
type Phase = "home" | "building" | "playing";

const BEFORE = -30; // where the clock rests while no set plays
const EMPTY: SetFile = { version: VERSION, genre: "", bpm: 120, duration_s: 0, lufs: -14, tracks: [], transitions: [], events: [], moments: [] };
const DEMO = "This is the demo of one set file, without sound. Open the page without ?t= to talk to the DJ.";
const STEPS: Record<string, [string, string]> = {
  asking: ["Reading your request", "Step 1 of 3"],
  planning: ["Planning the set", "Step 2 of 3"],
  rendering: ["Getting the mix ready", "Step 3 of 3"],
  done: ["Getting the mix ready", "Step 3 of 3"],
  error: ["Could not build the set", ""],
};
const searchLibrary = (typed: string) => (typed.trim().length < 2 ? Promise.resolve([]) : call<Pick[]>(`/api/tracks?q=${encodeURIComponent(typed)}`));

// `demo` is a set file to show without the API (?t= and the headless check).
export default function App({ demo }: { demo?: SetFile }) {
  const opened = new URLSearchParams(location.search).get("t"); // ?t=600 opens the demo at that second
  const clock = useRef<Clock>({ t: demo ? +(opened ?? 0) : BEFORE, playing: !!demo }).current;
  const [phase, setPhase] = useState<Phase>(demo ? "playing" : "home");
  const [t, setT] = useState(clock.t); // the clock as the page shows it, in quarter seconds
  const [playing, setPlaying] = useState(clock.playing);
  const [lines, setLines] = useState<Line[]>(demo ? [{ who: "note", text: DEMO }] : []);
  const [options, setOptions] = useState<string[]>([]); // the answers to the DJ's last question
  const [id, setId] = useState(""); // the set on the server
  const [state, setState] = useState<State | null>(null);
  const [made, setMade] = useState<SetFile>(EMPTY); // its set file, as far as it is rendered
  const set = demo ?? made;
  // On the decks, the planned tracks that are not rendered yet show by name, so no deck is empty.
  // So is a track the plan no longer has at that place: its transition is being rendered again.
  const decks = useMemo(() => {
    const plan = state?.tracks ?? [], same = set.tracks.findIndex((k, i) => plan[i] && plan[i].track_id !== k.track_id);
    const kept = same < 0 ? set.tracks : set.tracks.slice(0, same);
    return { ...set, tracks: [...kept, ...plan.slice(kept.length).map((p) => (
      { ...NONE, waiting: true, lanes: { ...NONE.lanes, pos: [[0, 0], [1, 1]] }, n: p.n, deck: p.n % 2 ? "A" : "B", track_id: p.track_id, title: p.title, artist: p.artist, key: p.key, bpm: p.bpm } as Track))] };
  }, [set, state]);
  const player = useRef<Player | null>(null);
  const last = useRef(""); // the set played before: a new one takes its place on the server
  const talk = useRef<Message[]>([]); // the request and the answers to its questions
  const wishes = useRef<string[]>([]); // asked before the music started: sent when it does
  const picks = useRef<Pick[]>([]); // picked before the music started: queued when it does
  const dragged = useRef(""); // the queued card being dragged
  const [adding, setAdding] = useState<Pick[]>([]); // picked, not yet in the server's plan
  const [moved, setMoved] = useState<string[] | null>(null); // the queue as just reordered here
  const [lost, setLost] = useState(false); // the server no longer has the set
  const [stalled, setStalled] = useState(false); // the set plays, and the next audio is not there yet
  const [refused, setRefused] = useState(""); // why the server did not take the request
  const back = useRef(!demo && new URLSearchParams(location.search).has("set")); // the page was reloaded: go on where the set was
  const refresh = useRef(() => {}); // asks the server for the set's state now

  const say = (who: Line["who"], text: string) => setLines((old) => [...old, { who, text }]);
  const notes = (texts: (string | undefined)[]) => texts.filter(Boolean).forEach((text) => say("note", text!));
  const play = (on: boolean) => { clock.playing = on; player.current?.want(on); setPlaying(on); };
  function seek(to: number) {
    if (phase !== "playing") return;
    const at = Math.max(0, Math.min(set.duration_s - 1, to));
    if (player.current) player.current.seek(at); else clock.t = at;
  }

  // The set's state, every second: the tracklist, the set file and the segments to play.
  useEffect(() => {
    if (!id) return;
    let v = -1, failed = false;
    // the position from the audio's own clock: frames move `clock.t`, and a hidden page gets none while
    // the music goes on. The server then renders nothing more and the set runs out (2026-12-27).
    const poll = () => { if (clock.source) clock.t = clock.source(); return call<State>(`/api/sets/${id}?v=${v}${back.current ? "" : `&t=${Math.max(clock.t, 0).toFixed(1)}`}`).then((got) => {
      if (got.status === "error" && !failed) { failed = true; say("note", got.note); }
      v = got.v;
      setState(got);
      if (got.set) setMade(got.set);
      player.current?.sync(got.segments);
      if (back.current) { back.current = false; player.current?.seek(got.heard_s); }
    }).catch((e) => {
      console.error(e);
      // the server was restarted: it keeps sets in memory only
      if ((e as Error).message === "no such set" && back.current) { clearInterval(timer); home(); }
      else if ((e as Error).message === "no such set") { clearInterval(timer); setLost(true); say("note", "The server no longer has this set. Start a new one."); }
    }); };
    const timer = window.setInterval(poll, 1000);
    void poll();
    refresh.current = () => void poll();
    return () => clearInterval(timer);
  }, [id]);
  // The set's id is in the page's address, so a reload comes back to it. The browser lets a page
  // sound only after a click, so it waits for Play.
  useEffect(() => { if (id) history.replaceState(null, "", `?set=${id}`); }, [id]);
  useEffect(() => {
    const kept = new URLSearchParams(location.search).get("set");
    if (demo || !kept) return;
    open(); play(false);
    setId(kept);
    const talked = JSON.parse(sessionStorage.getItem("talk") ?? "{}");
    if (talked.id === kept) { wishes.current = talked.wishes; setLines(talked.lines); }
  }, []);
  // the talk stays in the browser, so a reload brings it back
  useEffect(() => { if (id && lines.length) sessionStorage.setItem("talk", JSON.stringify({ id, lines, wishes: wishes.current })); }, [id, lines]);
  useEffect(() => () => player.current?.close(), []);
  useEffect(() => { if (phase === "playing") void (async () => { for (const text of wishes.current.splice(0)) await change(text, true); for (const k of picks.current.splice(0)) await pick(k, true); })(); }, [phase]);
  // what the player did with the audio goes into the set's log on the server
  useEffect(() => { if (player.current && id) player.current.seen = (event, data) => void call(`/api/sets/${id}/log`, "POST", { event, t: Math.max(clock.t, 0), data }).catch(() => {}); }, [id]);

  function home() {
    if (id) last.current = id;
    back.current = false; setRefused(""); history.replaceState(null, "", location.pathname);
    player.current?.close();
    player.current = null; clock.source = undefined; clock.t = BEFORE; talk.current = []; wishes.current = []; picks.current = [];
    setLost(false); setAdding([]); setMoved(null); setId(""); setState(null); setMade(EMPTY); setPhase("home"); setLines([]); setOptions([]); play(false);
  }
  // The request goes to the DJ, who asks at most two questions and then builds.
  async function ask(text: string) {
    say("you", text); setOptions([]); setRefused("");
    talk.current.push({ role: "user", content: text });
    try {
      const got = await call<{ id?: string; summary?: string; notes?: string[]; question?: string; options?: string[] }>("/api/sets", "POST", { messages: talk.current, replaces: last.current || null });
      if (got.id) { say("dj", got.summary!); 
        // the rest of what the server assumed (the length, the genre) the listener need not read
        notes((got.notes ?? []).filter((n) => n.startsWith("no measured style for ")).map((n) => `I don't know ${n.slice(22)}'s style yet, so I left it out.`));
        setId(got.id); return; }
      say("dj", got.question!); setOptions(got.options ?? []);
      talk.current.push({ role: "assistant", content: got.question! });
    } catch (e) { talk.current.pop(); say("note", (e as Error).message); setRefused((e as Error).message); }
  }
  function build(asked: string) {
    const text = asked.trim().slice(0, 500);
    if (!text) return;
    open(); // on the click, or the browser keeps it silent
    play(true);
    void ask(text);
  }
  function open() {
    player.current = new Player();
    player.current.volume(+(localStorage.getItem("volume") ?? 1)); // as the listener left it
    clock.source = player.current.time;
    player.current.asked = play;
    setPhase("building");
  }
  async function change(asked: string, said = false) {
    const text = asked.trim().slice(0, 500);
    if (!text) return;
    if (demo) return say("note", DEMO);
    const asking = !id && talk.current.at(-1)?.role === "user"; // the DJ is still reading the request
    if (asking || (id && phase !== "playing")) {
      wishes.current.push(text);
      say("you", text);
      return say("dj", "I'll do that as soon as the music starts.");
    }
    if (!id) return void ask(text); // an answer to the DJ's question
    if (!said) say("you", text);
    setOptions([]);
    try {
      const got = await call<{ text: string; options: string[]; changes: string[]; note?: string }>(`/api/sets/${id}/chat`, "POST", { text, t: Math.max(clock.t, 0) });
      say("dj", got.text); setOptions(got.options); notes([got.note]); // what changed in detail is in the server's log
    } catch (e) { say("note", (e as Error).message); }
  }
  // A picked track, or the queue in a new order: the server replans what follows and says what changed.
  async function requeue(method: "POST" | "PUT", body: object, done: string) {
    if (demo) return say("note", DEMO);
    try {
      const got = await call<{ changes: string[]; note: string }>(`/api/sets/${id}/queue`, method, { ...body, t: Math.max(clock.t, 0) });
      if (done) say("note", `${done} ${got.note}`); // a move says nothing: the list shows it
    } catch (e) { say("note", (e as Error).message); }
    refresh.current();
  }
  // A pick shows in the tracklist at once; the server needs a few seconds to plan around it.
  async function pick(k: Pick, shown = false) {
    if (!shown) setAdding((old) => [...old, k]);
    if (phase !== "playing") return void picks.current.push(k);
    await requeue("POST", { track_id: k.track_id }, `Added "${k.title}".`);
    setAdding((old) => old.filter((x) => x !== k));
  }
  function onFrame(now: number) {
    const ready = player.current?.tick();
    if (phase === "building" && ready) setPhase("playing");
    // Bars going round once are heard as music, so they are not a stall (Anas, 2026-12-16). No
    // audio is, bars going round a second time are, and so is a set the server has lost.
    if (player.current) setStalled(clock.playing && (!ready || player.current.stuck() || (lost && player.current.holding())));
    if (demo && clock.playing && now >= set.duration_s) play(false);
    setT(Math.floor(now * 4) / 4);
  }

  const isHome = phase === "home";
  const heard = playing && phase === "playing"; // a set that is being made is not playing yet, it starts by itself
  const step = STEPS[refused ? "error" : id ? (state?.status ?? "planning") : "asking"];
  const failed = !!refused || state?.status === "error";
  const building = phase !== "playing" || !set.tracks.length;
  const busy = !isHome && !failed && (building || (stalled && !lost && state?.status !== "done")); // a step that is still running
  const [doing, coming] = building ? [step[0], failed ? refused || state!.note : step[1]]
    : lost && stalled ? ["The set has ended", "Start a new one"]
    : busy ? [set.duration_s > t + 1 ? "Loading the next part" : "Mixing the next part", "The set goes on in a moment"] : headline(set, t);
  const total = Math.max(state?.total_s ?? 0, set.duration_s, 1); // the bar is the whole set, rendered or not
  const coming_in = set.tracks.find((k) => k.n > 1 && t >= k.start_s && t < k.full_s);
  const current = coming_in ?? set.tracks.findLast((k) => t >= k.full_s);
  // The tracklist: the plan's tracks in order. One that is rendered shows when it starts and how it
  // comes in; one that is queued and has not started can be moved.
  const planned = state?.tracks ?? set.tracks.map((k) => ({ ...k, track_id: String(k.n), queued: false, new: false, asked: false }));
  const rows = planned.map((p, i) => {
    const heard = set.tracks[i];
    const same = heard && (demo || heard.track_id === p.track_id) ? heard : undefined;
    // a track to come can be dropped on; one the listener added can be moved
    const coming = !demo && i >= (state?.fixed ?? Infinity);
    return { p, heard: same, coming, waiting: p.queued && coming, soon: !demo && !same && !coming }; // soon: its place is fixed, it is being mixed in
  });
  const waiting = moved ?? rows.filter((r) => r.coming).map((r) => r.p.track_id);
  if (moved) {
    // the queue in the order it was just given, until the server's plan says the same
    const slots = rows.flatMap((r, i) => (r.coming ? [i] : [])), byId = new Map(rows.map((r) => [r.p.track_id, r]));
    if (slots.length === moved.length && moved.every((x) => byId.get(x)?.coming)) slots.forEach((slot, j) => { rows[slot] = byId.get(moved[j])!; });
  }
  // A pick shows at once where it will play: after the playing track and the picks before it.
  const first = rows.findLastIndex((r, i) => i < (state?.fixed ?? 1) || r.waiting) + 1;
  const shown = [...rows.slice(0, first), ...adding.filter((k) => !rows.some((r) => r.p.track_id === k.track_id)).map((pick) => ({ pick })), ...rows.slice(first)];
  function move(from: string, by: number, onto?: string) {
    const order = [...waiting], at = order.indexOf(from), to = onto === undefined ? at + by : order.indexOf(onto);
    if (at < 0 || to < 0 || to >= order.length || to === at) return;
    order.splice(to, 0, order.splice(at, 1)[0]);
    setMoved(order);
    return order;
  }
  const send = (order?: string[] | null) => { if (order) void requeue("PUT", { order }, "").then(() => setMoved(null)); };
  // While a track is dragged the rows it passes step aside: each row slides from where it was.
  const list = useRef<HTMLOListElement>(null), tops = useRef(new Map<string, number>()), stepped = useRef(0);
  const [held, setHeld] = useState(""); // the row being dragged
  useLayoutEffect(() => {
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    for (const li of (list.current?.children ?? []) as Iterable<HTMLElement>) {
      const id = li.dataset.id, top = li.offsetTop, was = tops.current.get(id ?? "");
      if (!id) continue; // the lines of a list that is loading
      if (!still && was !== undefined && was !== top) li.animate([{ transform: `translateY(${was - top}px)` }, { transform: "none" }], { duration: 160, easing: "cubic-bezier(.2,.8,.2,1)" });
      tops.current.set(id, top);
    }
  });
  // a row that slides passes under the pointer again: one step, then a short rest
  function over(id: string) {
    if (!dragged.current || id === dragged.current || performance.now() - stepped.current < 200) return;
    if (move(dragged.current, 0, id)) stepped.current = performance.now();
  }

  if (isHome) return <Home onAsk={(text) => void build(text)} />;
  return (
    <div className="mx-auto flex min-h-dvh max-w-[1680px] flex-col px-4 min-[1101px]:h-dvh min-[1101px]:min-h-[640px] min-[1101px]:px-8">
      <header className="flex flex-wrap items-center gap-4 border-b border-line pt-4 pb-3 text-[13px] whitespace-nowrap text-muted">
        <b className="font-head text-2xl leading-none font-normal tracking-[.06em] text-ink">AI DJ</b>
        {phase === "playing" && <><span className="text-accent before:mr-[7px] before:inline-block before:size-[7px] before:rounded-full before:bg-accent">On air</span><span className="first-letter:uppercase">{set.genre}</span></>}
        <span className="flex-1" />
        <GitHub />
        <button className="h-[34px] cursor-pointer rounded-full border border-white/20 px-4 font-semibold text-ink hover:border-ink" onClick={home}>New set</button>
      </header>

      <div className="grid flex-1 grid-cols-1 content-start gap-7 pt-7 min-[861px]:grid-cols-[232px_minmax(0,1fr)] min-[1101px]:min-h-0 min-[1101px]:grid-cols-[232px_minmax(0,1fr)_232px] min-[1101px]:content-stretch min-[1101px]:gap-6 min-[1101px]:pt-9 min-[1101px]:pb-6 min-[1500px]:grid-cols-[264px_minmax(0,1fr)_264px]">
        <aside className="arrive column">
          <div className="mb-3 flex items-baseline justify-between"><h2>Tracklist</h2>{rows.length > 0 && <span className="text-[13px] text-muted">{rows.length} tracks</span>}</div>
          <ol ref={list} className="thin -mx-2 max-h-[58vh] overflow-y-auto min-[1101px]:max-h-none min-[1101px]:min-h-0 min-[1101px]:flex-1">
            {shown.map((row) => {
              if ("pick" in row) return (
                <li key={row.pick.track_id} data-id={row.pick.track_id} title={`${row.pick.title}\n${row.pick.artist}`} className="arrive grid grid-cols-[44px_1fr] gap-x-1 gap-y-px px-2.5 py-2.5 font-mono text-xs/[normal] text-muted">
                  <span className="row-span-2 self-center justify-self-start px-1 text-lg leading-none text-accent">≡</span>
                  <span className="truncate font-sans text-[15px]/[1.35] font-semibold text-ink">{row.pick.title}</span>
                  <span className="truncate font-sans text-[13px]/[1.35]">{row.pick.artist}</span>
                </li>
              );
              const { p, heard, waiting, soon } = row;
              return (
                // a queued track is dragged by its handle, or moved with the arrow keys on it
                <li key={p.track_id} data-id={p.track_id} title={`${p.title}\n${p.artist}`} draggable={waiting} onDragStart={(e) => { dragged.current = p.track_id; setTimeout(() => setHeld(p.track_id)); /* after the browser has taken the picture it drags */ e.dataTransfer.setData("text/plain", p.track_id); e.dataTransfer.effectAllowed = "move"; }}
                  onDragOver={(e) => { e.preventDefault(); over(p.track_id); }} onDrop={(e) => e.preventDefault()} onDragEnd={() => { dragged.current = ""; setHeld(""); send(moved); }}
                  className={`${held === p.track_id ? "opacity-0" : ""} ${p.new && !p.queued ? "relative before:absolute before:top-[15px] before:left-0.5 before:size-1 before:rounded-full before:bg-accent" : ""} grid grid-cols-[44px_1fr] items-center gap-x-1 gap-y-px rounded-xl px-2.5 py-2.5 font-mono text-xs/[normal] aria-[current=true]:bg-accent/12`} aria-current={!!heard && heard === current}>
                  {waiting
                    ? <span role="button" tabIndex={0} aria-label={`Move ${p.title} in the queue`} title="Drag, or use the arrow keys"
                        onKeyDown={(e) => { if (e.key === "ArrowUp") send(move(p.track_id, -1)); if (e.key === "ArrowDown") send(move(p.track_id, 1)); }}
                        className="row-span-2 cursor-grab self-center justify-self-start px-1 text-lg leading-none text-accent">≡</span>
                    // a track the listener added keeps its handle, grey once its place is fixed
                    : p.queued ? <span title="Your track. Its place is fixed now" className="row-span-2 self-center justify-self-start px-1 text-lg leading-none text-muted/60">≡</span>
                    : <span className="row-span-2 text-muted">{heard ? mmss(heard.start_s) : soon ? "soon" : "next"}</span>}
                  <button disabled={!heard} onClick={() => heard && seek((heard.start_s + heard.full_s) / 2) /* the middle of its transition: from there it is the track that plays */} className="truncate text-left font-sans text-[15px]/[1.35] font-semibold enabled:cursor-pointer disabled:pointer-events-none">{p.title}</button>
                  <span className={`truncate font-sans text-[13px]/[1.35] ${heard && heard === current ? "text-[#ffc2d8]" : "text-muted"}`}>
                    {p.artist}
                  </span>
                </li>
              );
            })}
            {building && !failed && !rows.length && ( // the tracks are on their way: rows as they will stand, blinking as one
              <li aria-hidden className="loading">
                {[[70, 45], [52, 62], [84, 38], [60, 50]].map(([title, artist]) => (
                  <div key={title} className="grid h-[58px] grid-cols-[44px_1fr] items-center gap-x-1 px-2.5">
                    <i className="h-1.5 w-7 rounded-full bg-white/14" />
                    <div><i className="block h-2 rounded-full bg-white/20" style={{ width: `${title}%` }} /><i className="mt-2.5 block h-1.5 rounded-full bg-white/14" style={{ width: `${artist}%` }} /></div>
                  </div>
                ))}
              </li>
            )}
          </ol>
          {!(building && failed) && <AddTrack search={demo ? undefined : searchLibrary} onPick={(k) => void pick(k)} />}
        </aside>

        <main className="@container max-[860px]:order-first min-[1101px]:flex min-[1101px]:flex-col min-[1101px]:justify-center">
          {/* as high for every text, so the controller under it never moves; a long text is smaller, and the small line sits on it */}
          <div className="rise relative mb-1.5 sm:top-3 flex h-[calc(min(104px,11cqw)+1.75rem)] flex-col justify-end">
            <p className="mb-1.5 text-sm text-muted tabular-nums" id="eyebrow">{coming}</p>
            <h1 id="headline" style={{ fontSize: `min(104px, 11cqw, ${Math.floor(225 / doing.length)}cqw)` }}
              className="font-head leading-none tracking-[.01em] whitespace-nowrap uppercase"><span className={busy ? "dots" : ""}>{doing}</span></h1>
          </div>
          <Controller set={decks} clock={clock} onFrame={onFrame} />
        </main>

        <aside className="arrive column max-[1100px]:col-span-full">
          <Chat lines={lines} ready={phase === "playing" || state?.status !== "error"} options={options} onChange={(text) => void change(text)} />
        </aside>
      </div>

      <footer className="arrive sticky bottom-0 z-10 flex items-center gap-4 bg-ground pt-3 pb-5 font-mono text-xs text-muted max-[1100px]:mt-7">
        <button aria-label={heard ? "Pause" : "Play"} onClick={() => play(!heard)} className="size-[38px] flex-none cursor-pointer rounded-full bg-accent text-[13px] text-[#0B0D0C]">{heard ? "❚❚" : "▶"}</button>
        <span className="text-ink">{mmss(Math.max(t, 0))}</span>
        <div tabIndex={0} role="slider" aria-label="Position in the set" aria-valuemin={0} aria-valuemax={Math.round(total)} aria-valuenow={Math.round(t)}
          className="flex h-5 flex-1 cursor-pointer items-center"
          onClick={(e) => { const r = e.currentTarget.getBoundingClientRect(); seek((total * (e.clientX - r.left)) / r.width); }}
          onKeyDown={(e) => { if (e.key === "ArrowRight") seek(clock.t + 10); if (e.key === "ArrowLeft") seek(clock.t - 10); }}>
          <b className="relative h-[3px] flex-1 overflow-hidden rounded-sm bg-line">
            {/* what this browser has of the set and can play, and over it what has played */}
            <i className="absolute inset-y-0 left-0 bg-muted/50" style={{ width: `${(100 * (player.current?.loaded() ?? set.duration_s)) / total}%` }} />
            <i className="absolute inset-y-0 left-0 bg-accent" style={{ width: `${(100 * Math.max(t, 0)) / total}%` }} />
          </b>
        </div>
        <span className={`min-w-[5ch] text-right ${rows.length ? "arrive" : "invisible"}`}>{mmss(total)}</span> {/* comes with the tracklist */}
        <Volume onChange={(v) => player.current?.volume(v)} />
      </footer>
    </div>
  );
}

// The volume, drawn like the position line beside it: a speaker, a thin line, and what is filled.
// Click or drag along it, or use the arrow keys; a click on the speaker mutes.
function Volume({ onChange }: { onChange: (v: number) => void }) {
  const [v, setV] = useState(() => +(localStorage.getItem("volume") ?? 1));
  const before = useRef(1); // the volume a mute came from
  useEffect(() => { onChange(v); localStorage.setItem("volume", String(v)); }, [v]);
  const at = (e: React.PointerEvent) => { const r = e.currentTarget.getBoundingClientRect(); setV(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width))); };
  const step = (by: number) => setV(Math.max(0, Math.min(1, v + by)));
  return (
    <div className="flex items-center gap-2 max-[600px]:hidden" title={`Volume ${Math.round(v * 100)} %`}>
      <button type="button" aria-label={v ? "Mute" : "Unmute"} className="text-muted hover:text-ink" onClick={() => { if (v) before.current = v; setV(v ? 0 : before.current); }}>
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M2 5.2h2.2L7 2.8v8.4L4.2 8.8H2z" fill="currentColor" />
          {v > 0 && <path d="M9.2 5.2a2.6 2.6 0 0 1 0 3.6" />}
          {v > 0.5 && <path d="M10.9 3.6a4.9 4.9 0 0 1 0 6.8" />}
          {v === 0 && <path d="M9.4 5.4l3 3m0-3l-3 3" />}
        </svg>
      </button>
      <div tabIndex={0} role="slider" aria-label="Volume" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(v * 100)}
        className="group flex h-5 w-16 cursor-pointer touch-none items-center"
        onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); at(e); }} onPointerMove={(e) => e.buttons && at(e)}
        onKeyDown={(e) => { if (e.key === "ArrowRight" || e.key === "ArrowUp") step(0.1); if (e.key === "ArrowLeft" || e.key === "ArrowDown") step(-0.1); }}>
        <b className="relative h-[3px] flex-1 rounded-sm bg-line">
          <i className="absolute inset-y-0 left-0 rounded-sm bg-ink/70 group-hover:bg-accent" style={{ width: `${100 * v}%` }} />
        </b>
      </div>
    </div>
  );
}
