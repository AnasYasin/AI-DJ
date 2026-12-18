import { type FormEvent, useRef } from "react";
import { flushSync } from "react-dom";

const SAMPLES = ["peak time techno 50 mins set", "melodic house for dinner", "D&B 1 hour mix", "45 minutes in Solomun's style", "techno in Amelie's style", "afro house at sunset"];
const PLACEHOLDER = "a techno mix for a party"; // what an empty field builds

export const REPO = "https://github.com/AnasYasin/AI-DJ";
export const GitHub = () => (
  <a href={REPO} target="_blank" rel="noreferrer" aria-label="The code on GitHub" title="The code on GitHub" className="text-muted hover:text-ink">
    <svg viewBox="0 0 16 16" className="size-5 fill-current" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z" /></svg>
  </a>
);

// From the home page to the controller, as a camera that moves back: the record is the left deck's
// disk all along, and the controller around it comes into view and settles in its place. `next` puts
// the next page up. A copy of the home page lies over its disk, and both shrink as one.
function zoomOut(home: HTMLElement, next: () => void) {
  const box = home.getBoundingClientRect(), em = parseFloat(getComputedStyle(home).fontSize);
  const label = parseFloat(getComputedStyle(home.querySelector(".label-edge")!).r) * em;
  const hub = home.querySelector(".hub")!, hole = { x: box.width / 2, y: parseFloat(getComputedStyle(hub).top) };
  const turned = 360 * ((document.getAnimations().find((a) => (a as CSSAnimation).animationName === "turn")?.effect?.getComputedTiming().progress) ?? 0);
  const copy = home.cloneNode(true) as HTMLElement;
  flushSync(next);
  const stage = document.getElementById("stage"), root = document.getElementById("root")!;
  const plate = stage?.querySelector<SVGGElement>("[id$=plat]"), disk = plate?.getScreenCTM(); // the left deck's is the first
  if (!stage || !plate || !disk || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  // the disk's label is 56 of its units and its vinyl 108 (controller.ts)
  const size = (56 * Math.hypot(disk.a, disk.b)) / label, edge = (108 / 56) * label;
  const round = Math.max(edge, Math.hypot(Math.max(hole.x, box.width - hole.x), Math.max(hole.y, box.height - hole.y)));
  const dx = disk.e - box.x - hole.x, dy = disk.f - box.y - hole.y, place = stage.getBoundingClientRect();
  const move = { duration: 1200, easing: "cubic-bezier(.6,0,.15,1)", fill: "both" as const };
  root.style.overflow = "clip"; // the controller is larger than the window at first
  stage.style.transformOrigin = `${disk.e - place.x}px ${disk.f - place.y}px`;
  stage.animate([{ transform: `translate(${-dx}px, ${-dy}px) scale(${1 / size})` }, { transform: "none" }], { ...move, fill: "none" });

  copy.inert = true;
  copy.querySelector("input")!.value = home.querySelector("input")!.value; // a copy loses what was typed
  Object.assign(copy.style, { position: "fixed", left: `${box.x}px`, top: `${box.y}px`, width: `${box.width}px`, height: `${box.height}px`, zIndex: "20", transformOrigin: `${hole.x}px ${hole.y}px`, overflow: "visible" });
  // the whole record, also the part that was outside the window, on plain black
  const grooves = copy.querySelector<HTMLElement>(".grooves")!, black = grooves.cloneNode() as HTMLElement;
  grooves.style.setProperty("--fine", "1"); black.style.background = "#111112"; copy.prepend(black);
  for (const part of copy.querySelectorAll<HTMLElement>(".grooves, .sheen")) part.style.width = part.style.height = `${2 * round}px`;
  // what the window showed of the record past the disk's edge fades and uncovers the controller
  const rim = copy.cloneNode(true) as HTMLElement;
  rim.querySelectorAll("header, h1, main").forEach((words) => words.remove());
  copy.style.clipPath = `circle(${edge}px at ${hole.x}px ${hole.y}px)`;
  document.body.append(rim, copy);
  // the scratch starts 68 degrees from the top and ends on the disk's own mark
  const mark = (Math.atan2(disk.b, disk.a) * 180) / Math.PI - 68, on = (((mark - turned) % 360) + 360) % 360;
  plate.animate([{ rotate: `${-on}deg` }, { rotate: "0deg" }], { ...move, fill: "none" }); // the disk turns with the record
  for (const record of [rim, copy]) {
    record.animate([{ transform: "none" }, { transform: `translate(${dx}px, ${dy}px) scale(${size})` }], move);
    for (const part of record.querySelectorAll<HTMLElement>(".turns")) { part.style.animation = "none"; part.animate([{ rotate: `${turned}deg` }, { rotate: `${turned + on}deg` }], move); }
    record.querySelector("[style*='--fine']")!.animate({ opacity: [1, 0] }, { duration: 600, easing: "ease-in", fill: "both" }); // this small they would flicker
  }
  const fade = (part: Element, from: number, to: number, duration: number, delay = 0) => part.animate({ opacity: [from, to] }, { duration, delay, easing: "ease-in-out", fill: "both" });
  void fade(rim, 1, 0, 450).finished.then(() => rim.remove());
  for (const words of copy.querySelectorAll("header, h1, main")) fade(words, 1, 0, 250);
  // then the rest: the heading rises from behind the controller, the columns come from their sides
  const parts = [["header", "0 -20px", 850], ["aside:has(+ main)", "-115% 0", 950], ["main + aside", "115% 0", 950], ["footer", "0 100%", 950], ["#headline", "0 150px", 1100], ["#eyebrow", "0 150px", 1200]] as const;
  const arriving = parts.map(([name, from, delay]) => root.querySelector(name)?.animate({ opacity: [name[0] === "#" ? 1 : 0, 1], translate: [from, "0 0"] }, { duration: 700, delay, easing: "cubic-bezier(.2,.8,.2,1)", fill: "backwards" }).finished);
  void Promise.allSettled(arriving).then(() => { root.style.overflow = ""; });
  // the record becomes the disk while both move fastest, so it lands as the controller's own
  void fade(copy, 1, 0, 600, 300).finished.then(() => copy.remove());
}

// The home page is one record: the words are printed on its label, around the hole. Every size is
// in em and the page's em follows the window's height (index.css), so the label always fits it.
export default function Home({ onAsk }: { onAsk: (text: string) => void }) {
  const page = useRef<HTMLDivElement>(null);
  const ask = (text: string) => zoomOut(page.current!, () => onAsk(text));
  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    ask((e.currentTarget.elements.namedItem("ask") as HTMLInputElement).value || PLACEHOLDER);
  }
  return (
    <div ref={page} className="record cursor-default relative isolate grid overflow-clip text-center">
      <div aria-hidden="true" className="grooves hub absolute -z-10 size-[150vmax]" />
      <div aria-hidden="true" className="sheen hub turns absolute -z-10 size-[150vmax]" />
      <svg aria-hidden="true" viewBox="-45 -45 90 90" fill="none" stroke="#000" className="hub turns absolute -z-10 size-[90em] max-w-none overflow-visible">
        {[[29.4, 0.31], [34.25, 0.19], [40, 0.37], [45.4, 0.19], [50.75, 0.31]].map(([r, w]) => <circle key={r} r={r} strokeWidth={w} />)}
        <circle className="label-edge" fill="#17151a" strokeWidth=".62" />
        <circle className="label-ring" stroke="var(--accent)" strokeWidth=".125" />
        <path d="M30 -12.1L37.4 -15.1" stroke="#d9d5da" strokeWidth=".25" strokeLinecap="round" opacity=".75" />
      </svg>
      <i aria-hidden="true" className="hub absolute -z-10 size-[26px] rounded-full border border-white/35 bg-black shadow-[0_0_0_5px_#0b0a0d,0_0_0_6px_#ffffff1f]" />

      <header className="absolute inset-x-0 top-0 flex items-center justify-between px-6 py-4">
        <b className="font-head text-2xl leading-none font-normal tracking-[.06em]">AI DJ</b>
        <GitHub />
      </header>
      <h1 className="self-end px-4 pb-[30px] font-head text-[6.25em]/[.98] tracking-[.01em] uppercase max-sm:text-[3.6em]/[.98]">Tell the DJ<br />what you want.</h1>
      <main className="min-w-0 px-4 pt-[34px] pb-6 max-sm:pt-[30px] max-sm:pb-3">
        <p className="mb-[1.5em] max-sm:mb-4 text-[1.06em]/normal text-balance text-[#d2cbd4] max-sm:mx-auto max-sm:max-w-[20em]">Real tracks, beat-matched and mixed while you watch. Say the occasion or the mood.</p>
        <form onSubmit={submit} className="mx-auto flex h-[3.75em] max-sm:h-[3.25em] w-full max-w-[40em] rounded-full border border-white/30 cursor-text bg-[#0e0c10] focus-within:border-ink">
          <input name="ask" type="text" maxLength={500} autoComplete="off" placeholder={PLACEHOLDER} aria-label="Tell the DJ what you want" className="w-0 flex-1 rounded-l-full bg-transparent pr-2 pl-[1.2em] max-sm:pr-1 max-sm:pl-3.5 text-[max(16px,1em)] outline-none! placeholder:text-muted" />
          <button className="m-[5px] cursor-pointer rounded-full bg-accent px-[1.5em] max-sm:px-3.5 text-[.94em] font-semibold whitespace-nowrap text-[#17070d] hover:brightness-110">Build my set</button>
        </form>
        <div className="samples mx-auto mt-4 flex max-w-[38em] flex-wrap justify-center gap-2 max-sm:mt-3 max-sm:gap-1.5">
          {/* each prompt reaches halfway into the gaps, so the cursor stays a hand from one to the next */}
          {SAMPLES.map((s) => <button key={s} onClick={() => ask(s)} className="relative h-[2.4em] cursor-pointer after:absolute after:-inset-[5px] max-sm:after:-inset-[4px] rounded-full bg-accent/14 px-[1.04em] text-[max(12px,.78em)] max-sm:text-xs whitespace-nowrap text-[#ffc2d8] hover:bg-accent/30 max-sm:h-8">{s}</button>)}
        </div>
      </main>
    </div>
  );
}
