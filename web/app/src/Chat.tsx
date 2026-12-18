import { useLayoutEffect, useRef } from "react";
import { REPO } from "./Home";

export interface Line {
  who: "you" | "dj" | "note";
  text: string;
}
const QUICK = [["Upbeat", "Make it upbeat"], ["Calmer", "Make it calmer"], ["Longer", "Longer set"], ["Softer end", "Softer ending"]]; // what the button says, what it asks
const STYLE = {
  you: "mb-2.5 ml-auto w-fit max-w-[92%] rounded-2xl rounded-br-sm bg-accent/14 px-3.5 py-2.5 text-sm leading-normal text-[#ffd9e6]",
  dj: "mb-2.5 w-fit max-w-[92%] rounded-2xl rounded-bl-sm bg-raised px-3.5 py-2.5 text-sm leading-normal",
  note: "mb-2.5 w-fit max-w-[92%] rounded-2xl rounded-bl-sm bg-raised px-3.5 py-2.5 text-sm leading-normal",
};

// The DJ gives the app's own link to whoever asks about it. No other address becomes a link.
const linked = (text: string) => text.split(REPO).flatMap((part, i) => (i ? [<a key={i} href={REPO} target="_blank" rel="noreferrer" className="text-accent underline underline-offset-2 [overflow-wrap:anywhere]">{REPO.slice(8)}</a>, part] : [part]));

// The request and the talk about it. `onChange` gets a wish typed or clicked;
// `ready` is false when the set could not be made, when there is nothing to change.
// `options` are the answers to a question the DJ just asked; they take the place of the quick wishes.
export default function Chat({ lines, ready, options, onChange }: { lines: Line[]; ready: boolean; options?: string[]; onChange: (text: string) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const stood = useRef<number>(undefined); // where the first line stood
  // a new line pushes the others up: they glide there, and it follows from below
  useLayoutEffect(() => {
    const talk = box.current!, first = talk.firstElementChild as HTMLElement | null;
    talk.scrollTo(0, talk.scrollHeight);
    const top = first ? first.offsetTop - talk.scrollTop : undefined, by = (stood.current ?? 0) - (top ?? 0);
    if (top !== undefined && stood.current !== undefined && by > 0 && !matchMedia("(prefers-reduced-motion: reduce)").matches)
      for (const line of talk.children) line.animate({ translate: [`0 ${by}px`, "0 0"] }, { duration: 350, easing: "cubic-bezier(.2,.8,.2,1)" });
    stood.current = top;
  }, [lines]);
  return (
    <>
      <h2 className="mb-3">Requests</h2>
      {/* the talk stands on the box it is typed in, and older lines scroll away at the top */}
      <div ref={box} aria-live="polite" className="thin mb-1.5 flex max-h-[44vh] flex-col overflow-x-hidden overflow-y-auto *:shrink-0 *:first:mt-auto min-[1101px]:max-h-none min-[1101px]:min-h-0 min-[1101px]:flex-1">
        {lines.map((l, j) => <p key={j} className={STYLE[l.who]}>{linked(l.text)}</p>)}
      </div>
      <div className={ready ? "" : "invisible"}>
        {options?.length
          ? <div className="flex flex-wrap gap-1.5">{options.map((q) => <button key={q} className="btn" onClick={() => onChange(q)}>{q}</button>)}</div>
          : <div className="flex gap-1">{QUICK.map(([label, q]) => <button key={q} title={q} className="btn flex-auto px-1! text-[11px]! whitespace-nowrap" onClick={() => onChange(q)}>{label}</button>)}</div>}
        <form onSubmit={(e) => { e.preventDefault(); const input = e.currentTarget.elements.namedItem("more") as HTMLInputElement; onChange(input.value); input.value = ""; }}>
          <input name="more" type="text" maxLength={500} autoComplete="off" className="field mt-2.5" placeholder="Change the set while it plays" aria-label="Change the set" />
        </form>
      </div>
    </>
  );
}
