import { useEffect, useState } from "react";

export interface Pick {
  title: string;
  artist: string;
  track_id?: string; // from the API's library
}
// The demo's library (a page opened on a set file, without the API): copied from the Free Music Archive pool.
const LIBRARY: Pick[] = [
  {"title": "basin in my home", "artist": "Gorowski"},
  {"title": "GoldBlend #2", "artist": "LASVEGAS"},
  {"title": "Alice In Patternland", "artist": "NOISE64"},
  {"title": "1 The Model - I Am Always on Your Mind", "artist": "The Model"},
  {"title": "Ignorance", "artist": "Spectral Mystics"},
  {"title": "Timen Passing By", "artist": "Jason Shaw"},
  {"title": "Days Go By", "artist": "The Carrier Wave"},
  {"title": "Silver Saphron", "artist": "krackatoa"},
  {"title": "untitled", "artist": "Luminous in Nummer"},
  {"title": "8. Dwarf planet", "artist": "Droict"},
  {"title": "Sustem 240", "artist": "ENDRUDARK"},
  {"title": "Departures", "artist": "Cellar Dweller"},
  {"title": "Open Box", "artist": "Krowne"},
  {"title": "La Terre [Intro]", "artist": "Ezylohm_tek"},
  {"title": "a long shot", "artist": "People Skills"},
  {"title": "I Want You Alice_version", "artist": "Marlaja Virta & ono"},
  {"title": "(none given)", "artist": "Martin R."},
  {"title": "RELB 606 Delay 6 1 14 Bounce", "artist": "Russell E. L. Butler"},
  {"title": "Amelodic Knuckle", "artist": "Anagramm"},
  {"title": "MCO2", "artist": "Periodo Particular"},
  {"title": "Doping Pong", "artist": "MegaHast3r"},
  {"title": "Happy Jambo", "artist": "Angel Garcia"},
  {"title": "Evacuation", "artist": "Plus"},
  {"title": "Dreamy-Lovely Dance", "artist": "На 100 Процентов Отмудоханная Бабуля"},
];

// Up to six tracks for what was typed, from two letters on: titles that start with it, then titles
// that hold it, then artists.
export function suggest(typed: string): Pick[] {
  const q = typed.trim().toLowerCase();
  const rank = (k: Pick) => (k.title.toLowerCase().startsWith(q) ? 0 : k.title.toLowerCase().includes(q) ? 1 : k.artist.toLowerCase().includes(q) ? 2 : 9);
  return q.length < 2 ? [] : LIBRARY.filter((k) => rank(k) < 9).sort((x, y) => rank(x) - rank(y)).slice(0, 6);
}

// The search box under the tracklist. `onPick` gets the chosen track. `search` asks the API's library;
// without it the demo's list is searched.
export default function AddTrack({ onPick, search }: { onPick: (k: Pick) => void; search?: (typed: string) => Promise<Pick[]> }) {
  const [typed, setTyped] = useState("");
  const [active, setActive] = useState(0);
  const [open, setOpen] = useState(false);
  const [fetched, setFetched] = useState<Pick[]>([]);
  useEffect(() => {
    let stale = false;
    search?.(typed).then((got) => { if (!stale) setFetched(got); }).catch(() => setFetched([]));
    return () => { stale = true; };
  }, [typed, search]);
  const found = search ? fetched : suggest(typed), listed = open && typed.trim().length >= 2;
  const pick = (k?: Pick) => { if (k) { onPick(k); setTyped(""); } };
  return (
    <form className="relative" onSubmit={(e) => { e.preventDefault(); pick(found[active]); }}>
      <input
        type="text" role="combobox" aria-expanded={listed} aria-controls="suggestions" aria-label="Queue a track" autoComplete="off"
        className="field mt-5" placeholder="Queue a track" value={typed}
        onChange={(e) => { setTyped(e.target.value); setActive(0); setOpen(true); }}
        onBlur={() => setOpen(false)}
        onKeyDown={(e) => {
          if (e.key === "Escape") setTyped("");
          if (!found.length || !["ArrowDown", "ArrowUp"].includes(e.key)) return;
          e.preventDefault();
          setActive((active + (e.key === "ArrowDown" ? 1 : found.length - 1)) % found.length);
        }}
      />
      {listed && (
        <ul id="suggestions" role="listbox" className="absolute inset-x-0 bottom-full z-10 mb-1 max-h-60 overflow-y-auto rounded-2xl border border-line bg-surface p-1.5 shadow-[0_12px_28px_rgba(0,0,0,.55)]">
          {!found.length && <li className="px-2.5 py-2 text-[13px] text-muted">No track with that name in the library</li>}
          {found.map((k, j) => (
            // mouse down, so the pick lands before the input loses focus and the list closes
            <li key={k.track_id ?? k.title} title={`${k.title}\n${k.artist}`} role="option" aria-selected={j === active} onMouseDown={(e) => { e.preventDefault(); pick(k); }}
              className="cursor-pointer rounded-xl px-2.5 py-2 hover:bg-accent/14 aria-selected:bg-accent/14">
              <b className="block truncate text-sm font-semibold">{k.title}</b>
              <span className="block truncate text-[13px] text-muted">{k.artist}</span>
            </li>
          ))}
        </ul>
      )}
    </form>
  );
}
