// The API (src/api/app.py): a set that is rendered while it plays.
import type { SetFile } from "./set";

export interface Segment {
  k: number;
  start_s: number;
  end_s: number;
  url: string;
  until_s: number; // play up to here, and repeat the bars before it while what follows is not there
  at_s: number; // where its transition starts
  bar_s: number;
  last: boolean; // the set ends with it
}
export interface Planned {
  n: number;
  track_id: string;
  artist: string;
  title: string;
  bpm: number;
  key: string;
  queued: boolean;
  new: boolean; // a change brought it into the set
  asked: boolean; // a change the listener asked for starts with it
}
export interface State {
  id: string;
  v: number;
  heard_s: number; // where its listener was
  status: "planning" | "rendering" | "done" | "error";
  note: string;
  fixed: number; // the tracks that keep their place: a pick or a move comes after them
  total_s: number; // the whole set, rendered or not
  tracks: Planned[];
  segments: Segment[];
  set?: SetFile | null; // left out when nothing changed since version `v`
}
export interface Message {
  role: "user" | "assistant";
  content: string;
}

// The body of an answer, or an error that carries what the server said.
export async function call<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const r = await fetch(path, { method, headers: body ? { "content-type": "application/json" } : undefined, body: body ? JSON.stringify(body) : undefined })
    .catch(() => { throw new Error("Could not reach the DJ. Check your connection."); });
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? "Something went wrong. Try again.");
  return r.json();
}
