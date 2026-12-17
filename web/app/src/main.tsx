import { createRoot } from "react-dom/client";
import App from "./App";
import Door from "./Door";
import "./index.css";
import { type SetFile, VERSION } from "./set";

// The set comes from the mixer's set file. A file of another version is not drawn at all:
// its lanes or moments may mean something else.
const root = createRoot(document.getElementById("root")!);
const stop = (why: string) => root.render(<p className="p-8 font-mono text-sm">{why}</p>);

// The page talks to the API. With ?t= or ?test it is the demo: one set file from /set.json, no sound.
const query = new URLSearchParams(location.search);
if (!query.has("t") && !query.has("test")) root.render(<Door />);
else fetch("/set.json")
  .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`set.json: HTTP ${r.status}`))))
  .then(async (set: SetFile) => {
    if (set.version !== VERSION) return stop(`set.json is version ${set.version}, this page reads version ${VERSION}. Build it again with src/audio/set_file.py.`);
    if (query.has("test")) return (await import("./harness")).run(set);
    root.render(<App demo={set} />);
  })
  .catch((e) => stop(`Could not load the set: ${e.message}`));
