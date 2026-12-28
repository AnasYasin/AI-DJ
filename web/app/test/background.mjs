// A hidden page tells the server where the music is:  node test/background.mjs  (in web/app)
// Builds the page, serves it with a stand-in for the API (no model, no mixer), plays a set in headless
// Chrome, then hides the page the way a browser does: no more frames, `document.hidden`. The music goes
// on, so the position the page sends must go on too. On 2026-12-27 it stood still while the music
// played, the server rendered nothing more, and the set ran out of audio 9 minutes later.
import { execSync, spawn } from "node:child_process";
import { mkdtempSync, readFileSync, existsSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join } from "node:path";

const dir = new URL("..", import.meta.url).pathname, ID = "testset00000", sent = [];
execSync("npm run build --silent", { cwd: dir, stdio: "inherit" });

// 30 s of a quiet tone, the length of one slice the page downloads
const n = 8000 * 30, wav = Buffer.alloc(44 + 2 * n);
wav.write("RIFF", 0); wav.writeUInt32LE(36 + 2 * n, 4); wav.write("WAVEfmt ", 8); wav.writeUInt32LE(16, 16);
wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22); wav.writeUInt32LE(8000, 24); wav.writeUInt32LE(16000, 28);
wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write("data", 36); wav.writeUInt32LE(2 * n, 40);
for (let i = 0; i < n; i++) wav.writeInt16LE(Math.round(800 * Math.sin((2 * Math.PI * 220 * i) / 8000)), 44 + 2 * i);

const segment = { k: 0, start_s: 0, end_s: 600, until_s: 600, at_s: 590, bar_s: 1.875, last: true, url: `/api/sets/${ID}/audio/0/solo` };
const state = { id: ID, v: 1, heard_s: 0, status: "done", note: "", summary: "", fixed: 1, total_s: 600, tracks: [], segments: [segment], set: null };
const types = { ".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".svg": "image/svg+xml" };
const server = createServer((q, r) => {
  const url = new URL(q.url, "http://x"), json = (o) => { r.setHeader("content-type", "application/json"); r.end(JSON.stringify(o)); };
  if (url.pathname === `/api/sets/${ID}`) {
    if (url.searchParams.has("t")) sent.push(+url.searchParams.get("t"));
    return json(state);
  }
  if (url.pathname.startsWith(`/api/sets/${ID}/audio/`)) { r.setHeader("content-type", "audio/wav"); return r.end(wav); }
  if (url.pathname.startsWith("/api/")) return json({});
  const file = join(dir, "dist", url.pathname === "/" ? "index.html" : url.pathname);
  if (!existsSync(file)) { r.statusCode = 404; return r.end(); }
  r.setHeader("content-type", types[extname(file)] ?? "application/octet-stream");
  r.end(readFileSync(file));
}).listen(0);
const port = server.address().port;

const profile = mkdtempSync(join(tmpdir(), "aidj-chrome-"));
const chrome = spawn("google-chrome", ["--headless=new", "--no-sandbox", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--autoplay-policy=no-user-gesture-required", `http://localhost:${port}/?set=${ID}`], { stdio: "ignore" });
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
async function until(what, ok, s = 30) {
  for (let i = 0; i < s * 4; i++) { if (await ok()) return; await sleep(250); }
  throw new Error(`timed out: ${what}`);
}
let failed = true;
try {
  const active = join(profile, "DevToolsActivePort");
  await until("Chrome", () => existsSync(active) && readFileSync(active, "utf8").includes("\n"));
  const debug = readFileSync(active, "utf8").split("\n")[0];
  let page;
  await until("the page", async () => (page = (await (await fetch(`http://127.0.0.1:${debug}/json/list`)).json()).find((t) => t.type === "page")));
  const ws = new WebSocket(page.webSocketDebuggerUrl), waiting = new Map();
  let next = 0;
  ws.onmessage = (e) => { const m = JSON.parse(e.data); waiting.get(m.id)?.(m.result); };
  await new Promise((ok) => (ws.onopen = ok));
  const run = (expression) => new Promise((ok) => {
    const id = ++next; waiting.set(id, (res) => ok(res?.result?.value));
    ws.send(JSON.stringify({ id, method: "Runtime.evaluate", params: { expression, returnByValue: true } }));
  });

  await until("the Play button", () => run(`!!document.querySelector('button[aria-label=Play]')`));
  await run(`document.querySelector('button[aria-label=Play]').click()`);
  await until("the music to play", () => Math.max(0, ...sent) >= 3);
  // hidden: the browser stops drawing frames, timers and the audio go on
  await run(`Object.defineProperty(document, "hidden", { configurable: true, get: () => true }); window.requestAnimationFrame = () => 0; 1`);
  await sleep(1500);
  const hid = sent.at(-1);
  await sleep(10000);
  const later = sent.at(-1), moved = later - hid;
  failed = moved < 8;
  console.log(JSON.stringify({ at_hiding_s: hid, ten_seconds_later_s: later, moved_s: +moved.toFixed(1) }));
  console.log(failed ? "BACKGROUND CHECK FAILED: the position stood still while the page was hidden" : "background check passed");
} finally {
  chrome.kill(); server.close();
}
process.exit(failed ? 1 : 0);
