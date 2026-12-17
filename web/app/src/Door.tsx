import { type FormEvent, useEffect, useState } from "react";
import App from "./App";
import { call } from "./api";

// The page behind its password. The server keeps the password and checks it (src/api/app.py);
// without one it lets everybody in. Until then the page lies blurred and out of reach.
export default function Door() {
  const [open, setOpen] = useState<boolean>(); // undefined until the server has answered
  const [wrong, setWrong] = useState("");
  // only a 401 closes the page: with the server away the page itself says so
  useEffect(() => { fetch("/api/door").then((r) => setOpen(r.status !== 401), () => setOpen(true)); }, []);
  async function enter(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const field = e.currentTarget.elements.namedItem("password") as HTMLInputElement;
    try { await call("/api/door", "POST", { password: field.value }); setOpen(true); }
    catch (why) { setWrong((why as Error).message); field.select(); }
  }
  if (open === undefined) return null;
  if (open) return <App />;
  return (
    <>
      <div inert className="h-dvh overflow-hidden opacity-35 blur-xl select-none"><App /></div>
      <main className="fixed inset-0 grid place-items-center px-4">
        <form onSubmit={(e) => void enter(e)} className="arrive w-full max-w-[460px] text-center">
          <h1 className="mb-3 font-head text-[clamp(52px,8vw,96px)] leading-none tracking-[.01em] uppercase">On the list?</h1>
          <p className="mb-7 text-[17px] text-muted">Enter the password to come in.</p>
          <div className={`flex border bg-ground/80 transition-colors ${wrong ? "border-warn" : "border-muted/40 focus-within:border-ink"}`}>
            <input name="password" type="password" required autoFocus maxLength={200} autoComplete="current-password" placeholder="Password" aria-label="Password" aria-invalid={!!wrong} aria-describedby="wrong" onChange={() => setWrong("")} className="w-0 flex-1 bg-transparent px-4 py-3.5 text-[17px] outline-none! placeholder:text-muted/70" />
            <button className="cursor-pointer bg-accent px-6 font-mono text-sm font-bold text-[#0B0D0C]">Enter</button>
          </div>
          <p id="wrong" role="alert" className="mt-3 min-h-6 text-warn">{wrong}</p>
        </form>
      </main>
    </>
  );
}
