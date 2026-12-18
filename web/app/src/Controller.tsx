import { useEffect, useRef } from "react";
import { draw, mount } from "./controller";
import type { SetFile } from "./set";

// The set's clock. The loop below is the only thing that moves it while a set plays.
export interface Clock {
  t: number;
  playing: boolean;
  source?: () => number; // the audio's clock, when the set has sound
}
const SPEED = Number(new URLSearchParams(location.search).get("speed")) || 1; // ?speed=8 to watch the set faster

// Draws the controller once and moves it every frame. React never redraws it.
export default function Controller({ set, clock, onFrame }: { set: SetFile; clock: Clock; onFrame: (t: number) => void }) {
  const stage = useRef<HTMLDivElement>(null);
  const tick = useRef(onFrame);
  tick.current = onFrame;
  const shown = useRef(set); // a set that grows while it plays is drawn without mounting again
  shown.current = set;
  useEffect(() => {
    mount(stage.current!);
    let last = 0, raf = 0;
    const frame = (ms: number) => {
      const dt = Math.min(0.1, (ms - last) / 1000);
      last = ms;
      if (clock.source) clock.t = clock.source();
      else if (clock.playing) clock.t = Math.min(clock.t + dt * SPEED, shown.current.duration_s);
      draw(shown.current, clock.t); // an empty set draws two empty decks at rest
      tick.current(clock.t);
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [clock]);
  return <div id="stage" ref={stage} />;
}
