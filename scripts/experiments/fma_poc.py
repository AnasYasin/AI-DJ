"""
Proof of concept, 2026-11-28: sets from Free Music Archive tracks whose licence allows remixing.

    PYTHONPATH=. python scripts/experiments/fma_poc.py features     # features, embedding, BPM per track
    PYTHONPATH=. python scripts/experiments/fma_poc.py structure    # curves and segments per track
    PYTHONPATH=. python scripts/experiments/fma_poc.py dataset      # a temporary dataset beside the real one

The tracks are data/djdata/fma/tracks/fma<id>.mp3, picked in data/djdata/fma/out/picks.csv (genre tag,
licence, artist, title). Every measurement is made by the code the held sources use: `register`
(src/data/register_track.py), `one` (scripts/vm/track_structure.py), `bass_free` (src/data/profiles.py).

The temporary dataset is data/fma_poc/data/dataset/<date>/: its tracks and structure tables hold the
Free Music Archive tracks only, every other table and folder is a link to the real one. A set is made
from inside it, so the real dataset is never touched:

    cd data/fma_poc && PYTHONPATH=../.. python -m scripts.make_mix --genre techno --style auto ...
"""

import json
from multiprocessing import Pool
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path("data/djdata/fma")
WORK = Path("data/fma_poc")


def features() -> None:
    from src.data.register_track import register

    files = sorted((ROOT / "tracks").glob("*.mp3"))
    for n, path in enumerate(files, 1):
        t0 = time.time()
        try:
            row = register(path, path.stem, root=ROOT)
            note = row.get("status") or f"{row['minutes']} min, {row['bpm']} BPM"
        except Exception as e:  # a bad file must not stop the run
            note = f"failed: {type(e).__name__}: {e}"
        print(f"{n} / {len(files)}  {path.stem}  {note}  {time.time() - t0:.0f} s", flush=True)


def structure(workers: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from scripts.vm.track_structure import one

    for d in ("curves", "segments"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    jobs = [("fma", p) for p in sorted((ROOT / "tracks").glob("*.mp3"))]
    t0, failed = time.time(), 0
    with Pool(workers, maxtasksperchild=25) as pool:
        for n, (_, ref, status, seconds, downbeats) in enumerate(
            pool.imap_unordered(one, jobs), 1
        ):
            failed += status != "ok"
            print(
                f"{n} / {len(jobs)}  {ref}  {status}  {seconds} s  {downbeats}  "
                f"(failed {failed}, {time.time() - t0:.0f} s)",
                flush=True,
            )


def dataset() -> None:
    from djdata.dataset import record_key

    from src.data.dataset import latest
    from src.data.profiles import bass_free

    real = latest()
    picks = pd.read_csv(ROOT / "out" / "picks.csv")
    picks["track_id"] = [f"fma{i:06d}" for i in picks["fma_id"]]
    feats = pd.read_parquet(ROOT / "out" / "track_features.parquet").drop(columns=["corpus"])
    tracks = feats.merge(picks[["track_id", "artist", "title", "genre"]], on="track_id")
    tracks["record_key"] = [record_key(a, t) for a, t in zip(tracks["artist"], tracks["title"])]
    tracks["source"], tracks["audio"], tracks["source_ref"] = "fma", "full", tracks["track_id"]
    tracks["play_count"], tracks["dj_count"] = 0, 0
    tracks["release_year"], tracks["listeners"] = np.nan, np.nan
    columns = pd.read_parquet(real / "tracks.parquet").columns
    tracks = tracks[list(columns)]

    rows = []
    for ref in tracks["track_id"]:  # the rows `structure_table` writes for a held source
        path = ROOT / "segments" / f"{ref}.json"
        if not path.exists():
            continue
        seg = json.loads(path.read_text())
        first = {s["label"]: s["bars"] for s in reversed(seg["sections"])}
        last = {s["label"]: s["bars"] for s in seg["sections"]}
        rows.append(
            {
                "track_id": ref,
                "n_bars": seg["n_bars"],
                "bar_s": float(np.median(np.diff(seg["bars"]))),
                "intro_bars": first["intro"][1] if "intro" in first else 0,
                "first_drop_bar": first["drop"][0] if "drop" in first else np.nan,
                "outro_bars": seg["n_bars"] - last["outro"][0] if "outro" in last else 0,
                "downbeat_confidence": seg["downbeat_confidence"],
                "no_bass": bass_free("fma", ref),
            }
        )
    structure_rows = pd.DataFrame(rows)

    out = WORK / "data" / "dataset" / real.name
    out.mkdir(parents=True, exist_ok=True)
    tracks.to_parquet(out / "tracks.parquet", index=False)
    structure_rows.to_parquet(out / "structure.parquet", index=False)
    for table in real.iterdir():  # plays, seams, groups, ...: the real ones
        if not (out / table.name).exists():
            (out / table.name).symlink_to(table.resolve())
    for folder in Path("data").iterdir():  # djdata, interim, ...: the real ones
        if (
            folder.name not in ("dataset", WORK.name)
            and not (WORK / "data" / folder.name).exists()
        ):
            (WORK / "data" / folder.name).symlink_to(folder.resolve())
    if not (WORK / "models").exists():
        (WORK / "models").symlink_to(Path("models").resolve())
    print(f"wrote {out}: {len(tracks)} tracks, {len(structure_rows)} with structure")


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "structure":
        structure(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    else:
        {"features": features, "dataset": dataset}[step]()
