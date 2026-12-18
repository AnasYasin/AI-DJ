"""Stems of the held tracks: vocals, drums, bass and other, one FLAC each.

    python -m src.features.stems                      every held track on this machine
    python -m src.features.stems --source old --limit 10
    python -m src.features.stems --per-genre 10       the 10 most played tracks of each genre

Each track is split once with Demucs (htdemucs) into data/djdata/<source>/stems/<source_ref>/,
beside the track's curves and segments. A track whose folder is there is skipped, so the run can be
stopped and started again. Measured 2026-12-15 on the laptop CPU (4 threads): a track takes half
its own length, 1.9 GB of memory at the peak, and its stems are 18 MB per minute of music.

ponytail: one process, CPU. The whole library (12,211 tracks) is a GPU job with the stems on S3.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from src.data.track_fetcher import HELD

log = logging.getLogger(__name__)

STEMS = ("vocals", "drums", "bass", "other")
MIN_FREE_GB = 10.0  # the run stops before the disk is full
AUDIO = {".webm", ".m4a", ".mp3", ".opus", ".flac", ".wav", ".ogg"}


def stems_dir(source: str, source_ref: str, root: Path = Path("data/djdata")) -> Path:
    return root / source / "stems" / source_ref


def stem_paths(source: str, source_ref: str, root: Path = Path("data/djdata")) -> dict | None:
    """{stem: path} of a track that has been split, else None."""
    d = stems_dir(source, source_ref, root)
    return {s: d / f"{s}.flac" for s in STEMS} if d.is_dir() else None


def split(path: Path, out: Path, model=None) -> float:
    """Write the four stems of `path` into `out`. Returns the seconds the model took."""
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    import soundfile as sf
    import torch

    model = model or get_model("htdemucs")
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(model.samplerate),
         "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout  # fmt: skip
    y = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy())
    ref = y.mean(0)  # the model is trained on audio scaled this way
    t0 = time.time()
    with torch.no_grad():
        parts = apply_model(model, ((y - ref.mean()) / ref.std())[None], split=True)[0]
    took = time.time() - t0
    parts = parts * ref.std() + ref.mean()
    tmp = out.with_name(out.name + ".part")  # a stopped run leaves no half-written folder behind
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for name, x in zip(model.sources, parts):
        sf.write(tmp / f"{name}.flac", x.T.numpy(), model.samplerate)
    tmp.rename(out)
    return took


def todo(sources: list[str], only: set[str] | None = None) -> list[tuple[str, Path]]:
    """(source, file) of every held track on this machine that has no stems yet."""
    out = []
    for s in sources:
        folder = HELD[s][0]
        for p in sorted(folder.glob("*")) if folder.is_dir() else []:
            if p.suffix in AUDIO and (only is None or p.stem in only):
                if not stems_dir(s, p.stem).is_dir():
                    out.append((s, p))
    return out


def most_played(n: int, sources: list[str]) -> set[str]:
    """source_ref of the `n` most played tracks of each genre whose audio is on this machine."""
    from src.data.dataset import load_tracks

    here = {p.stem for s in sources if HELD[s][0].is_dir() for p in HELD[s][0].glob("*")}
    t = load_tracks(audio="full", columns=["source_ref", "genre", "play_count", "audio"])
    t = t[t["source_ref"].isin(here)].sort_values("play_count", ascending=False, kind="stable")
    return set(t.groupby("genre").head(n)["source_ref"])


def run(jobs: list[tuple[str, Path]], splitter=split, free_gb=None) -> int:
    """Split `jobs` in order. Stops when the disk has under `MIN_FREE_GB` left. Returns the count."""
    free_gb = free_gb or (lambda: shutil.disk_usage("data").free / 1e9)
    model, done, t0 = None, 0, time.time()
    for source, path in jobs:
        if free_gb() < MIN_FREE_GB:
            log.warning("stopped: under %.0f GB free, %d tracks done", MIN_FREE_GB, done)
            break
        if splitter is split and model is None:
            from demucs.pretrained import get_model

            model = get_model("htdemucs")
            model.eval()
        try:
            took = splitter(path, stems_dir(source, path.stem), model)
        except Exception as e:  # a bad file must not stop the run
            log.warning("%s failed: %s", path.name, e)
            continue
        done += 1
        log.info("%d / %d  %s  %.0f s  (%.1f h so far)", done, len(jobs), path.stem, took, (time.time() - t0) / 3600)  # fmt: skip
    return done


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", nargs="+", choices=list(HELD), default=list(HELD))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--only", nargs="+", default=None, help="source_ref of the tracks to split")
    p.add_argument("--per-genre", type=int, default=None, help="the N most played of each genre")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    only = set(a.only) if a.only else most_played(a.per_genre, a.source) if a.per_genre else None
    jobs = todo(a.source, only)[: a.limit]
    log.info("%d tracks to split", len(jobs))
    run(jobs)
