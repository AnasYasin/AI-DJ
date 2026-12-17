"""Where each held track sings: one line per track, a voice probability per second.

    python -m src.features.voice                      every track whose effnet vectors are here

The line comes from Essentia's `voice_instrumental-discogs-effnet-1` head, run over the per-second
effnet vectors the feature stage already saved (data/djdata/<source>/embeddings/<ref>.npy, one
vector per 0.992 s). No audio is read. It is written to data/djdata/<source>/voice/<ref>.npy as
percent, uint8. The head is 0.5 MB, from
https://essentia.upf.edu/models/classification-heads/voice_instrumental/ into models/essentia/.

Measured 2026-12-15 against the Demucs vocal stem, 45 s from each of 35 tracks: AUC 0.80 to 0.82
over all, house 0.94, tech house 0.87 to 0.91, techno 0.72 to 0.75, drum and bass 0.39 to 0.56.
So it is a hint, strongest where tracks sing most (docs/TODO.md, item 5).
"""

from __future__ import annotations

from functools import lru_cache
import logging
from pathlib import Path

import numpy as np

from src.data.track_fetcher import HELD

log = logging.getLogger(__name__)

HEAD = Path("models/essentia/voice_instrumental-discogs-effnet-1.pb")
HOP_S = 62 * 256 / 16000  # seconds between two effnet vectors: 62 frames of 256 samples at 16 kHz


def voice_dir(source: str) -> Path:
    return HELD[source][0].parent / "voice"


@lru_cache(maxsize=4096)
def voice_line(ref: str) -> np.ndarray | None:
    """Voice probability, 0 to 1, per `HOP_S` of the track with file stem `ref` (its source_ref
    or its track id). None when the track has no line yet."""
    for name in (ref, _refs().get(ref)):  # a fetched file is named by track id, not by its ref
        for source in HELD if name else ():
            p = voice_dir(source) / f"{name}.npy"
            if p.is_file():
                return np.load(p).astype(np.float32) / 100.0
    return None


@lru_cache(maxsize=1)
def _refs() -> dict:
    """track id -> source_ref, for the tracks where the two differ."""
    from src.data.dataset import load_tracks

    t = load_tracks(columns=["track_id", "source_ref"])
    return dict(t[t["track_id"] != t["source_ref"]].itertuples(index=False, name=None))


def run(sources: list[str]) -> int:
    """Write the line of every track that has vectors and no line. Returns how many were written."""
    import essentia.standard as es

    head = es.TensorflowPredict2D(
        graphFilename=str(HEAD), input="model/Placeholder", output="model/Softmax"
    )
    done = 0
    for source in sources:
        out = voice_dir(source)
        out.mkdir(parents=True, exist_ok=True)
        for e in sorted((HELD[source][0].parent / "embeddings").glob("*.npy")):
            if (out / e.name).exists():
                continue
            p = np.asarray(head(np.load(e).astype(np.float32)))[
                :, 1
            ]  # classes: instrumental, voice
            np.save(out / e.name, np.round(p * 100).astype(np.uint8))
            done += 1
    return done


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    log.info("%d voice lines written", run(list(HELD)))
