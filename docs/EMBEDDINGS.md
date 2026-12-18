# Track features and embeddings (2026-12-17)

What is measured per track, how, and the tests that decided it.

## What is used

- **Embedding.** discogs-effnet, frozen, 1,280 numbers per second of audio. The table holds the whole-track average, S3
  the per-second vectors (11.5 GB). It beat MERT, MuQ and CLAP on 200 tracks.
- **Tempo.** The mixer's kick autocorrelation (`_measure_tempo`). Any other tempo is only a hint for it.
- **Key.** essentia `edma` through `normalise_key()`. The root is right on about three of four tracks, major or minor is not
  reliable in any detector.
- **Loudness, energy, onset.** LUFS, RMS average, raw onset (see the onset gotcha in `CLAUDE.md`).
- Code `src/features/track_features.py`, table `data/djdata/<source>/out/track_features.parquet`.

The run covered 12,211 tracks in 5 hours on 16 vCPUs at 6 processes, 0 failed. 12,065 have a BPM, 138 Raveform tracks are
uncertain and 8 have no steady kick. No GPU is needed, 4.8 s per track in one process. The pool must be spawn. Forked
workers hang on the first model call.

## Which part of a track predicts the pair, 2026-10-07

500 measured transitions, 977 tracks, plain cosine, no training. The standard error of the AUC is about 0.02.

```
span          AUC vs same-genre   AUC vs other-genre   cos pair   cos same-genre random   cos other-genre random
whole track        0.665               0.869              0.843          0.788                  0.614
played span        0.657               0.860              0.837          0.778                  0.628
seam edge 32 bars  0.655               0.840              0.795          0.737                  0.575
preview 30 s       0.609               0.774              0.753          0.694                  0.557

preview against full track, same track, 977 tracks
  cosine distance median 0.053, p90 0.248; random other track median 0.384
  share of tracks whose own preview is farther than the random median: 5.7 %
```

- The whole track is the best span. The part played and the bars at the transition are within noise of it.
- Full audio gives more than a preview (0.665 against 0.609). The audio was the limit and not the model on top.
- A preview sits close to its own full track, so old and new tracks share one space.

## How good the old previews' features are, 2026-10-07

200 old tracks fetched in full and checked by fingerprint, 150 found.

```
BPM, old against the mixer's tempo on the full track, n = 150
  within 2 %  81.3 %      melodic house 93, tech house 88, trance 87, techno 86, afro house 73, drum and bass 47
  drum and bass: the old value sits at 84 to 87 (half of about 174) while the new value sits at 107 to
  139, the two-thirds lag the librosa hint produces above 150 BPM; neither side is right there, and
  without an annotation the full-track reference cannot be fixed for these tracks
key, old against full track: same key 69.3 %, same root 81.3 %
continuous features, median |old - new| against the spread (std) of the full-track values
  loudness_lufs      1.13 dB   spread 2.40    ratio 0.47   rank correlation 0.62
  energy_mean        0.052     spread 0.067   ratio 0.77   0.57
  onset_strength     0.234     spread 0.333   ratio 0.70   0.62
  spectral_centroid  605 Hz    spread 368     ratio 1.64   0.69
  mfcc_0 to 12       rank correlation 0.43 to 0.68
```

A preview value is a noisy reading of the track. A quarter of the old tracks could not be fetched and verified at all.
Script `scripts/features/old_sample_compare.py`, data `data/interim/old_sample_full/`.
