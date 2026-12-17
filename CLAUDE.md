# AI DJ — Claude Context

## Where things are documented

START_HERE.md is the index. It gives the basic state of the project and points to the md file for
each kind of work: the data files for data work, docs/SYSTEM_OVERVIEW.md and docs/PLAN.md for the mixer and planner,
and any new file for new work, for example model fine-tuning or retraining, which gets its own md
linked from START_HERE.md. Read START_HERE.md first, then the file it points to for the work at hand.
Detail lives in the specific file, never in START_HERE.md.

## Logging work

Whatever the session works on gets recorded in the md file for that area, dated, with the numbers
and how they were obtained. A new area gets a new md and a line in START_HERE.md. The plan in
docs/PLAN.md is Anas's and is not rewritten; a dated status paragraph under the relevant section is fine.
Ask before touching any md file, saying what will be added or removed.

## Keep the md files lean

An md file is read into context at the start of work, so stale notes cost context and mislead.
When a section is superseded, first move what still matters into the current text, then delete it.
No archive files (Anas, 2026-12-17), the git history keeps old versions. Keep history only where it
stops a mistake being repeated, for example a closed list of what was tried and failed. Numbers stay
with how they were obtained. Ask before deleting.

## Memory notes for the next session

Memory is how the next session knows what this one learned. Write a note whenever something is
settled that the code and the docs do not carry, and always when Anas says "save the session".
Each note is one fact, dated, in the memory folder, with a line in MEMORY.md. What goes in:

- What was tried, what worked and how, and what did not work and why, so it is not tried again.
- Decisions Anas made and the reason he gave.
- What is running or pending, where its output lands, and what to do with it when it finishes.
- What to check first next time: rows to inspect, numbers to compare, limits to keep in mind.
- Pitfalls hit this session, in the tools, the machine, the network or the data.
- Pointers: which md file holds the detail, which folder holds the clips or the tables.

Not what the repo already records. If it is in the code, the git history or an md file, point to it.

## When Anas says "save the session"

He will continue in a new session. In order, reporting each step:

1. Update the md file for the area worked on, and the pointer or status line in START_HERE.md if the
   state changed. Ask first, saying what will be added or removed.
2. Write the memory notes as above, and update MEMORY.md.
3. Say what is still running, what is uncommitted, and whether the VM is stopped.

Natural-language prompt → a real, beat-matched, stereo DJ mix.
Architecture diagrams: `docs/architecture/ai-dj-component-map.html`.

## Environment
`conda activate aidj` (Python 3.10). EC2 for GPU feature extraction (g4dn/g5.xlarge, T4).

## One command
```bash
python -m scripts.make_mix --genre techno --bpm 134 142 --curve peak \
    --n 6 --minutes 15 --min-energy-pct 65 --compat-weight 5 --out mix.flac
```
plan → fetch + verify → replan around unfetchable tracks → render. Stages are also usable alone:
`predict_model` (--json plan.json) → `track_fetcher` (--plan) → `audio_mixer` (--plan --tracks-dir).

In the style of real DJs (2026-11-25, design, ear findings and what is open in `docs/TRANSITION_EXPERIMENTS.md`,
"The design that follows"):
```bash
python -m scripts.make_mix --dj "fred again" --n 6 --out mix.flac                    # his tracks, his style
python -m scripts.make_mix --genre house --style auto --energy 0.9 --n 6 --out mix.flac   # the genre's groups
python -m scripts.make_mix --genre techno --style blend cut --n 8 --out mix.flac     # two groups by weight
```
From a sentence (2026-12-08, `docs/REQUEST_PARSER.md`): `python -m scripts.make_mix --prompt "a techno mix for a party" --out mix.flac`.
An LLM (Sonnet 5.5) fills genre, DJs, energy, shape, transitions, tempo and length in words, asks at most two
questions, and `resolve` turns the words into the arguments above from the group table.

The web app (`docs/WEB_APP.md`): `uvicorn src.api.app:app --port 8000`, and `npm run dev` in `web/app` while working on the page.
A restart of the server ends every playing set, so ask first.

## Rules for the code

- `--dj`, `--style` or `--group` switch the **planned path** on. The web app always uses it. Without them the legacy planner
  and mixer run as before.
- **Design changes go beside the legacy code, behind the plan flag, never by editing it** (Anas, 2026-11-25). Legacy lines are
  marked `LEGACY` in `audio_mixer.py` and a test guards the split. After a change to shared mixer code, compare a legacy
  render sample by sample with `data/external/ear_test/system_2026-11-18/rules_techno.flac`.
- Efficiency work never lowers the sound quality.
- The look of the page's controller does not change.
- **Before every push, run `make ci-clean`** and push only when it passes. It runs CI in a clean copy of the last commit,
  without the dataset and caches that hid ten failures on 2026-12-17. A red CI on GitHub is not acceptable (Anas, 2026-12-17).

## What exists

| part | where |
|---|---|
| request and chat | `src/intent/request.py`, `live.py` |
| style and set plan, planner, pair model | `src/models/set_plan.py`, `predict_model.py`, `pair_model.py` |
| changing a running set, placing gimmicks | `src/models/replan.py`, `gimmick_plan.py` |
| fetcher | `src/data/track_fetcher.py` |
| segmenter, mixer, transitions by channel | `src/data/audio_segmenter.py`, `src/audio/audio_mixer.py`, `channels.py` |
| live rendering, API, page | `src/audio/segments.py`, `src/api/app.py`, `web/app/` |
| deployment | `deploy/README.md`, `.github/workflows/ci.yml`, `Dockerfile.api` |

Not built: a critic for transitions, a tempo ramp, vocals over another track, learned cue points.

## Key data files
- `data/dataset/<date>/` — what every model and the planner read: `tracks`, `plays`, `seams`,
  `layers` parquet, every row with `source` (old, raveform, djs), tracks with `audio` (preview, full),
  `split` on plays and seams (train | validation, by whole DJ, 56 validation DJs since the 2026-11-18 export, 58 before). Built by `djdata export-dataset --date <date>` from
  the three sources; read only through `src/data/dataset.py` (`load_tracks`, `load_plays`, ...).
  Layout, ids and rules: `docs/DATA_ARCHITECTURE.md`. `python -m src.data.profiles` adds six profile tables to the
  newest folder: `mixes` (what kind of set), `groups` (15 style groups of DJs per genre), `group_types` and
  `dj_types` (per transition type its share, how it is done, the track that goes there), `djs` (a DJ's own
  tempo, energy and bass-free limits) and `structure` (bars, sections, grid confidence and bass-free share
  per held track). Loaders `load_mixes`, `load_groups`, `load_group_types`, `load_dj_types`, `load_djs`,
  `load_structure`. The planner reads them when a style is asked for.
- `data/processed/tracklist_clean.csv`, `features.parquet` — the old source's tables (2,852 mixes,
  28,460 tracks from 30 s previews: `embedding`[1280 discogs-effnet], bpm, key, energy_mean,
  loudness_lufs, onset_strength (RAW — see below), mfcc_0..12).
- `data/djdata/<source>/out/` — the measured sources' tables (`docs/DATA_PIPELINE.md`).
- `data/djdata/<source>/curves/` and `segments/` hold one file per held track (12,211, measured 2026-11-13),
  which are level curves on a 0.25 s grid and the segmenter's bars, sections and downbeats. `out/seam_cues.csv` says where
  in each track a measured seam happens, and the dataset from 2026-11-14 on carries it as 37 seam columns
  (`b_in_bar`, `a_bars_left`, sections, levels). Columns in `docs/DATA_ARCHITECTURE.md`, limits in `docs/DATASET_STATE.md`.
- `data/raw/previews/` — 28,460 × 30 s iTunes m4a. Ground truth for fetch verification.
- `data/interim/segments/` — segment JSON cache, keyed on path+size+mtime (20.1 s cold → 0 s warm)
- `models/` — pair_model.pt, the planner's one learned score (gitignored; `python -m src.models.pair_model` rebuilds it in about 6 h)

## Models

One learned score, the **pair model** (`src/models/pair_model.py`): how well track B follows track A, given the set so far. On
58 validation DJs never seen, AUC 0.876 and the true next track in the top 10 of 100 on 0.649 of pairs. It is only valid
among tracks of the same genre within 5 % BPM, so that limit is part of the model. Shape, training and everything tried
are in `docs/PAIRING_EXPERIMENTS.md`. The embedding is discogs-effnet, frozen. BPM from the mixer's kick measure, key from
essentia `edma`.

## Feature extraction (split GPU/CPU, both resumable)
```bash
python src/features/build_features.py --mode discogs-only   # EC2 GPU → embeddings.parquet
python src/features/build_features.py --mode librosa-only   # local CPU → features.parquet
```

## GOTCHA — onset is on two scales
`build_features` stores librosa's **raw** mean onset_strength (catalog range 1.1–2.5). Every threshold
is written for the **normalised** scale `raw / ONSET_SCALE` (5.0), where the catalog runs 0.22–0.51 and
`ONSET_HIGH_MIN = 0.35` sits near the median. `normalise_onset()` in `transition_labeler.py` is the one
definition — call it before comparing, always. Comparing raw against 0.35 passes for 100% of tracks.

Rule constants live in `transition_labeler.py` and are **imported** by the mixer, not copied.
Duplicating them is how the scales drifted apart.

## More gotchas (details in `docs/SYSTEM_OVERVIEW.md`)

- **The beat grid cannot give a tempo.** It is rounded to 23 ms, so 134, 135 and 137 BPM all read 136.05. Tempo is measured from
  the audio (`_measure_tempo`).
- **essentia names flats** (Eb, Ab, Bb). `normalise_key()` in `transition_labeler.py` is the one definition.
- **The plan has two energy fields.** The mixer needs `energy_target01`. `target_energy` is for display, and passing it flattens
  the curve without an error.
- Keep `SEAM_METHOD = "xcorr"`. The grid method measured better and Anas heard it as worse.
- Audio is stereo, `(samples, channels)`, time on axis 0. Analysis runs on the mono sum.
- The genre is "drum and bass" in the data and "drum and base" in the mixer, a bug still open (`docs/TODO.md`).
- `yt-dlp` must stay current or every download returns HTTP 403.

## Services
MLflow :5000 · Airflow :8080 (airflow/airflow) · W&B · S3 `aidj-telfy` (us-east-1, account telfy, use `AWS_PROFILE=telfy`; moved from `aidj-1` in the old AWS account on 2026-11-12; the old ai-dj-data bucket was deleted 2026-09-12)

## Notes
- `starting_time` rolls over hourly: if time_B < time_A → gap = (60−time_A)+time_B; skip pairs > 15 min
- `tests/conftest.py` — `tmp_audio_file` fixture (sine wave WAV). About 400 tests in tests/ (10 opt-in by marker, among them the two live LLM golden sets, `-m api`), 115 in djdata_package/tests/.
- `test_stretch_uses_the_r3_engine` fails on the laptop only: `data/interim/stretch/` holds a cached stretch of the test's own input, so `_stretch` returns it and never calls the mocked rubberband. CI has no cache. Checked 2026-09-28.
- S3 sync: `aws s3 sync data/processed/ s3://aidj-telfy/processed/`; the dataset and the archive go to `s3://aidj-telfy/dataset/<date>/` and `archive/<date>/`
