# The data pipeline, how to run it (2026-12-17)

From mix audio and track audio to a table of measured transitions. The numbers are in `docs/DATASET_STATE.md`, the
tables and the S3 layout in `docs/DATA_ARCHITECTURE.md`, the code in `djdata_package/`.

## Where the data is, and how a new VM gets it

Every file of both corpora is on S3, laid out in `docs/DATA_ARCHITECTURE.md` under "S3, what is there". No VM
exists between runs. A run starts a fresh instance (`docs/private/VM_SETUP.md`, 200 GB disk, both corpora
are about 145 GB), pulls what the run needs, and the instance is terminated after its new files are counted
on S3. The corpus roots in the configs map to the prefixes one to one:

```
aws s3 sync s3://aidj-telfy/djdata/      data/djdata/raveform/      # config.yaml      root; 63 GB with tracks, windows, embeddings
aws s3 sync s3://aidj-telfy/djdata_djs/  data/djdata/djs/           # config_djs.yaml  root; 79 GB with tracks, mixes_tmp, windows, embeddings
for s in data/djdata/djs/fred/segments/fred_*.m4a; do ln -sfn ../fred/segments/$(basename $s) data/djdata/djs/mixes_tmp/usb_$(basename $s); done
sudo swapon /swapfile                                           # or make one; locate at 16 workers was OOM-killed without it
```

The loop links all 43 segments; the 17 the corpus uses are the `usb_fred_*` rows in `out/mixes.csv`. Pull only the
subfolders a stage reads (`measure` needs `windows/` and `tracks/`, not `mixes_tmp/`) when disk is short.

Going back up: the role on the instance can write and copy on `aidj-telfy` and cannot delete, and the bucket
has no versioning, so a new run's tables and windows go to a dated prefix first, are counted against the
local folder by name and size, and only then replace the live prefix, with the previous live files moved
to one archive prefix under `archive/`. Deletes run from the laptop. The run scripts sync `out/` only;
`windows/` has to be synced by hand or S3 keeps the previous cut under the new tables.

## The stages

One config per source: `config.yaml` Raveform, `config_djs.yaml` the DJ data with Fred again. Run from the repo root. Every
stage can be stopped and run again, it skips what is done.

```bash
C=djdata_package/config_djs.yaml
PYTHONPATH=djdata_package:. python -m djdata.cli <stage> --config $C [--workers N]
```

| stage | writes | workers on 16 vCPUs |
|---|---|---|
| `tempo --all-tracks` | `tempos.csv`, BPM per track. First on a new source, `locate` needs it | 16 |
| `locate` | `plays.csv`, `presence.csv`, `mixes.csv`, every track found in its mix, its speed and mode | 14 |
| `pairs` | `seams.csv`, which track follows which, with `usable` and `reason` | 1 |
| `cut` | `cuts.csv` and `windows/`, one window per transition, checked at both ends | 16 |
| `measure` | `measures.csv`, entry and exit per band, bass swap, loop | 14 to 16 |
| `label`, `types` | `labels.csv` the moves in bars, `types.csv` the signature and the nearest recipe | 1 |
| `layers`, `layer-bands` | where tracks are stacked. DJ data only, Raveform has no full mixes | 16 |
| `voice` | `voice/<ref>.npy`, where each held track sings, a probability per second. No config. Reads `embeddings/`, no audio | 1 |
| `export-seams` | `seams_index.csv`, all of it joined | 1 |
| `ear-test --out <dir> --n 12` | clips for the ear with `MARKS.csv` | 1 |
| `export-dataset --date <date>` | `data/dataset/<date>/`, all sources joined, what the models read | 1 |

Needs `rubberband-cli`, `pyrubberband` and `pyarrow` on the machine. For Raveform its own alignment stands in for `locate` and
its windows for the cut. After the stages come the track features (`scripts/vm/run_track_features.sh`, it writes the embeddings `voice` reads), the bars and
sections (`scripts/vm/run_track_structure.sh`), `export-dataset`, and `python -m src.data.profiles` for the style tables. There is no
single command for all of it yet. Times are seconds into the mix in `plays.csv` and seconds into the window everywhere else.
Every number has its control floor beside it.

A tracklist row with `exact_time` 1 is searched only from 3 minutes before to 5 minutes after its time (Fred again's lists). Every
other row is searched in the whole mix.

**New data.** A new DJ is rows in `data/interim/tracklist.csv` plus the audio in `mixes_tmp/` and `tracks/`, named by id. A new
source is a config with its own root. Test it on a sample root of about 10 mixes first, that found the webm fault.

## Added 2026-11-13: curves and segments for every held track, and the cue table

Three files per source say where in a track a seam happens. They are built in this order.

1. `scripts/vm/track_structure.py --workers N` writes `curves/<id>.npz` and `segments/<id>.json` for every
   file under `data/djdata/<source>/tracks/`, both sources. The curves come from `curves()` in
   `scripts/experiments/seam_situation.py`. The segments come from `_segment_uncached()` in
   `src/data/audio_segmenter.py`, the mixer's segmenter, with Beat This! downbeats and the DeepRhythm BPM.
   One worker per vCPU, one thread per worker. A track with both files is skipped, so a rerun continues.
   A row per track goes to `out/track_structure_log.csv` (status, seconds, downbeat source).
2. `scripts/vm/run_track_structure.sh` is the whole VM job. It pulls `tracks/` of both sources from S3,
   runs step 1, syncs `curves/`, `segments/` and the log to S3 and stops the instance.
   `scripts/vm/watch_track_structure.sh` runs beside it in a second tmux session. It restarts the job with
   8 fewer workers when available memory drops under 8 GB, restarts it after 15 minutes without a new
   segment file, and gives up after 3 restarts.
3. `PYTHONPATH=. python scripts/experiments/seam_cues.py` on the laptop reads the newest dataset's measured
   seams and the two folders and writes `out/seam_cues.csv` per source, about 2 minutes. The columns are
   listed in `docs/DATA_ARCHITECTURE.md` under seams.parquet.
4. `djdata export-dataset --date <date>` joins `seam_cues.csv` onto the seams table by `seam_id`. The cue
   script reads seam ids from the newest dataset, so a newly measured seam gets its cue columns on the
   second export.
5. `python -m src.data.profiles` reads the newest dataset, the curves and the segments and writes
   `mixes`, `groups`, `group_types`, `dj_types`, `djs` and `structure` (parquet) into it, about 4 minutes. Run it after every export. When
   DJ data is added, measure the floors again (the comment above `FLOOR` in the module says how they were
   chosen), because more deep DJs let a floor rise.

What the machine needs beyond `docs/private/VM_SETUP.md`: `beat-this==1.1.0`, `deeprhythm==0.0.13`, `nnAudio==0.3.3`.
The segmenter falls back to librosa for BPM without a message when DeepRhythm is missing, so the driver
loads both models once before the pool and stops if either fails. Workers that download the DeepRhythm
checkpoint at the same time corrupt it (2 of 8 on 2026-11-13), which the same warm-up prevents.

The 2026-11-13 run: 12,211 tracks on one m7i.8xlarge (32 vCPU, 123 GB) in the telfy account, 26 tracks per
minute, about 8 hours, about 14 USD, 0 failed. A track takes 50 to 110 s on one core and a worker holds
about 0.9 GB, so the CPU is the limit. The numbers and checks are in `docs/DATASET_STATE.md`.

## Watch list

Memory and time
- `locate` holds about 1.5 GB per worker and 14 workers used 13 to 15 GB. One worker killed for memory breaks the pool, and every
  mix still waiting is marked failed. Read `failed` in the log after a run, then run it again. Keep a 10 GB swap file on.
- The DJ data took 14.5 h for locate and 7.1 h for measure, Raveform 10.9 h for measure (2026-09-29 and 30, 16 vCPUs). The
  placement with key lock is slower, about 72 minutes a mix on one worker.
- A pool that forks after TensorFlow is loaded hangs with no error. Use spawn. Never start a job during a pip install.

Reading the results
- `measured == 1` needs only one band to clear. Filter on the per-band separations.
- A subset run (`locate --mixes A B`) draws other control tracks, so its floors differ. Never mix its rows with a full run's.
- Few mixes give thin floors. Check `control_n` and the `*_floor_trusted` columns.
- "Weak" presence is chance level. It never makes a stack and is never read per band.
- A looped outgoing track reads as `unmeasured` (6 of 70 on the sample). A measure that follows loops is the next improvement.
- A track under 135 s can never be "confident".
- Tempo above 150 BPM is mostly wrong without an annotation, the librosa hint reads half or two thirds.
- Fred again's windows fail the cut check more often, because he plays two tracks at once.

Files and S3
- `aws s3 sync` follows links. Use `--no-follow-symlinks`, or Fred's `tracks` link uploads 31 GB again.
- A new run writes the old table names. Copy the old tables to a dated folder and count them first.
- The laptop's connection drops long uploads. Move anything large through S3.
- A run script that must leave the VM on must not end in `shutdown`.
