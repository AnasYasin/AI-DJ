# START_HERE.md, "State in one paragraph", 2026-09-30 to 2026-10-14

Moved whole from `START_HERE.md` on 2026-12-08. It is the run history of the two seam corpora, the VM runs
and the dataset layer; the detail is in `DATASET_STATE.md`, `DATA_PIPELINE.md` and `DATA_ARCHITECTURE.md`.

## State in one paragraph (2026-09-30)

Both seam runs are done. The DJ profiling run: 285 mixes, 3,365 seams, 2,459 cut, measured and
labelled, layer tables for the stacking DJs (`DATASET_STATE.md` 2026-09-29). The Raveform run: 5,060
seams cut, measured, tempo'd and labelled, 4,639 with both records clear (`DATASET_STATE.md`
2026-09-30, which also has the webm start fix it needed). `DATA_PIPELINE.md` has how each runs. The
tables are on the laptop in `data/djdata/djs/out/` and `data/djdata/raveform/out/` and on
S3 at `s3://aidj-telfy/djdata_djs/out/` and `s3://aidj-telfy/djdata/out/`. The old untracked `scripts/diag`
code is deleted and archived on S3. Raveform's tempos were checked against its beat annotations on
2026-10-07 and 1,056 seams relabelled (`DATASET_STATE.md`). Track features and embeddings for both seam
corpora are extracted from the full tracks (2026-10-07, 12,211 tracks, `data/djdata/<corpus>/out/
track_features.parquet` and `embeddings/`, laptop and S3; plan, checks and numbers in
`EMBEDDINGS.md`); every track has a measured BPM except 146 that stay null. How the old and the new
data are used from here is the top section of `DATASET_STATE.md`, with the data layout as an open
proposal. The Raveform `dj` column held dates until 2026-10-08 and is fixed. 2026-10-09: the DJ corpus placement
was wrong on key-locked records and is fixed (`DATASET_STATE.md` 2026-10-08/09); the seam reader was tested on
mixer renders; the nine type names are gone, replaced by measured moves plus a signature and the nearest mixer
recipe (`djdata types`). Both corpora were re-run on the VM with the new placement and types (2026-10-09 to 11; the run was OOM-killed twice
and finished at 20:38 German time on 2026-10-11, how in the memory note `vm-run-restart-2026-10-10`): DJ corpus 2,617 seams
measured and typed, 21 windows over 50 minutes left out as not transitions (`data/djdata/djs/out/measure_big_windows_2026-10-11.csv`),
Raveform 5,060. The tables are on the laptop and S3; the run before the fix is in `s3://aidj-telfy/archive/2026-10-09_old_placement/`. There is no VM: `aidj-data` is terminated, every file is on S3 (`DATA_ARCHITECTURE.md`, "S3, what is there"), and the next one is set up from `djdata_package/VM_SETUP.md` and pulls the corpora from S3. Current work: the
DJ data report notebook (`DJ_DATA_REPORT.md`, read its "State, 2026-10-13" section first): rebuilt on 2026-10-13 around
eight findings, chapters 1 to 7 drafted, the appendix not written; two enrichment passes (Spotify release years, Last.fm
listeners) fill two charts in the background; training decisions wait for the analysis. `SYSTEM_OVERVIEW.md` holds the
system as it runs today. The pick-up (verify the tables, choose the cast of famous DJs that runs through every
chapter, which charts go and which come, every remaining plot, the DJ music library for the website) is the last section of
`DJ_DATA_REPORT.md`, "PENDING, waiting on the VM run". Read it before touching the notebook. 2026-10-13: the dataset layer is
built (`DATA_ARCHITECTURE.md`): `djdata export-dataset` writes `data/dataset/<date>/`, every model and the planner read it
through `src/data/dataset.py`, ChromaDB and `split_mixes.csv` are gone, 1.4 GB of superseded files sit in `data/archive/2026-10-14/`. After a VM start, `sudo swapon /swapfile`. Never call the
old dataset "the catalog". Raveform's tier 1 and tier 2 are one dataset; the split was run order only.

