# AI-DJ, start here (2026-12-17)

A sentence turns into a real, beat-matched DJ mix in the style of real DJs. A web page plays it while it is rendered.
This file is only an index. Read it, then read the file for the work at hand in full.

## Where to look

| you want | read |
|---|---|
| what to build next, the deployment first | **`docs/TODO.md`** |
| the ten-step plan and how far each step is | **`docs/PLAN.md`** (Anas's file) |
| how the system works, from sentence to sound, with the constants | **`docs/SYSTEM_OVERVIEW.md`** |
| the web app: server, live rendering, page, set file, gimmicks | **`docs/WEB_APP.md`** |
| the deployment: pipeline, server, how to go back to an older version | **`deploy/README.md`** |
| the AI that reads a request, and the chat while a set plays | **`docs/REQUEST_PARSER.md`** |
| **experiments:** which track follows which, every model tried | **`docs/PAIRING_EXPERIMENTS.md`** |
| **experiments:** how DJs mix, the style groups, what Anas heard | **`docs/TRANSITION_EXPERIMENTS.md`** |
| **experiments:** embeddings, previews against full audio | **`docs/EMBEDDINGS.md`** |
| the state of the data, what is closed and must not be tried again | **`docs/DATASET_STATE.md`** |
| the tables, ids, loaders and the S3 layout | **`docs/DATA_ARCHITECTURE.md`** |
| how to run the data pipeline | **`docs/DATA_PIPELINE.md`**, the package in `djdata_package/README.md` |
| Fred again's data | **`docs/FRED_AGAIN_SETS.md`** |
| the DJ data report notebook | **`docs/DJ_DATA_REPORT.md`** |
| music a public demo may play | **`docs/DEMO_MUSIC.md`** |
| rules for working in this repository, commands, gotchas | **`CLAUDE.md`** |
| a VM for a data run | `docs/private/VM_SETUP.md` (not in the repository), `scripts/vm/vmssh` |
| old versions of these notes | the git history |

New kinds of work get their own file and a row here.

## State

- **Data.** Built and at rest. 12,153 tracks in full, 6,731 measured transitions, 15 style groups. Everything is on S3.
- **Sets.** The design works end to end. Anas on the techno and house sets of 2026-11-28: "ok and we can improve it". Fred again's
  sets are not good enough yet. New transitions that move channel by channel wait for his ear.
- **Web app.** Works on the laptop, for several listeners at once.
- **Next.** Switch the deployment on. The pipeline is built, `docs/TODO.md` item 1.

## Working rules

- Say what is about to be done and wait for a go, also inside an approved job.
- Measure first, act second. A threshold is a measurement.
- The ear is ground truth. No automatic check counts as proof.
- Report results in chat. `docs/PLAN.md` is the owner's file.
- Plain words in column names, files and variables. Times as 1:45. Say tracks, not records. Never call the old dataset "the catalog".
- Bulk audio work runs on a VM that pulls from S3.
- Do not lose data. Anything skipped is written down and a list saved.
