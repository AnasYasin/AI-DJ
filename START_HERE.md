# AI-DJ, start here (index, 2026-12-14)

A prompt turns into a real, beat-matched DJ mix. The mixer is deterministic and ear-verified. The learned
parts choose the track, the length, the move and its parameters, trained on how real DJs actually mix.
Nothing learned replaces a rule until it beats it in a blind listen.

This file is only an index. Read it, then go to the file for the work at hand and read that in full.
Detail never lives here.

## Where to look for what

| you want | read |
|---|---|
| the whole plan, its ten steps, and the decisions in date order | **`docs/PLAN.md`** (the owner's file; a dated status paragraph is the most anyone else adds) |
| what is agreed to build next, in order, with the numbers behind each item; how is decided when it starts | **`docs/TODO.md`** |
| the mixer, the planner, the fetcher, the models, their gotchas, and how sessions work in this repo | **`CLAUDE.md`** (read at the start of every session) |
| the whole system as it runs today, stage by stage: planned at the start, what is there, planned next | **`docs/SYSTEM_OVERVIEW.md`** (written 2026-10-13, before the next changes) |
| how to run the seam pipeline, its stages, tables, configs, how to add data, the watch list for a run | **`docs/DATA_PIPELINE.md`** |
| the state of the data: what is measured, what was found, what is closed, the numbers and their dates | **`docs/DATASET_STATE.md`** |
| the data layout as it runs: the three sources, the ids, the dataset the models read, the loader, the archive, S3 | **`docs/DATA_ARCHITECTURE.md`** |
| the djdata package: install, stages, adding a corpus, reading the tables | **`djdata_package/README.md`** |
| Fred again, a separate job: his sources, segments, what is proved | **`docs/FRED_AGAIN_SETS.md`** |
| track features and embeddings for the seam corpora: the plan, the checks, the numbers as they land | **`docs/EMBEDDINGS.md`** |
| the DJ data report notebook: what was decided, the chapters, the style, how to build it | **`docs/DJ_DATA_REPORT.md`** |
| every pairing model tried (which record follows which), what it saw, its numbers on the validation DJs | **`docs/PAIRING_EXPERIMENTS.md`** |
| what decides the transition type and the cue points: the tests on the measured seams, the ear test of 2026-10-15, club against radio, the style groups of DJs and the design built on them | **`docs/TRANSITION_EXPERIMENTS.md`** |
| a sentence to a set: the LLM that reads a request, its fields and rules, the golden set, Sonnet against Haiku | **`docs/REQUEST_PARSER.md`** |
| the chat while a set plays: reply, ask or change, the limits that are code, its golden set | **`docs/REQUEST_PARSER.md`**, "The chat while a set plays" |
| the web app: the page prototype and its decisions, the set file, changing a running set, the gimmicks and what the DJ data shows about them | **`docs/WEB_APP.md`** |
| music with licences that allow remixing: the sources counted, the Free Music Archive test | **`docs/DEMO_MUSIC.md`** |
| how to set the VM up for a data run | `docs/private/VM_SETUP.md` (a private runbook, kept out of the repository) |
| ssh to the VM whatever its address is today (holds the instance id; set it to the new VM's) | `scripts/vm/vmssh` |
| how to run the mixer end to end, the product side | **`README.md`** |
| old session records and superseded notes, kept whole with their dates | `docs/notes-archive/` |

New kinds of work, for example model fine-tuning or retraining, get their own md and a row here.

## State (2026-12-14)

The data is built and at rest: three sources in one dataset (`data/dataset/2026-11-18/`, read through
`src/data/dataset.py`), 12,153 tracks held in full, 6,731 measured seams, 15 style groups of DJs with
their profile tables. There is no VM; every file is on S3 (`docs/DATA_ARCHITECTURE.md`). The run history of the
corpora is in `docs/DATASET_STATE.md`, and the state paragraph that stood here until now is in
`docs/notes-archive/start_here_state_2026-09-30.md`.

The system runs end to end. A sentence becomes the arguments (`docs/REQUEST_PARSER.md`, built 2026-12-08), the
planner picks tracks and a transition plan in the style of real DJs, the fetcher brings the audio, the
mixer renders (`make_mix --prompt`, `--dj`, `--style`, or the legacy flags). The verdict by ear on the techno and house
sets of 2026-11-28: "ok and we can improve it but it proves the design end-to-end". On the Fred again
sets: not good enough yet, in the pairs and in the transitions, so the whole system is judged before DJ
profiling goes further.

Current work, with what is open in each file:

- The planned sets by ear: cuts (never first, two at most), time alone between transitions, runs of one
  type. `docs/TRANSITION_EXPERIMENTS.md`, "The design that follows", the open list.
- Music with licences that allow remixing: the sources counted and the Free Music Archive test (two sets
  waiting for a listen), streaming while rendering. `docs/DEMO_MUSIC.md`.
- The web app (2026-12-11 to 2026-12-14). A page prototype of the playing set with a DJ controller
  (`web/prototype/`), the set file the mixer writes for it, a picked track and a new request changing a
  running plan, a chat that talks while the set plays, and four gimmicks behind `--gimmicks`. No API, no
  sound in the browser, and the page does not read the real set file yet. `docs/WEB_APP.md`, "Open".

Never call the old dataset "the catalog". Say tracks, not records.

## Working rules for this repository

- **Say what is about to be done and wait for a go.** Also inside a job that was already approved.
  Running things to "see if they work" has cost real time.
- **Measure first, act second.** Never the reverse. A threshold is a measurement, not a constant.
- Report results in chat. `docs/PLAN.md` is the owner's file; a section is added only when asked for.
- Plain words in column names, files and variables. No `rf_b_in_s`. Times as 1:45.
- The ear is ground truth. No automatic check counts as proof.
- Bulk audio work runs on a VM that pulls the files from S3, not over a home connection.
- Do not lose data: the sets were already trimmed once, so anything skipped gets written down and a list
  saved.
