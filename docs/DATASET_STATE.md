# Dataset state, 2026-09-25

## The chain

Nothing here is independent. Each thing needs the one below it.

```
feature extraction
   needs  transition reading
             needs  band reading, bass reading, gimmick reading
                       needs  the transition correctly identified
                              AND the correct records used in it
                                 needs  the record located in the mix by its anchor
                                        needs  the right audio file for that record
```

**Raveform is resolved to the top of that chain.**
**DJ profiling breaks at the bottom**, at finding the record inside the mix.

**2026-09-24, what it turned out to be.** Neither the track files nor the playback speed was the main fault.
The MIX files were: every DJ mix had been chosen by a YouTube title search that was never checked, and many
were other sets, radio shows or clips, so no track could be found in them. That is fixed (281 mixes from
their own 1001 page links, see the DJ PROFILING note below and `docs/DATA_ARCHITECTURE.md` section 0). The
speed theory and the quad-fingerprint work in **THE BLOCKER** below are kept as a record of what was tested;
the speed part is superseded, the quad fingerprint remains a valid second opinion.

# Curves, segments and the cue table for every held track (2026-11-13 and 14)

**What was measured.** Every held track of both measured sources, 12,211 files (Raveform 6,917, DJ data
5,294), got `curves/<id>.npz` and `segments/<id>.json`. What is in them is in `docs/DATA_ARCHITECTURE.md`, how
to run it in `docs/DATA_PIPELINE.md`. One VM in the telfy account, 32 vCPU, about 8 hours, 0 failed.

**How it was checked.**

- Before the full run, 8 tracks were measured on the laptop and on the VM. Curves, bars, sections and
  BPM matched on all 8 after two faults were fixed. DeepRhythm was missing on the VM, so 7 of 8 BPMs came
  from the librosa fallback. Then 8 workers downloaded its checkpoint at once and 2 got a broken file.
- After the run, every file was loaded on the laptop. 12,211 segment files have a BPM and at least one
  section. 12,211 curve files have five arrays of equal length with no missing or infinite value.
- The S3 object counts equal the track counts for both folders of both sources.

**Numbers.**

- Downbeats come from Beat This! on 12,155 tracks and from the kick-phase fallback on 56 (0.5 %). The
  fallback is a coin toss on 4/4, so bar numbers on those 56 are not to be trusted. 0.3 % of measured seams
  touch one of them (`a_downbeat_source`, `b_downbeat_source`).
- `downbeat_confidence` has a median of 0.71. A quarter of the tracks are under 0.54 and 5 % under 0.36.
- `out/track_structure_log.csv` for Raveform has 6,853 rows for 6,917 tracks. The run was stopped once and
  the unflushed rows were lost. The files of those 64 tracks exist and the downbeat source is inside each
  segment file.

**The cue table (`out/seam_cues.csv`, 2026-11-14).** One row for each of the 6,731 measured seams, 425 DJs,
1,172 mixes. Both tracks are held for every one of them. The bass swap position exists on 83 %, the share
of seams that have a bass swap reading.

It reproduces the 2026-11-13 analysis made without real downbeats. On the same 4,989 seams and with the
same definition the share of entries before bar 8 is 0.60, 0.42, 0.39 and 0.31 for house, tech house,
trance and techno, against 0.59, 0.42, 0.39 and 0.31 then, and 4.4 % of entries are past bar 48 in both.
Drum and bass moved from 0.41 to 0.51. The earlier figure took the bar length from the BPM column, which
is half-time on some of those tracks.

**Limits, to keep in mind before learning from it.**

- The cue times are the seam window reading, `window_t0 + in_s` and `out_s`. It agrees with the coarse
  locate reading (`b_first_heard_s`, `a_last_heard_s`, the plays' `played_from_s` and `played_to_s`) within
  5 s on 19 % of entries and 37 % of exits. The coarse reading lags by a median of 7.6 s. The window
  reading is the one checked on mixer renders (section below, 2026-10-09). It reads the entry late by 7 to
  17 bars when the incoming track is cued at a sparse intro, because it measures when the track is audible.
- `in_s` and `out_s` sit on a 2.5 s grid, which is more than one bar. `_phrase_pos` of the entry comes out
  near uniform (10 to 15 % per bar of the phrase), so the table cannot say whether DJs enter on a phrase
  line. `_edge_bars` has the same limit. The 8-bar bucket and the section are usable.
- 17.5 % of entries read before second 0 of the incoming track, 9.1 % by more than 5 s (Raveform 18.7 %,
  DJ data 14.7 %). The cause is not separated. It is a looped intro, a different version of the track or a
  wrong `time_zero_s`. 6.6 % of exits read past the last bar of the outgoing track, 0.4 % by more than 5 s
  past its end.
- The export of 2026-11-14 equals the 2026-10-14 one on every old column of plays, seams and layers. On
  tracks, `listeners` is filled on 25 more rows (36,179 against 36,154), none changed. The cause was not
  found.
- The export of 2026-11-18 differs from 2026-11-14 in two columns. `dj_key` changed on 214 plays, because
  the key now drops accents and Roman Flügel's two keys merged. `split` changed on 67 plays in 4 mixes.
  Every other column of the four tables is identical. It also carries the profile tables
  (`docs/DATA_ARCHITECTURE.md`).

# Cleanup (2026-10-13, Anas: "do it now")

Removed from git: `scripts/diag/loudfix_render.py`, `loudfix_worst.py`, `seamfix_ab.py` (nothing referenced them) and
`djdata/legacy/mixesdb_client.py`, `legacy/preview_fetcher.py` (nobody imported them; identical copies live in
`src/data/`). Still in `djdata/legacy/` because live code imports them: `track_fetcher.py` (the fingerprint, the coarse
placement, the DJ-corpus track search), `tracklists1001_client.py` (the scraper, `djdata scrape-tracklists`) and
`locate_slice.py` (the coarse locator in `fetch/mix.py`, the DJ-corpus download path). The folder name is wrong for what
it holds; moving the three into `fetch/` is a rename of six imports, not done. New this week and now lint-clean:
`scripts/enrich/` (three scripts, `djdata_package/README.md`), `scripts/diag/recreate_seams_from_measures.py` (the
left-right ear test), `report_cast_census.py` and `report_where_it_holds.py` (the cast and where-it-holds checks).
`dj_previews_fetch.py` and `seam_previews_fetch.py` stay as the section below says. The dated VM scripts in `scripts/vm/`
record the 2026-10-09 to 12 re-run and stay; the next run wants one script with the worker counts as arguments.

# The re-run landed (2026-10-11): placement fixed on the whole DJ corpus, both corpora re-measured

The VM re-run (`scripts/vm/rerun_placement_2026-10-09.sh`, then `rerun_raveform_2026-10-10.sh` and
`after_measure_2026-10-11.sh`, started 2026-10-09, OOM-killed twice, finished 20:38 German time 2026-10-11; the memory note
`vm-run-restart-2026-10-10` has the worker counts and the pitfalls). Tables on the laptop and S3; the old ones in
`s3://aidj-telfy/archive/2026-10-09_old_placement/` (its tables for both corpora and 1,694 of its 2,459 DJ windows).

**Beat-match check, whole corpus (script in the session scratchpad, same method as the 2026-10-08 section: record BPM from
`track_features.parquet` times the placement's rate, both sides of a blend, half or double tempo folded; blends = centre,
late or end swap with 8 or more overlap bars).**

```
                                     blends   median mismatch   within 0.5 %   within 1 %
DJ corpus, our locator, old run        395        0.82 %            42 %         54 %
DJ corpus, our locator, now            293        0.05 %            86 %         90 %
Raveform, its own placement           2,588       0.05 %            91 %         97 %
```

So the DJ corpus now beat-matches as well as Raveform. 52 % of the 4,024 found records matched key-locked, 48 % resampled;
13 % read exactly 1.00, 75 % are more than 0.5 % off speed. Speed and played BPM from the DJ corpus are usable again (the
2026-10-08 exclusion no longer applies; the report still shows Raveform only until the notebook is rebuilt).

**Counts.** DJ corpus: 3,489 seams in the index, 2,638 cut, 2,617 measured (35 windows of 25 minutes to 4 hours were set aside
in `windows_big/`, list `out/measure_big_windows_2026-10-11.csv` with a `decision` column; the 14 under 50 minutes were
measured at 2 workers on 2026-10-12 and are in, the 21 over 50 minutes are left out as not transitions, Anas 2026-10-12; their
window files were not kept, the csv is the record). Of the 3,489 (before the 14 came in): 1,108 typed, 728 gap, 644
unmeasured (floors not trusted), 851 unusable (a gap of minutes between A last heard and B first heard). Raveform: 5,060
measured, 4,076 typed, 546 gap, 337 unmeasured.

**Signatures now (types.csv).** Raveform: centre swap 1,711, cut 760, tension 617, end swap 574, late swap 382, loop 32
(provisional 2026-10-09 on the old measures: 2,001 / 600 / 625 / 436 / 457 / 37). The exit fix reads the outgoing record's exit
earlier, so overlaps shorten and swaps sit later in them: fewer centre swaps, more cuts and end swaps. DJ corpus: tension
421, cut 363, centre swap 146, end swap 114, late swap 33, loop 31. The DJ corpus leans on tension and cut far more than
Raveform (per-DJ table and the check that it is not a measurement artefact: see the 2026-10-12 notes below when written).
The types have still not been checked by ear; 12 clips are in `data/external/ear_test/types_2026-10-12/` (two per
signature from the DJ corpus, `picks.csv` beside them) for Anas. Beside them, `recreated/` holds the same 12 seams built
from the measurements alone in the LEFT channel against the original in the RIGHT (Anas's design, 2026-10-12;
`scripts/diag/recreate_seams_from_measures.py`): records at their measured time zero and speed, each band faded at its
measured entry or exit over one bar. A band the reader never heard enter is silent on the left, which is the first
thing to listen for: B's highs read as never arriving on 5 of the 12.

**OPEN, drum and bass tempos fold (found 2026-10-13 on the tempo-by-year chart).** Played tempo (record BPM from
`track_features.parquet` times the placement rate) for Raveform's drum and bass sets reads a median 127 BPM in 2014-15
(0 % of plays over 150), 172 in 2016-18 (70 % over 150) and 132 in 2019-20. Drum and bass does not change tempo like
that; the 127 to 132 readings are a 3:4 fold of about 170 (the same fault as the 107-for-143 record in the 2026-10-09
section). Which sets and whether the fold is in the record BPM or the rate is not yet separated. Until it is, drum and
bass is left out of the tempo-by-year and tempo-peak charts, and every drum and bass bar count built on `bar_s` carries
the same doubt.

**The Raveform `dj` column held dates again after the re-run (found 2026-10-12, fixed at the root).** The 2026-10-08 fix
rewrote `seams_index.csv` only; the export stage copies `dj` from `plays.csv`, which the September pairs stage wrote with the
old reader, so every re-export brought the dates back. On 2026-10-12 `plays.csv` and `seams.csv` were rewritten on the VM
with `dj_from_title` over the Raveform titles (0 % dates after), the index re-exported, synced to S3 and pulled. Any future
Raveform re-run of the pairs stage writes names from the start.

# DJ corpus playback speed fails a beat-match check (2026-10-08; fixed in code 2026-10-09, re-run pending)

**What is wrong.** `a_rate` / `b_rate` in `data/djdata/djs/out/seams_index.csv` (our locator, the 7 profiling
DJs) do not hold up. Raveform's rates (its own alignment, `matched_time_track / matched_time_mix`) do.

**How it was found.** In a long blend or layer both records play at one tempo, so record BPM x speed must agree
on both sides (half or double tempo counted as agreeing). Record BPM from `track_features.parquet`.

```
                      blends   median mismatch   within 0.5 %   within 1 %
Raveform rates         2,307        0.07 %            87 %         94 %
DJ corpus rates          395        0.82 %            42 %         54 %
DJ corpus, both 1.00     122        1.62 %                         43 %
```

The 122 pairs read as untouched on both sides disagree by the same 1.6 % as the two records' own BPMs, so a
reading of 1.00 there says nothing. Within one genre the two sources never agree on the share played untouched
(techno within 1 %: Raveform 50 %, DJ corpus 77 %).

**Likely cause, not proven.** The locator tries speeds the turntable way (`locate.py`, `at_mix_speed` resamples,
pitch moves with tempo). A record played faster with key lock keeps its pitch, so no tried speed matches and the
pick falls back near 1.00 on a short stretch that still matches. Unchecked DJ corpus tempos (about one in eight
off, see the tempo section) explain part of the gap, not half the blends.

**Why the tests missed it.** The locator test played a record 3 % fast by resampling, the same change the
locator assumes, so it could not see key lock. The 2026-10-07 tempo check covered record BPM, not speed. The
rate refinement was judged on votes from the same instrument. Nothing compared the two sides of a blend before.

**What it touches.** Any speed or played-BPM number from the DJ corpus: excluded, the report uses Raveform only
for those (Anas, 2026-10-08). Bar counts move 1 to 2 % at most. Band timings for these seams are NOT checked: a
1.6 % speed error drifts about 1 s per minute away from the anchor, against a 0.25 s vote tolerance.

**Proven and fixed, 2026-10-09 (commit be46c08).** Tested on the laptop on 40 Raveform records from 20 local
windows, Raveform's placement as truth, 24 of them played off speed by more than 0.5 %:

```
                                   median speed err   speed within 0.1 %   off-speed within 0.1 %   time zero within 0.25 s
current locator (resampling only)       0.055 %             60 %                  46 %                     60 %
tempo + key lock, vote-refined          0.018 %             82 %                  92 %                     80 %
```

20 of the 40 records matched best with the pitch kept, so key lock was the cause. On 32 local DJ-corpus blends the
beat-match mismatch went from a median 0.31 % to 0.02 % (91 % within 1 %); the two left at 25 % share a record
whose stored BPM is a 3:4 misread (107 for about 143), a record-tempo fault. Still open: 4 of 40 land a whole
phrase (4 or 8 bars) off because the short test window matched a repeated phrase, which the whole-mix run should
settle but is not measured; 8 differ from Raveform by 0.10 to 0.19 %, on 5 of them the votes favour us.

The method now lives in `seam/locate.py::tempo_refine`: after the resampling search, the played tempo over the
record's heard span (mixer `_measure_tempo`, the record's own BPM from `tempos.csv` as the hint) divided by that BPM
gives the speed; the record is matched resampled and key-locked (rubberband R3) at that speed, the speed refined by
votes ±1 % then ±0.2 %, and the better-voted of old and new stands. `plays.csv` carries `mode` and `played_bpm`.
Needs `tempo --all-tracks` before `locate`, and rubberband-cli + pyrubberband on the machine. The DJ corpus is being
re-run with it on the VM (`scripts/vm/rerun_placement_2026-10-09.sh`, started 2026-10-09); every stage after locate
runs again; the old tables are in `s3://aidj-telfy/archive/2026-10-09_old_placement/`.

The mixer was never affected: `_stretch` uses rubberband time-stretch, which keeps pitch.

# The seam reader against mixer renders, and the transition signatures (2026-10-09)

**Test 1, the old pair (`data/external/ear_test/transition_types/`, 2 Sep renders, same two records, 7 types).**
Both stems found with 9,000+ and 500 votes against controls of 40, yet the reader heard the incoming record 7 to 17
bars late (rise 13, fade 12, melt 17, drop 9, blend 7) and read the bass swap after the outgoing had gone. Cause, in
two parts: the incoming record was cued at a sparse intro (its bands 3 to 7 dB under its own loud parts), and the
old recipes faded it in from silence, so it was not audible to a fingerprint until late. The reader measures
audibility, not the fader. Also found: my first stretch of record A was 0.5 % off the mixer's and the locator's
resampling correction spoiled the high band (5 votes against a floor of 8); fixed by stretching at the right rate.

**Test 2, a steady pair (`FZwpKThgSPE` 138 BPM, `Dr9pcy8bqz8` 134 BPM, every band within 2.5 dB of its loud
parts throughout, 7 renders by the current mixer, 16-bar overlaps, slam 4).** Both stems 30,000+ votes against 45.
Bars after the true overlap start:

```
type    swap read   swap truth   incoming late by   outgoing read late by   bass both   (incoming highs, mids, lows)
fade        9          8              0.0               2.3                  2.8        2.8   0.6   7.9
melt        9          8              0.0               2.3                  3.4        5.1   1.7   7.9
wave        9          8              0.0               2.3                  2.8        2.8   0.0   7.3
blend      12.4       12              1.4               2.3                  3.4        2.8   5.6  10.7
rise       15.8       13.6            0.0               2.3                  4.5       10.7   0.0  14.7
drop       15.8       16              0.0               2.3                  4.5       10.7   0.0  14.7
slam     reads as a 9.9-bar overlap for a 4-bar cut (2.8 early in, 3.1 late out)
```

So: the bass swap reads within a bar, the incoming entry on time, the outgoing exit one 4 s chunk late on every
render (fixed: `presence.last_present` now returns the chunk centre, which read 1 s early). Blend's three-band
order is visible. Fade, melt and wave read the same, and rise and drop read the same: their differences are
attenuations and the drop position, and a fingerprint only says whether a band's pattern is there, not how loud.
A slam reads as about 7 bars because a half-covered presence chunk clears the floor. Scripts and tables: session
scratchpad `render_types/` and `render2/` (not kept).

**What follows (code, commit be46c08).** `labels.csv` holds the moves as features (bars, and each moment as a
fraction of the overlap); `types.csv` holds a `signature` the reader can tell apart (gap, loop, tension, cut,
centre swap, late swap, end swap; boundaries at the midpoints of the measured swap positions 0.56 / 0.78 / 0.99,
cut at 8 bars) and the nearest of the seven recipes by distance to the templates above. Per band and record,
`measures.csv` carries `carried_db` (how loud the stem itself is across the overlap against its loud parts), so a
late moment on a sparse record can be seen for what it is. Raveform on the laptop's old measures, provisional:
centre swap 2,001, tension 625, cut 600, late swap 457, end swap 436, gap 433, no swap read 144, loop 37,
unmeasured 327 of 5,060. Splitting fade, melt and wave needs a level-based band reader (the gain decomposition
of plan step 5); not built. The types have never been checked by ear.

# How the old and the new data are used (decisions, 2026-10-07)

Settled in conversation after the embedding sample numbers (`docs/EMBEDDINGS.md`, phase 3). "Decided" means Anas said so; "proposed" means my
recommendation, waiting on his word.

**The two datasets and their roles.**

```
                        old dataset                       Raveform + DJ corpus
tracks                  28,460, 30 s previews only        12,211, full audio on S3
plays / pairs           29,393 plays, 2,834 sets          about 20,000 plays, 1,224 mixes
seam measurements       none                              7,519 seams: bands in/out, bass swap, overlap, loop, label, bars
vectors                 preview mean, DeepRhythm BPM,     whole-track mean, patches kept, measured tempo,
                        key on the preview                key on the full track
```

- The chooser (which record follows which: Model A, Model B, the GBM) trains on BOTH datasets'
  pairs. Order and adjacency are all it needs, and the old set has five times the pairs.
- The transition model (how to mix: Step 6) trains on the new corpora ONLY, because only they have
  measured seams. The old dataset was never meant for it.
- The planner's pool of candidate tracks is the old 28,460 plus the 12,211 new ones. A plan may pick
  from either. Built 2026-10-13: the pool reads `data/dataset/<date>/tracks.parquet`
  (`docs/DATA_ARCHITECTURE.md`).

**How good the old rows are (measured 2026-10-07, `docs/EMBEDDINGS.md`, "How good are the old dataset's
features").** On 150 old tracks fetched in full: the old BPM is within 2 % of the full-track tempo on
81 % (47 % on drum and bass, where DeepRhythm reads the half tempo), the old key matches the full-track
key on 69 % (root 81 %), and the old loudness, energy, onset and centroid are off by half to three
quarters of the between-track spread (rank correlation 0.5 to 0.7). So an old row's features are a
noisy reading of the record, usable with a `source = preview` flag, and any rule derived from
features should be measured on the full-track rows.

**Mixed vectors, and the experiment that decides it (decided).** A preview vector and a whole-track
vector come from the same model and mean the same thing at different sample lengths; the sample put
the same track's two vectors 0.053 apart against 0.384 for a stranger. The preview's pairing signal is
weaker (AUC 0.609 against 0.665). So Model A's head is retrained twice, same split, same settings:
once on the new full-audio rows only, once on new plus old rows with a `source` column (`preview` or
`full`). Both are scored on a validation set of new full-audio seams, so the test audio is identical.
The higher AUC wins; a tie within 0.02 goes to the simpler one, new rows only. Minutes on the laptop.

**Span for the chooser (proposed: whole track).** Played span and seam edge were within noise of it
(0.657 and 0.655 against 0.665). Whole track is also the cheapest to serve, since the planner picks a
record before any cue point exists.

**Validation split.** By DJ (`fold` on every play and seam, md5 of the DJ key mod 5, fold 0 held out), so
every mix of a DJ and every mix two sources share sit on one side. The export's README prints the track
overlap between folds (7 % of tracks on 2026-10-14). The seven DJ-data DJs all hashed into folds 1 to
4, so fold 0 holds old and Raveform mixes only; a balanced assignment is open. Records shared between
the old data and Raveform are one id by the title hash (683 of 732 letters-only matches, the 49 others
differ by punctuation and share `record_key`).

**Planner.** Same code: beam search, vetoes, score weights. Reads the dataset's tracks (both tables,
full-audio rows winning), and the retrained head if it wins. The planner switches encoder only when
the new head's adjacency AUC beats 0.663 on the new split, and a render is listened to after.

**Mixer.** Unchanged in this phase. It measures tempo, key, loudness and energy itself on the full file
at render time, so the render does not depend on which dataset a track came from. The rule table
(`measured_transition`, the genre overlap defaults) is replaced only by the Step 6 transition model,
and only after it beats the rules in a blind listen.

**Transition model, Step 6 (not built).** Inputs per seam: the two records' seam-edge patch vectors
(last and first bars, pooled from the stored patches), their features, the DJ and genre. Targets: the
label, the overlap in bars, the bass swap point, the band order. Training data: the 7,519 measured
seams, with `measured == 1` and the per-band separations as the filter.

**Tempo and bars.** Old rows keep DeepRhythm's BPM (`bpm_source = deeprhythm`). New rows carry the
mixer's kick-autocorrelation tempo, checked against Raveform's annotations and corrected where the hint
was wrong (`bpm_source = measured`; 138 Raveform records `uncertain`, null). Bars in the seam tables
come from that tempo divided by the playback rate; the Raveform labels were recomputed on 2026-10-07
with the corrected tempos. The DJ corpus tempos are unchecked (no annotation, no drum and bass). Every
track on disk in both corpora has a measured BPM since 2026-10-07 (`docs/EMBEDDINGS.md`, phase 5), except
138 uncertain Raveform records and 8 DJ records with no periodic kick, which stay null.

**Key.** essentia edma through `normalise_key()` on both datasets; full-track keys are better than
preview keys (14/21 against 10/21) and will differ from the old table on about a third of shared
tracks. Policy unchanged: root only, soft term in the planner, ignored by the mixer.

**Pair weights (later).** A long blend is stronger evidence that two records belong together than an
edit or a cut. Weighting pairs by the seam label is a second experiment after the two-retrain baseline.

**DJ profiles, Step 8 (later).** Per DJ from the seam tables: label shares, overlap distribution, bass
swap timing. `dj_profiler.py` and `dj_profiles.json` are still missing.

**No medians in DJ profiling (Anas, 2026-10-12).** A profile and anything the system learns from a DJ carries the
DJ's whole distribution, never a middle value. The case: Fred again.. slams half his changes in a few bars and layers a
fifth of them for 64 bars or more, so his overlap median is 6 bars and describes neither; a mix in his style must do
both. Same for every move share and every length: keep the shape (the modes, the tail), sample from it or condition
on it, and show it in the report as a distribution, not a dot.

**What does not change.** The md files and how they are kept (`CLAUDE.md`). `START_HERE.md` is the
index, one md per area, this file for this area. No issue tracker and no domain docs for now; Anas may
try the issue skills after training, for the UI and other independent features.

---

# TO DO: a record's genre in the old dataset (2026-10-09, Anas: look at it again)

A record in the old dataset gets the genre of the FIRST set it was listed in (`_load_pool` in
`src/models/predict_model.py` does `drop_duplicates("track_id")` on the tracklist, and the report's
`genre_of` does the same). 882 of the 29,552 listed records appear in sets of two or more genres and
carry only one. The planner's pool, the per-genre charts and the training batches (genre-blocked)
all use that one genre. Counted 2026-10-09 on `tracklist_clean.csv`. Options not decided: the most
common genre across the record's sets, every genre it was played in (a record in two pools), or the
genre from the audio. Look at it again before the pool reads both datasets.

# 2026-09-30, the full Raveform run

Run on the VM 2026-09-29 20:26 to 2026-09-30 09:07 UTC, code e862a82 (75d703f plus the webm start fix
below), `djdata_package/config.yaml`, run script `~/AI-DJ/data/djdata/raveform/run_full_2026-09-30.sh`.
Tables in `data/djdata/raveform/out/` on the VM and the laptop, and at `s3://aidj-telfy/djdata/out/`.
Stages locate (the alignment stands in), pairs, cut (adopts the manifest's windows and audits them),
measure, tempo, label, export-seams. `layers` and `layer-bands` cannot run: the full mixes were deleted
when the windows were cut, and neither S3 nor the VM holds them (checked 2026-09-29).

```
mixes 939   records 14,570   seams 6,842   usable 5,060 (the other 1,782: no raveform window on disk)
cut audit    start 4,890   end 4,866   both 4,745  93.8 %   (mp3 94.4, m4a 90.4, webm 89.4)
measured     5,060, both records clear on 4,639  91.7 %   (mp3 91.9, m4a 90.1, webm 90.7)
median separation, mid band A / B     mp3 55.5 / 48.4   m4a 53.8 / 41.8   webm 70.8 / 71.1
labels   long_blend 2,414  tension 625  short_blend 476  edit_or_talk 404  sweep_out 346
         unmeasured 327  sweep_in 282  cut 98  loop 66  layer 22      (after the 2026-10-07 relabel)
tempo    6,905 records, 138 uncertain and null, 5 to 95 % 120 to 174 BPM   (after the 2026-10-07 check)
times    locate 2 min, pairs 2 min, cut 1.2 h at 16, measure 10.9 h at 14, tempo 26 min at 16
memory   peak 17.9 GB of 30, swap touched 255 MB
```

Every cut audit failure is a record not heard at the window's edge (on the first 854: 30 starts with A
unheard, 38 ends with B unheard, 1 with A still there, none with B early). None is a window cut wrong.

**The webm start fix.** 216 of the windows are webm. The manifest cut them with `-ss` before `-i` and
`-c copy`, so each file starts at the keyframe before the asked start: 209 of 216 are 0.25 s or more too
long, median 4.9 s, max 9.9 s, all of it at the front. Read from the asked start, every record sat that
far off its 0.5 s presence anchor. On the 10-mix sample the 14 webm windows read a median mid-band
separation of 1.3, and 13 of 14 still passed `measured`, so the wrong rows looked right.
`seam/cut.py::file_start` now takes the excess off the start of an adopted window at least 0.25 s longer
than asked (mp3 and m4a land within 0.12 s); the audit, measure and the ear-test clips use it. The same
14 seams re-measured with it: median mid-band separation 121. Synthetic test in `test_raveform.py`:
8 s of front excess, every band time lands 8.0 s later than on the clean window.

**Sample first.** Before the full run the whole pipeline ran on 10 mixes (82 seams, every main genre, 14
webm) in a separate root `data/djdata/raveform_sample/`, which found the webm fault. Measure at 16 workers
there peaked at 17.6 GB with the CPU the limit, so the full run used 14.

**Tempo check and relabel, 2026-10-07.** The run's tempos against Raveform's beat annotations; the
method and the fix in full.

**Tempo check, 2026-10-07.** `data/interim/raveform_tempo_check_2026-10-07.csv`. Annotation BPM is
60 over the mean of the beat intervals within 25 % of their median (the files round beats to 0.01 s,
so a single interval is only good to 2 %). All 6,899 records with a BPM have an annotation file.

```
within 2 % of the annotation      5,773   83.7 %
half the annotation                 111    1.6 %
two thirds of it (ratio 0.667)      329    4.8 %
four thirds of it (ratio 1.333)      90    1.3 %
other                               584    8.5 %

by annotation band     n     within 2 %
  115 to 125        2,176   2,113  97 %
  125 to 135        2,702   2,610  97 %
  135 to 150          731     657  90 %
  150 to 200        1,204     333  28 %   (105 at half, most of the rest at two thirds)
```

So the instrument is right on house, techno and trance and wrong on most drum and bass. The cause is
the hint: librosa's tempo with `start_bpm=128` pulls a 174 BPM record to about 116, and the refinement
only searches within 6 % of that, so it locks on a wrong lag. The annotation is itself from a beat
tracker, so the 40 records whose mean-interval and median-interval BPM disagree by over 2 % are not
trusted on either side. The DJ corpus has no drum and bass, so its 2,959 rows carry the 3 to 10 % rate
of the 115 to 150 bands, with no annotation to say which rows.

**Re-measure with the annotation as hint, 2026-10-07.** The 1,132 records outside 2 % went through
the same `_measure_tempo` with the annotation BPM as the hint (VM, 16 processes, 178 s;
`data/interim/raveform_tempo_remeasured_2026-10-07.csv`, script `scripts/features/raveform_tempo_remeasure.py`). 994 of 1,127 measurements landed within 2 %
of the annotation, 963 within 1 %; 5 gave no measurement; 133 still disagree with the annotation by
more than 2 %, and on several the instrument gives the same value from both hints, so the annotation
may be the wrong side there. Neither algorithm can settle those, so they are `uncertain`.

Result table `data/djdata/raveform/out/tempos_checked.csv`, one row per record in `tempos.csv`:
`bpm_corrected`, `bpm_source`, `bpm_first_run`, `remeasured_bpm`, `ann_bpm`.

```
measured, librosa hint        5,773
measured, annotation hint       994
uncertain                       138
trusted bpm in all            6,767 of 6,905   98.0 %
```

The feature table takes `bpm_corrected`. Consequence for the seam tables: `labels.csv` has bars from
the first-run tempo, and 1,056 of the 5,060 usable seams touch a record whose tempo changed or is
uncertain, nearly all drum and bass. Their bar counts were wrong until the rerun below.

**Label rerun, 2026-10-07.** `tempos.csv` now holds `bpm_corrected` (138 rows null); the first-run
tables are kept as `tempos_first_run_2026-09-30.csv` and `labels_first_run_2026-09-30.csv`. The 1,056
affected rows were dropped from `labels.csv` and `label` rerun on them (75 unmeasured, long_blend 521,
tension 140, short_blend 103, sweep_out 63, sweep_in 61, edit_or_talk 60, cut 19, loop 12, layer 2),
then `export-seams`. Laptop and S3 copies updated. The DJ corpus tables are unchanged; its tempos have
no annotation to check against.

**The dj column, fixed 2026-10-08.** `sources/raveform.py` took the text before the first " - " of the
title, and Raveform titles start with the date, so `plays`, `seams` and `seams_index` held dates in
`dj` and every per-DJ count was per date. `dj_from_title()` drops a leading date, month or year (X
allowed for an unknown day) and cuts at " - " or " @ "; the three tables were rewritten from
`mixes.jsonl` on the laptop and S3 (commits 6916147, 7fb5c19). 428 distinct DJs in the seam tables;
by measured seams Adam Beyer 533, Claptone 268, Scuba 108, then 13 DJs at 50 or more.

**Open.** Pairs gives 5,060 usable against 5,063 seams with a window and both tracks in `state.sqlite`;
the 3 are not traced. The ear has not heard any Raveform output of this code.

# 2026-09-29, the full DJ profiling run, every DJ with Fred

Run on the VM 2026-09-28 16:05 to 2026-09-29 16:01 UTC, then a fix-up to 17:08 UTC, code 75d703f.
Tables in `data/djdata/djs/out/` on the VM and at `s3://aidj-telfy/djdata_djs/out/`.
285 mixes (265 from their 1001 page, Fred's 3 own-audio shows and 17 solo sets), 5,571 records on disk.

```
dj                 records   found        seams  usable  measured (both records clear)
Amelie Lens          1,135     922  81 %     833     659     593
Black Coffee           395     277  70 %     235     169     152
DJ Tennis              703     462  65 %     395     237     203
Fred again..           649     376  57 %     266     165     113
Roman Flügel           153     117  76 %     102      65      60
Solomun              2,021   1,267  62 %   1,131     810     730
Sultan + Shepard       515     453  87 %     403     354     261
total                5,571   3,874         3,365   2,459   2,112
```

Cut audits: start 2,149 of 2,459, end 2,075. Labels: edit_or_talk 594, tension 487, unmeasured 414,
long_blend 396, short_blend 244, loop 107, sweep_in 78, sweep_out 73, cut 62, layer 4. Layers: 112,105
windows of 10 s, 6,781 with two or more records present, 226 with three or more, 457 with one
recording under two ids; 382 stacked spans band-read (Amelie Lens 136, Solomun 94, Sultan + Shepard 61,
Fred 46, DJ Tennis 16, Black Coffee 15, Roman Flügel 14).

Times: locate 14.5 h at 14 workers, pairs 2 s, cut 45 min, measure 7.1 h at 16, tempo 10 min.

**What the fix-up changed, 2026-09-29.** (1) Fred's LDN 3 solo set had failed locate on an ffmpeg read
timeout while the VM swapped (RAM full, 7 GB in swap); relocated, 3 seams. (2) A record listed twice in
one tracklist made two identical plays rows, and pairs paired them: 84 seams from a record to itself (82
of them Fred's) and 18 doubled seam ids. Pairs now uses each record once (48c5496); the fix-up redid pairs
for the affected mixes, kept every seam whose window came out the same with its cut and measure, and
dropped the rest with their windows: 3,448 seams to 3,365, 2,541 cut and measured to 2,459. Most of the 29
"layer" labels were those self-seams; 4 remain. (3) The layers stage ran one mix at a time, about 19 s a
mix with no progress line, and was stopped after 83 min; it now runs in the pool (75d703f). Checks after
the fix-up, all 0: self seams, duplicate ids in every table, usable seams without a cut, good cuts
without a measure, measures without a label.

---

# 2026-09-28, Fred again.. checked, fixed and joined to the DJ corpus

All on the VM unless it says laptop. The code is in `docs/DATA_PIPELINE.md` under 2026-09-28.

## His tracklists and his audio

The USB002 marathon (`GiXKukOtmeE`, 108.5 h, 48 kbps HE-AAC) is cut into 42 segments, 18 solo. The
tracklists for it come from usb002-tracklist.app: its `data.json` has 20 shows, 103 sets and 3,267
tracks, each with the marathon second it is heard at, and its set times equal our `segments.csv`
exactly. 17 of the 18 solo segments have a list (San Francisco's is empty). Anas's screenshot lists of
2026-09-21 are the same data for five sets.

Tracks fetched 2026-09-28 into `djs/tracks/` with a fresh cookie, no block: 189 of the 193 missing 1001
Fred tracks (Fred's 1001 lists now 1,118 of 1,153 on disk, 31 ID or blank, 4 with no upload), and 171 of
the 175 app solo tracks not already held.

## Spot check, 3 to 5 random records per show, whole-file search

76 show and file pairs, 38 files, 64 min at 12 workers, `data/djdata/fred/spot_report.csv`. On the app
lists, 9 of 17 solo segments had most records found near the app time, the rest 0 to 2 of 5. Most 1001
city lists do not match the marathon's solo audio (Brussels, Dublin, Lyon solo, Chicago, SF, HydeFM: 0
to 1 of 5); Toronto 2 (f0015906a0, 5 of 5 on the Four Tet b2b), Toronto 1 (56bf970778, 4 of 5) and Lyon
(cea5b407bc, 3 of 5 on the b2b) do. Own audio: 452b91b4c4 3 of 5, 4560f420f5 4 of 5, bWUsbsTUKV4 is
51f57bd5cc (2 of 3 at 10,442 and 29,449 votes); 40caea7a7d and e3249f53e6 1 of 5, the wrong files.

## The whole file was the noise, not the bitrate

Bitrate test, Black Coffee 74a372440e, the same 17 records and 3 controls at three qualities:

```
version              control votes   floor   found   median record votes
MP3 128 kbps         79 67 64          158    15/17     646
AAC 48 kbps 22 kHz   86 61 58          172    14/17     446
AAC 32 kbps 22 kHz   86 51 29          172    14/17     295
```

The floor hardly moves with bitrate; records lose 30 to 55 % of their votes. Better uploads of his shows
would help a little, not decide it.

Window check, every app record searched only from 3 min before to 5 min after its app time, controls in
the same windows (`data/djdata/fred/window_check.csv`, 739 lookups):

```
segment              floor   found            segment           floor   found
Brussels fred_05       102   34 of 63         NY1 fred_23          94   43 of 77
Toronto 1 fred_12      108    5 of 19         NY2 fred_26         128   23 of 57
Toronto 1 fred_13      108   35 of 60         LDN 3 fred_42       110    5 of 12
Vancouver fred_19      110   32 of 53         LDN 4 fred_43        96   12 of 26
Chicago (known)        102   19 of 28         Madrid (known)       94   31 of 44
```

Controls peak at 47 to 64 inside a window against up to 135 over a whole two hour file. All 17 solo
segments are their shows; 40 to 60 % of his records found is his realistic yield.

## What the misses are: layers

Ten missed records cut from the mix at their app time (`data/external/ear_test/fred_shazam_2026-09-28/test10`)
and run through Shazam by Anas: almost all are two or more records playing at once, for example Café
Del Mar with Fred and Romy's "strong" over its end, "Set Me Free" under the vocal of "backseat". He
layers on purpose, bass from one record and vocal from another. The layer tables were built for that.

## The small real run before the full one

Black Coffee and Fred's NY6 solo set (22 min, 10 records) through every stage on the VM, 2026-09-28,
`data/djdata/test_2026-09-28/`: no stage failed. NY6 located in 12.6 min, 6 of 10 found in their
windows (10,000 to 16,700 votes against floors 70 to 106). Black Coffee 14 of 17 found, 10 of 10 cut,
audits 9 and 10 of 10. It found two faults, both fixed before the full run: weak rows made 17 of Black
Coffee's 18 layer spans (so spans now need present records), and one recording under two ids read as
two records together (now merged when time zero, windows and the audio itself agree). After the fixes
Black Coffee has 3 spans, one pair of present records at 1:49:20 to 1:52:30, NY6 two.

---

# 2026-09-25, the profiling pipeline is in the package, checked on synthetic audio, three passes on
# five real mixes, and heard

**Heard.** Anas listened to the pass-three clip sets in `data/external/ear_test/pipeline_2026-09-25_all_djs`
(twelve seams across Amelie Lens, DJ Tennis, Solomun and Black Coffee), `_loops` (the three loop
seams) and `_tension` (six tension seams), each with the window in the left ear and both records placed
as located in the right, and the measured entry, exit, bass swap and label in MARKS.csv. His verdict on
2026-09-25: the ear test is right and usable. So the locate, the pairing, the cut and the labels of
this pass hold on real DJ audio by ear, which is the only proof that counts here.

Read `docs/PLAN.md` "DATA PIPELINE" for the plan and `docs/DATA_ARCHITECTURE.md` section 9 for the layout.
Everything below was built and run on 2026-09-25 on the laptop, on the development sample
(`data/interim/dev_sample_files.csv`, four DJ mixes, Fred's Vancouver segment, 20 Raveform seams).

## What is in `djdata_package/djdata` now

```
seam/fingerprint.py  the landmark fingerprint, imported from the fetcher, the vote arithmetic
seam/floors.py       the control floor rule, moved from scripts/diag unchanged
seam/locate.py       the whole-mix locator, ported from scripts/diag/mix_locate_once.py
seam/pairs.py        which record follows which, from what was heard; the bounded window
seam/cut.py          ffmpeg stream copy and the ten second audit at both ends
seam/bands.py        per band entry and exit (fp_bands library functions)
seam/bass.py         the bass swap and the bass words (fp_bass, fp_bass_timeline)
seam/presence.py     full-band presence along the window (fp_presence_batch3 rule)
seam/loops.py        the outgoing record standing still (the labeller's rule)
seam/measure.py      one seam measured, every floor from three controls on that window
seam/tempo.py        BPM per record, librosa hint then the mixer's kick autocorrelation
seam/labels.py       the nine transition types, in bars, first match wins
seam/eartest.py      clips for Anas from the tables, window left, records right
sources/tracklists.py, sources/raveform.py   what a corpus is and where its audio is
store/tables.py      the dataset tables, append only CSVs: plays, seams, cuts, measures, tempos, labels
pipeline.py          the stages, one function each, resumable, spawn pools with BLAS pinned to one thread
cli.py               djdata locate | pairs | cut | measure | tempo | label | export-seams | ear-test
```

The old run's locate moved to `legacy/locate_slice.py` with its bug noted. `fetch/mix.py` still
imports it for the old fetch path and is untouched. Nothing in `scripts/diag` was deleted yet.

## Tests: 88 on synthetic audio, all green, in `make ci`

`tests/synth.py` builds records from random chords with a known answer and mixes with known time
zero, speed, deep cue, band gates and a bass swap. Every module has its own test file. What they
prove: a record played 3 % fast at 90.00 s comes back at 90.00 s and rate 1.03; a deep cue's played
part is right to 5 s; an absent record sits under a floor set by three controls; pairs follow the
audio order and flag the tracklist; a window that starts inside the overlap or ends before A left
fails the audit; band entries and exits land on their gates to one step; the bass swap lands on the
swap; the words read outgoing, both, cut, incoming; a loop is a record standing still; a synthetic
record at 127.5 BPM reads 127.5 within 0.2; Raveform's alignment stands in for locate and its windows
for the cut through to a label.

Two things the synthetic tests exposed and the code now carries:

- **The presence sweep loses a record early when the other record dominates the peaks.** On a
  synthetic seam with both records at equal level, A's last heard came 80 s before A stopped. So
  `pairs.REACH_S` is 120 s past last heard, the cut audit catches a window that still ends too soon,
  and the measure stage's anchored per-band exit is the precise number. Play length must come from
  the measured exit, not the sweep, and that comparison is still to be made on real seams.
- **A record shorter than three 45 s sections can never be "confident".** Real records are five to
  eight minutes; a two minute edit will read "by votes" at best.

## Tempo, checked against the catalog on the development tracks

`data/interim/tempo_check_dev_2026-09-25.csv`, 48 tracks that have a catalog BPM (DeepRhythm, integer).

```
within 1 %   39 of 48      within 2 %   40 of 48      median error   0.18 %
off by more than 2 %:  1 an octave, 2 spoken word (Chaplin, Funkadelic), 5 real disagreements (3 to 20 %)
```

The catalog is not ground truth either. Bars from this tempo are used, and a seam's label in bars
is only as good as this on about one record in eight. Not fixed.

## The development sample located: five mixes, 126 listed records, 1 h 48 min at two laptop workers

```
mix          DJ               min  listed found confident by votes not found  floor  audio order = listed
be77589ff6   Amelie Lens       57     15    15         6        9         0    140   14 of 14
ead5fc8098   Amelie Lens NYE  125     35    27         7       20         8    176   26 of 26
3ec220759a   Solomun          223     31    24        23        1         7    126   23 of 23
74a372440e   Black Coffee     120     17    14         7        6         3    292   13 of 13
b945ffd03d   DJ Tennis NYE    175     28    26        23        3         2    214   23 of 25
```

106 of 126 found (84 %), 66 confident (52 %). Audio order agrees with the listed order on 99 of 101
consecutive found pairs; the two disagreements are in the DJ Tennis set that held the repeated-record
case of the 2026-09-25 ear test. Each record is heard a median 2.5 to 3.2 min by the sweep. The
counts match the 2026-09-24 sample run on the mixes both runs share (Solomun 24 of 31, DJ Tennis
26 of 28). Amelie Lens techno reads "by votes" on most records: two to four 45 s sections per record
and loops that make sections disagree.

## The development sample through every stage (first pass, sweep at 15 % share)

```
dj             seams usable  cut  start ok  end ok  measured  both clear  window med  sep A med  sep B med  overlap med  bass swap
Amelie Lens       40     31   31        31      27        31          31       176 s        8.8        7.4         10 s     26 of 31
Solomun           23      2    2         2       2         2           2       184 s       85.8      114.9         14 s      2 of 2
Black Coffee      12      4    4         3       4         4           4       154 s       87.2       80.7         45 s      4 of 4
DJ Tennis         25     15   15        15      15        15          15       170 s       62.8       43.7         25 s     12 of 15
labels over 52    long_blend 15  short_blend 13  edit_or_talk 9  tension 4  loop 4  sweep_in 3  sweep_out 3  cut 1
```

All 52 cut windows measured with both records over their floors. The end audit failed on 4 of 52
(A still there at the end of the window) and the start audit on 1. Solomun and DJ Tennis separations
are ten times Amelie Lens's: house records with melodic content fingerprint far better than looped
techno. Every rule fired at least once on real DJ audio.

**48 of 100 seams were set aside, all for one reason: a gap of 128 to 1,199 s between A last heard and
B first heard.** Solomun kept 2 of 23. He plays each record about nine minutes and the sweep heard a
median 2.5, because a window only counted as present at 15 % of the record's own loudest window. That
rule was replaced the same day: the presence floor is now twice the loudest window any control record
scored in the mix, the same control rule as everywhere else, and it travels in `plays.csv` as
`sweep_votes` and `sweep_floor`. Re-run on the sample below.

## Second pass, sweep at the control floor: almost no change, so the share was not the cause

```
                     pass 1 (15 % share)      pass 2 (control floor)
records found            106 of 126               106 of 126
heard median             2.6 min                  2.7 min   (Solomun 2.5 -> 2.8, Black Coffee 2.7 -> 5.2)
seams usable             52 of 100                53 of 98  (Solomun 2 -> 4 of 23)
cut audits               start 51/52 end 48/52    start 51/53 end 47/53
measured, both clear     52 of 52                 53 of 53
labels                   long 15 short 13 edit 9 tension 4 loop 4 sweeps 6 cut 1
                                                  long 20 short 9 edit 8 tension 5 loop 3 sweeps 7 cut 1
```

Records are matchable for about 2.5 to 3 minutes whichever threshold is used, on every DJ. The
sweep counts pairs within 2 frames (23 ms) of one offset. The speed grid is 0.05 %, so a residual
error of 0.025 % drifts 23 ms in about 90 s, and presence can only reach a minute or two either side
of the anchor. That is the median heard. Checked next on Solomun's records section by section; the
fix, if it holds, is to read presence per 45 s section at each section's own offset, which the
locator already computes and which tolerates 15 s of drift.

**Checked, and it is not drift.** Solomun's three strongest records, section by section against
the mix: every 45 s section sits at +0.00 s from the consensus offset across up to nine minutes, with
1,500 to 7,700 votes each, and the sweep's extent equals the sections' extent on all three (6.3, 8.7
and 4.1 min heard). The fingerprint stays locked. What the 27 unusable listed-neighbour seams have in
common is 2 to 19 min of mix between A last heard and B first heard with both records confident,
for example Solomun's record 26, a four minute record played whole, then 3.6 min before record 27.
That is looping or edits, which one offset cannot follow, or unlisted audio. Tested next by a free
match of both records and a control against the gap region.

**It is loops.** Four Solomun gaps, both records and a wrong-record control matched freely against
the gap audio, best offsets and their votes:

```
seam 7->8   gap 11.8 min   A at four offsets 431, 337, 306, 196 s before the region: 637, 625, 550, 507 votes
                           B at 598 s (its located place) 752 votes            control 35
seam 26->27 gap  3.6 min   A at 2, 41, 9, 17 s: 2,755, 2,629, 2,583, 2,515 votes   B absent (27)   control 35
seam 8->9   gap 10.1 min   A at 241 s (three bins) and 272 s: 3,318 to 2,969   B at 379, 389, 401, 413 s: 1,724 to 1,649
seam 14->15 gap 11.2 min   A at 189, 158, 181, 165 s: 312 to 274                  B at 665, 667, 663, 655 s: 830 to 698
```

The DJ repeats sections. Each repeat shifts the fingerprint offset by the loop length, and the sweep
at one offset heard none of it. So presence is now read per 30 s window at the record's best offset
in that window, whatever it is, against the controls' per-window floor; the section consensus keeps
one time zero for the cut. A record heard past its own end (looped) bounds its window by where it was
last heard, not by its length. Third pass on the sample follows.

## Third pass, presence per window at any offset: the loops are heard

```
                        pass 2 (one offset)       pass 3 (any offset per window)
heard median            2.7 min                   4.7 min   (Solomun 2.8 -> 5.8, DJ Tennis 2.7 -> 5.7, Black Coffee 5.2 -> 6.7)
gap median A to B       106 s                     1 s
seams usable            53 of 98                  70 of 98  (Solomun 4 -> 11, DJ Tennis 13 -> 19, Amelie Lens 29 -> 32)
cut audits              start 51/53 end 47/53     start 66/70 end 64/70
measured, both clear    53 of 53                  66 of 70, the 2 that crashed on an empty slice now read as unmeasured
bass swap found         47                        55
labels                  long 23 short 15 edit 8 tension 6 sweep_in 5 sweep_out 3 loop 3 cut 1 unmeasured 4
locate time             5 mixes, 61 min at four laptop workers
```

The 28 seams still set aside are gaps the records themselves do not cover, records not found, or
listed records between the pair. They stay as rows with the reason. Everything measured here is
unheard; the clip sets in `data/external/ear_test/pipeline_2026-09-25*` are rebuilt from this pass.

**A limit the loops leave in the measure stage.** Locate now follows a looped record, but measure
still lays each record on the window at its one time zero and counts anchored votes there. When the
outgoing record is looped into the window, it is absent at that offset, its exit reads as nothing,
and the seam is `unmeasured` (6 of 70, two of them crashed on an empty slice before the guarded zero
reading). The honest fix is a loop-tolerant measure, per band free matching of the record slice per
step inside the window, and it is not built. Those seams stay unmeasured rather than guessed.

## The first real mix through every stage: Amelie Lens be77589ff6 (57 min, 15 tracks)

```
locate    15 of 15 found, floor 140 from controls at 51 to 70 votes, 6 confident, 9 by votes
          audio order equals the listed order on all 15; listed minutes sit about 2 min late throughout
pairs     14 seams, 13 usable; one flagged: 6 min between record 1 last heard and record 2 first heard
cut       13 of 13, windows 107 to 237 s, start audit A alone 13 of 13, end audit B alone 13 of 13
```

```
measure   13 of 13, both records over their floors on all 13; separations 1.3 to 304, median about 6
          the bass swap agrees with the low band's entry within a few seconds on 11 of 13 (two
          independent fingerprints); mids enter before lows on 9 of the 11 seams that have both
          about 110 s per seam at two laptop workers
tempo     15 of 15 records, 120 to 155 BPM, bars 1.55 to 2.0 s
label     long_blend 5, short_blend 4, edit_or_talk 4 (overlap -8 to -27 bars), no loop, no sweep, no tension
clips     data/external/ear_test/pipeline_2026-09-25/  ten seams, window left ear, both records right ear,
          MARKS.csv with in, out, bass swap and label per clip. NOT YET HEARD.
```

The sweep against the measured exit on these 13. The locator's last heard came 30 to 70 s before
the measured full-band exit on four seams and 20 to 55 s after it on two, so it is not a play-length
measurement. The measured exit inside the window is. The four `edit_or_talk` labels are seams where
the incoming record's presence starts 20 to 50 s after the outgoing record's ends, which is odd for
a techno set and is the first thing to listen for in the clips: either the presence floor misses a
quiet tail or filtered intro, or those are real edits.


---

# RAVEFORM — good

5,062 usable seams, 919 mixes, 6,579 tracks. On the VM at `~/AI-DJ/data/djdata/raveform` and on S3 at
`s3://aidj-telfy/djdata/`.

## How we find the tracks

We do not search for them. Raveform ships a YouTube video id per record, and **the track id IS the video
id**. `s2OWD0_5Fkw` is both the row key and `youtube.com/watch?v=s2OWD0_5Fkw`. Download is by url, never
by name, so there is no wrong-recording risk.

Position in the mix comes from Raveform's own DTW alignment, shipped in `alignments/*.jsonl`. Per record
it gives `mixin_time_mix`, `mixin_time_track`, `mixout_time_mix`, `mixout_time_track` and the playback
rate. **Our `locate.py` never runs on this corpus.**

How good that alignment is, measured on 60 seams, one per mix, all five genres, wrong-record control on
every seam:

```
both records found in the window        56 / 60   93%
a record not found at all                4 / 60    7%
Raveform's anchor vs the measured position, median lag    A 0.06 s   B 0.07 s
free fingerprint votes, median          A 994   B 880
wrong-record control, median            13
control failures                        0
```

Anas ear-checked placement on 45 files across two sets. **40 of 45 right.** The 2 marked off were loops,
where the record stands still and the fingerprint reads it as not advancing. That is not a wrong placement.

## How we cut

`djdata_package/djdata/manifest/raveform.py::_coarse`, then `fetch/mix.py::cut_window`.

```python
b_track0_mix   = b.mixin_time_mix  - b.mixin_time_track / rb      # where B's own 0:00 falls in the mix
a_trackend_mix = a.mixout_time_mix + (a_dur - a.mixout_time_track) / ra   # where A must be finished

t0 = max(a.mixin_time_mix,  min(b_track0_mix   - pad_s, ov_start - alone_s))
t1 = min(b.mixout_time_mix, max(a_trackend_mix + pad_s, ov_end   + alone_s))
```

Params `pad_s` and `alone_s` in `djdata_package/config.yaml` under `window`.

The rule is that B cannot be audible before its own time zero and A cannot be audible after its own end,
so cutting that span holds the transition by construction.

Measured on a random 300 windows across every container:

```
cut accuracy   mp3 and m4a (291 of 300)     within 0.05 s
               webm (9 of 300)              median 5.9 s of excess, at the FRONT
the overlap sits inside the file            290 / 300   96.7%
margin before the overlap                   median 53 s, minimum 45 s
margin after                                median 62 s, minimum 45 s
```

248 of the 6,218 windows are webm and carry that front excess, because the old cut put `-ss` before `-i`
with `-c copy`. It does not matter, because the aligner re-derives position from the window audio rather
than trusting the nominal start, and all 248 have at least 40.6 s of head margin.

## Band, bass and transition reading

`scripts/diag/measure_seam.py` is the runner. Bands are low 20 to 200 Hz, mid 200 to 3000 Hz, high 3000
to 14000 Hz, defined as `BANDS` in `fp_bands.py`. Bass is the low band on a 2.7 Hz grid in `fp_bass.py`.

Measured on 30 seams, all genres, three wrong-record controls each, every floor derived from those
controls:

```
band   floor   separation, median   records clearing their own floor
low        4                 14.7                            57/60
mid       10                 67.1                            58/60
high       8                 24.2                            45/60
bass       5                 25.0                            58/60

measured (both records clear somewhere)                       30/30
```

Separation is how many times the real record beats its own noise floor. At 15 to 67 these are settled
measurements, not close calls.

Earlier on the 25-seam set: the wrong-record control never exceeded 7 votes in any band across 75 rows,
the bass swap was found on 24 of 25 with a control of 3 or less, and the EQ order fell out of it. Mids
enter before bass on 13 of 16, bass leaves before highs on 13 of 18, highs outlast bass by a median 10.5 s.

## Transition labels

`scripts/diag/transition_labels.py` turns those measured columns into types by threshold rules. It has
run on **124 seams across 79 DJs and 5 genres**, output in
`data/external/ear_test/transition_labels_all_seams.csv`.

```
long_blend 64   tension 12   short_blend 11   sweep_in 10   sweep_out 9
edit_or_talk 6  unmeasured 6  loop 5   cut 1
```

Nine types with thresholds written: loop, edit_or_talk, tension, sweep_out, sweep_in, cut, layer,
long_blend, short_blend.

## What Raveform still needs

**Measured at scale on 2026-09-30**, see the section at the top. The dead NNLS gain fit's 1,181 rows
moved to `djdata/out/old_gainfit_2026-09-14/` (S3).

**The measured times have never been checked by ear.** In `ear_test/raveform_mapping/MARKS.csv` and
`raveform_mapping_genres/MARKS.csv` the columns `your_incoming_in`, `your_outgoing_out` and
`your_bass_swap` are empty on all 45 files. There is a third set, `ear_test/label_check/` with 93 seams,
whose marks I have not examined. So placement is ear-verified and timing is not.

---

# DJ PROFILING — the cut works, finding the record does not

> **2026-09-24.** The section below describes the corpus as it was before the mix audio was redone. What changed:
> the mix files were the problem, not the tracks. All 135 fetched mixes had come from a YouTube title search that
> was never checked, and many were other sets or clips. Every mix's audio now comes from the link on its own 1001
> page: 281 mixes, 4,414 tracks on disk, 25 tracks with no upload anywhere. Radio shows and mixes with no page link
> or a dead one are on the exclusion list, 279 mixes. The fingerprint-once whole-mix locate (`mix_locate_once.py`)
> found 29 of 35 page-link mixes to be their set with the listed minute right to within about a minute. What is
> still unmeasured is the tracks against their mixes, and no window is cut until that has run and been heard.
> Details in `docs/DATA_ARCHITECTURE.md` section 0.

1,475 ready seams, 137 mixes, 3,158 tracks, on the VM at `~/AI-DJ/data/djdata/djs`.

```
Amelie Lens  695     DJ Tennis       52
Solomun      367     Fred again..    49
Black Coffee 288     Sultan+Shepard  24
                     Roman Flügel     0
```

## 2026-09-24/25 — the track locator for the DJ corpus, what was tried, how, and where it stands

Read this before touching the DJ corpus. Everything below was run on the VM (`aidj-data`, 16 cores) unless
it says laptop. All scripts are in `scripts/diag/`, all configs in `djdata_package/config_djs.yaml`.

### The question

For every record a DJ played, do we hold the right file, where in the mix does its own 0:00 fall, at what
speed, and which part of it played. Nothing downstream (window cut, band and bass reading, features) is
worth running until those four are trusted, and Anas's rule is that only his ears count as proof.

### The instrument: `scripts/diag/mix_locate_once.py`

Fingerprints a mix ONCE (the run's landmark fingerprint, `djdata.seam.locate.fingerprint`, unchanged: 22,050 Hz,
hop 256, peak pairs) in ten-minute chunks, then looks every listed track up in that one table. Per track:

1. speed: the nine coarse speeds of `locate.COARSE_RATES` by whole-record votes, early-accept at 400 votes at
   speed 1.0, then `FINE_RATE_STEP` = 0.05% steps within 0.25% of the best;
2. offset: the whole-record best, then each `SECTION_S` = 45 s section of the record searched within
   `LOCAL_FRAMES` = 15 s of it, and the vote-weighted median of the sections' offsets becomes the record's
   time zero (a loop-shifted pick moves to where most of the record agrees); `sections_agree` counts the
   sections within 0.5 s of that;
3. presence: the hashes agreeing with that offset are counted in `SWEEP_WIN_S` = 30 s windows stepping 10 s;
   the first and last windows at 15% of the record's best window (and at least 5 hashes) are `entry_min` and
   `exit_min`, and `played_from_s`/`played_to_s` = (entry/exit - time zero) x rate is the part of the record played;
4. floor: three control records from other mixes go through the identical path per mix and the floor is
   `floors.from_controls` (twice the loudest control). Acceptance is LOOSE on purpose (Anas, 2026-09-24):
   `found` = votes >= floor OR `sections_agree` >= 3; `confidence` says which ("confident" = both, "by votes",
   "by sections", "not found").

Output: one row per record and per control, `data/interim/mix_locate_*.csv`. Row columns: mix_id, dj,
mix_title, mix_minutes, play_order, track_id, title, is_control, listed_min, found_min (time zero, mix minutes),
drift_min (found - listed), votes, rate, control_max, floor, sections, sections_agree, found, confidence,
entry_min, exit_min, played_from_s, played_to_s, seconds.

Run: `python -m scripts.diag.mix_locate_once --mixes <ids> --workers 14 --out data/interim/<name>.csv`
(`--page-link` takes every mix with a 1001 page link). Resumable: rows already in `--out` are skipped.
Memory: 14 workers used 10 GB of 30 on 12 mixes including three-hour sets. Time: about 20 min per mix, so
the full 281 is ~7 h; the speed search on a section instead of the whole record would cut that to 2-3 h and
has NOT been done, so the set that was heard is the set that ran.

### How the instrument was checked, in order

1. **Synthetic, known answer** (`--selftest A B`, laptop): a record played 3% fast placed at 90.00 s comes back
   at 90.00 s, rate 1.03, every version. The production `locate.py::locate_one` returns 92.7 s on the same
   input: it multiplies the offset by the rate after the record was already resampled. That bug is NOT fixed
   in `locate.py`; everything here avoids it.
2. **Against the run's own locate** on the Amelie Lens NYE mix (`ead5fc8098`, 35 tracks the run had located,
   laptop): 29 found, time zero agrees to a median 0.6 s, p90 3.3 s (was 7.4 s before the section step; the
   6-9 s disagreements were loop shifts). One 55-minute disagreement is a record at 147 votes over a 142 floor
   with 1 of 8 sections agreeing: a vote-only acceptance, flagged as such.
3. **Ear test 1, one record at a time** (`scripts/diag/locate_lr_test.py`, 10 clips, record left ear, mix right,
   drawn across the floor): Anas heard six. 01 close, 06 match, 05 match but drifting (the 0.25% speed grid,
   now 0.05%) and a true match UNDER its floor, 02 same track wrong segment (loop shift, now the section
   step), 03 talk in the mix (correct negative), 04 same track badly placed at 49 votes (correct negative).
   Clips 07-10 were not heard. Folder `data/external/ear_test/locate_lr_2026-09-24/`.
4. **Ear test 2, the whole thing at once** (`scripts/diag/seam_ear_test.py`): every consecutive pair of a
   tracklist with both records found is a seam; the bounded window it would be cut on is written per seam;
   one 52-90 s clip across the crossing, mix left ear, BOTH records right ear placed at their located time
   zero and speed. 12 clips from the 12-mix sample, 8 with both records confident, 4 with a vote-only one.
   Folder `data/external/ear_test/seams_lr_2026-09-24/`, verdict columns in its MARKS.csv. **Not yet heard.**
   Clips 05, 06 and 10 have B's entry and A's exit 26-57 min apart, so the presence sweep is wrong on one
   record there and the clip may miss the crossing.

### The sample and its numbers (12 random mixes, seed 24, ids in the CSV)

```
tracks listed 276    located 204 (74%): confident 117, by votes 85, by sections 2    not found 72
consecutive pairs 262    both records located 160 (61%): both confident 63, a vote-only record 97
per DJ, both found:  DJ Tennis 77/133   Solomun 26/64   Amelie Lens 27/28   Sultan + Shepard 17/21   Black Coffee 13/16
```

Scaled to the 281 mixes that is roughly 1,500-1,800 seams with both records. Solomun is the outlier every
time (his own edits, festival recordings); nothing was done about him.

### What went wrong on the way, so it is not repeated

- The first section rule searched each section freely across the whole mix and drowned in coincidences
  (1-2 of 8 sections agreeing on strong records). Sections must be searched near the whole-record offset.
- The database still carried `data/djdata_djs/...` paths after the layout move; 159 of 268 sampled tracks were
  silently skipped until the paths were repointed (both copies, 2026-09-24). Glob by id, do not trust `path`.
- A 10-second presence window is too short for techno (Anas): a loop matches anywhere. 30 s it is.
- The run's own locate (`claim_track_before_mixes`) only claims tracks named by seams in tier `tracklists`
  that are not failed; 1,676 seams were still tagged `skipped_cut` from the September trim and 1,073 were
  `failed` from old track failures, so the track fetch sat idle until they were retagged and reset.

### Where it stands and what comes next

Waiting on Anas's marks in `seams_lr_2026-09-24/MARKS.csv` (A aligned, B aligned, transition inside). If the
confident seams pass and the vote-only ones are mixed, the plan is: the speed-search speed-up, then
`mix_locate_once --page-link` over all 281 mixes (one CSV, the seam index), then the second ear test Anas asked
for on the seam mechanics (alignment shift and stretch, bands, bass swap, sweeps) using `measure_seam.py` on
windows cut by `recut_windows_bounded.py` from that CSV, and only then features. No window has been cut from
the new locate and nothing in `out/played/` should be read.

## How we find the tracks — two separate steps, and the first one is the suspect

**Step 1, get the audio file.** The 1001 scrape gives "Artist - Title" and nothing else. `fetch/track.py`
searches YouTube for that text, ranks the results by name, downloads the top candidate, and **accepts it
on the name score alone when that score clears 2.6**, before it ever looks at the audio.

```
accepted on the title text only          2,911 of 3,158
no preview existed to check against        175
actually verified by fingerprint            72
```

**Step 2, locate it in the mix.** `djdata_package/djdata/seam/locate.py`. The track is resampled to each
of nine candidate speeds, fingerprinted, and matched against a slice of the mix. Every shared peak pair
votes for one time offset. The best offset must clear 40 votes. It returns `rate` and `mix_t`, which is
**the mix time the record's own time zero falls on**, not where the DJ brought it in.

If step 1 fetched the wrong recording, step 2 cannot find it, and the seam has no usable anchor.

How often step 2 succeeds, over all 2,950 records in ready seams:

```
under  60 locate votes     18%      (the floor is 40)
under 100 locate votes     31%
```

## How we cut

`scripts/diag/recut_windows_bounded.py`. Same rule as Raveform, but the inputs come from our locate
rather than from a DTW alignment.

```python
t0 = max(0,       b.mix_t - PAD_S)
t1 = min(mix_len, a.mix_t + a.duration / a.rate + PAD_S)

PAD_S = 25.0    MIN_WINDOW_S = 60    MAX_WINDOW_S = 900
```

Output goes to `data/djdata/djs/windows_v3`. Measured on 149 windows: **149 of 149 within 0.026 s, and
the span the transition must lie in is inside the file 149 of 149.** Window length median 177 s, p90
440 s, max 744 s.

**Only 149 of 1,475 have been cut.** The rest is minutes of ffmpeg and about 5 GB.

## The cut is fine. Finding the record decides everything

Same audit on both corpora, wrong-record control on every seam:

```
                                    both records found   clean crossing   record not found
DJ, bounded cut, votes >= 150              92%            84% of those          8%
Raveform, its own windows                  93%            77% of those          7%
DJ, bounded cut, iTunes-verified           68%            79% of those         32%
```

**Once both records are found, the DJ cut is as good as Raveform's.**

```
cut                                       transition inside
old, listed 1001 time, 90 s before 210 after    never audited
b.mix_t +/- 120 s                               20 / 60   33%
bounded span, any tracks                        26 / 60   43%
bounded span, iTunes-verified tracks            27 / 50   54%
bounded span, locate votes >= 150               38 / 50   76%
Raveform, identical audit                       43 / 60   72%
```

Gating on both records scoring at least 150 locate votes keeps **719 seams in 95 mixes**, and 76% of
those have a clean crossing. So about **550 usable DJ seams today**.

## Why the two earlier cuts were wrong

| where | what it centred on | what that is |
|---|---|---|
| the run, `fetch/mix.py::_window_for` | the 1001 page's listed start time | accurate to the minute, rolls over hourly |
| the recut, `scripts/diag/recut_windows.py` | `coarse["B"]["mix_t"]` ± 120 s | where the record's own 0:00 falls, not the entry |

A record cued in 90 s deep enters 90 s after that window's centre. Measured: the incoming record first
sounds a median **22.5 s after the centre**, 30 of 35 after it, worst +102.5 s. And the outgoing record's
theoretical end falls inside that window in only **643 of 1,475 seams, 44%**.

The manifest's "transition inside 98.7%" was arithmetic. It cut at `entry - 120` and reported
`entry - t0`, which is 120 by construction.

**The same geometry is copied into seven scripts.** Anyone running `recut_windows.py`,
`seam_window_check.py`, `ear_test_djseams.py`, `align_windows.py`, `seam_reconstruct.py`,
`fp_bands_dj.py` or `seam_rebuild.py` recreates it.

## The measurement gap this causes

Same code, same controls, both corpora:

```
                                   measured    low    mid   high   bass
Raveform, 30 seams                   30/30    14.7   67.1   24.2   25.0
DJ, vote-gated, 49 seams             39/49     2.0    3.2    1.3    2.2
DJ, iTunes-verified, 50 seams        29/50     1.0    1.5    0.7    1.0
```

The floors the two corpora derive are almost identical, so the noise is the same. The difference is how
far above it the real records sit. A separation of 1.3 means half the DJ records scrape past their own
noise, which is luck and not evidence.

---

# CLOSED — do not try these again

## The iTunes check is not a gate. Stop using it to judge DJ tracks

`verify_match` against a track's 30 s iTunes preview answers "is this file the commercial release of
this title". That is not the question. The question is "is this the audio that plays in this mix", and
the check does not answer it.

Three independent measurements, all 2026-09-21/22:

```
on Raveform, where tracks are downloaded by id and cannot be wrong,
iTunes still calls them wrong                                        11%
on records that locate strongly in their mix, iTunes calls wrong      8%
on 100 records that iTunes calls CORRECT, invisible in their window  33%
```

That last one is decisive. A clean sample of 100 iTunes-verified records, and a third of them cannot be
found in the mix they belong to. iTunes verification carries no information about findability.

It also measures worse as a gate. Seams selected by iTunes verification give a median separation of 1.0.
Seams selected by locate votes give 2.0 on the same code.

**Use locate votes.** The iTunes preview has no further role in judging the DJ corpus.

## Refining the playback rate does not help. It slightly hurts

`align_record` was wired into `measure_seam --refine-rate` and run against an identical plain run on the
same 50 seams.

```
separation        mean    median          per record
plain            11.52      2.38          improved by >20%   11
refined           9.81      2.25          worse    by >20%   16

of the 34 records whose rate actually moved: improved 8, worse 16
shifts applied: median 0.22%, max 1.23%
```

The shifts were the size that theory said would matter, 0.22% against the 0.4% that costs a factor of
five in votes. They were applied and nothing improved. **Playback rate is closed as an explanation for
the weak DJ readings.**

A second result from the same run is more useful. **The envelope fit could not lock on to 66 of 100
records at all.** The envelope uses onset energy and the fingerprint uses spectral peaks, so they fail
for different reasons. When both fail on the same record, the simplest reading is that the record is not
in that audio.

---
# THE 2026-09-22 BLOCKER, moved to the archive

The 330 line account of the quad fingerprint work of 2026-09-22 (what was tried, the synthetic test
with a known answer, the two position bugs it caught, its three runs and its final verdict) is in
`docs/notes-archive/dataset_state_2026-09-22_blocker.md`, whole. It was superseded on 2026-09-24:
the mix files were the fault, not the instrument. Do not revive the quad fingerprint without reading it.

---

# FEATURE EXTRACTION — what we found, and the open question

## What was tested

Two tests on 2026-09-18, both on seam-corpus tracks, in `data/external/ear_test/d4_check/` and
`d4_pairs/`.

**Does a full track represent the same thing as its 30 s preview.** 184 tracks with both embedded,
1,280 dimensions, and the crucial split is by whether the download actually matched its preview:

```
                    n     cosine to own preview    own preview is nearest of 21
right recording   164                     0.962                     146   89%
wrong recording    20                     0.720                       6   30%

unrelated tracks, for scale             median 0.549, p90 0.806      chance is 5%
```

**Does it change how pairs rank.** 100 real pairs, the same pairs scored both ways:

```
score                  preview    full    full minus preview
raw_embedding_cosine     0.701   0.718              +0.017
gbm_edge                 0.597   0.628              +0.031
loudness_closeness       0.515   0.541              +0.025
onset_closeness          0.515   0.538              +0.023
model_a_cosine           0.600   0.614              +0.014
compatibility            0.631   0.634              +0.003
tempo_closeness          0.673   0.666              -0.007
energy_closeness         0.569   0.541              -0.028
key_closeness            0.614   0.582              -0.032
```

Also measured on 60 tracks: bpm identical on 45 of 60, key identical on 35 of 60, loudness difference
a median of −0.1 LUFS.

## What that settles

**Full audio and previews sit in the same space.** 0.962 against 0.549 for unrelated tracks is not a
close call. A model trained on preview features can read full-track features.

**Neither is better for ranking pairs.** The differences are small and, more tellingly, they point both
ways across features that all derive from the same audio. If full audio carried real extra information
the audio-derived scores would move together. They do not. That is stronger evidence than the sample
size allows any single number to be.

This matters because the old dataset's 28,460 tracks will never have full audio. It does **not** mean we
should use previews where full audio exists.

## Do not use iTunes previews for Raveform

**About 11% of them are a different version of the record that is actually in the mix.**

The 20 "wrong recordings" in that table are seam-corpus tracks, and Raveform tracks are downloaded by
YouTube id with no search, so the fetcher cannot have fetched the wrong record. Something in each of
those pairs is a different version, and it is not the full track.

The full track is right, and the mix proves it. On 60 seams, one per mix, both records were found inside
their own window with a median of 900 votes against a wrong-record control of 13, and Anas ear-checked
placement on 45 files with 40 right. The record on disk is demonstrably the one playing in the mix.
`seam_previews_fetch.py` looks the same track up on iTunes by artist and title, and iTunes has no idea
which of the extended mix, the radio edit or a remaster the DJ played.

So for the 6,579 seam tracks the preview is not a cheaper substitute for the full audio. It is a lossier
copy that is the wrong record 11% of the time, and we already hold 41 GB of the right ones.

Two consequences.

**For Raveform, drop the previews.** Extract from the full audio. The 5,989 files in
`data/interim/seam_previews/audio` stop being needed.

**For the DJ corpus, this is a measurement of the instrument.** On a corpus where the tracks are known
correct, the iTunes check still calls 11% of them wrong. That is its false-alarm rate, and it agrees with
the 8% measured independently from the locate side. The DJ corpus's 15% "wrong download" figure therefore
carries roughly 11 points of instrument error. The real wrong-download rate is much lower than 15%.

## Decision

**Extract the 6,579 seam tracks from the full audio.** 6,917 files, 41 GB, already on the VM, downloaded
by id. The 5,989 iTunes seam previews stop being needed.

## The open question — which features, over which span

There are two different needs and they have been treated as one.

**Track-level features, for choosing which record follows which.** Whole-track is right. That is what the
old dataset holds and what Models A, B and the GBM were trained on. Nothing changes except the source.

**Section-level features, at the seam.** A transition model does not need the average of a seven-minute
record. It needs what the outgoing record was doing in its last bars and what the incoming one was doing
in its first. A record with a quiet intro and a hard drop has a whole-track energy that describes neither
end of it. Nobody has built these.

**Hypothesis.** Whole-track features are too coarse to predict a transition, and the section actually
played is what carries the signal. The alignment already tells us which part of each record sits in the
window, so the played span is addressable for the first time.

**Why it is open.** It has never been measured. We do not know whether section features beat whole-track
features at predicting anything, and we do not know what span to take. Candidates: a fixed 30 s either
side of the seam, the whole overlap, the last and first phrase, or the cue-out and cue-in sections from
the segmenter.

**What would test it.** Take the seams where the measurement is solid, compute both feature sets, and see
which better predicts a held-out measured property of the same seam, for example overlap length or
whether the bass swapped. If whole-track does as well, the simpler thing wins and section features are
not worth building.

**The constraint.** Section features depend on the alignment being right. That is settled for Raveform and
is exactly what is unsettled for the DJ corpus, so this is a Raveform job first.

## Status

Extraction itself is not blocked. The audio, the discogs-effnet model and the extractors are on the VM.
GPU quota is 0, so it runs on CPU. What is undecided is the span, not the ability to run it.

# HOW THRESHOLDS WORK NOW

Every floor used by the measurement scripts is derived from controls run on that seam, in that band, on
that audio. `scripts/diag/floors.py`.

```
MIN_CONTROLS = 3     one control is a single draw of the noise
MARGIN       = 2.0   a real match must beat the loudest wrong record by this factor
ABSOLUTE_MIN = 4
```

Every row carries `control_n`, `control_max`, `floor` and `separation`, so the evidence for a threshold
travels with the number it produced.

This exists because the old constants were picked, not fitted. On Fred's 48 kbps audio three control
records by a different DJ scored 43, 47 and 58 while `MIN_VOTES` was 40, so the floor sat under the noise
and everything between 30 and 80 passed. On Raveform's audio the same control sits at 13.

**The constants inside `locate.py` and `fetch/track.py` have not been changed.** Locate still uses a flat
40 and the fetcher still uses a name score of 2.6.

---

# WHICH CODE TO USE (updated 2026-09-27)

The package replaces the diag scripts for every job below. The 59 untracked diag scripts were deleted
on 2026-09-30, after both VM runs; all 61 untracked ones are kept at
`s3://aidj-telfy/archive/scripts_diag_untracked_2026-09-30.tar.gz`. `dj_previews_fetch.py` and
`seam_previews_fetch.py` stay, since nothing replaces them. The 18 tracked mixer diagnostics in
`scripts/diag/` are untouched.

| job | use | replaced |
|---|---|---|
| find every record in a mix | `djdata locate` (`djdata/seam/locate.py`) | `mix_locate_once.py`, `locate.py::locate_one` (now `legacy/locate_slice.py`, bug noted) |
| pair records and bound the window | `djdata pairs` (`seam/pairs.py`) | the hand pairing in `seam_ear_test.py` |
| cut a DJ window and check it | `djdata cut` (`seam/cut.py`, audit at both ends) | `recut_windows_bounded.py`, `audit_recut.py`, `recut_windows.py`, `seam_window_check.py` |
| cut a Raveform window | the manifest's windows, adopted by `djdata cut` under `config.yaml` | `manifest/raveform.py` cut them |
| measure bands, bass, presence, loop | `djdata measure` (`seam/measure.py`, `bands.py`, `bass.py`, `presence.py`, `loops.py`) | `measure_seam.py`, `fp_bands*.py`, `fp_bass*.py`, `fp_presence*.py` |
| tempo and bars | `djdata tempo` (`seam/tempo.py`, the mixer's kick autocorrelation) | `transition_labels.bar_seconds` (Raveform beats only) |
| label a transition | `djdata label` (`seam/labels.py`) | `transition_labels.py` |
| clips for Anas | `djdata ear-test` (`seam/eartest.py`) | `seam_ear_test.py`, `locate_lr_test.py` |
| check a DJ track is the right recording | `djdata locate`: found in listed order | `verify_dj_tracks.py`, the fetcher's name score |
| match a Fred segment to a show | `djdata locate` on the segment under the candidate mix id: three or more records found in listed order | `fred_match2.py` (play order by hand), `fred_match_segments.py` (by votes, proven not to work) |
| fetch previews | `dj_previews_fetch.py`, `seam_previews_fetch.py` | — |

**Closed and not ported, by decision:** rate refinement (`align_windows.py::align_record`,
`measure_seam --refine-rate`, `seam_rate_envelope.py`): it made the readings worse.

**Dead, do not revive:** `djdata/seam/gains.py`, `analyse.py`, `params.py` (the gain fit failed its
wrong-record control), `seam_rebuild.py`, `seam_reconstruct.py` (the rebuild metric scored a wrong
record as well as a right one in 6 of 12), `refetch_wrong_tracks.py` (built and does not work).

---

# RUNNING IT (updated 2026-09-27)

VM `aidj-data`, c6i.4xlarge, 16 vCPU, 30 GB. Its address changes; use `scripts/vm/vmssh`. Stop it
after every use.

```
locate         14 workers         about 1.5 GB per worker (a two hour mix's hash table); watch free -g early
cut            16 workers         ffmpeg stream copy, IO bound
measure        16 workers         each record fingerprinted over the stretch that can sound in the window only
tempo          16 workers         about 4 s per record
```

Laptop reference: 10 h of mix audio located in 61 min at 4 workers; 70 seams measured in 37 min at 4.
The commands are in `docs/DATA_PIPELINE.md`.

---

# FRED, separate job

Parked until the rest of the DJ data works. He is the hardest case and needs his own attention.

- Four sources. **Three of them, including the 108.53 h marathon, are 48.7 kbps HE-AAC**, the lowest
  YouTube serves. The normal fetch gets about 130 kbps opus.
- 42 segments cut, every cut within 0.046 s. **18 solo, 24 b2b. Only the 18 solo go into profiling.**
- **Vancouver is proved.** Four of his own records found in that segment in exact play order, 406 to
  3,154 votes. `c55b5a562e` is `fred_19_vancouver_fred.m4a`. The other ten cities are unproved.
- Vote count cannot separate his shows, because the tour repeats its own USB. **Play order can.**
- Commercial records never match, because he plays his own edits. Four of ten tracks per show is the
  realistic yield, and his wrong-download rate is 38%.
- **Zero seams exist for his eleven tour mixes.** All eleven are `pending` and the segments are joined to
  nothing in the database.
