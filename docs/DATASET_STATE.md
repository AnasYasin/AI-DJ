# Dataset state, 2026-12-17

What is measured, how good it is, and what was tried and closed. The layout is in
`docs/DATA_ARCHITECTURE.md`, how to run the pipeline in `docs/DATA_PIPELINE.md`.

| | Raveform | DJ data (seven DJs) |
|---|---|---|
| tracks held in full | 6,917 | 5,294 |
| mixes | 939 | 286 |
| transitions measured | 5,060 (4,723 in the dataset) | 2,617 (2,008 in the dataset) |
| how a track is found in the mix | Raveform's own alignment | our fingerprint locator |
| blends that beat-match, median mismatch | 0.05 % | 0.05 % |

**What the runs taught, in short.**

- The right mix file comes first. In September most DJ mixes had been picked by a YouTube title search and were
  other sets, so no track could be found in them. Every mix now comes from the link on its own 1001 page.
- A DJ repeats parts. Presence is read per 30 s window at any offset, which follows loops. With one offset
  52 of 100 transitions were usable on the sample, with any offset 70 of 98.
- Key lock matters. The locator first tried speeds by resampling only, and half the tracks are played with
  key lock. Trying both took the beat-match mismatch from 0.82 % to 0.05 % (2026-10-09).
- Windows cut from webm start up to 10 s early. `seam/cut.py::file_start` takes that off. Without it 13 of 14
  wrong readings still passed as measured, so filter on the separations and not on `measured` alone.
- Tempo from the kick is right on 97 % of tracks between 115 and 135 BPM and on 28 % above 150, because the
  hint is wrong there. Raveform's were corrected with its beat annotations (6,767 of 6,905 trusted). The DJ data
  has no drum and bass.
- A listed time is only a hint. Windows cut around it held the transition on 33 %, windows cut from where the tracks were really
  heard on 76 %, and Raveform's on 72 % by the same check.
- Anas checked the placement of 45 Raveform clips by ear, 40 right, and the two he marked off were loops. The measured entry,
  exit and bass swap times of Raveform have not been checked by ear.
- Anas heard the clips of 2026-09-25 and called placement, cut and labels right. The type signatures have not
  been checked by ear.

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

# How the old and the new data are used (Anas, 2026-10-07, updated 2026-12-17)

- The pair model trains on the plays of all three sources. Order is all it needs.
- How to mix is learned from the measured sources only, since only they have measured transitions.
- The planner's pool is every track. A live set uses only tracks held in full on the machine.
- An old track's numbers come from a 30 s preview. On 150 of them fetched in full the BPM was within 2 % on
  81 % (drum and bass 47 %), the key the same on 69 %, and loudness and energy off by half to three quarters of
  the spread between tracks. A rule derived from features is measured on the full tracks.
- The split is by whole DJ, so no validation DJ is ever trained on.
- **No medians for a DJ (Anas, 2026-10-12).** A profile carries the whole distribution. Fred again slams half
  his changes in a few bars and layers a fifth of them for 64 bars or more, so his median of 6 bars describes neither.
- The mixer measures every track itself at render time and does not depend on which source it came from.

**Open.** An old track has the genre of the first set it was listed in. 882 tracks sit in sets of two or more
genres (counted 2026-10-09). Options are the most common genre, every genre, or the genre from the audio.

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

## A second fingerprint (quads, 2026-09-22) is only a second opinion

It survives 5 % faster and 3 % slower and gives the exact position and speed. It is far less sensitive. A track with 40,389 votes
in the main method got 87, only 11 of 30 tracks known to be present cleared a strict floor, and it takes 90 s a track. A yes is
sure, a no is not. No parameter was tuned. The fault it was built to find was the mix files.

## Also tried and failed

- Fetching a wrong track again. 0 of 8 recovered, the uploads are restricted. A fresh cookie file changed nothing.
- Presence by one offset, or by a share of the track's loudest window. Both lose a DJ who loops.
- A 10 s presence window. Too short for techno, a loop matches anywhere. 30 s is used.
- Picking a show by vote count, see `docs/FRED_AGAIN_SETS.md`.

# PREVIEWS AGAINST FULL AUDIO, what was settled (2026-09-18 and 2026-10-07)

- Both sit in the same space. A track's preview is 0.962 similar to its own full audio (164 right recordings),
  unrelated tracks 0.549.
- About 11 % of the iTunes previews of Raveform tracks are another version of the track. Raveform downloads by
  YouTube id, so its full track is the one in the mix. Use the full audio wherever it exists.
- For choosing the next track the whole-track average is the best span. The played part and the bars at the
  transition are within noise of it (`docs/EMBEDDINGS.md`).

# HOW THRESHOLDS WORK NOW

Every floor used by the measurement scripts is derived from controls run on that seam, in that band, on
that audio. `djdata_package/djdata/seam/floors.py`.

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
