# The plan

Anas's file. It holds the first plan, the ten-step roadmap that replaced it, and how far each step is.
## MASTER ROADMAP — "Data-driven DJ mimic" (final, agreed 2026-09-09; supersedes the short locked plan above)

**Principle.** The mixer's signal path stays deterministic and ear-verified. The learned parts make the decisions: which track, how
long, which move, what parameters. Every learned part must beat the rule it replaces in a blind listen before it replaces it; the rule
stays as the floor. Working order for every feature: verify the input measurement → unit tests → one pair → full set. Small modules,
one clear path, no fallbacks.

**The regression set is the standing test bed.** Every real failure becomes a pair; loop pairs, tempo-ramp pairs and future features get
pairs; the numbers-only test runs before any mixer change; its tracks are excluded from all training. Open item: the kick verifier's
gate is deliberately strict (a majority-of-windows gate would correct 7:00 and 19:00) — Anas's ear decides.

**Key, settled.** Planner keeps veto-off, soft key term (KEY_WEIGHT −0.2) and clash cap. Mixer does nothing with key. Root readings right
~3/4, mode unreliable in every detector (essentia 14/21, CNNs 8/21 vs published keys, themselves algorithmic); a ±1 st shift was inaudible
to Anas. Melodic/trance sets watched by ear for far-key overlaps (compatibility tiers still shorten them). Not reopened without a new ear
result.

**Step 1 — Analytics notebook (text data only).** Sources: 2,834 tracklists (1,443 with start times on ≥95 % of tracks), catalog 28,460
tracks with features, play counts, mix_profiler curve shapes, DJ/genre list. Questions: play length when energy rises/holds/falls around
the change, by DJ, genre, fame, first vs last slot; which tracks get long/short plays (famous, own, remixes); curve shapes per DJ/genre;
key relations DJs use; tempo drift within sets; tracks per hour per DJ. Output: notebook Anas reviews + findings table read by steps 2
and 8. Part two when the seam table arrives: transition behaviour by role/genre/DJ.

**Step 2 — Roles, play length and window choice (planner).** At plan time the curve gives each slot a target; the role is how it moves:
climb / hold / peak / release (+ first, last). Role → play-length range + transition-length range, numbers from step 1 (later step 5).
Nothing per track precomputed; `_choose_window` takes its length from the role instead of GENRE_PLAY_MINUTES and still flexes to section
lines. Farrago rule: a cue-out must not begin a breakdown unless the role asks for one (= the start/end slot logic rebuild). Test: role
statistics vs real sets; one rendered set with visibly short and long slots.

**Step 3 — Energy and loudness check on rendered output.** Per-track measured energy and loudness of the finished mix vs planned target and
set level, in the render report and regression README; flag when a slot misses by a set margin or the level moves. Run first on the five
listening sets and the Fred set.

**Step 4 — Clean evaluation before any retrain.** Split by mix AND DJ AND track; regression tracks excluded. Every model number next to
baselines on the same held-out data: random, popularity, BPM+key heuristic. Metrics: next-track hit@k / MRR (Model B), pair AUC (GBM,
Model A) vs heuristic, set-level share of planned pairs adjacent in real sets vs chance. New pair feature: rhythmic compatibility (the
21:00 hat-pattern clash). Blind listening protocol: same pool, three orders (model / rules / a real DJ's), same mixer, Anas picks. Known:
Model A raw 0.622 vs BPM-only 0.624; B's +17 % MRR is relative; old split leaked.

**Step 5 — Seam pipeline (real transition ground truth), local first, then VM.** One resumable command: mix pages from the 1001tracklists
list (they have start times) → download mix audio from the page's link → fetch + verify the two tracks around each seam (fetcher +
fingerprint) → mix-to-track alignment → per-band gain decomposition with the two known sources (KAIST: Kim et al. ISMIR 2020, Kim/Yang/Nam
NIME 2021; code mir-aidj/transition-analysis). One row per seam: overlap bars, cue-out/cue-in on each track's structure, bass swap timing,
filter/EQ moves, level ride, cut vs blend, tempo change, DJ, genre, slot role. Test locally on 5–10 mixes of DJs we hold tracks for; run
on the VM (raw audio stays there, seam table + alignments come back); first 50 seams checked by ear before anything trains on them. The
28 mixes downloaded 2026-09-08 (data/raw/dj_mixes) only if their tracklists get scraped; swap the two shared bills. Adding DJs later is a
re-run, Fred first.

**Step 6 — Learned transitions and tempo ramps replace the type rules.** Recipes become parameters (overlap bars, bass-swap point, EQ
shape, level ride, cut/blend, tempo change) predicted from pair features + rhythmic compatibility + slot role + DJ profile, trained on
the seam table, evaluated on held-out seams (bar error, cut/blend agreement), then blind-listened against the seven rule types. Mixer
gains a per-seam tempo ramp within the stretch limits so a model-liked pair is not dropped for tempo alone. Style = conditioning on
genre/DJ. Rules stay as baseline until beaten. Prior art: DJtransGAN (ICASSP 2022) end-to-end only matched good rules → learn parameters,
not audio.

**Step 7 — Loops + tension bass cut (one designed move).** Mixer-decided from role + audio, reported, rare, role/profile-gated. Loop: 4/8-bar
phrase with identity (vocal/melodic over low kick share; block features + a vocal/melodic detector, a sub-task) at the outgoing cue-out,
repeated 2–4× with movement (filter opening, bass cut, level), ending on a phrase line where the incoming drop lands. Tension: both
records' bass off for a phrase or two, back together on the drop. Recipe unchanged (loop = tail material + high-pass). Stationary tails
tame messy seams. Loop pairs join the regression set; frequency by ear.

**Step 8 — DJ profiles, Fred in the data, retrain.** `dj_profiler.py` + `dj_profiles.json`: per DJ — pool (own tracks and share, artists,
labels), tempo, curve shapes, play length per role, key behaviour, transition parameters, move frequency; planner priors, role lengths,
transition conditioning; a prompt naming a DJ selects it. Fred: add https://www.1001tracklists.com/dj/fredagain../index.html to
src/data/tracklists1001_client.py (52 DJs now), scrape, fetch the tracks he plays that the catalog lacks, run his mixes through step 5.
Retrain A/B/GBM on the clean split with the re-keyed catalog (root only; key override table from full-track readings for tracks we hold,
growing with every render). Tests: profile statistics of a generated set vs the DJ's real sets; Anas's blind name-the-DJ test.
Expectation: fans say "in his style"; one-off edits/mashups are not reproducible.

**Step 9 — Intent parser (Phase 10).** A capable LLM maps a GENERAL vibe prompt to a small structured plan: genres, tempo range, length,
energy curve as numbers, mood words → roles/recipes, optional DJ profile, named tracks to include, a surprise knob (how often less likely
choices are taken). Everything downstream deterministic; templates are examples of the same schema; gaps filled from data defaults.
Named tracks fuzzy-matched to the catalog and pinned into slots; tracks outside the catalog via add-track-by-name (iTunes preview lookup →
features → fetch). Test: plan diffs template vs vague; one prompt with two profiles → visibly different plans.

Status 2026-12-08: the prompt-to-arguments part is built (`src/intent/request.py`, `make_mix --prompt`), with genre, DJs, energy, shape,
transitions, tempo and length, at most two questions, and a golden set of 59 cases. Named tracks, the surprise knob and FastAPI are not.
Detail in `docs/REQUEST_PARSER.md`.

**Step 10 — Gimmicks.** Small library of moves (volume cut/stutter, spinback, echo-out, filter sweep, a cappella drop, bass drop-out) as
options on any recipe, role/profile-gated, measured from mixes where step 5 can see them, otherwise ear-tuned. Last.

**Sequencing.** Build the step-5 pipeline first (long pole) and start the VM run; do steps 1–4 while it runs; extend the notebook when the
seam table lands; then 6–10. Steps 1–4 are not rebuilt by the seam data, they gain columns. Step 6 waits for data.

**Confidence.** High that learned decisions match real DJs better than rules on numbers; moderate that the first pass sounds better by ear
(measurement noise → the 50-seam ear check); low risk of regressing (rule floor). Prior art: KAIST mix analysis + transition
reverse-engineering (open code); DJtransGAN matched but did not beat rules; 2018 DnB auto-DJ: quality limited by analysis, not rules.

## Step 5 amendment (2026-09-10): Raveform + djdata package

Step 5 no longer scrapes and aligns 1001tracklists mixes for the bulk of the seam table. The KAIST Raveform dataset
(data/raw/raveform, CC BY 4.0) supplies the pairs, YouTube track ids, mix links and a mix-to-track alignment good to
about a bar. Filtered (year ≥ 2014, match rate ≥ 0.5 on both tracks, gap ≤ 60 s) it holds 14,080 seams in 2,084 mixes:
tier 1 = our named DJs (1,474 seams), tier 2 = 2016+ in our genres (12,606). Black Coffee and Fred again.. are not in it
and keep the old 1001 path (scrape → media link → fetch by name → fingerprint coarse anchors → same analysis).

The gain extraction was proven before any pipeline code (7 rendered seams with mixer truth, then a real Adam Beyer seam):
stretch-free per-beat two-record fit on 8 sub-slots × bins, alignment within 9 ms from a one-bar coarse guess, bass swap
exact in 13/14 runs, outgoing record's band gains within 1 dB, -6 dB crossings within 2 (outgoing) / 5 (incoming) beats.
Known limits: entry of a slow bed ±1–4 bars (use the -6 dB crossing), quiet record's high band unreliable below -10 dB,
filter sweeps inside a band misread with 3 bands (try 6). Filter-sweep frequency is dropped for launch.

Implementation: djdata_package/ (pip install -e), config.yaml with workers {mix 1, tracks 4, seams 4}, sqlite resume
log, outputs seams.csv / curves.csv / qa.csv, `djdata archivable` for S3 moves, one CLI subcommand per stage for
Airflow. Verified end to end on one mix (7 seams, 2 min wall clock, 30 s analysis per seam). VM: c6i.4xlarge, gp3 300 GB;
first command on the VM is `djdata probe` (YouTube from a datacenter IP is the main risk).

## Status 2026-09-13 (session hand-off)

VM `aidj-data` (c6i.4xlarge, us-east-1, 200 GB) launched and set up to the manifest step, then stopped (no Elastic IP: IP changes
on start). YouTube from a datacenter IP is solved and verified on the laptop: incognito-exported cookie file + deno + yt-dlp[default]
+ player_client=default,web_embedded (yt-dlp issue 17389); config keys `download.cookies_file`, `download.youtube_player_client`;
PR 7 merged. Old S3 bucket deleted, data copied to `aidj-1` (us-east-1, old AWS account). Next: start instance, copy the
cookie file, run the VM prompt (probe, smoke test), then `djdata run` tier 1 in tmux; qa.csv review; tier 2 by config.

## How far each step is, 2026-12-17

| step | state |
|---|---|
| 1 analytics notebook | built, appendix open (`docs/DJ_DATA_REPORT.md`) |
| 2 roles, play length, window | play time and cue points come from the style groups in a planned set; roles are not built |
| 3 energy and loudness check on the render | not built |
| 4 clean evaluation | done 2026-10-14, split by whole DJ, one pair model replaced three models (`docs/PAIRING_EXPERIMENTS.md`) |
| 5 seam pipeline | done, 6,731 measured transitions (`docs/DATASET_STATE.md`) |
| 6 learned transitions | a style's shares and one real DJ transition per join drive the mixer; no trained transition model, because the tracks do not predict the type (`docs/TRANSITION_EXPERIMENTS.md`). A tempo change is a cut with an echo, a ramp is not built |
| 7 loops and tension | tension recipe, repeat, skip and bass cut built; a short loop is not |
| 8 DJ profiles | style groups and DJ cards built, Fred again in the data; his sets are not good enough yet |
| 9 request from a sentence | built 2026-12-08, with a chat while the set plays; named tracks and the surprise knob are not |
| 10 gimmicks | echo and fader cut built; spinback, stutter and scratch are not |

Beyond the plan: a web app with live rendering (`docs/WEB_APP.md`). Next is the deployment (`docs/TODO.md`).

What the mixer sessions of September settled by ear, so it is not reopened without a new listen:

- **The seam.** The kick decides unless the other bands agree on something else by more than 60 ms and
  less than half a beat. Then the kicks of both tracks are compared one by one and the shift is corrected when most windows
  agree (p01 went from +121 to +14 ms). Tracks without a steady kick cannot use that check. A method that trusts each track's own beat grid measured better and sounded worse.
- **Loudness.** The overlap opens at the level of the last bars heard and ends at the incoming track's own level.
- **Key.** Anas heard no difference between a shift of -1, 0 and +1 semitone. No detector is right on
  major or minor often enough (14 of 21 at best). The mixer does nothing with key. The planner's key rule
  went too, on 2026-10-14. Also tried: finding the best shift from the two tracks' notes over the overlap (every shift scored
  about the same), and three detectors voting (right on 8 of 13 where they agreed).
- **The regression set** (`tests/regression/manifest.json`, `python -m scripts.regression_set`) holds 15 hard and
  plain pairs, every seam on a whole minute. New real failures are added as pairs.
  `pytest -m regression tests/test_regression_set.py` compares the pairs he approved.

---

The first plan, word for word. It is kept as the baseline.

# AI-DJ — Plan (rev. 2026-07-07)

> ORIGINAL PLAN, restored verbatim 2026-09-02. Everything above the divider is
> the pre-session plan as written on 2026-07-07/09. Do not edit it — it is the
> baseline for measuring drift. Session work is recorded below the divider.

## What happened
`embeddings.parquet` was corrupt: `DiscogsEmbedderGPU._mel_patches` fed `log10(mel)`
to discogs-effnet instead of essentia's `log10(1+10000·mel)` frontend. All signal
probes and the failed contrastive training ran on garbage. **Fixed + re-embedded
all 28,460 previews** (validated: cosine 0.9991 vs essentia wrapper).

## Signal (fixed embeddings, full data)
| Probe | corrupt | fixed |
|---|---|---|
| genre same/cross | 0.503 | **0.686** |
| next-track (raw cosine, 40k pairs) | 0.50 | **0.630** |
| next-track (MLP probe) | 0.52 | **0.688** |
| same-mix vs cross-mix | 0.515 | **0.602** |
| same-DJ (in-genre) | 0.517 | **0.569** |

Baselines to beat: BPM 0.624, combined scalars 0.597, MLP probe 0.688.

## Models
1. **A — Track Tower (now):** MLP(1287→256→128), NT-Xent, consecutive pairs =
   positives, genre-blocked in-batch negatives + ChromaDB semi-hard negatives
   (band recalibrated to [0.15, 0.40]). CPU-trainable ~1-2h.
2. **B — Sequence Model (next):** small transformer over mix history
   (A-embeddings + position + deltas, genre/DJ tokens) → InfoNCE next-track
   embedding prediction. Context tower of the two-tower retrieval.
3. **C — Transition Critic (v2):** real transitions (cut from downloaded mixes
   via validated timestamp alignment) vs synthetic splices. Judges rendered audio;
   also the evaluation metric vs real DJ mixes.
4. **D — DJ/style profiles (cheap, ongoing):** per-DJ BPM/energy-arc/transition
   stats → ~10-15 style archetypes (only 48 DJs have ≥2 mixes).

## Inference pipeline (unchanged)
prompt → intent (genre, energy curve, BPM, profile) → ChromaDB candidates →
A+B ranking + hard rules (BPM ±3%, Camelot, phrase alignment) → beam search →
segmenter picks played section per energy curve → mixer renders.

## Segmenter (Phase 7, inference on full tracks)
madmom beats → bar/phrase grid → per-bar RMS/onset/flux/kick features →
SSM novelty boundaries snapped to phrases → intro/buildup/drop/breakdown/outro
labels → energy curve selects sections (minimal = skip drops, long buildups).
v2: learn cue-point priors from aligned mix audio.

## Overlays ("w/" tracks)
4,615 simultaneous events in raw scrape (currently filtered out). v2: mine rules
(P(overlay|genre,position), key-delta≈0, phrase-aligned entry); rendering needs
stem separation — park until core loop ships.

## Data decisions
- Previews: sufficient for A + B. Full original tracks: never needed.
- Mix audio (yt-dlp search + duration check + preview-DTW verification — all
  validated): phase 2, for critic + played-segment fine-tune.
- Val split: `data/processed/split_mixes.csv` — mix-level, 15% per genre, frozen.

## Status (2026-07-08)
- [x] embeddings fixed & re-embedded (`embeddings.parquet` = fixed; corrupt kept
      as `*_corrupt_backup.parquet`); ChromaDB re-indexed
- [x] features merged (28,460 × [embedding + bpm/key/energy/…]); split frozen
- [x] **Model A** trained (z-scored inputs + scalar branch): val adjacency AUC
      0.663 vs raw 0.622 / BPM 0.624. 50 epochs is the sweet spot (150 overfits).
      Inference must apply `models/encoder_norm.npz`.
- [x] **Model B** (train_sequence.py, causal transformer + genre token, InfoNCE):
      val next-track MRR 0.0428 vs 0.0365 context-free baseline (+17%),
      median rank 870 vs 1138 (~4,700 candidates)
- [x] **Edge scorer** (edge_scorer.py → models/edge_gbm.pkl): val AUC ~0.69
- [x] **Planner** (predict_model.py): beam search over Model B context + GBM +
      hard rules (BPM ≤5%, Camelot ≤2, one track per artist) + energy curves
- [x] **Segmenter** (audio_segmenter.py): phrase-aligned sections, tested on 4 tracks
- [x] **Mixer** (audio_mixer.py): first mix rendered — 6.6 min @ 117 BPM,
      16-bar bass-swap transitions (data/external/first_mix.mp3)

## Next
- [ ] Listen-test the mix; tune segmenter/mixer from what the ears say
- [ ] Wire transition-type → overlap length (genre params in CLAUDE.md)
- [ ] Jamendo full-audio source → connect planner to mixer end-to-end
- [ ] Claude intent parsing + FastAPI (Phase 10)
- [ ] DJ style archetypes (48 multi-mix DJs → ~10-15 clusters)
- [ ] v2: mix-audio corpus (downloader/aligner validated), transition critic,
      learned cue-point priors

## Known issues — listening tests (2026-07-09, collecting before fixing)
1. **Transition classifier doesn't know the set's intent.** It fires on measured
   pair features only — a chill mix got a SLAM (ΔE 0.18 between windows, rule 1
   fired). Fix direction: pass curve/mood into classify_transition and gate
   types (chill → demote slam/rise to blend/melt; peak → allow).
2. **Audio quality is not good.** Suspects, in likely order of impact:
   - time-stretch is librosa phase vocoder (rubberband CLI not installed) —
     smears transients/kick; install rubberband-cli or pin stretch ≤ ~3%
   - double lossy: YouTube AAC (~128k) → decode → 192k MP3 re-encode
   - RMS gain matching (not LUFS) can pump quiet/loud tracks
   - band-split EQ uses butterworth sosfilt (non-linear phase) — possible
     smearing around crossover during transitions
   - beat grid: librosa beat tracker phase errors → sloppy bar alignment in
     overlaps
3. **Short YouTube edits slip through**: duration filter is >120s; planned
   tracks need ≥ ~4 min (two windows got cut to ~1 min: Digweed remix, VIP
   Business).
4. **"ID" tracks reach the planner** (e.g. "Massano – ID") — filter
   track_name == ID/Unknown at pool build.
5. **Beat misalignment** — melodic_house_chill.mp3, transition 1
   (Slove → Mosca, FADE 16 bars, ~3:10): beats audibly not locked during the
   overlap. Likely causes: per-track downbeat/beat-grid phase error (grids are
   estimated independently, never cross-checked at the seam), beat-tracker
   drift across the window, constant-ratio stretch vs real tempo drift inside
   the track. Fix direction: micro-align at each overlap start via onset-
   envelope cross-correlation (±½ beat) between tail and head, on top of the
   bar-grid placement.
6. (collecting more from listening…)
