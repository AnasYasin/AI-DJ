# TODO (2026-12-17)

What is agreed to build. How each one is built gets decided when it is started.

## 1. Deployment (now)

The pipeline is built (2026-12-17), how it works and the steps to switch it on are in `deploy/README.md`. Agreed with Anas: GitHub
reaches the server through AWS Systems Manager and no SSH, images are in a private ECR, an update waits up to 30 minutes until
nobody listens, and the paid AI tests run on a merge to main only.

**Left, in order**

1. Anas merges the pull request.
2. The one-time steps in `deploy/README.md`: AWS roles and address, data to S3, the secret, the server.
3. Voice lines for the whole library, below.
4. First deployment, then a load test with 5, 10 and 15 listeners, then protect main.

**Disk.** 72 GB for the 12,211 tracks (counted on S3), about 1 GB of tables, 10 GB stretch cache, an estimated 25 GB for the
system and images. About 108 of 120 GB, with an alarm at 80 %.

**Voice lines** exist for the 2,886 tracks on the laptop. The other 9,300 are made once from the stored embeddings, with the data
package's `djdata voice`, and go to S3 (item 5). The server only copies them. Until then those tracks blend without knowing where
they sing.

**Security.** Closed on 2026-12-17: the measured style table is out of both AI prompts (a test guards it), only a user and an
assistant can speak in a request, the model reads the last 19 chat lines, a log message has a size limit, and the `innerHTML`
writes of the page hold only numbers. In place before: the AI has no tools and fills closed fields, code decides what is planned,
500 characters per message, a daily limit on paid calls, a password page, at most 6 listeners.

Open: a monthly spend limit in the Anthropic console (Anas), and a longer password before a public link.

**After it runs.** Sentry for errors and uptime, CloudWatch for memory and disk, Dependabot weekly, a GitHub release per version
tag. The render time of each part and the tokens of each paid call go into the set's log. MLflow tracing is left out, the installed 2.13 has none for Anthropic and an upgrade touches the `pyarrow<16` pin.

**Open with Anas.** A domain for HTTPS. Testers first with the password and the full library, and only freely licensed music for
the public link (`docs/DEMO_MUSIC.md`)?

## 2. How the sets sound

1. Anas's verdict on the channel-by-channel transitions. `REAL_MOVES = False` in `src/audio/channels.py` goes back.
2. Beats drift about 52 ms in some transitions, in the old and the new way.
3. Real DJs use a filter on 26 to 32 % of long transitions. Today one is used only when the copied transition had one.
4. The open list in `docs/TRANSITION_EXPERIMENTS.md`, "The design that follows".
5. A chill set starts too low on energy. Its curve opens at the pool's 15th to 20th energy percentile, real sets at the 38th to
   53rd (median over 3,709 sets). Heard 2026-10-15.
6. R2 against R3 stretching, after the deployment (Anas).

## 3. A club or radio setting

A flag on the request. Measured 2026-10-15 over 3,937 mixes: tracks play shorter live than on radio in house and techno genres
(house 2.70 against 4.40 minutes), keys, energy and tempo are the same. The table is in `docs/TRANSITION_EXPERIMENTS.md`. The
setting is unknown on 1,603 mixes, mostly the DJ data, whose YouTube titles would settle it. The rule on titles: a show name or a
number means radio, "@", a venue, a festival or "club" means live.

## 4. Stems for the whole library (Anas runs it on a VM)

Demucs htdemucs, `src/features/stems.py`. It lets a set play the vocals of one track over the music of another, or hold a
new vocal back until the old one is gone. The mixer has no stem move yet.

- Decided 2026-12-15: keep only the vocals file. The music is the track minus its vocals, and bass stays with the EQ.
- Measured on the laptop, 5 tracks: half a track's length to split, 1.9 GB of memory, about 3 MB per minute of vocals. 1,226
  hours of audio, about 220 GB as a first estimate. GPU speed is not measured, time 20 tracks first.
- To build before the run: keep vocals only, a GPU switch, `--workers`.
- His ear passed the stems of two tracks. The other 25,459 tracks are previews and cannot be split.

## 5. Where a long overlap is possible

A voice line says per second whether a track sings (`src/features/voice.py`, from the stored embeddings, no audio read). The
mixer is told how long two tracks can overlap before both sing, and still decides (Anas, 2026-12-15).

- Against the Demucs vocals, 35 tracks: AUC house 0.94, tech house 0.87 to 0.91, techno 0.72 to 0.75, trance 0.70 to 0.77,
  melodic house 0.73 to 0.80, drum and bass 0.39 to 0.56. A head trained on our own stems gave 0.77 over all, no better than 0.80
  to 0.82.
- Both tracks are busy in the mids for 58 % of a real overlap against 67 % at random places (3,037 transitions).
- Only the tempo gap changes how long DJs overlap. Under 1 % gap 34 % are 32 bars or longer, over 8 % gap 11 %.
- To do: the lines for the whole library, then check `VOICE_OK` on real overlaps.

## 6. A critic that judges rendered transitions (Anas, 2026-11-23)

For each join the mixer renders a few short versions, a model trained to tell real DJ transitions from ours scores them, and
the best one the set's budget allows is kept. The real side is the 6,731 measured transitions, the other side renders of
the same pairs. It needs the mixer to render one join alone, the plan to keep more than one candidate per join, and the
budget of types to be a limit on the whole set.

## 7. The planner's downloads use the data pipeline's code (Anas, 2026-10-15)

`djdata_package/djdata/fetch/track.py` is the stronger one: several search queries, SoundCloud beside YouTube, artist and
version checks, the block handling with cookies. The search in `src/data/track_fetcher.py` would call it and lose its own.

## 8. Small fixes

- The mixer spells the genre "drum and base", the dataset "drum and bass", so its play length, phrase length and halved
  overlaps never apply (`src/audio/audio_mixer.py`, still so on 2026-12-17). The half tempo reading of that genre comes with it.
- 31 pairs of one track under two spellings among the held tracks. The one-artist rule cannot see them. Merge at export.
- 706 held tracks have a radio show or a time stamp in their title. Clean at export.
- The chat does not understand "20 more minutes" and "shorter" (golden set, 2026-12-17). "Hard" should mean peak energy.
- DJ data left out so far, lists in `data/djdata/djs/lists/`: 248 mixes without start times (`untimed_mixes_deferred.csv`, Fred's 8
  first, 106 are Sultan + Shepard's) and 317 mixes over the cap (`dj_profiling_mixes_skipped.csv`).
- 1,111 Raveform transitions have the mix part and one of the two tracks. The other track can be searched by name. Nobody has tried
  it, so the hit rate is unknown.
- How long a track plays and where it starts, predicted per track from `played_from_s` and `played_to_s`. Today it comes from the
  style or the genre. The fetcher's 240 s minimum length goes with it, because 3.5 minutes is normal in drum and bass.
- A learned vector per DJ for the pair model. Most DJs have few sets, so the genre stays the fallback.

## 9. One command for the whole data pipeline (Anas, 2026-12-17)

Build it when more data is added, or when vocals and the other instruments are separated (item 4), because testing it needs new
data. Today the order is the `djdata` stages, `run_track_features.sh`, `djdata voice`, `run_track_structure.sh`, `export-dataset` and
`src.data.profiles`, each started by hand. The idea is `refresh.sh --source djs --from tracks`, which picks the source and the step
to start from. The stems run becomes one of its steps. Retraining the pair model stays a separate choice, it takes about 6 hours.

## Heard on 2026-10-15, for the choice of type and cue points

Melodic house, `data/external/ear_test/sets_2026-10-15/`. 6:33 a fade with a falling energy, heard as wrong, Anas would land on
the drop or melt long. 9:34 a 16-bar blend cued at bar 48, heard as a track change. 13:40 also a 16-bar fade, heard as perfect.
So the type alone is not wrong, the track, the cue points and the level decide it. Details in
`docs/TRANSITION_EXPERIMENTS.md`.
