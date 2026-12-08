# Music a public demo can play (2026-11-28)

The tracks in the dataset are commercial releases, used here for research. A demo that plays generated
sets to the public needs tracks whose licence allows remixing. This file holds the sources counted and
the test that built two sets from Free Music Archive tracks.

## Sources counted, 2026-11-28

Creative Commons licences with NoDerivatives (BY-ND, BY-NC-ND) forbid remixing. BY, BY-SA, BY-NC and
BY-NC-SA allow it with the artist named.

| source | what was counted | tracks that allow remixing, 4 minutes or longer |
|---|---|---|
| Free Music Archive, full dataset | `fma_metadata` tracks table, by genre tag and licence | techno 1,118, house 638, drum and bass 312, hip hop 1,546; Indian 53 at 3 minutes or longer; no Pakistani or Bollywood |
| Jamendo | the MTG-Jamendo sample with licence data, 66 % allow remixing | techno 1,040, house 776, trance 708, hip hop and rap 548 |
| Internet Archive netlabels | 9,521 techno, house and minimal releases, 37 % allow remixing | not counted per track |
| ccMixter | mostly samples and stems | not useful for sets |

The dataset itself holds no rap, Pakistani or Indian tracks (0, 0 and 1 preview), so those sets cannot be
made from it. The Free Music Archive audio is 943.6 GB as one archive; single tracks are read out of the
remote zip with HTTP range requests. No Jamendo audio was downloaded. Its API needs a free key and its
terms are unread.

## The Free Music Archive test, 2026-11-28

Question: can the system make a set from tracks no DJ in the data has played, and how does archive music
sound in it.

- **Tracks.** 280 downloaded (194 tagged techno, 86 house, 3.3 GB), picked by direct genre tag, a
  licence that allows remixing and 4 to 10 minutes. `data/djdata/fma/tracks/`, the list with artist,
  title and licence in `data/djdata/fma/out/picks.csv`. Licences: 244 NonCommercial, 36 without it.
- **Measured** with the code the held sources use (`scripts/experiments/fma_poc.py`): features, embedding
  and BPM for 280 of 280, bars and sections for 280 of 280, 0 failed. About 50 s per track on the
  laptop's 4 cores (features about 20 s serial, structure about 30 s with 4 workers).
- **The tags are loose.** Measured tempo of the techno-tagged tracks: middle half 120 to 135 BPM, a
  quarter under 120, a tenth over 154, range 91 to 191. House: middle half 120 to 128. So a pool is cut
  by measured tempo. Inside 124 to 134 BPM there are 51 techno tracks, inside 118 to 128 there are 42
  house tracks.
- **A temporary dataset** (`fma_poc.py dataset`) at `data/fma_poc/`: its tracks and structure tables hold
  the archive tracks only, every other table and folder links to the real one. A set is made from inside
  it, so the real dataset is not touched:
  `cd data/fma_poc && PYTHONPATH=../.. python -m scripts.make_mix --genre techno --style auto --bpm 124 134 --n 6 --minutes 25 --out ...`
- **Two code changes it needed.** `HELD` in `src/data/track_fetcher.py` has an `fma` source. A styled set
  whose style DJs have played none of the pool falls back to the genre's whole pool
  (`plan_mix`, the last entry of `tries`), and an empty DJ pool is caught as that case.
- **One tempo dispute.** Graphiqs Groove "Deep Sky Blue" reads 120 BPM in the feature table and 90 in the
  mixer (a 4:3 ratio). The mixer refused the 29 % stretch. The track was taken out of the temporary
  table. A larger intake needs the two tempos compared before a track enters the pool.

The two sets, `data/external/ear_test/fma_2026-11-28/`, with their logs:

| set | length, tempo | transitions | to listen for |
|---|---|---|---|
| `techno.flac` | 25.1 min, 126 BPM | wave, rise, melt, slam, tension | the limiter cut up to 6.2 dB on 6.2 % of samples (tracks ran from −9.4 to −19.3 LUFS before matching); the last track plays about 2 minutes |
| `house.flac` | 24.9 min, 120 BPM | slam, wave, wave, slam, tension | opens with a cut (rendered before the first-join rule); the first track plays 6.9 minutes |

Anas has not said how they sound. That verdict is the open step: it decides whether archive music is good
enough for the demo or whether Jamendo gets the same test (about 4 hours for 150 tracks a genre).

What the licences ask of a page: artist, title and licence shown for every track played (attribution);
no commercial use for 244 of the 280; the mix shared under the same licence where a track is ShareAlike.

## Streaming while rendering, discussed 2026-11-28, not built

Anas's idea: start playing as soon as the first part exists and keep rendering in chunks, from audio
already held. Only the first track must be ready to start. Three steps of `render_mix` look at the whole
set and need a plan-time or chunked version: the set tempo (a median over the tracks), the loudness match
to the set median, and the final loudness and limiter. It would be a new render path beside `render_mix`.
A cheap timing check was offered and not run.
