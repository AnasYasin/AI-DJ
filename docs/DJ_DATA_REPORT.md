# The DJ data report (notebook), 2026-12-17

A study of what the data says about DJs and electronic music, for a reader who loves the music. Last worked on
2026-10-13.

## Files

```
notebooks/build_dj_data_report.py   writes the notebook cell by cell, executes it, exports the HTML
notebooks/dj_data_report.ipynb      the notebook with its outputs (renders on GitHub and in PyCharm)
reports/dj_data_report.html         static export, images capped at 900 px; keep it open in a browser
                                    and refresh after each build (PyCharm Community cannot run notebooks,
                                    and a JupyterLab tab autosaves its stale copy over the file)
data/dataset/findings.csv           one row per finding: chapter, item, sentence, number, unit, filter, n, date
data/dataset/findings_provenance.json   rows and md5 of every table the notebook read
notebooks/card_music.py             caches every local record's 20 ms loudness curve and tempo (5 min) into
data/interim/card_music.parquet     ... this; the transition cards pick their music from it, so a build never decodes audio
reports/rise_designs.html           the four candidate card designs of 2026-10-09 (A was chosen); scratch, can go
```

Build: `conda activate aidj && python notebooks/build_dj_data_report.py` (about 1 min). Needs
`nbformat nbconvert ipykernel jupyter_client jupyterlab` (installed 2026-10-08) and the `aidj` kernel.

## Decided

- Findings first, one chart and one sentence each. What the system should do with them is not in it.
- One dataset. Sources are never named on a chart. Split only by genre, setting and DJ.
- "Track" and never "record". "Transition" and never "move". Every chart text is checked as prose.
- No medians for a DJ. A chart of a DJ shows the whole distribution. A genre may show a median.
- The same famous DJs go through every chart, chosen for different ways to mix. The draft is Amelie Lens, Charlotte de Witte,
  Solomun, Black Coffee, Claptone, Adam Beyer, Armin van Buuren, DJ Tennis, Fred again. Anas has not confirmed it.
- Fame is Last.fm artist listeners, age is the Spotify release year. Read a rate limit before the first call and stop on
  a block.
- Style: dark card, monospace, two hues, orange only for "more", thin marks, no legends, sentence case. Rejected were busy
  charts, rainbow stacks, box plots, pure white and text around the plot. Several designs of a new chart first, Anas picks.

- Genres are techno, tech house, house, trance, drum and bass, melodic house, afro house, and "other" which is counted and never
  charted. A DJ gets an own chart with 50 or more measured transitions. Club and radio are pooled after chapter 1.
- The mixing measurements close the report in one chapter. A reader wants the tracks and the DJs.

## The findings

1. The data. Numbers table, mixes per genre by setting, the twenty DJs with the most sets.
2. What DJs play. (1) DJs do not play the same records: 91 % of 45,422 records are played by one DJ only, 80 % appear in
   one set, one record is played by ten or more DJs (bars by number of DJs). (2) The exceptions are pairs: Adam Beyer and
   Carl Cox 98 shared records, Amelie Lens and Charlotte de Witte 89, Aly & Fila and Paul van Dyk 89 (bars of pairs).
3. How DJs build a set. (3) A club set is a repeat, a radio show is new: 38 % of club plays repeat a record the DJ played
   before, 9 % on radio (paired bars per DJ, club cyan, radio grey). (4) Most records are gone in a season: of records
   played twice or more, 42 % are last seen within three months, 17 % after two years (dot strips per genre).
4. Tempo. (5) Techno got faster, 126 BPM in 2016 to 145 in 2026 (one coloured line per genre; drum and bass out until
   its tempo readings are checked). (6) Half of all plays are more than 1 % off the record's speed, 31 % sped up against
   21 % slowed (grid per genre).
5. The DJs. (7) Some DJs play themselves: Chase & Status 57 %, Anyma 47 %, Pendulum 46 %, Carl Cox 4 %, Solomun 3 %
   (bars). (8) Taste shows in whom you play: Amelie Lens 41 % of plays under ten thousand listeners, Fred again.. 98 %
   over a million (dot strips and a grid; Last.fm pass still filling, the n on each row says how far).
6. The cast's records. Top 30 per cast DJ with YouTube links where Raveform has one, and the records only this DJ plays.
7. How they mix. The cards, the per-DJ transition grid, the overlap dot strips.
Appendix: not written yet (method and trust, where the sets came from, the findings file).

## Numbers in findings.csv (2026-10-12, final tables of both corpora)

459 DJs, 3,892 mixes, 6,717 measured transitions (chapter 1 counts usable and measured). Typed transitions with a trusted
placement: 5,184 (Raveform 4,076, DJ corpus 1,108). Over all DJs: centre swap 36 %, cut 22 %, tension 20 %, end swap 13 %,
late swap 8 %, loop 1 %. The draft cast against that: Amelie Lens cut 48 %, Solomun tension 63 %, Black Coffee tension 58 %,
Claptone centre swap 45 %, Adam Beyer tension 37 % (centre swap 43 %), Armin van Buuren cut 35 %, DJ Tennis tension 35 %
(loop 7 %, the only looper). Overlaps of 32 bars or more, cuts excluded: drum and bass 60 %, techno 58 %, tech house 44 %, house 37 %, melodic house
15 %, trance 12 %, afro house 8 % (findings.csv, 2026-10-12); the longest blend is 216 bars by Black Coffee. The DJ corpus leans on tension and
cut (38 % and 33 %) far more than Raveform (15 % and 19 %); whether that is the DJs or the reader is the ear check.

**The DJ decides how to mix, the genre does not.** Share of the variance each split explains (2026-10-09, 4,156 Raveform
transitions, DJs with 50 or more):

```
split                 cut   tension   centre swap   overlap length
genre                 2 %      3 %        1 %           12 %
club vs radio         2 %      4 %        0 %            8 %
DJ (50+)             22 %     17 %        8 %           49 %
```

Tried and cut, so they are not built again: favourites per genre as one DJ's repertoire, who plays a track first,
tempo peak, age per DJ, a variation index, a per-genre grid of transition types, a "who leans on what" chart.

## Open

1. Anas: the ear verdict on 24 clips (`data/external/ear_test/types_2026-10-13/`), the names of the DJs, whether these are
   the right eight findings, a rule for a DJ's own tracks in the genre tables.
2. The Spotify pass (498 of about 45,000 done on 2026-10-13) and the Last.fm pass, `scripts/enrich/`. Both resume.
3. Drum and bass tempos fold to 127 to 132 BPM in some years. Out of the tempo chart until checked.
4. The appendix: method, where the sets came from, limits, the findings file.
5. **A DJ music library on the website (Anas, 2026-10-09).** Pick a DJ, see their tracks from most to least played, each
   with a YouTube link, and a filter for tracks only this DJ plays. The data is there, nothing is designed.
