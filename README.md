# AI DJ

Ask for a mix in a sentence, such as "a techno mix for a party". AI DJ plans a set in the style
of real DJs and mixes it, beat-matched, in stereo. You hear it while it is made, and you can
change it from the chat while it plays.

**Try it:** https://dj.telfy.de · password `demo321`

## How it works

- **Data.** Real DJ mixes, with each track found inside the mix and every transition measured.
- **Planner.** A model learned from those sets picks which track comes next. The DJs of each
  genre fall into style groups, and a set follows the style it is asked for.
- **Request.** Claude reads the sentence and fills in genre, DJ, energy, tempo and length.
- **Mixer.** Aligns the beats, picks the transition a DJ of that style would use, and renders it.

## Data

| Genre | Mixes | DJs | Tracks | Measured transitions |
|---|---:|---:|---:|---:|
| Tech house | 903 | 168 | 8,889 | 2,585 |
| Trance | 652 | 61 | 6,816 | 751 |
| Techno | 643 | 27 | 5,838 | 1,187 |
| Drum and bass | 564 | 99 | 7,194 | 777 |
| Melodic house | 526 | 10 | 3,739 | 271 |
| Afro house | 414 | 9 | 2,981 | 156 |
| House | 235 | 116 | 2,155 | 1,004 |
| **All** | **3,937** | **473** | **37,612** | **6,731** |

![Mixes per genre, and the twenty DJs with the most sets](docs/figures/mixes_per_genre.png)

## Run it locally

```bash
conda activate aidj
python -m scripts.make_mix --prompt "a techno mix for a party" --out mix.flac
```

`START_HERE.md` points to the docs for each part.
