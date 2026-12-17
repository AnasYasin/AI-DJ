# Fred again (2026-12-17)

Where his data comes from, what is proved, and what makes him hard.

## State

- He is one of the seven DJs of the DJ data. 20 mixes, of which 17 are his solo sets cut from the USB002 marathon
  (`GiXKukOtmeE`) and 3 are 1001 shows proved on their own audio (452b91b4c4, 4560f420f5, 51f57bd5cc).
- 649 of his listed tracks are held, 376 were found in the mixes (57 %). 165 usable transitions, 113 with both tracks clear,
  46 spans where tracks are stacked (run of 2026-09-29, before the re-run of 2026-10-11).
- A set in his style is not good enough yet, in the pairs and in the transitions (Anas, 2026-11-25). The whole system
  is judged first. His open points are in `docs/TRANSITION_EXPERIMENTS.md`.

## What was learned

- **Tracklists come from usb002-tracklist.app.** It lists every set with the second each track is heard. Most 1001 city lists do
  not describe the marathon's solo audio. Toronto 1, Toronto 2 and the Lyon b2b do. San Francisco's solo set has no list.
- **Search near the listed time.** Over a whole two hour file wrong tracks score up to 135 votes, in a window around the listed
  time 47 to 64. All 17 solo sets with a list were proved that way.
- **Votes cannot tell his shows apart, play order can.** The tour repeats the same tracks every night.
- **The low bitrate is not the problem.** Three of four sources are 48.7 kbps. The same mix at 128, 48 and 32 kbps found 15, 14
  and 14 of 17 tracks.
- **He layers two or more tracks at once.** Anas ran ten missed tracks through Shazam and almost all were stacks. 40 to
  60 % found is his realistic yield. He also plays his own edits, which no release matches.
- **Only solo sets count for his profile** (Anas, 2026-09-21). 24 b2b segments stay out.
- The marathon is cut into 42 segments, 18 solo and 24 b2b (`segments.csv` in his folder on S3). His lists are in
  `data/djdata/djs/fred/lists/`.
- Wrong audio from a title search, moved out: 40caea7a7d and e3249f53e6.
- The tracks he plays are never used as his control tracks (`controls_exclude_own_dj`), because his tour repeats them.
