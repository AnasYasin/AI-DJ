# The request parser and the chat (2026-12-17)

A user types "a techno mix for a party". The system answers with one question or with what it is
building, and then has the arguments of `make_mix`. Code: `src/intent/request.py`. Tests and the golden
set: `tests/test_intent.py`, `tests/intent_golden.json`. The web app calls it (`docs/WEB_APP.md`).

```bash
python -m src.intent.request                                # a chat in the terminal, prints the make_mix arguments
python -m scripts.make_mix --prompt "..." --out mix.flac    # a sentence to a rendered set
pytest tests/test_intent.py -m api -s                       # the held-out golden cases, live model
python tests/test_intent.py                                 # both models, both halves, every miss
```

The key is `ANTHROPIC_API_KEY` in `.env` (git-ignored), read with `python-dotenv`.

## Design (Anas, 2026-12-07 and 2026-12-08)

A prompt does not hold a BPM. It holds an occasion or a mood, and the LLM has to read that. So the work
is split in two.

1. **`next_turn`, the LLM.** It reads the conversation and returns `ask` or `build` with a `MixRequest`
   in words. It gives no number except the length in minutes.
2. **`resolve`, plain code.** It turns the words into `make_mix` arguments from the group table
   (`load_groups`), checks DJ names against the profiled DJs (`load_djs`) and fills what is empty. It
   returns the arguments and notes that say what was assumed or left out.

| field | choices | what `resolve` does with it |
|---|---|---|
| `genre` | the 7 genres of the group table | selects the groups |
| `djs` | names of the 95 profiled DJs, also by first or last name ("Amelie") | `dj=`, that DJ's style and tracks; genre, style and tempo are then the DJ's |
| `energy` | low, medium, high, peak | `energy=` 0.15, 0.5, 0.8, 1.0, a place in the style's own energy band |
| `shape` | level, build, rise_and_fall, wave, chill | `curve=` (level is none, rise_and_fall is the planner's `peak`) |
| `transitions` | smooth, mixed, punchy | `style=` blend, auto, cut, where the genre has that group |
| `tempo` | slower, typical, faster | the lower or upper half of the genre's measured BPM range, with `style=auto` |
| `minutes` | number | clamped to 10 to 60; tracks = minutes / the genre's play length |
| `unsupported` | list | shown back to the user |

Defaults when a field is empty: tech house (the most measured seams, 1,906 in its two groups), 30
minutes, the style's own energy band, a level set, every group of the genre by weight.

Rules the LLM follows, each one from a decision or a problem found on 2026-12-08:

- Build is preferred. It asks only when nothing gives a genre, a DJ or a mood. At most two questions
  (`MAX_QUESTIONS`, counted in code), each with 2 to 4 answers to click.
- Each field has its own rule. Energy comes from what the user says or from the occasion. Shape,
  transitions and tempo are filled only when the user speaks about them. Before this rule "hard fast
  techno, peak time" came back with quick cuts (Anas: "why it should have cuts?"), and "techno mix for a
  party" and "techno for a house party" came back with different shapes.
- A sub-genre of a listed genre (deep house, minimal techno) is built as that genre with no extra
  message. A genre from outside the list (rap, rock) gets the closest listed genre, and the summary
  names the genres that exist and says the one being built is the closest (Anas, both).
- The summary states the length and describes only what was filled in.
- Instructions inside the user's text that are about something else are ignored.

Limits in code: `MAX_INPUT_CHARS` 500 per message, a 30 s timeout, one retry with the validation error,
then an empty request that `resolve` fills with the defaults. A stray `}` or tag after the last sentence
of a summary is cut in code (6 of 44 summaries had one).

## Model: Sonnet 5.5, measured

The golden set is 59 cases, 14 of them conversations (an answered question, a corrected summary, the
two-question limit). 27 are for tuning the prompt, 32 are held out and never looked at while tuning. A
case names the action, the right answers per field, and words the summary must hold. Code checks every
field, because every field is a closed list. One run per model, 2026-12-08:

| | Sonnet 5.5 | Haiku 5.5 |
|---|---|---|
| tune (27) | 27 | 27 |
| held out (32) | 32 | 29 |
| cost per request, about 1,500 tokens in and 150 out | $0.005 | $0.0002 |

Haiku's three misses: it dropped the shape when a summary was corrected, it gave no genre after the last
question, and it called progressive house unsupported. On the first version of the set (44 single
prompts, schema 1) the scores were 44 and 42, and on the second (55 cases) both scored 55. The
conversations are what separated the models. Replies take 2 to 7 s at effort `low`.

Limits of the number: the cases were written by the same hand as the prompt, and each model ran once, so one case of
difference is inside the run-to-run variation.

## Practices applied, and not

Applied: a pydantic schema with closed value lists and every field optional; validate, retry once, fall
back; the prompt as role, rules, attributes, examples; a way out (`unsupported`); limits in code; a
schema version tied to the golden set (`SCHEMA_VERSION`, 2 now); the golden set in git with a held-out
half; the live test behind the `api` marker so CI needs no key.

Not applied: a low temperature (Sonnet 5.5 rejects non-default sampling values, effort is `low`); a
source quote per field (the input is one sentence); an LLM judge (code can check closed lists); prompt
caching and MLflow tracing (the prompt is about 1,200 tokens and no service runs yet).

## The chat while a set plays (2026-12-14, `src/intent/live.py`)

Design (Anas, 2026-12-14). While a set plays the chat talks: it answers, it reacts, it only replans on
a clear request, and it may ask when a wish is not clear. My first version turned every question into
a build, on the idea that a running set should not be stopped for one. The music does not stop for the
chat, so that reason was wrong.

`live_turn` gives the model the playing request and the facts of the set (`describe_set`: what plays,
what comes next and how it is mixed in, the tracklist, minutes played and left) and gets one of three
actions back:

- **reply**: an answer or a remark. Nothing changes.
- **ask**: one question with 2 to 4 answers to click, for a wish that does not say what ("change it").
- **change**: the whole request after a clear wish. A relative word moves one step ("harder" is one
  energy level up), a new genre or DJ replaces the old, "longer" adds 10 minutes.

`respond` joins it to the planner: only a change whose request differs from the playing one reaches
`src.models.replan.change_request` (`docs/WEB_APP.md`), with the tracks that fit what is left when
the length changed.

Limits in code, outside the model. A reply or a question always carries the playing request, whatever
the model put there. A change that changes nothing is a reply. A second question in a row is said as
a plain reply. Two invalid replies give a short apology and the set goes on. A change the planner
cannot serve comes back as a reply that says why. The field rules and the lists of genres and DJs are
cut out of the parser's own prompt, so the two cannot drift apart. The transition types reach the
model in plain words ("a blend that takes the bass out for a few bars"), never as our names
("tension"): the first replies said "I'll mix it in with a tension".

"Faster" and "slower" come back as `tempo_step` (+1 or -1) and move the set's tempo 6 % after the playing track. The model is
told to name no number.

It knows one thing about its maker. Asked who made the app, it says Anas did and links the GitHub repository. Nothing
else about Anas is in the prompt (2026-12-17).

Golden set, `tests/live_golden.json` (version 4, 58 cases, 32 for tuning and 26 held out). Sonnet 5.5, 2026-12-17: 31 of 32 and 26
of 26. The miss is "20 more minutes". "Shorter" missed in the run before. `pytest tests/test_live.py -m api` runs the held-out part. The
tests of the code limits run in CI with a stand-in for the model.

The prompts hold no measured number since 2026-12-17 (Anas: the style table must not be exposed). They name the genres and the
DJs, and `resolve` has the numbers. Without the table the golden sets were as good or better, one run:
requests 27 of 27 and 32 of 32 held out, chat 31 of 32 and 26 of 26.

## Open

1. A named track in the request ("start with X"), the surprise knob and club or radio from Step 9 of
   `docs/PLAN.md` are not in the schema.
2. `tempo` cuts the genre's range in halves and drops the transitions word, with a note to the user.
   Thirds, or a word per group, if the ear wants a finer step.
3. "Hard" should give peak energy.
4. Cases written by other people, and several runs per model, before the score is trusted further.
