"""
The request parser (src/intent/request.py).

`resolve` is plain code and runs in CI. The golden set (tests/intent_golden.json) calls the live
model and is opt-in:

    pytest tests/test_intent.py -m api -s                 # held-out part, the regression check
    python tests/test_intent.py                           # both models, both parts, every miss

A case names the action and, per field, the answers that are right (null: left empty). The "tune"
part is for changing the prompt; "held_out" is never looked at while doing so and is the score.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.dataset import dj_key
from src.intent.request import MODEL, SCHEMA_VERSION, MixRequest, next_turn, resolve

GOLDEN = json.loads((Path(__file__).parent / "intent_golden.json").read_text())
# Measured 2026-12-08 on schema 2 (59 cases, 14 of them conversations), one run each. Sonnet 5.5:
# 32 of 32 held out, 27 of 27 tune. Haiku 5.5: 29 of 32 and 27 of 27; it lost the shape when a
# summary was corrected, gave no genre after the last question, and called progressive house
# unsupported. The floor is one case under Sonnet's score, so one flaky answer does not fail.
HELD_OUT_FLOOR = 31 / 32

GROUPS = pd.DataFrame(
    {
        "group": ["techno blend", "techno fast", "techno cut", "afro house tension"],
        "genre": ["techno", "techno", "techno", "afro house"],
        "bpm_low": [126.0, 134.0, 126.0, 120.0],
        "bpm_high": [137.0, 145.0, 133.0, 123.0],
    }
)
DJS = {"solomun", "fredagain"}


def test_words_become_numbers_from_the_group_table():
    args, notes = resolve(
        MixRequest(genre="techno", energy="high", shape="build", tempo="faster", minutes=41),
        GROUPS,
        DJS,
    )
    assert args["bpm"] == (135.5, 145.0)  # the upper half of 126 to 145
    assert args["style"] == ["auto"] and args["energy"] == 0.8 and args["curve"] == "build"
    assert (
        args["n_tracks"] == 10 and args["minutes"] == 41 and notes == []
    )  # 41 / 4.08 min a track


def test_transitions_pick_a_group_only_where_the_genre_has_it():
    assert resolve(MixRequest(genre="techno", transitions="punchy"), GROUPS, DJS)[0]["style"] == [
        "cut"
    ]
    assert resolve(MixRequest(genre="afro house", transitions="punchy"), GROUPS, DJS)[0][
        "style"
    ] == ["auto"]


def test_a_named_dj_brings_their_own_genre_and_style():
    args, notes = resolve(MixRequest(djs=["Solomun", "Skrillex"], minutes=500), GROUPS, DJS)
    assert args["dj"] == ["Solomun"] and args["genre"] is None and args["style"] is None
    assert args["minutes"] == 60 and notes == ["no measured style for Skrillex"]


def test_an_empty_request_still_builds_and_says_what_it_assumed():
    args, notes = resolve(MixRequest(unsupported=["rap"]), GROUPS, DJS)
    assert args["genre"] == "tech house" and args["minutes"] == 30 and args["curve"] is None
    assert len(notes) == 3 and notes[0] == "cannot do: rap"


def test_the_prompts_hold_no_measured_number(dj_names):
    """A model can be talked into printing its prompt: the style table stays out (2026-12-17)."""
    from src.intent.live import live_prompt
    from src.intent.request import system_prompt

    for prompt in (system_prompt(), live_prompt(MixRequest(), "")):
        assert "solomun" in prompt and "techno" in prompt
        assert "BPM" not in prompt and "overlap" not in prompt and "% of" not in prompt


def conversation(case: dict) -> list[dict]:
    """A case is one prompt or a list of messages, the user's and the assistant's in turn."""
    texts = case.get("messages") or [case["prompt"]]
    return [{"role": ("user", "assistant")[i % 2], "content": t} for i, t in enumerate(texts)]


def misses(case: dict, model: str) -> list[str]:
    """What the model got wrong on one golden case, empty when right."""
    turn = next_turn(conversation(case), model=model)
    actions = case["action"] if isinstance(case["action"], list) else [case["action"]]
    wrong = [] if turn.action in actions else [f"action {turn.action}"]
    for field, right in case["expect"].items():
        if field == "summary":  # words the last message must hold; {genre} is the genre it chose
            said = (turn.summary or "").lower()
            lost = [w for w in right if w.format(genre=turn.request.genre) not in said]
            wrong += [f"summary lacks {lost}: {turn.summary!r}"] if lost else []
            continue
        got = getattr(turn.request, field)
        if field == "djs":
            ok = sorted(map(dj_key, got)) == sorted(right)
        elif field == "unsupported":
            ok = bool(got) == right
        else:
            ok = got in right
        if not ok:
            wrong.append(f"{field} {got!r}")
    return wrong


def run(model: str, split: str) -> dict[str, list[str]]:
    cases = [c for c in GOLDEN["cases"] if c["split"] == split]
    names = [" / ".join((c.get("messages") or [c["prompt"]])[::2]) for c in cases]
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(names, pool.map(lambda c: misses(c, model), cases)))


@pytest.mark.api
def test_the_held_out_golden_set(dj_names):
    assert GOLDEN["schema_version"] == SCHEMA_VERSION, "the schema changed: review the golden set"
    result = run(MODEL, "held_out")
    failed = {p: w for p, w in result.items() if w}
    print(f"\n{MODEL}: {len(result) - len(failed)} of {len(result)} held-out cases", failed)
    assert 1 - len(failed) / len(result) >= HELD_OUT_FLOOR, failed


if __name__ == "__main__":
    for model in ("claude-sonnet-5-5", "claude-haiku-5-5"):
        for split in ("tune", "held_out"):
            result = run(model, split)
            print(f"\n{model} {split}: {sum(not w for w in result.values())} of {len(result)}")
            for prompt, wrong in result.items():
                if wrong:
                    print(f"  {prompt!r}: {', '.join(wrong)}")


def test_a_first_name_finds_its_dj_only_when_one_dj_has_it():
    """The home page's "techno in Amelie's style" built a set with no DJ (2026-12-17)."""
    djs = {"amelielens", "adambeyer", "adambeyerb2bidaengberg", "paulvandyk", "pauloakenfold"}
    named = {
        n: resolve(MixRequest(genre="techno", djs=[n]), GROUPS, djs)[0]["dj"]
        for n in ("Amelie", "Beyer", "Adam", "Paul", "Amelie Lens", "Amelie Smith", "Ida")
    }
    assert named["Amelie"] == ["amelielens"] and named["Amelie Lens"] == ["Amelie Lens"]
    assert named["Beyer"] == named["Adam"] == ["adambeyer"]
    assert named["Paul"] is named["Amelie Smith"] is named["Ida"] is None
