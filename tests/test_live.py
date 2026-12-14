"""
The chat while a set plays (src/intent/live.py).

The limits that are code run in CI with a stand-in for the model. The golden set
(tests/live_golden.json) calls the live model and is opt-in:

    pytest tests/test_live.py -m api -s        # held-out part, the regression check
    python tests/test_live.py                  # both parts, every miss
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pytest

from src.data.dataset import dj_key
from src.intent.live import LIVE_VERSION, LiveTurn, describe_set, live_prompt, live_turn, respond
from src.intent.request import MODEL, MixRequest

GOLDEN = json.loads((Path(__file__).parent / "live_golden.json").read_text())
# Measured 2026-12-14, one run, Sonnet 5.5: see docs/REQUEST_PARSER.md. One case under the score,
# so one flaky answer does not fail.
HELD_OUT_FLOOR = 23 / 24
PLAYING = MixRequest(genre="techno", energy="high")
FACTS = describe_set(GOLDEN["plan"] | {"genre": "techno"}, 1, 600)


class Client:
    """Stands in for the API: hands back the given parsed replies in turn."""

    def __init__(self, *replies):
        self.replies, self.systems, self.messages = iter(replies), [], self

    def parse(self, system, **_):
        self.systems.append(system)
        return type(
            "Reply", (), {"parsed_output": next(self.replies), "stop_reason": "end_turn"}
        )()


def say(text="harder"):
    return [{"role": "user", "content": text}]


def test_the_facts_name_what_plays_and_what_comes():
    assert "Playing now: track 2, Trikk – Firma (122 BPM, key Cm)." in FACTS
    assert (
        "Next: Hot Since 82 – Rise (123 BPM, key Gm), mixed in with a blend that takes the bass out"
        in FACTS
    )
    assert (
        "tension" not in FACTS and "centre swap" not in FACTS
    )  # our type names stay out of the chat
    assert "Played so far: 10 minutes. Left: 20 minutes." in FACTS and "4. Audion" in FACTS
    assert "This is the last track." in describe_set(GOLDEN["plan"], 3)


def test_the_prompt_carries_the_parsers_own_field_rules_and_lists():
    prompt = live_prompt(PLAYING, FACTS)
    assert '"genre":"techno"' in prompt and "Trikk – Firma" in prompt
    assert "- genre: a sub-genre" in prompt and "DJs with a measured style" in prompt
    assert "<example>" not in prompt and "{" not in prompt.replace('{"genre"', "")


def test_only_a_change_that_changes_something_is_a_change():
    harder = PLAYING.model_copy(update={"energy": "peak"})
    turn = live_turn(
        say(),
        PLAYING,
        FACTS,
        client=Client(LiveTurn(action="change", text="Harder.", request=harder)),
    )
    assert turn.action == "change" and turn.request.energy == "peak"
    same = live_turn(
        say(),
        PLAYING,
        FACTS,
        client=Client(LiveTurn(action="change", text="Same.", request=PLAYING)),
    )
    assert same.action == "reply" and same.request == PLAYING


def test_a_reply_or_a_question_never_carries_a_new_request():
    other = MixRequest(genre="house")
    reply = live_turn(
        say("nice"),
        PLAYING,
        FACTS,
        client=Client(LiveTurn(action="reply", text="Glad.", request=other)),
    )
    assert reply.request == PLAYING
    ask = LiveTurn(
        action="ask", text="What should change?", options=["Harder", "Calmer"], request=other
    )
    first = live_turn(say("change it"), PLAYING, FACTS, client=Client(ask))
    assert (
        first.action == "ask"
        and first.options == ["Harder", "Calmer"]
        and first.request == PLAYING
    )
    # a second question in a row is said as a plain reply
    second = live_turn(say("change it"), PLAYING, FACTS, may_ask=False, client=Client(ask))
    assert (
        second.action == "reply" and second.options == [] and second.text == "What should change?"
    )


def test_two_bad_replies_leave_the_set_alone():
    turn = live_turn(say(), PLAYING, FACTS, client=Client(None, None))
    assert turn.action == "reply" and turn.request == PLAYING and "set goes on" in turn.text


def test_respond_replans_only_on_a_change():
    plan, calls = GOLDEN["plan"] | {"genre": "techno"}, []
    harder = PLAYING.model_copy(update={"energy": "peak", "minutes": 40})
    resolver = lambda r: ({"energy": 1.0, "minutes": 40, "n_tracks": 10}, [])  # noqa: E731

    def replan(plan, now, asked, n_tail):
        calls.append((now, asked["energy"], n_tail))
        return {"tracks": ["new"]}

    talk = lambda *a: LiveTurn(action="reply", text="It is Firma.", request=PLAYING)  # noqa: E731
    out = respond(
        plan, PLAYING, say("what is this"), 1, turn=talk, replan=replan, resolver=resolver
    )
    assert out["plan"] is None and out["text"] == "It is Firma." and calls == []

    change = lambda *a: LiveTurn(action="change", text="Harder.", request=harder)  # noqa: E731
    out = respond(plan, PLAYING, say(), 1, 600, turn=change, replan=replan, resolver=resolver)
    # 40 minutes asked, 10 played, 4 minutes a track: 8 tracks (rounded) for what is left
    assert (
        out["plan"] == {"tracks": ["new"]} and out["request"] == harder and calls == [(1, 1.0, 8)]
    )

    def cannot(*a):
        raise ValueError("not enough tracks")

    out = respond(plan, PLAYING, say(), 1, turn=change, replan=cannot, resolver=resolver)
    assert out["action"] == "reply" and out["plan"] is None and out["request"] == PLAYING
    assert "not enough tracks" in out["text"]


def misses(case: dict, model: str) -> list[str]:
    """What the model got wrong on one golden case, empty when right."""
    playing = MixRequest(**case["current"])
    plan = GOLDEN["plan"] | {"genre": playing.genre or "house"}
    texts = case.get("messages") or [case["message"]]
    said = [{"role": ("user", "assistant")[i % 2], "content": t} for i, t in enumerate(texts)]
    turn = live_turn(
        said, playing, describe_set(plan, GOLDEN["now"], GOLDEN["elapsed_s"]), model=model
    )
    wrong = [] if turn.action in case["action"] else [f"action {turn.action}: {turn.text!r}"]
    for field, right in case["expect"].items():
        if field == "text":
            lost = [w for w in right if w not in turn.text.lower()]
            wrong += [f"text lacks {lost}: {turn.text!r}"] if lost else []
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
    names = [f"{c.get('message') or c['messages']} [{json.dumps(c['current'])}]" for c in cases]
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(names, pool.map(lambda c: misses(c, model), cases)))


@pytest.mark.api
def test_the_held_out_live_set():
    assert GOLDEN["live_version"] == LIVE_VERSION, "the live chat changed: review the golden set"
    result = run(MODEL, "held_out")
    failed = {p: w for p, w in result.items() if w}
    print(f"\n{MODEL}: {len(result) - len(failed)} of {len(result)} held-out live cases", failed)
    assert 1 - len(failed) / len(result) >= HELD_OUT_FLOOR, failed


if __name__ == "__main__":
    for split in ("tune", "held_out"):
        result = run(MODEL, split)
        print(f"\n{MODEL} {split}: {sum(not w for w in result.values())} of {len(result)}")
        for prompt, wrong in result.items():
            if wrong:
                print(f"  {prompt}: {', '.join(wrong)}")
