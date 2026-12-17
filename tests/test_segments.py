"""A set rendered in segments (`src.audio.segments`): the parts as one report for the set file."""

from src.audio.audio_mixer import SR
from src.audio.segments import report


def part(k, ids, start_s, end_s, zero_s, at_s=None, echo=None, bpm=126.0):
    join = [{"at_s": at_s, "end_s": at_s + 60.0, "echo": None, "type": "blend"}] if at_s else []
    return {
        "k": k, "tracks": ids, "start_n": int(start_s * SR), "end_n": int(end_s * SR),
        "zero_n": int(zero_s * SR), "echo_beats": echo, "entries": [{"track_id": f"t{i}"} for i in ids],
        "report": {"target_bpm": bpm, "lufs": -14.0, "tracks": [{"name": f"t{i}"} for i in ids],
                   "transitions": join},
    }  # fmt: skip


def test_the_parts_read_as_one_set_in_set_seconds():
    # segment 0 is tracks 0 and 1, its transition from 100 to 160 s. Segment 1 is a render that
    # starts 60 s before the segment does (track 1 came in there), its transition 240 s into it.
    made = report(
        [part(0, [0, 1], 0, 160, 0, at_s=100.0), part(1, [1, 2], 160, 460, 100, at_s=240.0)]
    )
    (sec,) = made["sections"]
    assert [t["name"] for t in sec["tracks"]] == ["t0", "t1", "t2"]
    assert [(j["at_s"], j["end_s"]) for j in sec["transitions"]] == [
        (100.0, 160.0),
        (340.0, 400.0),
    ]
    assert sec["duration_s"] == made["duration_s"] == 460.0 and made["joins"] == []
    assert [t["track_id"] for t in made["plan_tracks"]] == ["t0", "t1", "t2"]


def test_a_tempo_step_starts_a_section_and_a_changed_plan_replaces_what_followed():
    first = part(0, [0, 1], 0, 160, 0, at_s=100.0)
    alone = part(1, [1], 160, 300, 100)  # track 1 leaves on a tempo step
    after = part(2, [2, 3], 300, 500, 300, at_s=120.0, echo=5, bpm=134.0)
    made = report([first, alone, after])
    one, two = made["sections"]
    assert (one["duration_s"], two["first_track"], two["target_bpm"]) == (300.0, 2, 134.0)
    assert two["transitions"][0]["at_s"] == 120.0  # a section's seconds start at its own start
    assert made["joins"] == [{"at_s": 300.0, "echo_beats": 5}]
    # the listener queued a track: segment 1 was rendered again with another track 2
    again = part(1, [1, 2], 160, 400, 100, at_s=180.0)
    again["entries"][1] = {"track_id": "picked"}
    assert [t["track_id"] for t in report([first, again])["plan_tracks"]] == ["t0", "t1", "picked"]
