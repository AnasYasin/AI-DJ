"""Tests for planner rules that are easy to evade by accident."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.models.predict_model import CURVES, split_artists


@pytest.mark.parametrize(
    "credit,expected",
    [
        ("Reinier Zonneveld & Miro", {"reinier zonneveld", "miro"}),
        ("Odd Mob & OMNOM pres. HYPERBEAM", {"odd mob", "omnom", "hyperbeam"}),
        ("Eric Prydz vs. Pink Floyd", {"eric prydz", "pink floyd"}),
        ("Simon Doty feat. Forrest", {"simon doty", "forrest"}),
        ("Solardo x JOSHWA", {"solardo", "joshwa"}),
        ("Charlotte de Witte", {"charlotte de witte"}),
        ("Mind Against", {"mind against"}),
        ("", set()),
    ],
)
def test_split_artists(credit, expected):
    assert split_artists(credit) == expected


def test_a_collaboration_blocks_the_solo_artist():
    """The bug this guards: comparing whole credit strings let Reinier Zonneveld
    open and close the same three-track set."""
    assert split_artists("Reinier Zonneveld & Miro") & split_artists("Reinier Zonneveld")


def test_unrelated_artists_do_not_collide():
    assert not (split_artists("Mind Against") & split_artists("Charlotte de Witte"))


def test_trailing_period_is_not_left_behind():
    """`pres.` and `ft.` must take their period with them."""
    for credit in ("A pres. B", "A ft. B", "A feat. B", "A vs. B"):
        assert all(not n.startswith(".") for n in split_artists(credit)), credit


# ── Energy curves ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", list(CURVES))
def test_curves_stay_in_range(name):
    import numpy as np

    t = np.linspace(0, 1, 32)
    v = CURVES[name](t)
    assert v.min() >= -1e-9 and v.max() <= 1 + 1e-9, name


def test_chill_curve_stays_low():
    import numpy as np

    assert CURVES["chill"](np.linspace(0, 1, 32)).max() < 0.3


def test_build_curve_rises_monotonically():
    import numpy as np

    v = CURVES["build"](np.linspace(0, 1, 32))
    assert (np.diff(v) >= 0).all() and v[0] < v[-1]


# ── Slot repair ────────────────────────────────────────────────────────────────


def test_make_mix_repairs_the_slot_and_keeps_the_verified_tracks(monkeypatch, tmp_path):
    """One track cannot be fetched: the other three stay, the empty slot is refilled
    from the model's candidates, and the whole set is never replanned."""
    import scripts.make_mix as mm

    plan = {
        "genre": "techno",
        "curve": "arc",
        "tracks": [
            {
                "n": i + 1,
                "track_id": f"t{i}",
                "artist": f"A{i}",
                "title": f"T{i}",
                "target_energy": 0.3,
                "energy_target01": 0.5,
            }
            for i in range(4)
        ],
    }
    calls = {"plan": 0}

    def fake_plan_mix(*a, **k):
        calls["plan"] += 1
        return json.loads(json.dumps(plan))

    def fake_fetch_plan(plan_path, out_dir):
        p = json.loads(Path(plan_path).read_text())
        return {
            "results": [
                {
                    "track_id": t["track_id"],
                    "status": "no_verified_candidate" if t["track_id"] == "t2" else "ok",
                }
                for t in p["tracks"]
            ]
        }

    def fake_repair(plan_, slot, bpm, excluded, n, cw, mep):
        assert slot == 2 and "t2" in excluded
        return [
            {
                "track_id": "bad",
                "artist": "X",
                "title": "x",
                "n": 3,
                "target_energy": 0.3,
                "energy_target01": 0.5,
            },
            {
                "track_id": "good",
                "artist": "Y",
                "title": "y",
                "n": 3,
                "target_energy": 0.3,
                "energy_target01": 0.5,
                "next_link": {"d_bpm": 1.0, "cam_dist": 1.0},
            },
        ]

    def fake_fetch_track(artist, title, tid, out_dir, preview=None, **source):
        return {"track_id": tid, "status": "ok" if tid == "good" else "no_verified_candidate"}

    rendered = {}
    monkeypatch.setattr(mm, "plan_mix", fake_plan_mix)
    monkeypatch.setattr(mm, "fetch_plan", fake_fetch_plan)
    monkeypatch.setattr(mm, "repair_candidates", fake_repair)
    monkeypatch.setattr(mm, "fetch_track", fake_fetch_track)
    monkeypatch.setattr(mm, "preview_paths", lambda: {})
    monkeypatch.setattr(
        mm,
        "render_plan",
        lambda pp, td, out, **k: rendered.update(plan=json.loads(Path(pp).read_text())) or {},
    )
    mm.make_mix("techno", (120, 130), tmp_path / "m.flac", n_tracks=4, work_dir=tmp_path)
    ids = [t["track_id"] for t in rendered["plan"]["tracks"]]
    assert ids == ["t0", "t1", "good", "t3"]
    assert calls["plan"] == 1, "the set was repaired, not replanned"
    assert rendered["plan"]["tracks"][3]["d_bpm"] == 1.0, (
        "the link into the next track is refreshed"
    )


@pytest.mark.skipif(
    not (Path("data/dataset").exists() and Path("models/pair_model.pt").exists()),
    reason="needs the dataset and the saved pair model",
)
def test_repair_candidates_fit_both_neighbours():
    """Real techno pool: the candidates for a middle slot pass the hard rules
    against the previous AND the next track and repeat no track or artist."""
    from src.models.predict_model import (
        MAX_BPM_LOG_RATIO,
        plan_mix,
        repair_candidates,
        split_artists,
    )

    plan = plan_mix("techno", (126, 136), n_tracks=4, curve="arc", compat_weight=5.0)
    slot = 1
    excluded = {plan["tracks"][slot]["track_id"]}
    cands = repair_candidates(plan, slot, (126, 136), excluded, n=5, compat_weight=5.0)
    assert len(cands) == 5
    used = {t["track_id"] for i, t in enumerate(plan["tracks"]) if i != slot}
    artists = set().union(
        *(split_artists(t["artist"]) for i, t in enumerate(plan["tracks"]) if i != slot)
    )
    prev, nxt = plan["tracks"][slot - 1], plan["tracks"][slot + 1]
    for c in cands:
        assert c["track_id"] not in used and c["track_id"] not in excluded
        assert not (split_artists(c["artist"]) & artists)
        for nb in (prev, nxt):
            assert abs(np.log(c["bpm"] / nb["bpm"])) <= MAX_BPM_LOG_RATIO + 0.01
        assert "cam_dist" in c and "cam_dist" in c["next_link"]  # key is reported, never vetoed


@pytest.mark.skipif(
    not (Path("data/dataset").exists() and Path("models/pair_model.pt").exists()),
    reason="needs the dataset and the saved pair model",
)
def test_a_named_djs_signature_tracks_stay_out_when_the_caller_leaves_them_out():
    """A Solomun set on 2026-12-17 held four tracks whose audio was not on the machine."""
    from src.models.predict_model import plan_mix

    ids = lambda out: {t["track_id"] for t in plan_mix(None, None, 6, None, audio="full", dj=["solomun"], exclude_ids=out)["tracks"]}  # fmt: skip  # noqa: E731
    first = ids(set())
    assert not ids(first) & first


@pytest.mark.skipif(
    not any(Path("data/dataset").glob("20*/seams.parquet")), reason="needs the dataset, not in git"
)
def test_a_style_with_too_little_data_does_not_stop_the_set():
    """Every plain trance request failed on `trance blend`, 30 seams in all (2026-12-17)."""
    from src.models.set_plan import pick_styles, set_plan

    _, styles = pick_styles("trance", None, ["auto"])
    assert "trance blend" in {s["group"] for s in styles}
    seams = set_plan(styles, 7)
    assert len(seams) == 6 and "trance blend" not in {s["group"] for s in seams}
    with pytest.raises(ValueError, match="no style"):
        set_plan([s for s in styles if s["group"] == "trance blend"], 7)


def test_an_asked_energy_has_a_ceiling_and_a_peak_set_has_none(monkeypatch):
    from src.models import predict_model

    # seen 2026-12-16: with a floor alone "calmer" left the upbeat tracks in, and nothing changed
    assert predict_model.energy_ceiling([0.48, 0.64], 0.5) == 0.64
    assert predict_model.energy_ceiling([0.64, 0.80], 1.0) is None
    monkeypatch.setattr(predict_model, "ENERGY_CEILING", False)  # the switch back
    assert predict_model.energy_ceiling([0.48, 0.64], 0.5) is None


def test_the_energy_levels_take_tracks_from_parts_of_the_genre_that_do_not_overlap(monkeypatch):
    from src.intent.request import ENERGY
    from src.models import predict_model

    styles = [0.41, 0.72]  # where a house style's own sets sit
    low, medium, high, peak = (predict_model.asked_band(styles, ENERGY[k]) for k in ENERGY)
    assert low[1] < medium[0] and medium[1] < high[0] and high[0] < peak[0] and peak[1] == 1.0
    monkeypatch.setattr(predict_model, "WIDE_ENERGY", False)  # the switch back: the styles' band
    old = predict_model.asked_band(styles, 0.5)
    assert old == pytest.approx([0.4875, 0.6425])


@pytest.mark.skipif(
    not any(Path("data/dataset").glob("20*/seams.parquet")), reason="needs the dataset"
)
def test_a_style_too_thin_to_plan_from_gives_the_genres_groups():
    from src.models.set_plan import pick_styles, set_plan

    genre, styles = pick_styles("trance", words=["blend"])  # 30 seams, no type with 15
    assert genre == "trance" and len(styles) > 1
    assert len(set_plan(styles, 6)) == 5
    assert [s["group"] for s in pick_styles("techno", words=["cut"])[1]] == ["techno cut"]
