"""The stems run: skips what is done, goes on after a bad file, stops before the disk is full."""

from pathlib import Path

from src.features import stems


def test_the_run_goes_on_after_a_bad_file_and_stops_on_a_full_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(stems, "stems_dir", lambda s, r, root=None: tmp_path / s / r)
    seen, free = [], iter([50, 50, 50, 5])

    def fake(path, out, model):
        seen.append(path.stem)
        if path.stem == "bad":
            raise ValueError("cannot decode")
        out.mkdir(parents=True)
        return 1.0

    jobs = [("old", Path(f"{n}.webm")) for n in ("a", "bad", "b", "c")]
    assert stems.run(jobs, splitter=fake, free_gb=lambda: next(free)) == 2
    assert seen == ["a", "bad", "b"]  # "c" was not started: under 10 GB free
    assert (tmp_path / "old" / "a").is_dir() and not (tmp_path / "old" / "bad").exists()
