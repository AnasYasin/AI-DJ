"""The voice stage writes a line for every held source (src/features/voice.py does the work)."""

import json

from djdata import cli
from src.data.track_fetcher import HELD
from src.features import voice


def test_the_voice_stage_runs_every_source(monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(voice, "run", lambda sources: asked.extend(sources) or 3)
    cli.main(["voice"])
    assert asked == list(HELD) and json.loads(capsys.readouterr().out) == {
        "voice_lines_written": 3
    }
