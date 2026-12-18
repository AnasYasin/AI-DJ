"""Builds the page prototype. python build.py -> deck.html (the page) and test.html (the page plus the harness).

deck.src.html is the source. decks.json holds the six tracks' measured curves, cue points and sections.
test.html is for a headless browser:

    google-chrome --headless=new --no-sandbox --virtual-time-budget=40000 --dump-dom file://$PWD/test.html

Its last element holds RESULT{json}END: the parts that never change over the set, every headline line
against the deck state, every light against its state, and the track search.
"""

from pathlib import Path

here = Path(__file__).parent
page = (here / "deck.src.html").read_text().replace("__DECKS__", (here / "decks.json").read_text())
(here / "deck.html").write_text(page)
(here / "test.html").write_text(page.replace("</body>", (here / "harness.html").read_text() + "</body>"))
