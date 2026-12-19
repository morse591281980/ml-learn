"""Rebuild the HTML slide decks: inject each deck's data into its template.

    python tools/decks/build_decks.py
"""
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
DECKS = {"01_the_machine_learning_landscape": "01_deckdata.json"}

for name, data in DECKS.items():
    html = (HERE / f"{name}.template.html").read_text(encoding="utf-8")
    html = html.replace("__DATA__", (HERE / data).read_text(encoding="utf-8"))
    (ROOT / "slides" / f"{name}.html").write_text(html, encoding="utf-8")
    print("wrote slides/" + name + ".html")
