"""Rebuild the HTML slide decks.

    python tools/decks/precompute_session01.py   # only when the data changes
    python tools/decks/build_decks.py

Each deck is one template with its data injected as `D`.
"""
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
DECKS = {"01_landscape_and_classification": ("01_session01.template.html", "01_deckdata.json")}

for name, (template, data) in DECKS.items():
    html = (HERE / template).read_text(encoding="utf-8")
    html = html.replace("__DATA__", (HERE / data).read_text(encoding="utf-8"))
    out = ROOT / "slides" / f"{name}.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KB)")
