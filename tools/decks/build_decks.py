"""Rebuild the HTML slide decks.

    python tools/decks/build_decks.py

Session 1 = template + Chapter 3 slides and script, with the data
(01_deckdata_ch1.json and 01_deckdata_ch3.json) injected as `D`.
01_deckdata_ch3.json is made by precompute_ch3.py (needs MNIST, takes ~20 min).
"""
import base64
import json
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]


def pack4(b64):
    """Quantise a 28x28 uint8 image to 4 bits per pixel to keep the deck small."""
    raw = base64.b64decode(b64)
    out = bytearray()
    for i in range(0, 784, 2):
        out.append((raw[i] >> 4) << 4 | (raw[i + 1] >> 4))
    return base64.b64encode(bytes(out)).decode()


def session01():
    html = (HERE / "01_landscape_and_classification.template.html").read_text(encoding="utf-8")
    html = html.replace("<!--__CH3_SLIDES__-->", (HERE / "01_ch3_slides.html").read_text(encoding="utf-8"))
    html = html.replace("/*__CH3_JS__*/", (HERE / "01_ch3.js").read_text(encoding="utf-8"))
    d1 = json.loads((HERE / "01_deckdata_ch1.json").read_text(encoding="utf-8"))
    d3 = json.loads((HERE / "01_deckdata_ch3.json").read_text(encoding="utf-8"))
    data = dict(d1, ch3=d3["OUT"], img={k: pack4(v) for k, v in d3["IMG"].items()})
    html = html.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    out = ROOT / "slides" / "01_landscape_and_classification.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    session01()
