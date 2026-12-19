"""Point every Colab badge and pip-install link at your GitHub account.

    python tools/set_github_owner.py <your-github-username>

Run it once, before the first push. Safe to re-run with a different name.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "tools" / ".github_owner.json"
PLACEHOLDER = "YOUR-GITHUB-USERNAME"
SUFFIXES = {".md", ".py", ".ipynb", ".yml", ".toml", ".txt"}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    new = sys.argv[1].strip()
    old = json.loads(STATE.read_text())["owner"] if STATE.exists() else PLACEHOLDER
    changed = 0
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in SUFFIXES and ".git" not in p.parts and p.name != Path(__file__).name:
            text = p.read_text(encoding="utf-8")
            if old == PLACEHOLDER:
                updated = text.replace(old, new)
            else:
                updated = text.replace(f"/{old}/", f"/{new}/").replace(f'OWNER = "{old}"', f'OWNER = "{new}"')
            if updated != text:
                p.write_text(updated, encoding="utf-8")
                changed += 1
    STATE.write_text(json.dumps({"owner": new}))
    print(f"Updated {changed} files: links now point to github.com/{new}/ml-learn")


if __name__ == "__main__":
    main()
