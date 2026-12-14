"""Build the self-contained visualizer: `python3 -m swm.viz.build [out.html]`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .cases import all_cases

HERE = Path(__file__).parent
DEFAULT_OUT = HERE.parent.parent / "viz" / "index.html"


def build(out: Path = DEFAULT_OUT) -> Path:
    data = json.dumps({"cases": all_cases()}, ensure_ascii=False, separators=(",", ":"))
    html = (HERE / "template.html").read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/null", data.replace("</", "<\\/"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
    print(f"wrote {p} ({p.stat().st_size // 1024} KB)")
