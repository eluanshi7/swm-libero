"""Instruction → goal for the LIBERO-goal scene (docs/libero-pro-plan.md §3: the goal must come from the language,
not from the BDDL, whose goal is the checker).

A small deterministic grounder, no model: a lexicon of the scene's object and place names, then three patterns —
open a drawer, switch the stove on / off, move an item to a place (in / on by the place's kind, our convention
in(x, bowl) for "on the bowl"). Written against LIBERO-goal's own 10 instructions and LIBERO-PRO's Goal-Task and
Goal-Pos ones; LIBERO-PRO's paraphrases (libero_goal_lan, "Sem") are held out to measure it.

  python3 -m swm.instruct          # accuracy on the dev and held-out instructions
"""
from __future__ import annotations

import os
import re
import sys
from typing import List, Optional, Tuple

ITEMS = [("wine bottle", "wine"), ("bottle", "wine"), ("cream cheese", "cheese"), ("cheese", "cheese"),
         ("bowl", "bowl"), ("plate", "plate")]
DRAWER = r"(top|middle|bottom)\s+(?:layer|drawer)"


def _places(text: str) -> List[Tuple[int, str]]:
    """(position, place) for every place mention, in order."""
    out = []
    taken = []

    def add(m, name):
        if not any(a <= m.start() < b for a, b in taken):
            out.append((m.start(), name))
            taken.append((m.start(), m.end()))

    for m in re.finditer(r"top of the (?:cabinet|drawer)|cabinet top|top side of the cabinet", text):
        add(m, "cabinet_top")
    for m in re.finditer(r"(?:front of the stove|stove's front|in front of the stove)", text):
        add(m, "stove_front")
    for m in re.finditer(DRAWER, text):
        add(m, f"{m.group(1)}_drawer")
    for m in re.finditer(r"(?:wine )?rack", text):
        add(m, "rack")
    for m in re.finditer(r"stove|cooktop|burner", text):
        add(m, "stove")
    for pat, name in (("bowl", "bowl"), ("plate", "plate")):
        for m in re.finditer(pat, text):
            add(m, name)
    return sorted(out)


def _item(text: str) -> Optional[Tuple[int, int, str]]:
    best = None
    for pat, name in ITEMS:
        m = re.search(pat, text)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), m.end(), name)
    return best


def ground(instruction: str) -> List[Tuple[str, ...]]:
    """Goal literals in our vocabulary, or [] if the instruction is not understood."""
    t = instruction.lower().replace("’", "'").strip().rstrip(".")
    t = re.sub(r"\s+", " ", t)
    m = re.search(r"\b(?:turn|switch)\s+(on|off)\b|\b(?:turn|switch)\b.*\b(on|off)\s*$", t)
    if m and re.search(r"stove|cooktop|burner", t):
        on = (m.group(1) or m.group(2)) == "on"
        return [("device_on", "stove")] if on else [("not", "device_on", "stove")]
    item = _item(t)
    places = _places(t)
    if item is not None:
        after = [p for pos, p in places if pos >= item[1] and p != item[2]]
        if not after and re.search(r"\b(?:inside|in it|into it)\b", t[item[1]:]):
            after = [p for pos, p in places if pos < item[0] and p != item[2]][-1:]   # "open X and put Y inside"
        if after:
            dest = after[-1]
            if dest.endswith("_drawer") or dest == "bowl":
                return [("in", item[2], dest)]
            return [("on", item[2], dest)]
    if re.search(r"\bopen\b", t):
        drawers = [p for _, p in places if p.endswith("_drawer")]
        if drawers:
            return [("open", drawers[0])]
    return []


def _sets():
    from .libero_pro import DATA, parse_goal
    lib = os.path.expanduser("~/src/LIBERO/libero/libero/bddl_files/libero_goal")
    dirs = {"dev": [lib] + [os.path.join(DATA, "bddl_files", f"libero_goal_{k}") for k in ("task", "swap")],
            "held-out (LIBERO-PRO Sem)": [os.path.join(DATA, "bddl_files", "libero_goal_lan")]}
    out = {}
    for name, ds in dirs.items():
        rows = []
        for d in ds:
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if f.endswith(".bddl"):
                    text = open(os.path.join(d, f)).read()
                    lang = re.search(r"\(:language\s+([^)]*)\)", text).group(1).strip()
                    rows.append((lang, parse_goal(text)))
        out[name] = rows
    return out


def evaluate() -> dict:
    res = {}
    for name, rows in _sets().items():
        wrong = [(l, g, ground(l)) for l, g in rows if sorted(ground(l)) != sorted(g)]
        res[name] = {"n": len(rows), "correct": len(rows) - len(wrong), "wrong": wrong}
    return res


if __name__ == "__main__":
    for name, r in evaluate().items():
        print(f"{name}: {r['correct']}/{r['n']}")
        for l, g, p in r["wrong"]:
            print(f"   ✗ {l!r}: gold {g} got {p}")
    if len(sys.argv) > 1:
        print(ground(" ".join(sys.argv[1:])))
