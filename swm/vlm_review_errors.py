"""Error anatomy over every VLM model answer on tier (c) v2 (2,934 LIBERO-PRO frames), for the review (CPU only,
existing answers; user via scheduler, 2026-12-06):

  hard       for each (frame, atom): how many of the trained models answer it wrong (only models that were asked the
             atom count: v1 saw 35 questions). Which (frame, atom) almost every model gets wrong, and on which state
             categories (state-categories.jsonl), predicates and items do they fall? Which are wrong for one seed only?
  unsure     the models with the unsure class (v1, v2, v3): do their "unsure" answers fall where the physical state is
             ambiguous (flagged frames, and the flagged item itself), or mostly on clean frames?
  confusion  main error types (FP / FN) by predicate and item, per version, and how they move from version to version.
  page       docs/libero/perception/vlm-review.html

Scoring as everywhere in §10.12: PRO vocabulary, on(x, table) not scored while x is in front of the stove.
"""
from __future__ import annotations

import collections
import html
import json
import os
import sys
from typing import Dict, List, Tuple

from . import vlm_report as R
from .libero_perception import OUT, grounded_atoms

ATOMS = grounded_atoms(pro=True)
OLD = set(grounded_atoms())
VERSIONS = [
    ("v1", ["q35-4b-v1", "q35-4b-v1-1200", "q35-4b-v1-nounsure", "q35-4b-v1-nounsure-1200"]),
    ("v2", ["q35-4b-v2-q45", "q35-4b-v2-s1-q45", "q35-4b-v2-nounsure-q45", "q35-4b-v2-nounsure-s1-q45"]),
    ("v3", ["q35-4b-v3-q45", "q35-4b-v3-s1-q45", "q35-4b-v3-nounsure-q45", "q35-4b-v3-nounsure-s1-q45",
            "q35-4b-v3-nounsure-l20-q45"]),
    ("v4", [f"q35-4b-v4-nounsure{s}-q45p" for s in ("", "-s1", "-s2", "-s3")]),
    ("v5", [f"q35-4b-v5-nounsure{s}-q45p" for s in ("", "-s1", "-s2", "-s3")]),
]
ZERO = [("4B 零样本", "qwen35-4b-q45"), ("35B 零样本", "qwen4-35b-q45")]
UNSURE = ["q35-4b-v1", "q35-4b-v1-1200", "q35-4b-v2-q45", "q35-4b-v2-s1-q45", "q35-4b-v3-q45", "q35-4b-v3-s1-q45"]
TRAINED = [m for _, ms in VERSIONS for m in ms]


def asked(m: str) -> set:
    return set(ATOMS) if ("q45" in m or m.startswith("qwen")) else OLD


def load(m: str) -> Dict[tuple, Tuple[set, set, set]]:
    out = {}
    for r in map(json.loads, open(os.path.join(OUT, f"pro2-vlm-{m}.jsonl"))):
        out[(r["seed"], r["k"])] = tuple({tuple(a) for a in r[x]} for x in ("oracle", "true", "unknown"))
    return out


def scored(a, O) -> bool:
    return not (a[0] == "on" and a[2] == "table" and ("on", a[1], "stove_front") in O)


def cats() -> Dict[tuple, dict]:
    out = {}
    for l in open(os.path.join(OUT, "state-categories.jsonl")):
        r = json.loads(l)
        if r["test"] == "pro2":
            out[(r["seed"], r["k"])] = {"cats": r["cats"] or ["clean"], "why": r["why"]}
    return out


def objs(a) -> set:
    return {x for x in a[1:] if x != "right"}


def why_objs(why: List[str]) -> set:
    """Objects named by a frame's flags (edge:cheese, moving:wine, drawer:top_drawer, knob -> stove)."""
    out = set()
    for w in why:
        k, _, v = w.partition(":")
        out.add("stove" if k == "knob" else v)
    return out


def item_of(a) -> str:
    return a[2] if a[0] == "in_hand" else a[1]


def hard(data, C) -> dict:
    wrong = collections.Counter()
    n_asked = collections.Counter()
    truth = {}
    for m in TRAINED:
        A = asked(m)
        for key, (O, T, U) in data[m].items():
            for a in ATOMS:
                if a not in A or not scored(a, O):
                    continue
                n_asked[(key, a)] += 1
                truth[(key, a)] = a in O
                wrong[(key, a)] += (a not in U) and ((a in T) != (a in O))
    frac = {k: wrong[k] / n for k, n in n_asked.items()}
    hist = collections.Counter()
    for k, f in frac.items():
        if wrong[k]:
            hist["1 个模型" if wrong[k] == 1 else ("≥ 80% 的模型" if f >= 0.8 else ("50–80%" if f >= 0.5 else "2 个到 50%"))] += 1
    hardset = [k for k, f in frac.items() if f >= 0.8]
    single = [k for k in frac if wrong[k] == 1]

    def profile(keys):
        cat = collections.Counter("+".join(C.get(k[0], {"cats": ["?"]})["cats"]) for k in keys)
        pred = collections.Counter(f"{k[1][0]} {'FN' if truth[k] else 'FP'}" for k in keys)
        item = collections.Counter(item_of(k[1]) for k in keys)
        on_flag_item = sum(1 for k in keys if objs(k[1]) & why_objs(C.get(k[0], {"why": []})["why"]))
        return {"n": len(keys), "cats": cat.most_common(6), "pred": pred.most_common(8), "item": item.most_common(5),
                "flagged_item": on_flag_item}
    ex = sorted(hardset, key=lambda k: -frac[k])[:12]
    return {"hist": dict(hist), "n_pairs": len(frac), "hard": profile(hardset), "single": profile(single),
            "examples": [{"frame": list(k[0]), "atom": list(k[1]), "truth": truth[k], "wrong": wrong[k], "of": n_asked[k],
                          "cats": C.get(k[0], {}).get("cats"), "why": C.get(k[0], {}).get("why")} for k in ex]}


def unsure(data, C) -> dict:
    """Unsure answers vs flagged frames / flagged items; base rates over all scored (frame, atom) pairs."""
    n_flag_frames = sum(1 for v in C.values() if v["cats"] != ["clean"])
    out = {"flagged_frame_share": n_flag_frames / len(C), "models": {}}
    for m in UNSURE:
        A = asked(m)
        tot = on_flag = on_item = base_item = base = 0
        kinds = collections.Counter()
        for key, (O, T, U) in data[m].items():
            c = C.get(key, {"cats": ["clean"], "why": []})
            flagged = c["cats"] != ["clean"]
            wo = why_objs(c["why"])
            for a in ATOMS:
                if a not in A or not scored(a, O):
                    continue
                base += 1
                base_item += bool(objs(a) & wo)
                if a in U:
                    tot += 1
                    on_flag += flagged
                    on_item += bool(objs(a) & wo)
                    kinds[a[0]] += 1
        out["models"][m] = {"unsure": tot, "on_flagged_frames": on_flag / max(1, tot), "on_flagged_item": on_item / max(1, tot),
                            "base_flagged_item": base_item / max(1, base), "by_pred": kinds.most_common(5)}
    return out


def confusion(data) -> dict:
    out = {}
    for name, ms in VERSIONS + [(z, [m]) for z, m in ZERO]:
        c = collections.Counter()
        for m in ms:
            A = asked(m)
            for key, (O, T, U) in data[m].items():
                for a in ATOMS:
                    if a not in A or not scored(a, O) or a in U or (a in T) == (a in O):
                        continue
                    c[(a[0], item_of(a), "FN" if a in O else "FP")] += 1
        out[name] = {"per_model": {f"{k[0]} {k[1]} {k[2]}": v / len(ms) for k, v in c.most_common(10)}}
    return out


def run() -> dict:
    C = cats()
    data = {m: load(m) for m in TRAINED + UNSURE + [m for _, m in ZERO]}
    res = {"hard": hard(data, C), "unsure": unsure(data, C), "confusion": confusion(data)}
    json.dump(res, open(os.path.join(OUT, "vlm-review-errors.json"), "w"), indent=1, ensure_ascii=False)
    h = res["hard"]
    print("pairs scored:", h["n_pairs"], "| wrong-by histogram:", h["hist"])
    for part in ("hard", "single"):
        p = h[part]
        print(f"{part}: n={p['n']} on the flagged item {p['flagged_item']} | cats {p['cats']} | pred {p['pred']} | item {p['item']}")
    u = res["unsure"]
    print(f"flagged frames: {100 * u['flagged_frame_share']:.1f}% of frames")
    for m, v in u["models"].items():
        print(f"  {m:20s} unsure {v['unsure']:5d}: on flagged frames {100 * v['on_flagged_frames']:.1f}% | on the flagged item "
              f"{100 * v['on_flagged_item']:.1f}% (base {100 * v['base_flagged_item']:.2f}%) | {v['by_pred']}")
    for name, v in res["confusion"].items():
        print(f"  {name}: " + "; ".join(f"{k} {x:.0f}" for k, x in list(v["per_model"].items())[:6]))
    return res




def page(path: str = os.path.join(OUT, "vlm-review.html")) -> str:
    """The review page: error anatomy (this module) + seed voting / val-loss selection / the v5 wine case
    (swm/vlm_review.py outputs, copied next to the answers)."""
    res = json.load(open(os.path.join(OUT, "vlm-review-errors.json")))
    ens = json.load(open(os.path.join(OUT, "review-ensemble.json")))
    sel = json.load(open(os.path.join(OUT, "review-select.json")))
    fr = {(r["seed"], r["k"]): r for r in json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]}
    e = html.escape
    h = res["hard"]

    def tbl(head, rows, cls=""):
        return (f'<table class="{cls}"><thead><tr>' + "".join(f"<th{' class=l' if i == 0 else ''}>{e(x)}</th>" for i, x in enumerate(head))
                + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td{' class=l' if i == 0 else ''}>{x}</td>" for i, x in enumerate(r)) + "</tr>"
                                                 for r in rows) + "</tbody></table>")
    hist_rows = [[k, v] for k, v in sorted(h["hist"].items(), key=lambda kv: ["1 个模型", "2 个到 50%", "50–80%", "≥ 80% 的模型"].index(kv[0]))]
    prof = lambda p: (f'{p["n"]} 个；涉及帧上被标记的那个物品 {p["flagged_item"]} 个 · 状态类别 ' + "，".join(f"{e(k)} {v}" for k, v in p["cats"])
                      + ' · 谓词 / 错误方向 ' + "，".join(f"{e(k)} {v}" for k, v in p["pred"][:6]) + ' · 物品 ' + "，".join(f"{k} {v}" for k, v in p["item"]))
    ex_rows = []
    for x in h["examples"]:
        f = fr[tuple(x["frame"])]
        ex_rows.append([f'{e(f["kind"])} · {e(f["name"][:34])} · k={x["frame"][1]}', e(" ".join(x["atom"])), "是" if x["truth"] else "否",
                        f'{x["wrong"]}/{x["of"]}', e("+".join(x["cats"] or [])), e(", ".join(x["why"] or []))])
    u = res["unsure"]
    un_rows = [[e(m), v["unsure"], f'{100 * v["on_flagged_frames"]:.1f}%', f'{100 * v["on_flagged_item"]:.1f}%',
                f'{100 * v["base_flagged_item"]:.2f}%', e("，".join(f"{k} {n}" for k, n in v["by_pred"][:4]))] for m, v in u["models"].items()]
    conf_rows = [[e(name)] + [e(k) + f" <b>{x:.0f}</b>" for k, x in list(v["per_model"].items())[:5]] for name, v in res["confusion"].items()]
    vote_rows = []
    for g in ("v3", "v4", "v5", "v4+v5"):
        s = ens[g]["singles"]; v = ens[g]["vote"]
        vote_rows.append([g, f'{min(x["wrong_clean"] for x in s)}–{max(x["wrong_clean"] for x in s)}', f'<b>{v["wrong_clean"]}</b>',
                          f'{min(x["wrong_flagged"] for x in s)}–{max(x["wrong_flagged"] for x in s)}', f'{v["wrong_flagged"]}', f'{100 * v["all"]:.3f}%'])
    sel_rows = [[e(r["model"])] + [f'{r["val"].get(str(st), r["val"].get(st, float("nan"))):.4f}' if isinstance(r["val"], dict) else "" for st in (150, 300, 450, 600)]
                + [f'{100 * r["clean"]:.3f}%'] for r in sel["rows"]]
    corr = sel["corr"]
    body = f"""
<h1>VLM 感知：复盘材料（错误剖析、投票、挑模型）</h1>
<div class="muted">DESIGN §10.12 · 2026-12-06 · 只用已有回答，不训练、不推理 · 测试集 (c) v2：LIBERO-PRO 2,934 帧，PRO 词表打分（灶台前的 on(x, table) 不计分）· 训练过的模型 21 个（v1 4、v2 4、v3 5 含 L20 复现、v4 4、v5 4）+ 零样本 4B、35B · 状态类别见 state-categories.jsonl · 核对情况：第 2 节"不确定"、第 4 节投票、第 5 节 val_loss、第 6 节酒瓶已由调度会话用独立代码复核；第 1 节硬骨头、第 3 节混淆由 VLM 感知统计，未独立复核</div>
<div class="card"><h4>要点</h4><ul>
<li><b>硬骨头很少，几乎都在特殊状态上</b>：{h["n_pairs"]:,} 个（帧，原子）里，被 ≥ 80% 的训练模型答错的只有 {h["hard"]["n"]} 个，其中 {h["hard"]["flagged_item"]} 个涉及的正是该帧被标记的物品（还在动 / 不在任何地方 / 拿法有歧义）；以碗为主。</li>
<li><b>只有一个模型答错的</b>有 {h["single"]["n"]:,} 个，96% 在干净帧上，集中在碗和顶层抽屉：这是种子的随机性，8 个模型投票后干净帧错误降到 {ens["v4+v5"]["vote"]["wrong_clean"]} 个（少于最好的单个模型）。</li>
<li><b>"不确定"学到的是"外观没见过"，不是"物理上有歧义"</b>：带"不确定"的模型，"不确定"只有 1.6–2.1% 落在被标记帧上（被标记帧占 {100 * u["flagged_frame_share"]:.1f}%），落在被标记物品上的比基准还低；80–82% 落在物体外观扰动这一类（它只占 55% 的帧）。这和"不确定"训练标签的来源一致：只在遮挡和抽屉阈值附近打过，从没为斜靠、运动、拿法歧义打过。</li>
<li><b>碗是贯穿各版本的难点</b>："碗在某处上"漏判、"手里拿着碗"误报，从 v1 到 v5 都在前几位。</li>
<li><b>同分布的 val_loss 挑不出好种子</b>：8 个模型 r = {corr["v4+v5@600"]["pearson"]:+.2f}，v4 内部甚至反向（r = {corr["v4@600"]["pearson"]:+.2f}）。</li>
</ul></div>
<h2>1 硬骨头：每个（帧，原子）有多少个训练模型答错</h2>
<div class="card">{tbl(["答错的模型", "（帧，原子）数"], hist_rows)}
<p class="small">≥ 80% 都错：{prof(h["hard"])}</p>
<p class="small">只有一个模型错：{prof(h["single"])}</p>
{tbl(["帧", "原子", "真值", "答错", "状态类别", "标记"], ex_rows, "small")}</div>
<h2>2 "不确定"落在哪里</h2>
<div class="card">{tbl(["模型", "不确定回答", "在被标记帧上", "在被标记的物品上", "基准（被标记物品的原子占比）", "主要谓词"], un_rows, "small")}</div>
<h2>3 主要错误类型（每个模型平均的错误数，前 5）</h2>
<div class="card">{tbl(["版本", "1", "2", "3", "4", "5"], conf_rows, "small")}</div>
<h2>4 多数投票（平局判"否"）</h2>
<div class="card">{tbl(["组", "单个模型·干净帧错", "投票·干净帧错", "单个模型·被标记帧错", "投票·被标记帧错", "投票·全部原子判错"], vote_rows)}</div>
<h2>5 val_loss 能不能挑种子</h2>
<div class="card">{tbl(["模型", "val@150", "val@300", "val@450", "val@600", "pro2 干净帧判错"], sel_rows, "small")}</div>
<h2>6 v5 的 on(wine, stove_front)</h2>
<div class="card"><ul><li>pro2 里为真的 11 帧是同一个状态（seed 633、任务扰动第 6 号任务、k = 2–12）：酒瓶横躺（倾角 90–97°），中心在区域边界内侧 0.2–1.54 cm；按 state-categories，11 帧中 10 帧在边界带里（调度复核）。</li>
<li>v5 都答"在桌上"、不答"在灶台前"；v4 多数两个都答。v4 和 v5 训练正例的姿态分布几乎一样（立着约 63%、躺着约 37%，中心离边界中位数 2.6 cm）；v5 多了大量"区域外 2–7 cm"的反例，边界学得更窄。这是一个边界带判断，样本量相当于 1 个状态。</li></ul></div>
"""
    page_ = f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>VLM 复盘材料</title><style>{R.CSS}</style></head><body>{body}</body></html>'
    with open(path, "w") as f:
        f.write(page_)
    print(f"{path}  {len(page_) / 1024:.0f} KB")
    return path


if __name__ == "__main__":  # pragma: no cover
    {"run": run, "page": page}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
