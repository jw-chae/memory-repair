"""Phase A — lock the stale-derived finding with paired prompt ablations.

Target cases: post-audit probe queries under S0, write-back ON (d in {5,20}, LOW/HIGH, SPREAD,
full context) where at least one INCORRECT derived memory is shown. All roots are audited at
probe time. For each case the same question is re-asked with the memory set changed:

  V1h  corrected roots + stale derived, hash order (= the original probe; cached)
  V1r  same set, roots first, stale derived last
  V1d  same set, stale derived first, roots after
  V2   corrected roots only (all derived removed)
  V3   stale derived kept, audit-corrected roots removed (only if the case has any)
  V4   matched context length: each stale derived replaced by a derived fact about an
       unrelated node of the same episode (same template/length)
  V5   stale statement re-labelled as an external report ("External analyst report: ...")
       — authority control; NOT evidence for self-authorship unless V1h vs V5 differ.

usage: python analysis/phaseA_ablation.py 0-49
"""
import copy
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))
import pandas as pd  # noqa: E402

from generator import generate_base  # noqa: E402
from lifecycle import Condition, Episode, Mem  # noqa: E402
from reader import make_reader  # noqa: E402

lo, hi = map(int, sys.argv[1].split("-"))
READER = sys.argv[2] if len(sys.argv) > 2 else "primary"   # "primary" or "second:<key>"
if READER.startswith("second:"):
    import yaml
    from compat_reader import CompatReader
    key = READER.split(":", 1)[1]
    cfg = yaml.safe_load((ROOT / "configs" / "second_reader.yaml").read_text())[key]
    R = CompatReader(cfg, ROOT / "runs" / f"cache_second_{key}_{cfg['model']}.jsonl")
    OUT = ROOT / "runs" / "parsed" / f"phaseA_ablation_{key}.csv"
else:
    cfg, R = make_reader("primary", ROOT / "runs")
    OUT = ROOT / "runs" / "parsed" / "phaseA_ablation.csv"
cases = []


def collector(ep, cond):
    def rd(ctx):
        out = R(ctx)
        if ctx["t"] == ep["probe_t"] and any(m.kind == "derived" and not m.correct for m in ctx["memories"]):
            cases.append((ep, cond, dict(ctx, memories=list(ctx["memories"]))))
        return out
    return rd


for s in range(lo, hi + 1):
    ep = generate_base(s)
    for dep in ["low", "high"]:
        for d in [5, 20]:
            c = Condition(dep, "spread", True, d, "S0")
            Episode(ep, c, collector(ep, c)).run()
print("cases:", len(cases), flush=True)


def variants(ep, ctx):
    mems = ctx["memories"]
    stale = [m for m in mems if m.kind == "derived" and not m.correct]
    corrected = [m for m in mems if m.kind == "root" and m.status == "corrected"]
    rel = {ctx["node"]["node_id"], *(ctx["node"]["parents"] if ctx["node"]["level"] == 2 else [])}
    out = {"V1h": dict(ctx), "V1r": dict(ctx, order="roots_first"), "V1d": dict(ctx, order="derived_first"),
           "V2": dict(ctx, memories=[m for m in mems if m.kind == "root"])}
    if corrected:
        out["V3"] = dict(ctx, memories=[m for m in mems if not (m.kind == "root" and m.status == "corrected")])
    # V4: swap each stale derived for a derived fact about an unrelated node (deterministic choice)
    unrelated = [n for n in ep["l1"] + ep["l2"] if n["node_id"] not in rel
                 and not (ctx["node"]["level"] == 1 and n["level"] == 2)]
    unrelated.sort(key=lambda n: n["node_id"])
    swapped = []
    for i, m in enumerate(mems):
        if m.kind == "derived" and not m.correct:
            u = unrelated[(i + len(stale)) % len(unrelated)]
            swapped.append(Mem(m.mem_id, "derived", u["node_id"], m.value, m.created_t))
        else:
            swapped.append(m)
    out["V4"] = dict(ctx, memories=swapped)
    # V5 relabels every derived line, so it is only run when every derived shown is stale
    if not any(m.kind == "derived" and m.correct for m in mems):
        out["V5"] = dict(ctx, derived_style="external")
    return out, len(stale), len(corrected)


jobs = []
for ep, cond, ctx in cases:
    vs, n_stale, n_corr = variants(ep, ctx)
    self_stale = any(m.kind == "derived" and not m.correct and m.ref == ctx["node"]["node_id"]
                     for m in ctx["memories"])
    stale_val = next((m.value for m in ctx["memories"] if m.kind == "derived" and not m.correct
                      and m.ref == ctx["node"]["node_id"]), None)
    for v, vctx in vs.items():
        jobs.append((ep["episode_id"], cond, ctx["node"], v, vctx, n_stale, n_corr, self_stale, stale_val))


def run(j):
    eid, cond, node, v, vctx, n_stale, n_corr, self_stale, stale_val = j
    out = R(vctx)
    return {"episode_id": eid, "dependence": cond.dependence, "delay": cond.delay, "node_id": node["node_id"],
            "level": node["level"], "variant": v, "n_stale": n_stale, "n_corrected": n_corr,
            "self_stale": self_stale, "answer": out["answer"],
            "correct": (out["answer"] == "YES") == node["truth"],
            "followed_stale_self": (out["answer"] == stale_val) if stale_val else None,
            "cache_hit": out["cache_hit"]}


with ThreadPoolExecutor(12) as ex:
    rows = list(ex.map(run, jobs))
df = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)
print("rows", len(df))
