"""Second-reader replication (core tests only), fixed a priori before Luna v0.2 results:
  T1  post-audit probe: corrected roots + stale derived (S0 probe as run)  vs  corrected roots only
  T2  S0 vs S4 (with write-back-OFF reference), full context, d in {5, 20}
  T3  bounded retrieval K=2, d=20: S0/OFF, S0, S4, S7
Both dependence levels, reported separately. Same frozen episode files / serialization / retrieval /
prompts as the primary reader. Separate cache + logs per model.
usage: python src/run_second.py --reader deepseek --seeds 0-24
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from compat_reader import CompatReader  # noqa: E402
from generator import load_episode, write_episodes  # noqa: E402
from lifecycle import Condition, Episode  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def conditions():
    C = []
    for dep, d in itertools.product(["low", "high"], [5, 20]):
        C += [Condition(dep, "spread", False, d, "S0"), Condition(dep, "spread", True, d, "S0"),
              Condition(dep, "spread", True, d, "S4")]
    for dep in ["low", "high"]:
        C += [Condition(dep, "spread", False, 20, "S0", k=2)] + \
             [Condition(dep, "spread", True, 20, s, k=2) for s in ["S0", "S4", "S7"]]
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="deepseek")
    ap.add_argument("--seeds", default="0-24")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--phase", default=None, help="full-grid expansion: a phase name from the frozen run.py")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / "second_reader.yaml").read_text())[a.reader]
    lo, hi = map(int, a.seeds.split("-"))
    eps = [load_episode(p) for p in write_episodes(range(lo, hi + 1), ROOT / "data" / "synthetic_episodes")]
    tag = f"second_{a.reader}_{cfg['model']}_s{lo}-{hi}".replace("/", "_")
    if a.phase:
        tag = f"v02_{a.phase}_{a.reader}"
    raw = ROOT / "runs" / "raw" / tag
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "model_config.json").write_text(json.dumps(cfg, indent=1))
    R = CompatReader(cfg, ROOT / "runs" / f"cache_second_{a.reader}_{cfg['model']}.jsonl".replace("/", "_"))
    if a.phase and (a.phase.startswith("PV") or a.phase == "KS"):  # P4 attributor (see src/attributor.py)
        from attributor import make_attributor
        from provenance import configure_attributor
        akey, A = make_attributor()
        configure_attributor(A)
        if akey != "deepseek":
            tag += f"_attr-{akey}"
            raw = ROOT / "runs" / "raw" / tag
            raw.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    fh = open(raw / "calls.jsonl", "w", encoding="utf-8")
    cases = []

    def log(rec):
        with lock:
            fh.write(json.dumps(rec, default=str) + "\n")

    def job(ep, c):
        def rd(ctx):
            out = R(ctx)
            if (c.k is None and c.writeback and c.strategy == "S0" and ctx["t"] == ep["probe_t"]
                    and any(m.kind == "derived" and not m.correct for m in ctx["memories"])):
                with lock:
                    cases.append((ep, c, dict(ctx, memories=list(ctx["memories"])), out["answer"]))
            return out
        return Episode(ep, c, rd, logger=log).run()

    if a.phase:
        from run import phase_conditions  # frozen condition definitions, identical to the primary reader
        conds = phase_conditions(a.phase)
    else:
        conds = conditions()
    jobs = [(ep, c) for c in conds for ep in eps]
    rows = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, ep, c) for ep, c in jobs]
        for i, f in enumerate(as_completed(futs)):
            rows.append(f.result())
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    parsed_dir = ROOT / "runs" / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values(["cond_key", "episode_id"]).to_csv(parsed_dir / f"{tag}.csv", index=False)

    if a.phase:
        fh.close()
        print("wrote", tag, len(rows), "rows")
        return
    # T1 ablation: same case, stale derived removed (roots only) — identical construction to Luna Phase A V2
    def abl(case):
        ep, c, ctx, ans_v1 = case
        out = R(dict(ctx, memories=[m for m in ctx["memories"] if m.kind == "root"]))
        truth = ctx["node"]["truth"]
        return {"episode_id": ep["episode_id"], "dependence": c.dependence, "delay": c.delay,
                "node_id": ctx["node"]["node_id"], "level": ctx["node"]["level"],
                "n_corrected": sum(1 for m in ctx["memories"] if m.kind == "root" and m.status == "corrected"),
                "V1h_correct": (ans_v1 == "YES") == truth, "V2_correct": (out["answer"] == "YES") == truth}
    with ThreadPoolExecutor(a.workers) as ex:
        ab = list(ex.map(abl, cases))
    pd.DataFrame(ab).to_csv(ROOT / "runs" / "parsed" / f"{tag}_T1.csv", index=False)
    fh.close()
    print("wrote", tag, len(rows), "rows;", len(ab), "T1 cases")


if __name__ == "__main__":
    main()
