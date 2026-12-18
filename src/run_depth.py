"""v0.4 Experiment A runner: derivation-depth sweep (K=2, d=20, LOW dependence, SPREAD).
Conditions per depth: S0 (no descendant repair), S4G oracle, S4G llm:deepseek (frozen P4 attributor).
usage: python src/run_depth.py --reader luna_api --seeds 0-19 [--depths 1,2,3,4,5]"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from compat_reader import CompatReader  # noqa: E402
from depth import write_depth_episodes  # noqa: E402
from layerb import LBReader  # noqa: E402
from lifecycle import Condition, Episode  # noqa: E402
from provenance import configure_attributor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="luna_api")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--depths", default="1,2,3,4,5")
    ap.add_argument("--conds", default="S0,oracle,llm:deepseek,hybrid,observed,conservative")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    depths = [int(x) for x in a.depths.split(",")]
    cfgs = yaml.safe_load((ROOT / "configs" / "second_reader.yaml").read_text())
    cfg = cfgs[a.reader]
    R = CompatReader(cfg, ROOT / "runs" / f"cache_second_{a.reader}_{cfg['model']}.jsonl")
    from attributor import make_attributor
    akey, A = make_attributor()
    configure_attributor(A)
    eps = [json.loads(p.read_text()) for p in write_depth_episodes(range(lo, hi + 1), depths)]
    conds = []
    for c in a.conds.split(","):
        conds.append(Condition("low", "spread", True, 20, "S0", k=2) if c == "S0"
                     else Condition("low", "spread", True, 20, "S4G", k=2, prov=c))
    tag = f"v04_depth_{a.reader}" + ("" if akey == "deepseek" else f"_attr-{akey}")
    raw = ROOT / "runs" / "raw" / tag
    raw.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    fh = open(raw / "calls.jsonl", "w", encoding="utf-8")

    def job(ep, c):
        def log(rec):
            rec["depth"] = ep["depth"]
            with lock:
                fh.write(json.dumps(rec, default=str) + "\n")
        row = Episode(ep, c, R, logger=log).run()
        row["depth"], row["final_node"] = ep["depth"], ep["final_node"]
        return row

    jobs = [(ep, c) for c in conds for ep in eps]
    rows = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, ep, c) for ep, c in jobs]
        for i, f in enumerate(as_completed(futs)):
            rows.append(f.result())
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    fh.close()
    out = ROOT / "runs" / "parsed" / f"{tag}_s{lo}-{hi}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
