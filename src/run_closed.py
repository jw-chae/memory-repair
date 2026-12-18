"""Revision closed-loop runner: each arm runs the full lifecycle with fresh reader answers after every repair and, for LLM
arms, refreshed attribution of every (re-)formation. Prompts and caches are the frozen ones, so arms and cells identical to
earlier runs are served from cache and cost nothing.

Families: depth (D = 1..5, LOW, K = 2), main (LOW + HIGH, K = 2), nonunate, wide, sens (main LOW with --k / --nd / --miss).
Arms:  S0 | S4 | oracle | observed | conservative | llm | value | cert | rule | matched:<seed> | cutoff | rollback | llm_cutoff
usage: python src/run_closed.py --family depth --reader luna_api --seeds 0-49 --arms oracle,llm,value
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from compat_reader import CompatReader  # noqa: E402
from depth import write_depth_episodes  # noqa: E402
from gen_stress import write_stress  # noqa: E402
from generator import generate_base  # noqa: E402
from lifecycle import Condition, Episode, trusting_reader  # noqa: E402
from provenance import configure_attributor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LLM_ARMS = ("llm", "matched", "llm_cutoff")


def condition(arm, dep, k, nd, miss, attr_label):
    common = dict(dependence=dep, schedule="spread", writeback=True, delay=20, k=k, n_distract=nd, retr_miss=miss)
    if arm in ("S0", "S4"):
        return Condition(strategy=arm, **common)
    prov, policy = arm, "closure"
    if arm == "cutoff":
        prov, policy = "oracle", "cutoff"
    elif arm == "llm_cutoff":
        prov, policy = f"llm:{attr_label}", "cutoff"
    elif arm == "rollback":
        prov, policy = "oracle", "rollback"
    elif arm == "llm":
        prov = f"llm:{attr_label}"
    return Condition(strategy="S4G", prov=prov, policy=policy, **common)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="depth")
    ap.add_argument("--reader", default="luna_api")
    ap.add_argument("--seeds", default="0-49")
    ap.add_argument("--depths", default="1,2,3,4,5")
    ap.add_argument("--arms", default="oracle,llm,value")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--attributor", default="deepseek")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--nd", type=int, default=None)
    ap.add_argument("--miss", type=float, default=0.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    seeds = range(lo, hi + 1)
    arms = a.arms.split(",")
    if a.reader == "trusting":  # symbolic reader: correct on stored inputs, follows stored state (no model call; theorem check)
        R = trusting_reader
    else:
        cfg = yaml.safe_load((ROOT / "configs" / "second_reader.yaml").read_text())[a.reader]
        R = CompatReader(cfg, ROOT / "runs" / f"cache_second_{a.reader}_{cfg['model']}.jsonl")
    if any(x.split(":")[0] in LLM_ARMS for x in arms):
        from attributor import make_attributor
        _, A = make_attributor(a.attributor)
        configure_attributor(A)
    # episodes + per-episode dependence / budget
    jobs_ep = []
    if a.family == "depth":
        depths = [int(x) for x in a.depths.split(",")]
        jobs_ep = [(json.loads(p.read_text()), "low", 2) for p in write_depth_episodes(seeds, depths)]
    elif a.family == "main":
        jobs_ep = [(generate_base(s), dep, 2) for s in seeds for dep in ("low", "high")]
    elif a.family == "sens":
        jobs_ep = [(generate_base(s), "low", a.k) for s in seeds]
    elif a.family in ("nonunate", "wide"):
        for p in write_stress(a.family, seeds):
            ep = json.loads(p.read_text())
            jobs_ep.append((ep, "low", ep["max_k"]))
    else:
        raise SystemExit(a.family)
    suffix = (f"_{a.tag}" if a.tag else "") + (f"_attr-{a.attributor}" if a.attributor != "deepseek" else "")
    tag = f"v05_{a.family}_{a.reader}{suffix}"
    raw = ROOT / "runs" / "raw" / tag
    raw.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        lock = threading.Lock()
        fh = open(raw / f"{arm.replace(':', '-')}.jsonl", "w", encoding="utf-8")

        def job(ep, dep, k, arm=arm, fh=fh, lock=lock):
            def log(rec):
                rec["depth"] = ep.get("depth")
                rec["dependence"] = dep
                rec["arm"] = arm
                with lock:
                    fh.write(json.dumps(rec, default=str) + "\n")
            c = condition(arm, dep, k, a.nd, a.miss, a.attributor)
            row = Episode(ep, c, R, logger=log).run()
            return row["probe_err"]
        with ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(job, *j) for j in jobs_ep]
            errs = [f.result() for f in as_completed(futs)]
        fh.close()
        print(f"{tag} {arm}: cells={len(errs)} mean_probe_err={sum(errs) / max(len(errs), 1):.3f}", flush=True)


if __name__ == "__main__":
    main()
