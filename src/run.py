"""Experiment runner. Episodes are generated/saved first; then every condition of a
phase is run on the same episode files. Outputs:
  runs/raw/<tag>/calls.jsonl     one line per reader call
  runs/parsed/<tag>.csv          one row per (episode, condition)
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

sys.path.insert(0, str(Path(__file__).parent))
from generator import load_episode, write_episodes  # noqa: E402
from lifecycle import Condition, Episode, logic_reader, trusting_reader  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EP_DIR = ROOT / "data" / "synthetic_episodes"


def phase_conditions(phase: str) -> list[Condition]:
    C = []
    if phase == "phase1":
        for dep, wb, d in itertools.product(["low", "high"], [False, True], [2, 5, 10, 20]):
            C.append(Condition(dep, "spread", wb, d, "S0"))
    elif phase == "phase2":
        for dep, sch, wb in itertools.product(["low", "high"], ["spread", "burst"], [False, True]):
            C.append(Condition(dep, sch, wb, 10, "S0"))
    elif phase == "phase3a":
        for dep, d, s in itertools.product(["low", "high"], [5, 20], ["S0", "S1", "S2", "S3", "S4", "S5"]):
            C.append(Condition(dep, "spread", True, d, s))
    elif phase == "phase3":
        for dep, sch, d, s in itertools.product(["low", "high"], ["spread", "burst"], [2, 5, 10, 20],
                                                 ["S0", "S1", "S2", "S3", "S4", "S5"]):
            C.append(Condition(dep, sch, True, d, s))
    # ---------------- spec v0.2 ----------------
    elif phase == "B":  # root correction != recovery: OFF vs S0 vs S4 across delay
        for dep, d in itertools.product(["low", "high"], [2, 5, 10, 20]):
            C += [Condition(dep, "spread", False, d, "S0"), Condition(dep, "spread", True, d, "S0"),
                  Condition(dep, "spread", True, d, "S4")]
    elif phase == "C":  # S5 format controls
        for dep, d, wb, s in itertools.product(["low", "high"], [5, 20], [False, True], ["S0", "S5N", "S5"]):
            C.append(Condition(dep, "spread", wb, d, s))
    elif phase == "D":  # full-context diagnostic (Regime A)
        for dep, d, s in itertools.product(["low", "high"], [5, 20], ["S0", "S2", "S4", "S5", "S7"]):
            C.append(Condition(dep, "spread", True, d, s))
    elif phase == "E":  # bounded retrieval (Regime B)
        for dep, d, k in itertools.product(["low", "high"], [5, 20], [2, 4]):
            C.append(Condition(dep, "spread", False, d, "S0", k=k))
            for s in ["S0", "S2", "S4", "S5", "S7"]:
                C.append(Condition(dep, "spread", True, d, s, k=k))
    elif phase == "R":  # representative bounded cell with post-audit re-derivation (S4R/S7R)
        for dep in ["low", "high"]:
            C.append(Condition(dep, "spread", False, 20, "S0", k=2))
            for s in ["S0", "S4", "S4R", "S7", "S7R"]:
                C.append(Condition(dep, "spread", True, 20, s, k=2))
    elif phase == "RS":  # S7-soft control in the representative cell (compare with phase R)
        for dep in ["low", "high"]:
            C.append(Condition(dep, "spread", True, 20, "S7S", k=2))
    elif phase == "FR":  # lineage-loss robustness with re-derivation, bounded K=2
        for dep, d, s, r in itertools.product(["low", "high"], [5, 20], ["S4R", "S7R"],
                                              [1.0, 0.75, 0.5, 0.25, 0.0]):
            C.append(Condition(dep, "spread", True, d, s, retention=r, k=2))
    # ---------------- spec v0.3: repair-sufficient provenance (K=2, d=20) ----------------
    elif phase in ("PV2", "PV3", "PV4", "PV5"):
        provs = {"PV2": ["oracle"] + [f"drop:{p}" for p in [0.1, 0.25, 0.5, 0.75, 1.0]]
                        + [f"dropspur:{pm}:{ps}" for pm in [0.0, 0.25, 0.5] for ps in [0.25, 0.5]],
                 "PV3": ["conservative", "observed", "llm:deepseek"],
                 "PV4": ["depth:0.9:0.6", "implicit:1.0", "implicit:0.5", "ctx:4"],
                 "PV5": ["reach", "changed"]}[phase]
        for dep in ["low", "high"]:
            if phase == "PV2":
                C.append(Condition(dep, "spread", True, 20, "S0", k=2))   # no descendant repair
            for pv in provs:
                C.append(Condition(dep, "spread", True, 20, "S4G", k=2, prov=pv))
    elif phase == "KS":  # v0.4 Experiment B: retrieval breadth (999 = all active memory); d=20
        for dep, k in itertools.product(["low", "high"], [2, 4, 8, 16, 999]):
            C.append(Condition(dep, "spread", True, 20, "S0", k=k))
            for pv in ["oracle", "llm:deepseek", "hybrid", "observed", "conservative"]:
                C.append(Condition(dep, "spread", True, 20, "S4G", k=k, prov=pv))
    elif phase == "F":  # lineage-loss robustness, S4 vs S7
        for dep, d, k, s, r in itertools.product(["low", "high"], [5, 20], [None, 2], ["S4", "S7"],
                                                 [1.0, 0.75, 0.5, 0.25, 0.0]):
            C.append(Condition(dep, "spread", True, d, s, retention=r, k=k))
    else:
        raise ValueError(phase)
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--reader", default="primary", help="logic | trusting | <models.yaml key>")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    paths = write_episodes(range(lo, hi + 1), EP_DIR)
    eps = [load_episode(p) for p in paths]
    conds = phase_conditions(a.phase)
    tag = a.tag or f"{a.phase}_{a.reader}_s{lo}-{hi}"
    raw_dir = ROOT / "runs" / "raw" / tag
    raw_dir.mkdir(parents=True, exist_ok=True)

    if a.reader == "logic":
        reader = logic_reader
    elif a.reader == "trusting":
        reader = trusting_reader
    else:
        from reader import make_reader
        cfg, reader = make_reader(a.reader, ROOT / "runs")
        (raw_dir / "model_config.json").write_text(json.dumps(cfg, indent=1))

    lock = threading.Lock()
    fh = open(raw_dir / "calls.jsonl", "w", encoding="utf-8")

    def log(rec):
        with lock:
            fh.write(json.dumps(rec, default=str) + "\n")

    def job(ep, c):
        return Episode(ep, c, reader, logger=log).run()

    jobs = [(ep, c) for c in conds for ep in eps]  # condition-major: concurrent jobs hit different episodes
    rows = []
    with ThreadPoolExecutor(max_workers=a.workers if reader not in (logic_reader, trusting_reader) else 1) as ex:
        futs = [ex.submit(job, ep, c) for ep, c in jobs]
        for i, f in enumerate(as_completed(futs)):
            rows.append(f.result())
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    fh.close()
    df = pd.DataFrame(rows).sort_values(["cond_key", "episode_id"])
    out = ROOT / "runs" / "parsed" / f"{tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("wrote", out, len(df), "rows")


if __name__ == "__main__":
    main()
