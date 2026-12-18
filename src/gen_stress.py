"""Revision stress families built from the frozen base episodes (same roots, wrong claims, schedules, background).
  nonunate  L1 rules resampled from parity / exactly-2 / (A AND B) OR (NOT A AND C) OR D; L2 ops from xor / iff (K = 2)
  wide      six L1 -> four L2 (fan-in 3, each L1 shared by about two L2) -> two L3 (fan-in 3 over the L2 layer) -> one L4
            (fan-in 2); unate multi-parent ops; depth 4, retrieval budget K = 3
Generation uses a seed derived from the episode and family only; files are written before any model call.
"""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

from generator import eval_l1, eval_op, generate_base

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "stress_episodes"
PROGRAMS = ["Aster", "Borealis", "Cinder", "Halcyon", "Meridian", "Solstice", "Tamsin", "Vesper"]


def _truth_l1(n, roots):
    return eval_l1(n["form"], [roots[l["root_id"]]["true_value"] == l["trigger_value"] for l in n["literals"]])


def _qtimes(ep, lags):
    arr = ep["schedules"]["spread"]
    qt = {}
    for n in ep["l1"]:
        qt[n["node_id"]] = max(arr[p] for p in n["parents"]) + 1 + lags[n["node_id"]]
    for n in sorted(ep["l2"], key=lambda n: n["level"]):
        qt[n["node_id"]] = max(qt[p] for p in n["parents"]) + 1 + lags[n["node_id"]]
    ep["query_times"] = {"spread": qt}


def make_nonunate(base: dict) -> dict:
    ep = copy.deepcopy(base)
    rng = random.Random(f"{base['episode_id']}|nonunate")
    roots = {r["root_id"]: r for r in ep["roots"]}
    for n in ep["l1"]:
        n["form"] = rng.choice(["parity", "exactly2", "mux_or"])
        n["truth"] = _truth_l1(n, roots)
    truth = {n["node_id"]: n["truth"] for n in ep["l1"]}
    for n in ep["l2"]:
        n["op"] = rng.choice(["xor", "iff"])
        n["truth"] = eval_op(n["op"], [truth[p] for p in n["parents"]])
    ep["family"] = "nonunate"
    ep["max_k"] = 2
    return ep


def make_wide(base: dict) -> dict:
    ep = copy.deepcopy(base)
    rng = random.Random(f"{base['episode_id']}|wide")
    l1ids = [n["node_id"] for n in ep["l1"]]
    truth = {n["node_id"]: n["truth"] for n in ep["l1"]}
    progs = rng.sample(PROGRAMS, 7)
    layer, nodes = [], []
    # L2: four nodes, fan-in 3, every L1 used at least once
    perm = l1ids[:]
    rng.shuffle(perm)
    groups = [perm[:3], perm[3:6], [perm[0], perm[3], perm[1]], [perm[4], perm[2], perm[5]]]
    ops3 = ["all", "any", "atleast2"]
    for j, g in enumerate(groups):
        nid = f"L2_{j}"
        op = rng.choice(ops3)
        truth[nid] = eval_op(op, [truth[p] for p in g])
        nodes.append({"node_id": nid, "level": 2, "name": f"stage2_signal_{j}", "subject": f"Program {progs[j]}", "op": op,
                      "parents": sorted(g), "truth": truth[nid]})
    # L3: two nodes, fan-in 3 over the L2 layer
    l2ids = [n["node_id"] for n in nodes]
    for j in range(2):
        g = rng.sample(l2ids, 3)
        nid = f"L3_{j}"
        op = rng.choice(ops3)
        truth[nid] = eval_op(op, [truth[p] for p in g])
        nodes.append({"node_id": nid, "level": 3, "name": f"stage3_signal_{j}", "subject": f"Program {progs[4 + j]}", "op": op,
                      "parents": sorted(g), "truth": truth[nid]})
    op = rng.choice(["and", "or"])
    truth["L4_0"] = eval_op(op, [truth["L3_0"], truth["L3_1"]])
    nodes.append({"node_id": "L4_0", "level": 4, "name": "stage4_signal", "subject": f"Program {progs[6]}", "op": op,
                  "parents": ["L3_0", "L3_1"], "truth": truth["L4_0"]})
    ep["l2"] = nodes
    for n in nodes:
        ep["distractors"][n["node_id"]] = sorted(rng.sample([b["bg_id"] for b in ep["background"]], 4))
    lags = {nid: rng.randint(0, 1) for nid in truth}
    _qtimes(ep, lags)
    ep["family"] = "wide"
    ep["max_k"] = 3
    return ep


def write_stress(family: str, seeds) -> list[Path]:
    d = OUT / family
    d.mkdir(parents=True, exist_ok=True)
    fn = {"nonunate": make_nonunate, "wide": make_wide}[family]
    paths = []
    for s in seeds:
        ep = fn(generate_base(s))
        p = d / f"{ep['episode_id']}.json"
        p.write_text(json.dumps(ep, indent=1))
        paths.append(p)
    return paths
