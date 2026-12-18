"""v0.4 Experiment A — derivation-depth episodes built from the frozen base episodes.

For each base episode (same roots, same bad roots, same arrival/audit schedule, same six L1 questions):
  * leaf a = the L1 node containing a bad root whose audit arrives latest (deterministic, generator-based;
    so the error is still uncorrected when the chain forms); leaves b..e = the next four L1 nodes by id;
  * chain C2 = op2(L1_a, L1_b), Ck = opk(C_{k-1}, L1_k) for k = 3..5 (ops seeded per episode, shared by
    every depth: the depth-D chain is a prefix of the depth-5 chain);
  * depth D query = L1_a (D=1) or C_D; all six L1 questions are always asked;
  * all chain nodes are formed at the same step T_c = max(L1 query times) + 1, so depth does not
    shift formation time relative to audits;
  * (5 - D) padding derived entries (canonical derived-fact text about unrelated programs, never
    descendants of any root) are created at T_c so every depth has 6 L1 + 4 other derived entries;
  * original L2 questions are removed (identical across depths).
Files are written to data/depth_episodes/ before any model call.
"""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

from generator import L2_OPS, eval_l2, generate_base

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "depth_episodes"
CHAIN_NAMES = ["stage2_signal", "stage3_signal", "stage4_signal", "stage5_signal"]
PROGRAMS = ["Aster", "Borealis", "Cinder", "Halcyon", "Meridian", "Solstice", "Tamsin", "Vesper"]
PAD_NAMES = ["budget_review", "vendor_rotation", "hiring_freeze", "audit_window"]


def make_depth_episode(base: dict, D: int, dep: str = "low") -> dict:
    ep = copy.deepcopy(base)
    rng = random.Random(f"{base['episode_id']}|depth-chain")
    l1 = {n["node_id"]: n for n in ep["l1"]}
    arr = ep["schedules"]["spread"]
    bad = set(ep["error_sets"][dep])
    cand = [(max(arr[r] for r in n["parents"] if r in bad), nid) for nid, n in l1.items()
            if any(r in bad for r in n["parents"])]
    leaf_a = max(cand)[1]
    others = [nid for nid in sorted(l1) if nid != leaf_a][:4]
    leaves = [leaf_a] + others
    ops = [rng.choice(L2_OPS) for _ in range(4)]
    progs = rng.sample(PROGRAMS, 8)
    qt = ep["query_times"]["spread"]
    T_c = max(qt[n] for n in l1) + 1
    chain, prev = [], leaf_a
    for k in range(2, D + 1):
        par = [prev, leaves[k - 1]]
        truth_of = {n["node_id"]: n["truth"] for n in ep["l1"]} | {c["node_id"]: c["truth"] for c in chain}
        node = {"node_id": f"C{k}", "level": k, "name": CHAIN_NAMES[k - 2], "subject": f"Program {progs[k - 2]}",
                "op": ops[k - 2], "parents": par, "truth": eval_l2(ops[k - 2], truth_of[par[0]], truth_of[par[1]])}
        chain.append(node)
        prev = node["node_id"]
    pads = [{"node_id": f"PAD{i}", "level": 0, "pad": True, "name": PAD_NAMES[i], "subject": f"Program {progs[4 + i]}",
             "parents": [], "truth": True, "value": rng.choice(["YES", "NO"]), "t": T_c} for i in range(5 - D)]
    ep["l2"] = chain
    ep["pads"] = pads
    ep["final_node"] = chain[-1]["node_id"] if chain else leaf_a
    ep["depth"] = D
    ep["depth_dependence"] = dep
    ep["chain_leaves"] = leaves
    for sched in ep["query_times"]:
        ep["query_times"][sched] = {k: v for k, v in ep["query_times"][sched].items() if k.startswith("L1")}
        for c in chain:
            ep["query_times"][sched][c["node_id"]] = T_c
    for c in chain:
        ep["distractors"][c["node_id"]] = sorted(random.Random(f"{base['episode_id']}|{c['node_id']}|dist")
                                                 .sample([b["bg_id"] for b in ep["background"]], 4))
    # episode_id is kept identical to the base episode so that every L1 prompt (and its cached answer)
    # is the same across depths: depth conditions are paired on identical L1 state.
    return ep


def write_depth_episodes(seeds, depths=(1, 2, 3, 4, 5), dep="low") -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in seeds:
        base = generate_base(s)
        for D in depths:
            p = OUT / f"ep{s:04d}_D{D}_{dep}.json"
            if not p.exists():
                p.write_text(json.dumps(make_depth_episode(base, D, dep), indent=1))
            paths.append(p)
    return paths
