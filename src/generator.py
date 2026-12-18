"""Synthetic episode generator (Layer A).

One *base episode* per seed fixes: hidden world, root claims, source assignment,
query DAG, arrival schedules (spread/burst), query times, distractors.
Error regimes (LOW / HIGH dependence) are two alternative bad-root sets on the
SAME base episode with the SAME number of bad roots (exact-count construction).

Nothing in here depends on any strategy or model. Episodes are written to disk
before any model call and never regenerated per strategy.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

GEN_VERSION = "gen_v1"

# (entity type, attribute text, (value_a, value_b), entity-name suffix)
ROOT_TYPES = [
    ("company", "revenue trend", ("up", "down"), "Corp"),
    ("company", "margin trend", ("up", "down"), "Industries"),
    ("supplier", "delivery status", ("on_time", "delayed"), "Supplies"),
    ("port", "operating status", ("open", "disrupted"), "Port"),
    ("factory", "production status", ("normal", "reduced"), "Works"),
    ("warehouse", "inventory level", ("adequate", "low"), "Depot"),
    ("carrier", "capacity", ("available", "constrained"), "Freight"),
    ("regulator", "permit status", ("approved", "pending"), "Authority"),
]
BACKGROUND_TYPES = [
    ("headcount trend", ("up", "down"), "Labs"),
    ("audit rating", ("clean", "qualified"), "Holdings"),
    ("credit outlook", ("stable", "negative"), "Capital"),
    ("fleet status", ("active", "idle"), "Lines"),
]
SYL_A = ["Kel", "Bren", "Tov", "Mar", "Quen", "Vol", "Dra", "Zel", "Orv", "Pell", "Stra", "Yor",
         "Fen", "Gald", "Hask", "Jov", "Lur", "Nim", "Prax", "Rhel", "Sov", "Tarq", "Ulm", "Wex"]
SYL_B = ["var", "nna", "ik", "lo", "dris", "tane", "mor", "vey", "ath", "quin", "ros", "dell",
         "wick", "ara", "unt", "osk", "iel", "ember", "ax", "oth"]
PROJECTS = ["Orion", "Vega", "Lyra", "Draco", "Cetus", "Pavo", "Hydra", "Norma", "Tucana", "Volans"]
PROGRAMS = ["Aster", "Borealis", "Cinder", "Halcyon", "Meridian", "Solstice"]
L1_NAMES = ["at_risk", "expansion_ready", "delivery_safe", "cost_pressure", "supply_stable", "launch_ready"]
L2_NAMES = ["expedite", "approve_budget", "escalate"]
L1_FORMS = ["or_and", "and_or", "atleast2", "atleast3"]
L2_OPS = ["and", "or", "and_not", "not_and"]

N_SOURCES, PER_SOURCE, N_BAD = 6, 4, 6
N_L1, N_L2, N_DISTRACT = 6, 3, 4
PROBE_T = 46


def eval_l1(form: str, lits: list[bool]) -> bool:
    a, b, c, d = lits
    if form == "or_and":
        return (a or b) and (c or d)
    if form == "and_or":
        return (a and b) or (c and d)
    if form == "atleast2":
        return sum(lits) >= 2
    if form == "atleast3":
        return sum(lits) >= 3
    if form == "parity":      # non-unate (revision stress family)
        return sum(lits) % 2 == 1
    if form == "exactly2":    # non-unate
        return sum(lits) == 2
    if form == "mux_or":      # non-unate in a
        return (a and b) or ((not a) and c) or d
    raise ValueError(form)


def eval_l2(op: str, x: bool, y: bool) -> bool:
    return {"and": x and y, "or": x or y, "and_not": x and not y, "not_and": (not x) and y,
            "xor": x != y, "iff": x == y}[op]


def eval_op(op: str, xs: list[bool]) -> bool:
    """Any-arity derived rule. Binary ops keep eval_l2 semantics; multi-parent ops are for the wide family."""
    if op in ("all", "any"):
        return all(xs) if op == "all" else any(xs)
    if op.startswith("atleast"):
        return sum(xs) >= int(op[len("atleast"):])
    return eval_l2(op, xs[0], xs[1])


# parent signs of unate derived rules (None = non-unate)
OP_SIGNS = {"and": (1, 1), "or": (1, 1), "and_not": (1, -1), "not_and": (-1, 1), "xor": None, "iff": None}
UNATE_L1 = {"or_and", "and_or", "atleast2", "atleast3"}


def _names(rng: random.Random, n: int) -> list[str]:
    pool = [a + b for a in SYL_A for b in SYL_B]
    rng.shuffle(pool)
    return pool[:n]


def generate_base(seed: int) -> dict:
    rng = random.Random(seed)
    while True:  # rejection-sample for balanced ground truth
        ep = _try_generate(rng, seed)
        l1t = [n["truth"] for n in ep["l1"]]
        l2t = [n["truth"] for n in ep["l2"]]
        if sum(l1t) == 3 and 0 < sum(l2t) < 3:
            return ep


def _try_generate(rng: random.Random, seed: int) -> dict:
    names = _names(rng, 24 + 12)
    roots = []
    for i in range(24):
        etype, attr, vals, suffix = ROOT_TYPES[i % len(ROOT_TYPES)]
        roots.append({
            "root_id": f"r{i:02d}", "entity": f"{names[i]} {suffix}", "etype": etype,
            "attr": attr, "values": list(vals), "true_value": rng.choice(vals),
        })
    rng.shuffle(roots)  # semantic types randomly assigned to source slots
    for i, r in enumerate(roots):
        r["source"] = f"S{i // PER_SOURCE + 1}"
        r["slot"] = i % PER_SOURCE
    roots.sort(key=lambda r: r["root_id"])
    by_id = {r["root_id"]: r for r in roots}

    # Query DAG: each root is a parent of exactly one L1 node (random partition).
    ids = [r["root_id"] for r in roots]
    rng.shuffle(ids)
    projects = rng.sample(PROJECTS, N_L1)
    l1 = []
    for k in range(N_L1):
        parents = sorted(ids[4 * k:4 * k + 4])
        lits = [{"root_id": p, "trigger_value": rng.choice(by_id[p]["values"])} for p in parents]
        form = rng.choice(L1_FORMS)
        truth = eval_l1(form, [by_id[l["root_id"]]["true_value"] == l["trigger_value"] for l in lits])
        l1.append({"node_id": f"L1_{k}", "level": 1, "name": L1_NAMES[k],
                   "subject": f"Project {projects[k]}", "form": form, "literals": lits,
                   "parents": parents, "truth": truth})
    order = list(range(N_L1))
    rng.shuffle(order)
    programs = rng.sample(PROGRAMS, N_L2)
    l2 = []
    for j in range(N_L2):
        x, y = l1[order[2 * j]], l1[order[2 * j + 1]]
        op = rng.choice(L2_OPS)
        l2.append({"node_id": f"L2_{j}", "level": 2, "name": L2_NAMES[j],
                   "subject": f"Program {programs[j]}", "op": op,
                   "parents": [x["node_id"], y["node_id"]],
                   "truth": eval_l2(op, x["truth"], y["truth"])})

    background = []
    for i in range(12):
        attr, vals, suffix = BACKGROUND_TYPES[i % len(BACKGROUND_TYPES)]
        background.append({"bg_id": f"b{i:02d}", "entity": f"{names[24 + i]} {suffix}",
                           "attr": attr, "value": rng.choice(vals)})
    distractors = {n["node_id"]: sorted(rng.sample([b["bg_id"] for b in background], N_DISTRACT))
                   for n in l1 + l2}

    # Arrival schedules. SPREAD: round-robin over sources. BURST: contiguous per source.
    src_order = [f"S{i + 1}" for i in range(N_SOURCES)]
    rng.shuffle(src_order)
    schedules = {"spread": {}, "burst": {}}
    for r in roots:
        pos = src_order.index(r["source"])
        schedules["spread"][r["root_id"]] = pos + N_SOURCES * r["slot"]
        schedules["burst"][r["root_id"]] = PER_SOURCE * pos + r["slot"]
    lags = {n["node_id"]: rng.randint(0, 2) for n in l1 + l2}
    query_times = {}
    for sched, arr in schedules.items():
        qt = {}
        for n in l1:
            qt[n["node_id"]] = max(arr[p] for p in n["parents"]) + 1 + lags[n["node_id"]]
        for n in l2:
            qt[n["node_id"]] = max(qt[p] for p in n["parents"]) + 1 + lags[n["node_id"]]
        query_times[sched] = qt

    # Error regimes, exact count N_BAD in both.
    sources = sorted({r["source"] for r in roots})
    per_src = {s: [r["root_id"] for r in roots if r["source"] == s] for s in sources}
    low = sorted(rng.choice(per_src[s]) for s in sources)
    hi_src = rng.sample(sources, 2)
    high = sorted(x for s in hi_src for x in rng.sample(per_src[s], 3))

    return {
        "episode_id": f"ep{seed:04d}", "seed": seed, "gen_version": GEN_VERSION,
        "roots": roots, "l1": l1, "l2": l2, "background": background,
        "distractors": distractors, "schedules": schedules, "query_times": query_times,
        "probe_t": PROBE_T, "error_sets": {"low": low, "high": high},
    }


def claimed_value(root: dict, bad: bool) -> str:
    a, b = root["values"]
    if not bad:
        return root["true_value"]
    return b if root["true_value"] == a else a


def write_episodes(seeds, out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in seeds:
        p = out / f"ep{s:04d}.json"
        if not p.exists():  # never regenerate
            p.write_text(json.dumps(generate_base(s), indent=1))
        paths.append(p)
    return paths


def load_episode(path) -> dict:
    return json.loads(Path(path).read_text())
