"""Machine checks for the revision's theory (no model calls).

Lemma (value agreement is a certificate). For every monotone Boolean function g on n <= 4 inputs and every input z, the
coordinates with z_i = g(z) force the output under all completions. Checked exhaustively over all monotone functions.
Counterexamples are enumerated for non-unate functions (parity, exactly-2, mux).

Proposition 2 (certificate support across sequential corrections). Deterministic rules over any finite value domain; at each
formation the node records edges containing a certificate of its stored value (a parent subset whose current values force the
rule output under every completion); the reader is correct; on each audit, all active nodes reachable from the corrected roots
are invalidated and re-derived in topological order with fresh edges. Then every active stored value equals its task value
after every audit, for any audit order, including several roots corrected at once. Checked on random DAG systems, with
but-for, random-subset and (for non-unate rules) value-agreement edges as negative controls.
Output: analysis/review/theorem_check.json"""
import itertools
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = {}


# ---------------------------------------------------------------- lemma: exhaustive over monotone functions
def monotone_functions(n):
    pts = list(itertools.product([0, 1], repeat=n))
    for bits in itertools.product([0, 1], repeat=len(pts)):
        f = dict(zip(pts, bits))
        if all(f[p] <= f[q] for p in pts for q in pts if all(a <= b for a, b in zip(p, q))):
            yield f


def agreement_is_certificate(f, z, n):
    b = f[z]
    keep = [i for i in range(n) if z[i] == b]
    free = [i for i in range(n) if z[i] != b]
    for fill in itertools.product([0, 1], repeat=len(free)):
        v = list(z)
        for i, x in zip(free, fill):
            v[i] = x
        if f[tuple(v)] != b:
            return False
    return True


lem = {}
for n in range(1, 5):
    cnt = viol = fns = 0
    for f in monotone_functions(n):
        fns += 1
        for z in f:
            cnt += 1
            viol += not agreement_is_certificate(f, z, n)
    lem[n] = {"monotone_functions": fns, "assignments_checked": cnt, "violations": viol}
OUT["lemma_monotone"] = lem
nonunate = {"parity4": lambda z: sum(z) % 2, "exactly2of4": lambda z: int(sum(z) == 2),
            "mux_or": lambda z: int((z[0] and z[1]) or ((not z[0]) and z[2]) or z[3])}
OUT["nonunate_agreement_failures"] = {}
for name, fn in nonunate.items():
    f = {z: fn(z) for z in itertools.product([0, 1], repeat=4)}
    OUT["nonunate_agreement_failures"][name] = {"assignments": 16, "agreement_not_certificate": sum(not agreement_is_certificate(f, z, 4) for z in f)}


# ---------------------------------------------------------------- lifecycle simulation
class Rule:
    def __init__(self, kind, k=None, domain=(0, 1), table=None):
        self.kind, self.k, self.domain, self.table = kind, k, domain, table

    def __call__(self, xs):
        if self.kind == "and":
            return int(all(xs))
        if self.kind == "or":
            return int(any(xs))
        if self.kind == "atleast":
            return int(sum(xs) >= self.k)
        if self.kind == "parity":
            return sum(xs) % 2
        if self.kind == "exactly":
            return int(sum(xs) == self.k)
        if self.kind == "max":
            return max(xs)
        if self.kind == "thresh_sum":
            return int(sum(xs) >= self.k)
        if self.kind == "table":
            return self.table[tuple(xs)]
        raise ValueError(self.kind)


def certificates(rule, vals, domain):
    """All minimal parent subsets forcing the current output under every completion over `domain`."""
    n, out, found = len(vals), rule(vals), []
    for size in range(n + 1):
        for S in itertools.combinations(range(n), size):
            if any(set(c) <= set(S) for c in found):
                continue
            free = [i for i in range(n) if i not in S]
            if all(rule([dict(zip(free, fill)).get(i, vals[i]) for i in range(n)]) == out
                   for fill in itertools.product(domain, repeat=len(free))):
                found.append(S)
    return found


def edges_for(mode, rule, vals, domain, rng, unate_sign=True):
    n, out = len(vals), rule(vals)
    if mode == "oracle":
        return set(range(n))
    if mode == "cert":
        return set(rng.choice(certificates(rule, vals, domain)))
    if mode == "agree":
        return {i for i in range(n) if vals[i] == out}
    if mode == "butfor":
        res = set()
        for i in range(n):
            if any(rule(vals[:i] + [d] + vals[i + 1:]) != out for d in domain):
                res.add(i)
        return res
    if mode == "random":
        return {i for i in range(n) if rng.random() < 0.7}
    raise ValueError(mode)


def simulate(rng, mode, family, n_roots=6, n_nodes=6, batch=False):
    domain = (0, 1, 2) if family == "numeric" else (0, 1)
    truth = [rng.choice(domain) for _ in range(n_roots)]
    held = [rng.choice([d for d in domain if d != truth[i]]) if rng.random() < 0.5 else truth[i] for i in range(n_roots)]
    nodes = []
    for j in range(n_nodes):
        pool = list(range(n_roots)) + [n_roots + q for q in range(j)]
        parents = rng.sample(pool, rng.randint(2, min(4, len(pool))))
        m = len(parents)
        if family == "unate":
            rule = rng.choice([Rule("and"), Rule("or"), Rule("atleast", rng.randint(1, m))])
        elif family == "nonunate":
            rule = rng.choice([Rule("parity"), Rule("exactly", rng.randint(1, m)), Rule("and"), Rule("or")])
        elif family == "table":  # arbitrary Boolean function
            tbl = {z: rng.randint(0, 1) for z in itertools.product((0, 1), repeat=m)}
            rule = Rule("table", table=tbl)
        else:  # numeric: non-binary inputs, derived values stay in the domain
            rule = rng.choice([Rule("max"), Rule("thresh_sum", rng.randint(1, 2 * m))])
        nodes.append((parents, rule))

    def task(state):
        vals = list(state)
        for parents, rule in nodes:
            vals.append(rule([vals[p] for p in parents]))
        return vals
    # formation
    stored = list(task(held))
    edges = {}
    dom_all = domain
    for j, (parents, rule) in enumerate(nodes):
        vals = [stored[p] for p in parents]
        edges[j] = {parents[i] for i in edges_for(mode, rule, vals, dom_all, rng)}
    wrong = [i for i in range(n_roots) if held[i] != truth[i]]
    rng.shuffle(wrong)
    groups = [wrong[i:i + 2] for i in range(0, len(wrong), 2)] if batch else [[w] for w in wrong]
    state = list(held)
    violations = 0
    rederive = 0
    for g in groups:
        for w in g:
            state[w] = truth[w]
        stored[:n_roots] = state
        reach = set(g)
        order = range(n_nodes)
        reached = set()
        for j in order:
            if edges[j] & reach:
                reach.add(n_roots + j)
                reached.add(j)
        for j in order:
            if j in reached:
                parents, rule = nodes[j]
                vals = [stored[p] for p in parents]
                stored[n_roots + j] = rule(vals)
                edges[j] = {parents[i] for i in edges_for(mode, rule, vals, dom_all, rng)}
                rederive += 1
        tv = task(state)
        violations += sum(stored[n_roots + j] != tv[n_roots + j] for j in range(n_nodes))
    return violations, rederive


rng = random.Random(20261107)
res = []
N = 20000
for family, modes in [("unate", ["oracle", "cert", "agree", "butfor", "random"]),
                      ("nonunate", ["oracle", "cert", "agree", "butfor", "random"]),
                      ("table", ["oracle", "cert", "agree", "butfor", "random"]),
                      ("numeric", ["oracle", "cert", "butfor", "random"])]:
    for mode in modes:
        for batch in (False, True):
            v = r = bad = 0
            for _ in range(N):
                vi, re_ = simulate(rng, mode, family, batch=batch)
                v += vi
                r += re_
                bad += vi > 0
            res.append({"family": family, "edges": mode, "batched_corrections": batch, "systems": N,
                        "systems_with_stale": bad, "stale_events": v, "rederivations_per_system": r / N})
            print(res[-1], flush=True)
OUT["lifecycle_simulation"] = res
(ROOT / "analysis" / "review").mkdir(exist_ok=True)
(ROOT / "analysis" / "review" / "theorem_check.json").write_text(json.dumps(OUT, indent=1))
print(json.dumps({k: OUT[k] for k in ["lemma_monotone", "nonunate_agreement_failures"]}, indent=1))
