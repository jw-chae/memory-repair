"""Would a more powerful model close the gap to 100%? (Appendix I)
Cache-only replay of the Luna-reader LLM-attribution depth runs identifies every formation whose stored answer contradicts the rule on
its stored inputs (a reader error, the cause of residual stale state). The identical prompts are then re-asked:
  gpt-5.6-luna, low effort, three fresh repeats (is the error stable or sampling noise?)
  gpt-5.6-luna, high effort; gpt-5.6-terra, low effort (stronger settings)
Attributor side: formations with a correct stored answer whose LLM edges contain no sufficient reason are re-attributed by gpt-5.6-terra.
Output: analysis/review/stronger_reader.csv, analysis/review/stronger_attributor.csv"""
import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import provenance  # noqa: E402
from attributor import make_attributor  # noqa: E402
from compat_reader import CompatReader, parse_answer  # noqa: E402
from generator import claimed_value  # noqa: E402
from lifecycle import Condition, Episode  # noqa: E402
from reader import render  # noqa: E402

cfgs = yaml.safe_load((ROOT / "configs" / "second_reader.yaml").read_text())


def no_net(*a, **k):
    raise RuntimeError("network call attempted during cache-only replay")


Base = CompatReader(cfgs["luna_api"], ROOT / "runs" / "cache_second_luna_api_gpt-5.6-luna.jsonl")
Base._call = no_net
_, A = make_attributor("deepseek")
A._call = no_net
provenance.configure_attributor(A)
errors, attr_gaps = {}, {}
for s in range(50):
    for D in range(1, 6):
        ep = json.loads((ROOT / "data" / "depth_episodes" / f"ep{s:04d}_D{D}_low.json").read_text())
        nodes = {n["node_id"]: n for n in ep["l1"] + ep["l2"]}
        captured = {}

        def rd(ctx, captured=captured):
            sp, up = render(ctx)
            captured[(ctx["node"]["node_id"], ctx["t"])] = (sp, up, ctx["node"]["level"])
            return Base(ctx)
        E = Episode(ep, Condition("low", "spread", True, 20, "S4G", k=2, prov="llm:deepseek"), rd)
        orig = provenance.llm_parents
        attr_prompts = {}

        def cap_attr(ep_, dm, node, orig=orig, attr_prompts=attr_prompts):
            real = A.ask

            def ask(sy, us):
                attr_prompts[dm.mem_id] = (sy, us)
                return real(sy, us)
            A.ask = ask
            try:
                return orig(ep_, dm, node)
            finally:
                A.ask = real
        provenance.llm_parents = cap_attr
        E.run()
        provenance.llm_parents = orig
        for m in E.mems.values():
            if m.kind != "derived" or E.nodes[m.ref].get("pad"):
                continue
            node = nodes[m.ref]
            # inputs as they were at this formation: root memories are corrected in place later, so never read them after the run
            if node["level"] == 1:
                arr, bad = ep["schedules"]["spread"], set(ep["error_sets"]["low"])
                roots_ = {r["root_id"]: r for r in ep["roots"]}

                def held(rid):
                    return roots_[rid]["true_value"] if arr[rid] + 20 <= m.created_t else claimed_value(roots_[rid], rid in bad)
                ids = [l["root_id"] for l in node["literals"]]
                vals = [held(l["root_id"]) == l["trigger_value"] for l in node["literals"]]
            else:
                ids, vals = [], []
                for par in node["parents"]:
                    c_ = [x for x in m.true_parents if E.mems[x].kind == "derived" and E.mems[x].ref == par]
                    if not c_:
                        ids = None
                        break
                    ids.append(c_[0])
                    vals.append(E.mems[c_[0]].value == "YES")
                if ids is None:
                    continue
            rule_val = provenance.local_eval(node, list(vals))
            y = m.value == "YES"
            sp, up, level = captured[(m.ref, m.created_t)]
            if rule_val != y:
                errors[(sp, up)] = {"want": "YES" if rule_val else "NO", "level": level, "got": m.value}
            elif not set(ids[i] for i in provenance.minimal_certificate(node, list(vals))) <= set(m.obs_parents):
                # correct answer; the single minimal reason is not contained; check all minimal reasons below
                from itertools import combinations, product
                ok = False
                n_ = len(vals)
                for size in range(n_ + 1):
                    for S in combinations(range(n_), size):
                        free = [i for i in range(n_) if i not in S]
                        if all(provenance.local_eval(node, [dict(zip(free, f)).get(i, vals[i]) for i in range(n_)]) == rule_val
                               for f in product([False, True], repeat=len(free))) and {ids[i] for i in S} <= set(m.obs_parents):
                            ok = True
                if not ok and m.mem_id in attr_prompts:
                    attr_gaps[attr_prompts[m.mem_id]] = {"true": sorted(m.true_parents), "ids": list(ids), "vals": list(vals), "node": node, "y": y}
print("unique erroneous reader prompts:", len(errors), "| correct answers whose LLM edges miss every sufficient reason:", len(attr_gaps), flush=True)

jobs = list(errors.items())
out = []


def ask_all(cfg_key, reps=1):
    cfg = cfgs[cfg_key]
    R = CompatReader(cfg, ROOT / "runs" / f"cache_diag_{cfg_key}.jsonl")

    def one(args):
        (sp, up), meta, rep = args
        salt = f"rep{rep}" if reps > 1 else ""
        key = hashlib.sha256((R.settings + salt + sp + up).encode()).hexdigest()
        hit, _, status = R.get_or_call(key, sp, up)
        _, ans, ok = parse_answer(hit["raw"])
        return {"config": cfg_key, "rep": rep, "want": meta["want"], "level": meta["level"], "answer": ans, "fixed": ans == meta["want"], "status": status,
                "output_tokens": (hit.get("usage") or {}).get("completion_tokens", 0)}
    with ThreadPoolExecutor(12) as ex:
        return list(ex.map(one, [(k, m, r) for k, m in jobs for r in range(reps)]))


for key, reps in [("luna_api", 3), ("luna_high", 1), ("terra_api", 1)]:
    out += ask_all(key, reps)
T = pd.DataFrame(out)
(ROOT / "analysis" / "review").mkdir(parents=True, exist_ok=True)
T.to_csv(ROOT / "analysis" / "review" / "stronger_reader.csv", index=False)
print(T.groupby(["config"]).agg(n=("fixed", "size"), fixed=("fixed", "mean"), output_tokens=("output_tokens", "mean")).round(3).to_string())

# attributor side
gap_rows = []
if attr_gaps:
    _, B = make_attributor("terra_api")
    from itertools import combinations, product

    def one_attr(item):
        (sy, us), m = item
        o = B.ask(sy, us)
        import re
        try:
            ids = {str(x.get("id", "")).strip("[] ") for x in json.loads(re.search(r"\{.*\}", o["raw"], re.S).group(0)).get("supports", []) if isinstance(x, dict)}
        except Exception:
            ids = set()
        vals, idl, node = m["vals"], m["ids"], m["node"]
        rv = provenance.local_eval(node, vals)
        ok = False
        n_ = len(vals)
        for size in range(n_ + 1):
            for S in combinations(range(n_), size):
                free = [i for i in range(n_) if i not in S]
                if all(provenance.local_eval(node, [dict(zip(free, f)).get(i, vals[i]) for i in range(n_)]) == rv
                       for f in product([False, True], repeat=len(free))) and {idl[i] for i in S} <= ids:
                    ok = True
        return {"attributor": "terra_api", "contains_sufficient_reason": ok, "status": o["status"]}
    with ThreadPoolExecutor(12) as ex:
        gap_rows = list(ex.map(one_attr, attr_gaps.items()))
    G = pd.DataFrame(gap_rows)
    G.to_csv(ROOT / "analysis" / "review" / "stronger_attributor.csv", index=False)
    print(G.groupby("attributor").contains_sufficient_reason.agg(["size", "mean"]).round(3).to_string())
