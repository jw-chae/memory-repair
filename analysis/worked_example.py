"""Worked example for the appendix (NO API calls): cache-only replay of one logged LLM-attribution trajectory in the main
setting (K=2, d=20), Luna reader, capturing every reader prompt/answer and attributor prompt/output of one node.
usage: python analysis/worked_example.py ep0017 low L1_5  -> prompt_release/worked_example_<ep>_<dep>_<node>.{json,md}"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import compat_reader  # noqa: E402
import provenance  # noqa: E402
from attributor import make_attributor  # noqa: E402
from compat_reader import CompatReader  # noqa: E402
from generator import claimed_value, eval_l1, eval_l2, generate_base  # noqa: E402
from lifecycle import Condition, Episode, l1_rule_text, l2_rule_text  # noqa: E402
from reader import render  # noqa: E402


def no_net(self, *a, **k):
    raise RuntimeError("network call attempted during cache-only replay")


compat_reader.CompatReader._call = no_net
eid, dep, target = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = yaml.safe_load((ROOT / "configs" / "second_reader.yaml").read_text())["luna_api"]
R = CompatReader(cfg, ROOT / "runs" / f"cache_second_luna_api_{cfg['model']}.jsonl")
_, A = make_attributor("deepseek")
events = []
orig = provenance.llm_parents


def cap(ep, dm, node):
    real = A.ask

    def ask(s, u):
        o = real(s, u)
        if node["node_id"] == target:
            events.append({"kind": "attribution", "t": dm.created_t, "derived_mem_id": dm.mem_id, "system": s, "user": u,
                           "attributor_raw_output": o.get("raw"), "attributor_status": o.get("status")})
        return o
    A.ask = ask
    try:
        ids = orig(ep, dm, node)
        if node["node_id"] == target:
            events[-1]["parsed_support_edges"] = sorted(ids)
        return ids
    finally:
        A.ask = real


provenance.llm_parents = cap
provenance.configure_attributor(A)


def rd(ctx):
    out = R(ctx)
    if ctx["node"]["node_id"] == target:
        s, u = render(ctx)
        events.append({"kind": "reader", "t": ctx["t"], "system": s, "user": u, "reader_answer": out.get("answer"),
                       "reader_raw_output": out.get("raw_output")})
    return out


ep = generate_base(int(eid[2:]))
recs = []
Episode(ep, Condition(dep, "spread", True, 20, "S4G", k=2, prov="llm:deepseek"), rd, logger=recs.append).run()
logged = [json.loads(l) for l in open(ROOT / "runs" / "raw" / "v02_PV3_luna_api" / "calls.jsonl", encoding="utf-8")]
logged = {r["derived_mem_id"]: r for r in logged if r["episode_id"] == eid and "prov=llm" in r["condition"]
          and f"dep={dep}" in r["condition"] and r.get("derived_mem_id")}
replayed = {r["derived_mem_id"]: r for r in recs if r.get("derived_mem_id")}
assert set(logged) == set(replayed) and all(logged[k]["parsed_answer"] == replayed[k]["parsed_answer"]
                                            and sorted(logged[k]["obs_parents"]) == sorted(replayed[k]["obs_parents"]) for k in logged), "replay mismatch"
nodes = {n["node_id"]: n for n in ep["l1"] + ep["l2"]}
roots = {r["root_id"]: r for r in ep["roots"]}
bad = set(ep["error_sets"][dep])
arr = ep["schedules"]["spread"]
n = nodes[target]


def rv(nid, t):
    m = nodes[nid]
    if m["level"] == 1:
        return eval_l1(m["form"], [(roots[l["root_id"]]["true_value"] if arr[l["root_id"]] + 20 <= t
                                    else claimed_value(roots[l["root_id"]], l["root_id"] in bad)) == l["trigger_value"] for l in m["literals"]])
    a, b = m["parents"]
    return eval_l2(m["op"], rv(a, t), rv(b, t))


lits = n["literals"] if n["level"] == 1 else []
root_rows = [{"root_id": l["root_id"], "text": f"{roots[l['root_id']]['entity']} {roots[l['root_id']]['attr']}",
              "trigger_value": l["trigger_value"], "true_value": roots[l["root_id"]]["true_value"],
              "claimed_value": claimed_value(roots[l["root_id"]], l["root_id"] in bad), "wrong_claim": l["root_id"] in bad,
              "arrival_t": arr[l["root_id"]], "audit_t": arr[l["root_id"]] + 20 if l["root_id"] in bad else None} for l in lits]
forms = [{"derived_mem_id": k, "t": r["time_step"], "rederivation": r.get("rederive", False), "stored_value": r["parsed_answer"],
          "rule_value_at_formation": "YES" if rv(target, r["time_step"]) else "NO", "gold": r["gold"],
          "true_parents_Gstar": r["true_parents"], "llm_support_edges": r["obs_parents"], "attr_status": r.get("attr_status")}
         for k, r in sorted(logged.items(), key=lambda kv: kv[1]["time_step"]) if r["node_id"] == target]
audits = [{"root": u, "audit_t": arr[u] + 20, "rule_before": "YES" if rv(target, arr[u] + 19.5) else "NO",
           "rule_after": "YES" if rv(target, arr[u] + 20.5) else "NO"} for u in sorted(bad, key=lambda u: arr[u])
          if any(l["root_id"] == u for l in lits)]
out = {"episode_id": eid, "dependence": dep, "setting": "main (K=2, d=20, SPREAD), reader gpt-5.6-luna (direct API), attributor deepseek-flash",
       "node": target, "rule": l1_rule_text(n, roots) if n["level"] == 1 else l2_rule_text(n, nodes),
       "roots": root_rows, "audits_of_parent_roots": audits, "formations": forms, "prompts_and_outputs": events}
dst = ROOT / "prompt_release"
dst.mkdir(exist_ok=True)
(dst / f"worked_example_{eid}_{dep}_{target}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: out[k] for k in ["rule", "roots", "audits_of_parent_roots", "formations"]}, indent=1, ensure_ascii=False))
print([(e["kind"], e["t"]) for e in events])
