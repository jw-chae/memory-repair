"""Revision R1: LLM attribution on public multi-hop memory (MemoryAgentBench FactConsolidation), replacing oracle path support.

Same units, memory, reader prompts and write-back as layerb_mh.py / layerb_prov.py. Only the provenance used by the fixed
repair operator changes. The operator: when a fact key is corrected, invalidate every active derived intermediate whose
observed support contains it, then re-ask the question and write back new intermediates.
  oracle        support of hop-k intermediate = the facts of hops 1..k on the path resolved at formation (G*)
  llm           frozen deepseek-flash attributor, given the stored conclusion, its question and all facts in memory at
                formation; no gold path, no future corrections
  matched:<s>   the attributor's counts of G* and non-G* edges for this formation, G* edges redrawn uniformly
  conservative  every fact in memory at formation (any later correction triggers repair; see layerb_prov for the shortcut)
Reference arms OFF and S0 keep layerb_mh semantics.

Per-event logging over ACTIVE intermediates at each correction: structural (a corrected key is in the formation-time path),
update-sensitive (the hop-k entity resolved from memory differs across the correction), stale (the stored entity differs
from the hop-k entity after the correction), and reached (the observed support contains a corrected key).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from layerb import LBReader  # noqa: E402
from layerb_mh import SYS, build_units, derived_text, norm, run_unit  # noqa: E402
from layerb_prov import ATTR_SYS, key_id  # noqa: E402
from provenance import _usage_summary  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _tok(u):
    u = u or {}
    return (u.get("prompt_tokens", 0) or 0), (u.get("completion_tokens", 0) or 0)


def run_unit_prov2(W, u, method, ask, attr, log, events):
    derived, recs = [], []
    cost = {"rederive_calls_counted": 0, "rederive_calls_executed": 0, "attr_calls": 0, "edge_true": 0, "edge_obs": 0,
            "edge_hit": 0, "attr_unresolved": 0, "attr_input": 0, "attr_output": 0, "attr_reasoning": 0, "attr_latency": 0.0,
            "repair_input": 0, "repair_output": 0, "repair_latency": 0.0, "edge_bytes": 0}
    n_rel = len(u["rels"])

    def all_corrections():
        return sorted({t for h in W.hist.values() for t, _, _ in h[1:] if t > u["t_q"]})

    def query(t, kind):
        mems = W.memory(t)
        for d in derived:
            if d["active"]:
                mems.append((d["id"], derived_text(u, d["hop"], d["ent"])))
        user = f"Question: {u['question']}\n\nMemory entries:\n" + "\n".join(f"[{i}] {x}" for i, x in mems)
        out = ask(SYS, user)
        try:
            p = json.loads(re.search(r"\{.*\}", out["raw"], re.S).group(0))
            inter = [str(x) for x in (p.get("intermediate_entities") or [])]
        except Exception:
            inter = []
        rec = {"unit_id": u["unit_id"], "method": method, "t": t, "kind": kind, "pred": out["answer"], "gold": u["gold"],
               "correct": bool(out["answer"]) and norm(u["gold"]) in norm(out["answer"]), "prompt_hash": out["prompt_hash"]}
        log(rec)
        recs.append(rec)
        if kind == "rederive":
            i_, o_ = _tok(out.get("usage"))
            cost["repair_input"] += i_
            cost["repair_output"] += o_
            cost["repair_latency"] += out.get("latency_s") or 0.0
        return inter, mems

    def attribute(t, txt, mems):
        a_user = (f"Intermediate conclusion (recorded t={t}): {txt}\nQuestion it was produced for: {u['question']}\n\n"
                  "Memory items:\n" + "\n".join(f"[{i}] {x}" for i, x in mems if i.startswith("F")))
        ares = attr(ATTR_SYS, a_user)
        cost["attr_calls"] += 1
        us = _usage_summary(ares.get("usage"), ares.get("first_attempt_usage"))
        cost["attr_input"] += us["input"]
        cost["attr_output"] += us["output"]
        cost["attr_reasoning"] += us["reasoning"]
        cost["attr_latency"] += ares.get("latency_s") or 0.0
        if ares.get("status") == "unresolved":
            cost["attr_unresolved"] += 1
        try:
            p = json.loads(re.search(r"\{.*\}", ares["raw"], re.S).group(0))
            obs = {str(s.get("id", "")).strip("[] ") for s in p.get("supports", []) if isinstance(s, dict)}
        except Exception:
            obs = set()
        return obs & {i for i, _ in mems}

    def write_back(t, inter, mems):
        path_t = W.resolve(u["start"], u["rels"], t) or []
        for k, ent in enumerate(inter[:n_rel - 1], start=1):
            true_ids = {key_id(W, key) for key, _ in path_t[:k]}
            txt = derived_text(u, k, ent)
            if method == "oracle":
                obs = set(true_ids)
            elif method == "conservative":
                obs = {i for i, _ in mems if i.startswith("F")}
            else:
                ll = attribute(t, txt, mems)
                if method.startswith("matched"):
                    rng = random.Random(f"{u['unit_id']}|{t}|{k}|{method}")
                    obs = set(rng.sample(sorted(true_ids), min(len(ll & true_ids), len(true_ids)))) | (ll - true_ids)
                else:
                    obs = ll
            cost["edge_true"] += len(true_ids)
            cost["edge_obs"] += len(obs)
            cost["edge_hit"] += len(true_ids & obs)
            cost["edge_bytes"] += sum(len(x) + 1 for x in obs)
            derived.append({"id": f"D{len(derived) + 1}", "hop": k, "ent": ent, "true": true_ids, "obs": obs, "active": True})

    inter, mems = query(u["t_q"], "stream")
    write_back(u["t_q"], inter, mems)
    last_hit_t = None
    for tc in all_corrections():
        changed = {f"F{h[0][0]}" for k, h in W.hist.items() for tt, _, _ in h[1:] if tt == tc}
        pre, post = W.resolve(u["start"], u["rels"], tc - 1) or [], W.resolve(u["start"], u["rels"], tc) or []
        act = [d for d in derived if d["active"]]
        for d in act:
            k = d["hop"]
            pre_k = pre[k - 1][1] if len(pre) >= k else None
            post_k = post[k - 1][1] if len(post) >= k else None
            struct, reached = bool(d["true"] & changed), bool(d["obs"] & changed)
            sens = struct and (pre_k is None or post_k is None or norm(pre_k) != norm(post_k))
            stale = post_k is None or norm(d["ent"]) != norm(post_k)
            if struct or stale or reached:
                events.append({"unit_id": u["unit_id"], "method": method, "t": tc, "derived": d["id"], "hop": k, "struct": struct,
                               "sens": sens, "stale": stale, "in_lineage_stale": stale and struct, "reached": reached})
        hit = [d for d in act if d["obs"] & changed]
        if not hit:
            continue
        for d in hit:
            d["active"] = False
        cost["rederive_calls_counted"] += 1
        if method == "conservative":
            last_hit_t = tc
            continue
        cost["rederive_calls_executed"] += 1
        inter, mems = query(tc, "rederive")
        write_back(tc, inter, mems)
    if method == "conservative" and last_hit_t is not None:
        cost["rederive_calls_executed"] += 1
        inter, mems = query(last_hit_t, "rederive")
        write_back(last_hit_t, inter, mems)
    query(u["t_end"] + 1, "probe")
    pr = [r for r in recs if r["kind"] == "probe"][0]
    final = W.resolve(u["start"], u["rels"], u["t_end"]) or []
    stale_left = sum(d["active"] and (len(final) < d["hop"] or norm(d["ent"]) != norm(final[d["hop"] - 1][1])) for d in derived)
    return {"unit_id": u["unit_id"], "method": method, "hops": n_rel, "probe_correct": pr["correct"], "stale_left": stale_left,
            "n_derived_final": sum(d["active"] for d in derived), **cost}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="luna_api")
    ap.add_argument("--order", default="reversed", choices=["original", "reversed"])
    ap.add_argument("--split", default="mh_6k")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--methods", default="oracle,llm,matched:0,conservative")
    ap.add_argument("--attributor", default="deepseek")
    a = ap.parse_args()
    W, units, _ = build_units(a.order == "reversed", a.split)
    if a.limit:
        units = units[:a.limit]
    cfg = dict(yaml.safe_load((ROOT / "configs" / "second_reader.yaml").read_text())[a.reader])
    cfg["response_format"] = "json_object"
    R = LBReader(cfg, ROOT / "runs" / f"cache_layerb_{a.reader}_{cfg['model']}.jsonl")
    from attributor import make_attributor
    _, A = make_attributor(a.attributor)
    tag = f"v05_public_{a.split.replace('_', '')}_{a.reader}_{a.order}" + ("" if a.attributor == "deepseek" else f"_attr-{a.attributor}")
    raw = ROOT / "runs" / "raw" / tag
    raw.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    fh = open(raw / "calls.jsonl", "w", encoding="utf-8")
    events = []

    def log(rec):
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    jobs = [(u, m) for m in a.methods.split(",") for u in units]
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda j: run_unit_prov2(W, j[0], j[1], R.ask, A.ask, log, events), jobs))
    with ThreadPoolExecutor(a.workers) as ex:
        ref = list(ex.map(lambda j: run_unit(W, j[0], j[1], R.ask, log), [(u, s) for s in ["OFF", "S0"] for u in units]))
    for r in ref:
        rows.append({"unit_id": r["unit_id"], "method": r["strategy"], "probe_correct": r["probe_correct"]})
    fh.close()
    parsed_dir = ROOT / "runs" / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(parsed_dir / f"{tag}.csv", index=False)
    pd.DataFrame(events).to_csv(parsed_dir / f"{tag}_events.csv", index=False)
    d = pd.DataFrame(rows)
    print(tag, "units", len(units), d.groupby("method").probe_correct.mean().round(3).to_dict(), flush=True)


if __name__ == "__main__":
    main()
