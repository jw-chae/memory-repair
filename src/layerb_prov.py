"""v0.3 Step 6 — public provenance check on MemoryAgentBench FactConsolidation (mh_32k default).

Same units, memory, prompts and derived-intermediate write-back as layerb_mh.py. Only the provenance
used by the (fixed) repair operator changes:
  oracle        support of hop-k intermediate = the facts of hops 1..k on the path at formation (G*)
  llm           support inferred by the frozen deepseek-flash attributor from the full memory at formation
  conservative  every fact in memory at formation (any later correction triggers repair)
Repair operator (fixed): when a fact key is corrected, invalidate every active derived intermediate
whose OBSERVED support contains it, then re-ask the question and write back new intermediates (whose
observed support is again produced by the same provenance method).
Exactness shortcut for `conservative`: every correction invalidates *all* active intermediates, so the
state after the last correction is produced solely by the final re-derivation (its prompt contains no
derived entries). Only that call is executed; the earlier re-derivations are counted as cost
(`rederive_calls_counted`) but not executed. Accuracy is therefore identical to a full run.
Reference arms reuse layerb_mh semantics: OFF (no write-back) and S0 (no descendant repair).
"""
from __future__ import annotations

import argparse
import json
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

ROOT = Path(__file__).resolve().parents[1]
ATTR_SYS = ("You audit the provenance of an intermediate conclusion stored in an assistant's memory.\n"
            "You are given the conclusion, the question it was produced for, and the memory items that existed "
            "when it was recorded. Identify which memory items materially support the conclusion (items whose "
            "content the conclusion depends on). Return JSON: {\"supports\": [{\"id\": \"<memory id>\", \"confidence\": <0-1>}]}.\n"
            "attr_mh_v1")


def key_id(W, key):
    """Memory id of a fact key = F<serial of its first appearance> (as rendered by World.memory)."""
    return f"F{W.hist[tuple(key)][0][0]}"


def run_unit_prov(W, u, method, ask, attr, log):
    derived, recs, cost = [], [], {"rederive_calls_counted": 0, "rederive_calls_executed": 0, "attr_calls": 0,
                                   "edge_true": 0, "edge_obs": 0, "edge_hit": 0, "aff_true": 0, "aff_pred": 0, "aff_hit": 0}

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
        rec = {"unit_id": u["unit_id"], "method": method, "t": t, "kind": kind, "pred": out["answer"],
               "gold": u["gold"], "correct": bool(out["answer"]) and norm(u["gold"]) in norm(out["answer"]),
               "cache_hit": out["cache_hit"], "prompt_hash": out["prompt_hash"]}
        log(rec)
        recs.append(rec)
        return inter, mems

    def write_back(t, inter, mems):
        path_t = W.resolve(u["start"], u["rels"], t) or []
        final = W.resolve(u["start"], u["rels"], u["t_end"])
        for k, ent in enumerate(inter[:len(u["rels"]) - 1], start=1):
            true_ids = {key_id(W, key) for key, _ in path_t[:k]}
            txt = derived_text(u, k, ent)
            if method == "oracle":
                obs = set(true_ids)
            elif method == "conservative":
                obs = {i for i, _ in mems if i.startswith("F")}
            else:
                a_user = (f"Intermediate conclusion (recorded t={t}): {txt}\nQuestion it was produced for: {u['question']}\n\n"
                          "Memory items:\n" + "\n".join(f"[{i}] {x}" for i, x in mems if i.startswith("F")))
                ares = attr(ATTR_SYS, a_user)
                raw = ares["raw"]
                cost["attr_calls"] += 1
                from provenance import _usage_summary
                us = _usage_summary(ares.get("usage"), ares.get("first_attempt_usage"))
                for k_, v_ in us.items():
                    cost[f"attr_{k_}_tokens"] = cost.get(f"attr_{k_}_tokens", 0) + v_
                cost[f"attr_status_{ares.get('status')}"] = cost.get(f"attr_status_{ares.get('status')}", 0) + 1
                try:
                    p = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
                    obs = {str(s.get("id", "")).strip("[] ") for s in p.get("supports", []) if isinstance(s, dict)}
                except Exception:
                    obs = set()
                obs &= {i for i, _ in mems}
            cost["edge_true"] += len(true_ids)
            cost["edge_obs"] += len(obs)
            cost["edge_hit"] += len(true_ids & obs)
            stale = not final or norm(ent) != norm(final[k - 1][1])
            derived.append({"id": f"D{len(derived) + 1}", "hop": k, "ent": ent, "true": true_ids, "obs": obs,
                            "active": True, "stale": stale})

    inter, mems = query(u["t_q"], "stream")
    write_back(u["t_q"], inter, mems)
    corr = all_corrections()
    last_hit_t = None
    for tc in corr:
        changed = {f"F{h[0][0]}" for k, h in W.hist.items() for tt, _, _ in h[1:] if tt == tc}
        act = [d for d in derived if d["active"]]
        true_aff = [d for d in act if d["true"] & changed]
        pred_aff = [d for d in act if d["obs"] & changed]
        cost["aff_true"] += len(true_aff)
        cost["aff_pred"] += len(pred_aff)
        cost["aff_hit"] += len([d for d in pred_aff if d in true_aff])
        if not pred_aff:
            continue
        for d in pred_aff:
            d["active"] = False
        cost["rederive_calls_counted"] += 1
        if method == "conservative":
            last_hit_t = tc          # defer: only the final re-derivation determines the end state
            continue
        cost["rederive_calls_executed"] += 1
        inter, mems = query(tc, "rederive")
        cost["repair_prompt_chars"] = cost.get("repair_prompt_chars", 0) + sum(len(x) for _, x in mems)
        write_back(tc, inter, mems)
    if method == "conservative" and last_hit_t is not None:
        cost["rederive_calls_executed"] += 1
        inter, mems = query(last_hit_t, "rederive")
        write_back(last_hit_t, inter, mems)
    query(u["t_end"] + 1, "probe")
    pr = [r for r in recs if r["kind"] == "probe"][0]
    return {"unit_id": u["unit_id"], "method": method, "probe_correct": pr["correct"],
            "stale_left": sum(d["active"] and d["stale"] for d in derived),
            "n_derived_final": sum(d["active"] for d in derived), **cost}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="luna_api")
    ap.add_argument("--order", default="original", choices=["original", "reversed"])
    ap.add_argument("--split", default="mh_32k")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    W, units, _ = build_units(a.order == "reversed", a.split)
    cfgs = yaml.safe_load((ROOT / "configs" / "second_reader.yaml").read_text())
    cfg = dict(cfgs[a.reader]); cfg["response_format"] = "json_object"
    R = LBReader(cfg, ROOT / "runs" / f"cache_layerb_{a.reader}_{cfg['model']}.jsonl")
    from attributor import make_attributor
    akey, A = make_attributor()
    tag = f"layerb_prov_{a.split.replace('_', '')}_{a.reader}_{a.order}" + ("" if akey == "deepseek" else f"_attr-{akey}")
    raw = ROOT / "runs" / "raw" / tag
    raw.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    fh = open(raw / "calls.jsonl", "w", encoding="utf-8")

    def log(rec):
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    jobs = [(u, m) for m in ["oracle", "llm", "conservative"] for u in units]
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda j: run_unit_prov(W, j[0], j[1], R.ask, A.ask, log), jobs))
    # reference arms (OFF, S0) with the exact layerb_mh semantics (cached prompts)
    with ThreadPoolExecutor(a.workers) as ex:
        ref = list(ex.map(lambda j: run_unit(W, j[0], j[1], R.ask, log), [(u, s) for s in ["OFF", "S0"] for u in units]))
    for r in ref:
        rows.append({"unit_id": r["unit_id"], "method": r["strategy"], "probe_correct": r["probe_correct"]})
    fh.close()
    parsed_dir = ROOT / "runs" / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(parsed_dir / f"{tag}.csv", index=False)
    print("units", len(units), "rows", len(rows), "->", tag)


if __name__ == "__main__":
    main()
