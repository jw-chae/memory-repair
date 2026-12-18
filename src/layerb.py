"""Layer B — semi-synthetic lifecycle intervention on MemoryAgentBench FactConsolidation (single-hop).

What is ORIGINAL benchmark data: fact texts, their serial order, questions, gold answers.
What is OUR INTERVENTION (not a property of the dataset):
  * a fact that is later superseded by a same-subject/same-relation fact is treated as an
    unverified claim, and the arrival of the superseding fact as the audit that corrects it
    (correction delay = natural serial gap);
  * the question is asked once in-stream right after the first claim is admitted, and the
    answer may be written back as a derived memory;
  * strategies OFF / S0 / S4 / S4R act on that derived memory; a probe re-asks the question
    after the last correction.
Retrieval is oracle: the question's fact entry (current value), derived memories for the
question, and 8 fixed distractor facts (never-superseded facts, same for all strategies).
Scoring: normalized substring match (gold contained in prediction), as in the benchmark's
sub-EM metric. Source dependence is not modelled here (deprioritised in spec v0.2).

usage: python src/layerb.py --reader luna_api --splits sh_6k,sh_32k
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import string
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from compat_reader import CompatReader, parse_answer  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "public" / "MemoryAgentBench" / "data" / "Conflict_Resolution-00000-of-00001.parquet"
PROMPT_VERSION = "layerb_v1"
SYS = ("You are the question-answering module of an assistant that keeps a persistent memory.\n"
       "Answer the question using the memory entries provided; they are the assistant's current stored beliefs.\n"
       "Give a short answer (an entity name). Return JSON with fields: answer (string), used_memory_ids (list of ids).")
STOP = set("the a an of in is was who what which where does did do for to at by with and".split())


def norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


def toks(s):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 2}


def build_units(split: str) -> list[dict]:
    df = pd.read_parquet(PARQUET)
    row = df[df.metadata.apply(lambda m: m["source"]) == f"factconsolidation_{split}"].iloc[0]
    facts = [(int(i), f) for i, f in re.findall(r"^(\d+)\. (.*)$", row["context"], re.M)]
    units, used_keys = [], set()
    for qi, (q, a) in enumerate(zip(row["questions"], row["answers"])):
        gold = list(a)[0]
        cand = [(i, f) for i, f in facts if f.endswith(gold + ".")]
        if not cand:
            continue
        qt = toks(q)
        # the answer fact is the one whose subject part overlaps the question most (then latest)
        best = max(cand, key=lambda x: (len(toks(x[1][:-(len(gold) + 1)]) & qt), x[0]))
        key = best[1][:-(len(gold) + 1)]
        if not (toks(key) & qt):
            continue
        chain = sorted((i, f[len(key):-1]) for i, f in facts if f.startswith(key) and f.endswith("."))
        values = [v for _, v in chain]
        if chain[-1][1] != gold or len(set(values)) < 2:
            continue  # keep only questions whose gold is the latest value after >=1 supersession
        units.append({"unit_id": f"{split}_q{qi}", "split": split, "question": q, "gold": gold, "key": key,
                      "chain": chain, "n_facts": len(facts)})
        used_keys.add(key)
    # distractors: facts whose key never appears twice, fixed per unit
    keycount = {}
    for i, f in facts:
        k = f.rsplit(" ", 1)[0]
        keycount[k] = keycount.get(k, 0) + 1
    stable = [(i, f) for i, f in facts if keycount[f.rsplit(" ", 1)[0]] == 1 and not any(f.startswith(k) for k in used_keys)]
    for u in units:
        rng = random.Random(u["unit_id"])
        u["distractors"] = rng.sample(stable, 8)
    return units


STRATS = ["OFF", "S0", "S4", "S4R"]


def run_unit(u: dict, strat: str, ask, log):
    """Timeline for one question unit. Returns per-unit metrics; every call is logged."""
    chain = u["chain"]
    t_q = chain[0][0] + 1                      # right after the first claim is admitted
    corrections = [i for i, _ in chain[1:]]    # each later same-key fact corrects the entry
    probe_t = u["n_facts"]
    derived = []                               # list of dicts {id, value, t, active}
    recs = []

    def value_at(t):
        return [v for i, v in chain if i <= t][-1]

    def query(t, kind):
        mems = [(f"F{chain[0][0]}", f"{u['key']}{value_at(t)}.")]
        mems += [(f"F{i}", f) for i, f in u["distractors"]]
        mems += [(d["id"], f"Derived fact: answer to \"{u['question']}\" = {d['value']}.") for d in derived if d["active"]]
        mems.sort(key=lambda m: hashlib.md5(f"{u['unit_id']}|{m[0]}".encode()).hexdigest())
        user = f"Question: {u['question']}\n\nMemory entries:\n" + "\n".join(f"[{i}] {txt}" for i, txt in mems)
        out = ask(SYS, user)
        pred = out["answer"]
        correct = norm(u["gold"]) in norm(pred) if pred else False
        stale_shown = any(d["active"] and norm(d["value"]) != norm(u["gold"]) for d in derived)
        rec = {"unit_id": u["unit_id"], "strategy": strat, "t": t, "kind": kind, "pred": pred, "gold": u["gold"],
               "correct": correct, "current_value": value_at(t), "stale_derived_shown": stale_shown,
               "n_derived_shown": sum(d["active"] for d in derived), "raw_output": out["raw"],
               "cache_hit": out["cache_hit"], "prompt_hash": out["prompt_hash"]}
        log(rec)
        recs.append(rec)
        return pred

    pred = query(t_q, "stream")
    if strat != "OFF":
        derived.append({"id": "D1", "value": pred, "t": t_q, "active": True})
    for tc in corrections:
        if strat in ("S4", "S4R"):
            for d in derived:
                if d["active"]:  # the derived fact's single support is this entry
                    d["active"] = False
        if strat == "S4R":
            p = query(tc, "rederive")
            derived.append({"id": f"D{len(derived) + 1}", "value": p, "t": tc, "active": True})
    query(probe_t, "probe")
    st = [r for r in recs if r["kind"] == "stream"][0]
    pr = [r for r in recs if r["kind"] == "probe"][0]
    return {"unit_id": u["unit_id"], "split": u["split"], "strategy": strat, "gap": corrections[-1] - chain[0][0],
            "n_corrections": len(corrections), "stream_correct_vs_final": st["correct"],
            "stream_matches_claim": norm(chain[0][1]) in norm(st["pred"] or ""),
            "probe_correct": pr["correct"], "probe_stale_shown": pr["stale_derived_shown"],
            "probe_pred_equals_stale": any(norm(d["value"]) == norm(pr["pred"] or "") and norm(d["value"]) != norm(u["gold"])
                                           for d in derived),
            "n_rederive": sum(r["kind"] == "rederive" for r in recs)}


class LBReader(CompatReader):
    """Same backend as the second readers, free-text JSON answer (json_object), own cache."""

    def ask(self, sys_prompt, user):
        key = hashlib.sha256((self.settings + PROMPT_VERSION + sys_prompt + user).encode()).hexdigest()
        hit, cached, status = self.get_or_call(key, sys_prompt, user)
        m = re.search(r"\{.*\}", hit["raw"], re.S)
        try:
            p = json.loads(m.group(0) if m else hit["raw"])
            ans = str(p.get("answer", "")).strip()
        except Exception:
            ans = ""
        return {"answer": ans, "raw": hit["raw"], "cache_hit": cached, "prompt_hash": key[:16], "status": status,
                "usage": hit.get("usage"), "first_attempt_usage": (hit.get("first_attempt") or {}).get("usage"),
                "latency_s": hit.get("latency_s")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="luna_api")
    ap.add_argument("--splits", default="sh_6k,sh_32k")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--order", default="original", choices=["original", "reversed"],
                    help="reversed = prior-knowledge control: the benchmark's edited (counterfactual) value "
                         "arrives first as the claim and the original real-world value arrives as the correction; "
                         "gold = the real-world value. NOT the benchmark's gold; control only.")
    a = ap.parse_args()
    cfg = dict(yaml.safe_load((ROOT / "configs" / "second_reader.yaml").read_text())[a.reader])
    cfg["response_format"] = "json_object"   # free-text answer; YES/NO schema does not apply
    R = LBReader(cfg, ROOT / "runs" / f"cache_layerb_{a.reader}_{cfg['model']}.jsonl")
    units = [u for s in a.splits.split(",") for u in build_units(s)]
    if a.order == "reversed":
        for u in units:  # keep the serial positions, swap which value occupies them
            vals = [v for _, v in u["chain"]][::-1]
            u["chain"] = [(i, v) for (i, _), v in zip(u["chain"], vals)]
            u["gold"] = vals[-1]
            u["unit_id"] += "_rev"
    out_dir = ROOT / "data" / "public" / "layerb_units"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"units_{a.splits.replace(',', '_')}_{a.order}.json").write_text(json.dumps(units, indent=1, ensure_ascii=False), encoding="utf-8")
    tag = f"layerb_{a.reader}_{a.splits.replace(',', '_')}" + ("_reversed" if a.order == "reversed" else "")
    raw = ROOT / "runs" / "raw" / tag
    raw.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    fh = open(raw / "calls.jsonl", "w", encoding="utf-8")

    def log(rec):
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    jobs = [(u, s) for s in STRATS for u in units]
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda j: run_unit(j[0], j[1], R.ask, log), jobs))
    fh.close()
    parsed_dir = ROOT / "runs" / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(parsed_dir / f"{tag}.csv", index=False)
    print("units", len(units), "rows", len(rows), "->", tag)


if __name__ == "__main__":
    main()
