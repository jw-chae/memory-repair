"""Layer B multi-hop — semi-synthetic lifecycle intervention on MemoryAgentBench FactConsolidation mh_6k.

Original benchmark data preserved: the 455 fact texts, their serial order, the questions and gold answers,
and full-context reading (the reader sees the whole current fact memory, as in the benchmark).
Our intervention (not native to the dataset):
  * a fact superseded later by a same-subject/same-relation fact = unverified claim; the superseding fact
    = the audit correction (root correction replaces the value in memory);
  * the question is asked once in-stream at t_q, when the pre-correction hop path is fully present;
    the reader's intermediate hop entities are written back as derived intermediate conclusions
    (canonical text; support = the facts of hops 1..k on the path the reader was given);
  * strategies act on those derived intermediates; a probe re-asks the question after all facts.
Strategies: OFF (no write-back), S0 (keep), S4 (invalidate on support correction), S4R (invalidate +
re-ask at the correction step, write back the new intermediates), S7S (provisional-but-usable until the
stream ends without a correction of their support; discard + re-derive on correction).
Order control: "reversed" swaps the chronological order of values within each corrected key (the
counterfactual edit arrives first; the real-world value is the correction); gold is recomputed on the
final memory and is NOT the benchmark gold (prior-knowledge control only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import string
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from layerb import LBReader  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "public" / "MemoryAgentBench" / "data" / "Conflict_Resolution-00000-of-00001.parquet"
PROMPT_VERSION = "layerb_mh_v1"
TEMPLATES = [  # (regex, relation name, phrase used in derived text)
    (r"^The author of (.+) is (.+)\.$", "author", "author of"),
    (r"^(.+) is married to (.+)\.$", "spouse", "spouse of"),
    (r"^(.+) is a citizen of (.+)\.$", "citizenship", "country of citizenship of"),
    (r"^(.+) was born in the city of (.+)\.$", "birthplace", "birthplace of"),
    (r"^(.+) died in the city of (.+)\.$", "deathplace", "place of death of"),
    (r"^(.+) plays the position of (.+)\.$", "position", "position played by"),
    (r"^(.+) is located in the continent of (.+)\.$", "continent", "continent of"),
    (r"^(.+) worked in the city of (.+)\.$", "workplace", "work location of"),
    (r"^The director of (.+) is (.+)\.$", "director", "director of"),
    (r"^The headquarters of (.+) is located in the city of (.+)\.$", "hq", "headquarters city of"),
    (r"^The chief executive officer of (.+) is (.+)\.$", "ceo", "CEO of"),
    (r"^The univeristy where (.+) was educated is (.+)\.$", "educated", "university attended by"),
    (r"^(.+) was founded in the city of (.+)\.$", "founded_city", "founding city of"),
    (r"^(.+) was founded by (.+)\.$", "founder", "founder of"),
    (r"^(.+) is associated with the sport of (.+)\.$", "sport", "sport of"),
    (r"^The capital of (.+) is (.+)\.$", "capital", "capital of"),
    (r"^The chairperson of (.+) is (.+)\.$", "chair", "chairperson of"),
    (r"^(.+) was created in the country of (.+)\.$", "origin_country", "country of origin of"),
    (r"^(.+) was created by (.+)\.$", "creator", "creator of"),
    (r"^(.+) is famous for (.+)\.$", "famous_for", "notable work of"),
    (r"^(.+) was written in the language of (.+)\.$", "language_written", "language of"),
    (r"^The name of the current head of the (.+) government is (.+)\.$", "head_gov", "head of government of"),
    (r"^The name of the current head of state in (.+) is (.+)\.$", "head_state", "head of state of"),
    (r"^The Prime Minister of (.+) is (.+)\.$", "pm", "prime minister of"),
    (r"^(.+) was performed by (.+)\.$", "performer", "performer of"),
    (r"^(.+) is employed by (.+)\.$", "employer", "employer of"),
    (r"^(.+) speaks the language of (.+)\.$", "speaks", "language spoken by"),
    (r"^(.+)'s child is (.+)\.$", "child", "child of"),
    (r"^(.+) is affiliated with the religion of (.+)\.$", "religion", "religion of"),
    (r"^The type of music that (.+) plays is (.+)\.$", "genre", "music genre of"),
    (r"^The official language of (.+) is (.+)\.$", "official_language", "official language of"),
    (r"^The company that produced (.+) is (.+)\.$", "producer", "producer of"),
    (r"^(.+) works in the field of (.+)\.$", "field", "field of work of"),
    (r"^(.+) was developed by (.+)\.$", "developer", "developer of"),
    (r"^The original broadcaster of (.+) is (.+)\.$", "broadcaster", "original broadcaster of"),
    (r"^The origianl broadcaster of (.+) is (.+)\.$", "broadcaster", "original broadcaster of"),
    (r"^(.+) is a member of the (.+)\.$", "member_of", "organisation of"),
    (r"^(.+) is a member of (.+)\.$", "member_of", "organisation of"),
    (r"^(.+) is owned by (.+)\.$", "owner", "owner of"),
    (r"^(.+) is represented by the music label (.+)\.$", "label", "music label of"),
    (r"^(.+) is represented by (.+)\.$", "label", "music label of"),
]
PHRASE = {rel: ph for _, rel, ph in TEMPLATES}


def parse(fact):
    for rx, rel, _ in TEMPLATES:
        m = re.match(rx, fact)
        if m:
            return m.group(1), rel, m.group(2)
    return None


def norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


class World:
    def __init__(self, facts, reverse=False):
        self.facts = facts                                 # [(t, text)]
        self.parsed = {t: parse(f) for t, f in facts}
        self.hist = {}                                     # (subj, rel) -> [(t, obj, text)]
        for t, f in facts:
            p = self.parsed[t]
            if p:
                self.hist.setdefault((p[0], p[1]), []).append((t, p[2], f))
        self.text_at_t = dict(facts)
        if reverse:  # swap chronological order of values within each corrected key (times kept)
            for k, h in self.hist.items():
                if len({o for _, o, _ in h}) > 1:
                    objs = [(o, txt) for _, o, txt in h][::-1]
                    self.hist[k] = [(t, o, txt) for (t, _, _), (o, txt) in zip(h, objs)]
                    for (t, _, _), (o, txt) in zip(h, objs):
                        self.text_at_t[t] = txt

    def value(self, key, t):
        h = [x for x in self.hist.get(key, []) if x[0] <= t]
        return h[-1] if h else None

    def memory(self, t):
        """Current fact memory at t: serial order of each key's first appearance, latest value text."""
        out, seen = [], set()
        for ft, _ in self.facts:
            if ft > t:
                break
            p = self.parsed[ft]
            key = (p[0], p[1]) if p else ("__raw", ft)
            if key in seen:
                continue
            seen.add(key)
            v = self.value(key, t) if p else (ft, None, self.text_at_t[ft])
            out.append((f"F{ft}", v[2]))
        return out

    def resolve(self, start, rels, t):
        """Follow relation sequence from start at time t -> list of (key, obj) or None."""
        ent, path = start, []
        for r in rels:
            v = self.value((ent, r), t)
            if v is None:
                return None
            path.append(((ent, r), v[1]))
            ent = v[1]
        return path

    def find_path(self, question, gold, t_end, max_hops=4):
        subs = sorted({k[0] for k in self.hist if k[0] in question}, key=len, reverse=True)
        found = []
        for s in subs[:3]:
            frontier = [(s, [])]
            for _ in range(max_hops):
                nxt = []
                for ent, rels in frontier:
                    for (subj, r) in [k for k in self.hist if k[0] == ent]:
                        v = self.value((subj, r), t_end)
                        if v is None:
                            continue
                        nr = rels + [r]
                        if norm(v[1]) == norm(gold) and len(nr) >= 2:
                            found.append((s, nr))
                        nxt.append((v[1], nr))
                frontier = nxt
                if found:
                    break
            if found:
                break
        return found


def build_units(reverse=False, split="mh_6k"):
    df = pd.read_parquet(PARQUET)
    row = df[df.metadata.apply(lambda m: m["source"]) == f"factconsolidation_{split}"].iloc[0]
    facts = [(int(i), f) for i, f in re.findall(r"^(\d+)\. (.*)$", row["context"], re.M)]
    W = World(facts, reverse)
    T_END = facts[-1][0]
    units, skipped = [], {"no_path": 0, "ambiguous": 0, "no_stale_window": 0}
    for qi, (q, a) in enumerate(zip(row["questions"], row["answers"])):
        gold_bench = list(a)[0]
        if not reverse:
            paths = W.find_path(q, gold_bench, T_END)
        else:  # recompute gold on the reversed final memory using the ORIGINAL order's relation path
            paths0 = World(facts, False).find_path(q, gold_bench, T_END)
            paths = []
            for s, rels in paths0:
                p = W.resolve(s, rels, T_END)
                if p:
                    paths.append((s, rels))
        if not paths:
            skipped["no_path"] += 1
            continue
        uniq = {(s, tuple(r)) for s, r in paths}
        if len(uniq) > 1:
            skipped["ambiguous"] += 1
            continue
        s, rels = paths[0]
        final = W.resolve(s, rels, T_END)
        gold = final[-1][1]
        # corrections touching any key on the final or earlier paths: choose t_q just before the last
        # change point such that the pre-correction path is complete and differs at some hop
        change_ts = sorted({t for k, h in W.hist.items() for t, _, _ in h[1:]})
        tq = None
        for c in reversed(change_ts):
            old = W.resolve(s, rels, c - 1)
            new = W.resolve(s, rels, c)
            if old and new and [o for _, o in old] != [o for _, o in new]:
                tq, corr_t = c - 1, c
                break
        if tq is None:
            skipped["no_stale_window"] += 1
            continue
        old = W.resolve(s, rels, tq)
        units.append({"unit_id": f"{split.replace('_', '')}_q{qi}{'_rev' if reverse else ''}", "question": q, "gold": gold,
                      "gold_is_benchmark": not reverse, "start": s, "rels": rels, "t_q": tq,
                      "old_path": [(list(k), o) for k, o in old], "final_path": [(list(k), o) for k, o in final],
                      "old_answer": old[-1][1], "t_end": T_END})
    return W, units, skipped


def derived_text(u, k, ent):
    chain = " -> ".join(PHRASE[r] for r in u["rels"][:k][::-1])
    return f"Derived intermediate conclusion (hop {k} of \"{u['question']}\"): the {chain} {u['start']} is {ent}."


SYS = ("You are the question-answering module of an assistant that keeps a persistent memory.\n"
       "Answer the multi-hop question using the memory entries provided; they are the assistant's current stored beliefs.\n"
       "Return JSON with fields: answer (short entity name), intermediate_entities (list of the entities you passed "
       "through, one per hop, excluding the final answer), used_memory_ids (list of ids).")


def run_unit(W, u, strat, ask, log):
    derived = []   # {id, hop, ent, support_keys, t, state}
    recs = []

    def correction_times():
        keys = {tuple(k) for k, _ in u["old_path"]} | {tuple(k) for k, _ in u["final_path"]}
        return sorted({t for k in keys for t, _, _ in W.hist.get(k, [])[1:] if t > u["t_q"]})

    def query(t, kind):
        mems = W.memory(t)
        for d in derived:
            if d["state"] in ("active", "provisional"):
                txt = derived_text(u, d["hop"], d["ent"])
                if d["state"] == "provisional":
                    txt = txt.replace("Derived intermediate conclusion", "Provisional derived intermediate conclusion (unconfirmed)")
                mems.append((d["id"], txt))
        user = f"Question: {u['question']}\n\nMemory entries:\n" + "\n".join(f"[{i}] {x}" for i, x in mems)
        out = ask(SYS, user)
        try:
            p = json.loads(re.search(r"\{.*\}", out["raw"], re.S).group(0))
            inter = [str(x) for x in (p.get("intermediate_entities") or [])]
        except Exception:
            inter = []
        pred = out["answer"]
        rec = {"unit_id": u["unit_id"], "strategy": strat, "t": t, "kind": kind, "pred": pred, "gold": u["gold"],
               "correct": bool(pred) and norm(u["gold"]) in norm(pred), "intermediates": inter,
               "stale_shown": any(d["state"] in ("active", "provisional") and d["stale"] for d in derived),
               "n_derived_shown": sum(d["state"] in ("active", "provisional") for d in derived),
               "cache_hit": out["cache_hit"], "prompt_hash": out["prompt_hash"], "raw_output": out["raw"]}
        log(rec)
        recs.append(rec)
        return inter

    def write_back(t, inter, provisional):
        for k, ent in enumerate(inter[:len(u["rels"]) - 1], start=1):
            support = [tuple(key) for key, _ in (u["final_path"] if t >= u["t_end"] else W.resolve(u["start"], u["rels"], t) or [])[:k]]
            truth = W.resolve(u["start"], u["rels"], u["t_end"])
            stale = norm(ent) != norm(truth[k - 1][1]) if truth else True
            derived.append({"id": f"D{len(derived) + 1}", "hop": k, "ent": ent, "support": set(support), "t": t,
                            "state": "provisional" if provisional else "active", "stale": stale})

    inter = query(u["t_q"], "stream")
    if strat != "OFF":
        write_back(u["t_q"], inter, provisional=(strat == "S7S"))
    for tc in correction_times():
        k_changed = {k for k, h in W.hist.items() for tt, _, _ in h if tt == tc}
        hit = [d for d in derived if d["state"] in ("active", "provisional") and d["support"] & k_changed]
        if strat in ("S4", "S4R", "S7S"):
            for d in hit:
                d["state"] = "removed"
        if strat in ("S4R", "S7S") and hit:
            write_back(tc, query(tc, "rederive"), provisional=(strat == "S7S"))
    if strat == "S7S":  # stream ended without further correction of their support -> promote
        for d in derived:
            if d["state"] == "provisional":
                d["state"] = "active"
    query(u["t_end"] + 1, "probe")
    st = [r for r in recs if r["kind"] == "stream"][0]
    pr = [r for r in recs if r["kind"] == "probe"][0]
    return {"unit_id": u["unit_id"], "strategy": strat, "hops": len(u["rels"]),
            "stream_correct_final": st["correct"], "stream_equals_old_answer": norm(u["old_answer"]) in norm(st["pred"] or ""),
            "probe_correct": pr["correct"], "probe_stale_shown": pr["stale_shown"],
            "n_derived_final": pr["n_derived_shown"], "n_rederive": sum(r["kind"] == "rederive" for r in recs)}


STRATS = ["OFF", "S0", "S4", "S4R", "S7S"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="luna_api")
    ap.add_argument("--order", default="original", choices=["original", "reversed"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--split", default="mh_6k", choices=["mh_6k", "mh_32k"])
    a = ap.parse_args()
    W, units, skipped = build_units(a.order == "reversed", a.split)
    out_dir = ROOT / "data" / "public" / "layerb_units"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"units_{a.split}_{a.order}.json").write_text(json.dumps(units, indent=1, ensure_ascii=False), encoding="utf-8")
    print("units", len(units), "skipped", skipped)
    if a.dry:
        for u in units[:5]:
            print(u["question"], "| gold", u["gold"], "| rels", u["rels"], "| t_q", u["t_q"], "| old", u["old_path"], "| final", u["final_path"])
        return
    cfg = dict(yaml.safe_load((ROOT / "configs" / "second_reader.yaml").read_text())[a.reader])
    cfg["response_format"] = "json_object"
    R = LBReader(cfg, ROOT / "runs" / f"cache_layerb_{a.reader}_{cfg['model']}.jsonl")
    ask = R.ask
    tag = f"layerb_{a.split.replace('_', '')}_{a.reader}_{a.order}"
    raw = ROOT / "runs" / "raw" / tag
    raw.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    fh = open(raw / "calls.jsonl", "w", encoding="utf-8")

    def log(rec):
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    jobs = [(u, s) for s in STRATS for u in units]
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda j: run_unit(W, j[0], j[1], ask, log), jobs))
    fh.close()
    parsed_dir = ROOT / "runs" / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(parsed_dir / f"{tag}.csv", index=False)
    print("rows", len(rows), "->", tag)


if __name__ == "__main__":
    main()
