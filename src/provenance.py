"""v0.3 observed-provenance generators. Each derived memory gets G* edges (true_parents: the shown
memories it causally depends on — rule-ancestor roots and rule-parent derived facts) and G-hat edges
(obs_parents) produced here. The repair operator (lifecycle._graph_repair) only ever sees G-hat.

Spec strings (Condition.prov):
  oracle                      P0  G-hat = G*
  drop:<p>                    P1  each true edge independently missing with prob p (nested in p)
  dropspur:<pm>:<ps>          P2  drop as P1, plus round(ps * |true edges|) spurious edges sampled from
                                  type-compatible candidates (memories active at formation that are not
                                  true parents: roots and other nodes' derived facts). ps is a RATIO to
                                  the true edge count, not a per-candidate probability (documented).
  conservative                P3  every memory active at formation (all admitted roots + active derived)
  observed                    P5  everything shown to the reader at formation. In this benchmark the
                                  reader is shown only rule-relevant memories (oracle relevance), so P5
                                  coincides with P0 by construction (verified by edge metrics).
  depth:<a>:<b>               S-MISS-1  retain edges into L1 derived with prob a, into L2 derived with b
  implicit:<p>                S-MISS-2  "explicit" parents = derived rule parents and roots whose shown
                                  value satisfies their rule literal; "implicit" = roots whose literal
                                  is false at formation. Implicit edges dropped with prob p.
  ctx:<w>                     S-SPUR  G* plus roots admitted within the last w steps before formation
                                  (context-as-support; not causally required)
  value                       value-agreement: rule inputs whose signed formation-time value equals the stored output
  rule                        but-for: rule inputs whose flip alone changes the rule output at formation
  cert                        one minimal sufficient reason (certificate) of the stored output; falls back to
                              value-agreement when the stored output contradicts the rule (reader error)
  matched:<seed>              the attributor's counts of G* and non-G* edges for this formation, with the G* edges
                              redrawn uniformly (closed-loop version of the graph-only matched-random control)
All randomness is a deterministic hash of (episode, node, parent ref, formation index, spec kind).
"""
from __future__ import annotations

import hashlib
import random


def _u(*parts) -> float:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 16 ** 8


def _ref(ep, mid):
    m = ep.mems[mid]
    return m.ref if m.kind == "root" else f"D:{m.ref}"


def _literal_true(ep, node, root_mem):
    """Does this root's shown value satisfy its literal in the relevant L1 rule?"""
    def leaves(n):
        return [n] if n["level"] == 1 else [x for p in n["parents"] for x in leaves(ep.nodes[p])]
    l1s = leaves(node)
    for n in l1s:
        for lit in n["literals"]:
            if lit["root_id"] == root_mem.ref:
                return root_mem.value == lit["trigger_value"]
    return False


def observed_parents(ep, dm, node, shown, occ, t) -> set:
    spec = ep.cond.prov
    eid, nid = ep.ep["episode_id"], node["node_id"]
    true = set(dm.true_parents)
    kind, *args = spec.split(":")
    if kind in ("oracle", "observed"):
        return set(true) if kind == "oracle" else {m.mem_id for m in shown}
    if kind == "drop":
        p = float(args[0])
        return {x for x in true if _u(eid, nid, _ref(ep, x), occ, "drop") >= p}
    if kind == "dropspur":
        pm, ps = float(args[0]), float(args[1])
        kept = {x for x in true if _u(eid, nid, _ref(ep, x), occ, "drop") >= pm}
        cand = sorted(m.mem_id for m in ep.mems.values()
                      if m.active and m.mem_id not in true and m.mem_id != dm.mem_id)
        n_sp = round(ps * len(true))
        rng = random.Random(f"{eid}|{nid}|{occ}|spur")
        return kept | set(rng.sample(cand, min(n_sp, len(cand))))
    if kind == "conservative":
        return {m.mem_id for m in ep.mems.values() if m.active and m.mem_id != dm.mem_id}
    if kind == "depth":
        a, b = float(args[0]), float(args[1])
        keep = a if node["level"] == 1 else b
        return {x for x in true if _u(eid, nid, _ref(ep, x), occ, "depth") < keep}
    if kind == "implicit":
        p = float(args[0])
        out = set()
        for x in true:
            m = ep.mems[x]
            explicit = m.kind == "derived" or _literal_true(ep, node, m)
            if explicit or _u(eid, nid, _ref(ep, x), occ, "implicit") >= p:
                out.add(x)
        return out
    if kind == "ctx":
        w = int(args[0])
        recent = {m.mem_id for m in ep.mems.values()
                  if m.kind == "root" and m.active and t - w <= m.created_t < t and m.mem_id not in true}
        return true | recent
    if kind in ("reach", "changed"):
        # minimal-provenance diagnostics. reach: coarse "needs revisit" links from every true
        # ancestor ROOT straight to this artifact (no derived->derived structure). changed: only the links
        # from roots that will be audited bad (uses oracle knowledge: diagnostic lower bound, not deployable).
        anc, stack = set(), list(true)
        while stack:
            x = stack.pop()
            if x in anc:
                continue
            anc.add(x)
            if ep.mems[x].kind == "derived":
                stack.extend(ep.mems[x].true_parents)
        roots = {x for x in anc if ep.mems[x].kind == "root"}
        return roots if kind == "reach" else {x for x in roots if ep.mems[x].ref in ep.bad}
    if kind == "llm":
        return llm_parents(ep, dm, node)
    if kind in ("value", "rule", "cert"):
        return symbolic_parents(ep, dm, node, kind)
    if kind == "matched":
        ll = llm_parents(ep, dm, node)
        rng = random.Random(f"{eid}|{nid}|{occ}|matched|{args[0]}")
        return set(rng.sample(sorted(true), len(ll & true))) | (ll - true)
    if kind == "hybrid":
        # v0.4 diagnostic Typed-Hybrid: LLM attribution for root->derived support, retrieved context for
        # derived->derived support. No oracle edge information is used.
        roots_from_llm = {x for x in llm_parents(ep, dm, node) if ep.mems[x].kind == "root"}
        return roots_from_llm | {m.mem_id for m in shown if m.kind == "derived"}
    raise ValueError(spec)


def local_inputs(ep, dm, node):
    """[(mem_id, bool input value, sign)] of the rule's direct inputs at formation, or None if an input was not shown."""
    from generator import OP_SIGNS
    out = []
    if node["level"] == 1:
        for lit in node["literals"]:
            mid = ep.root_mem.get(lit["root_id"])
            if mid is None or mid not in dm.true_parents:
                return None
            out.append((mid, ep.mems[mid].value == lit["trigger_value"], 1))
        return out
    signs = OP_SIGNS.get(node["op"]) or (1,) * len(node["parents"])
    for par, sg in zip(node["parents"], signs):
        cand = [x for x in dm.true_parents if ep.mems[x].kind == "derived" and ep.mems[x].ref == par]
        if not cand:
            return None
        out.append((cand[0], ep.mems[cand[0]].value == "YES", sg))
    return out


def local_eval(node, vals):
    from generator import eval_l1, eval_op
    return eval_l1(node["form"], vals) if node["level"] == 1 else eval_op(node["op"], vals)


def minimal_certificate(node, vals):
    """Smallest input subset (first in index order) that forces the rule output under every completion."""
    from itertools import combinations, product
    n, out = len(vals), local_eval(node, vals)
    for size in range(n + 1):
        for S in combinations(range(n), size):
            free = [i for i in range(n) if i not in S]
            ok = True
            for fill in product([False, True], repeat=len(free)):
                v = list(vals)
                for i, b in zip(free, fill):
                    v[i] = b
                if local_eval(node, v) != out:
                    ok = False
                    break
            if ok:
                return list(S)
    return list(range(n))


def symbolic_parents(ep, dm, node, kind) -> set:
    inp = local_inputs(ep, dm, node)
    if inp is None:
        return set(dm.true_parents)
    ids, vals, signs = zip(*inp)
    y = dm.value == "YES"
    if kind == "rule":
        base = local_eval(node, list(vals))
        return {ids[i] for i in range(len(ids))
                if local_eval(node, [(not v) if j == i else v for j, v in enumerate(vals)]) != base}
    agree = {ids[i] for i in range(len(ids)) if (vals[i] if signs[i] > 0 else not vals[i]) == y}
    if kind == "value" or local_eval(node, list(vals)) != y:
        return agree
    return {ids[i] for i in minimal_certificate(node, list(vals))}


def _usage_summary(u, first):
    """Measured attribution tokens. For a rescued call, the failed 4k first attempt is counted too."""
    def one(x):
        x = x or {}
        det = x.get("completion_tokens_details") or {}
        return x.get("prompt_tokens", 0) or 0, x.get("completion_tokens", 0) or 0, det.get("reasoning_tokens", 0) or 0
    i, o, r = one(u)
    fi, fo, fr = one(first) if first else (0, 0, 0)
    return {"input": i + fi, "output": o + fo, "reasoning": r + fr, "first_attempt_output": fo}


# ---------------------------------------------------------------- P4: simple LLM support attribution
ATTR_PROMPT_VERSION = "attr_v1"
ATTR_SYS = ("You audit the provenance of a derived conclusion stored in an assistant's memory.\n"
            "You are given the conclusion, the question and decision rule it answered, and the candidate memory "
            "items that existed when it was recorded. Identify which candidate items materially support the "
            "conclusion (items whose content the conclusion depends on). Return JSON: "
            "{\"supports\": [{\"id\": \"<candidate id>\", \"confidence\": <0-1>}]}.")
_ATTR = {"reader": None}


def configure_attributor(reader):
    """reader: object with ask(sys_prompt, user) -> {"raw": ...} (layerb.LBReader)."""
    _ATTR["reader"] = reader


def llm_parents(ep, dm, node) -> set:
    import json
    import re
    from lifecycle import derived_text, l1_rule_text, l2_rule_text, root_text
    R = _ATTR["reader"]
    if R is None:
        raise RuntimeError("P4 requires configure_attributor()")
    cands = []
    for m in sorted(ep.mems.values(), key=lambda m: m.mem_id):
        if not m.active or m.mem_id == dm.mem_id:
            continue
        txt = root_text(ep.roots[m.ref], m.value) if m.kind == "root" else derived_text(ep.nodes[m.ref], m.value)
        cands.append((m.mem_id, txt))
    def one(n):
        return l1_rule_text(n, ep.roots) if n["level"] == 1 else l2_rule_text(n, ep.nodes)
    rule = one(node) if node["level"] == 1 else "\n".join([one(node)] + [one(ep.nodes[p]) for p in node["parents"]])
    user = (f"Derived conclusion (recorded t={dm.created_t}): {derived_text(node, dm.value)}\n"
            f"Question it answered: is {node['name']}({node['subject']}) YES or NO?\nDecision rule:\n{rule}\n\n"
            "Candidate memory items:\n" + "\n".join(f"[{i}] {t}" for i, t in cands))
    out = R.ask(ATTR_SYS + "\n" + ATTR_PROMPT_VERSION, user)
    dm.attr_status = out.get("status")
    dm.attr_usage = _usage_summary(out.get("usage"), out.get("first_attempt_usage"))
    dm.attr_latency = out.get("latency_s")
    try:
        p = json.loads(re.search(r"\{.*\}", out["raw"], re.S).group(0))
        ids = {str(s.get("id", "")).strip("[] ") for s in p.get("supports", []) if isinstance(s, dict)}
    except Exception:
        ids = set()
    valid = {i for i, _ in cands}
    return ids & valid
