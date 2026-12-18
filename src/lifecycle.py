"""Persistent-memory lifecycle simulator.

Event order per time step t:
  1. audits due at t (deterministic ground truth; strategy repair hooks fire)
  2. deferral-queue releases
  3. root arrivals at t (admission policy)
  4. in-stream queries at t (reader call, then optional deterministic write-back)
Final probes run at episode["probe_t"] after all audits; probes are never written back.

Harm is never computed here: correctness of every answer comes from the reader
(actual LLM), and derived memories are persisted exactly as the reader answered.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

from generator import claimed_value, eval_l1, eval_l2, eval_op

STRATEGIES = {
    #       admission        bad-audit repair   provenance shown     derived commit
    "S0":  ("all",          "root_only",       "hidden",            "immediate"),
    "S1":  ("random_defer", "root_only",       "hidden",            "immediate"),
    "S2":  ("source_defer", "root_only",       "hidden",            "immediate"),
    "S3":  ("all",          "cascade_source",  "hidden",            "immediate"),
    "S4":  ("all",          "closure",         "hidden",            "immediate"),
    "S5":  ("all",          "root_only",       "visible",           "immediate"),
    "S5N": ("all",          "root_only",       "visible_neutral",   "immediate"),
    "S6":  ("source_defer", "closure",         "hidden",            "immediate"),
    "S7":  ("all",          "root_only",       "hidden",            "provisional"),
    # v0.2 fair repair: invalidate/discard + post-audit re-derivation from corrected roots
    "S4R": ("all",          "closure",         "hidden",            "immediate"),
    "S7R": ("all",          "root_only",       "hidden",            "provisional"),
    # S7-soft: provisional conclusions are usable (retrievable, marked unconfirmed) but not
    # authoritative; promote / discard+rederive on audit exactly as S7R
    "S7S": ("all",          "root_only",       "hidden",            "provisional"),
}
STRATEGIES["S4G"] = ("all", "closure_graph", "hidden", "immediate")  # v0.3: repair driven by observed graph
REDERIVE = {"S4R", "S7R", "S7S", "S4G"}
SOFT_PROVISIONAL = {"S7S"}


def edge_retained(ep_id: str, node_id: str, root_id: str, r: float) -> bool:
    """Support-edge retention (Phase F). Nested in r and identical for S4 and S7."""
    if r >= 1.0:
        return True
    u = int(hashlib.md5(f"{ep_id}|{node_id}|{root_id}|edge".encode()).hexdigest()[:8], 16) / 16**8
    return u < r


@dataclass
class Condition:
    dependence: str = "low"        # low | high
    schedule: str = "spread"       # spread | burst
    writeback: bool = False
    delay: int = 10
    strategy: str = "S0"
    retention: float = 1.0         # support-edge retention r (S4 closure, S7 commit)
    k: int | None = None           # retrieval budget (None = full context, Regime A)
    prov: str = "oracle"           # v0.3 observed-provenance spec for S4G (see provenance.py)
    policy: str = "closure"        # closure | rollback | cutoff (repair-set policy under S4G; revision comparators)
    n_distract: int | None = None  # None = the frozen four distractors per query
    retr_miss: float = 0.0         # probability that a required parent is not retrieved for a query

    def key(self) -> str:
        base = (f"{self.strategy}|dep={self.dependence}|sch={self.schedule}|"
                f"wb={int(self.writeback)}|d={self.delay}|r={self.retention}|K={self.k}")
        base += (f"|prov={self.prov}" if self.strategy == "S4G" else "")
        if self.policy != "closure":
            base += f"|policy={self.policy}"
        if self.n_distract is not None:
            base += f"|nd={self.n_distract}"
        if self.retr_miss:
            base += f"|miss={self.retr_miss}"
        return base


@dataclass
class Mem:
    mem_id: str
    kind: str                  # root | derived
    ref: str                   # root_id or node_id
    value: str                 # root: categorical value; derived: YES/NO
    created_t: int
    status: str = "unverified"  # root: unverified|verified|corrected ; derived: n/a
    active: bool = True
    parents: list = field(default_factory=list)  # oracle lineage (mem ids)
    depth: int = 0
    correct: bool = True       # vs hidden ground truth
    removed_t: int | None = None
    removed_by: str | None = None
    support: list = field(default_factory=list)   # retained DAG support roots
    true_support: list = field(default_factory=list)
    pending: set = field(default_factory=set)     # S7: retained support unaudited at formation
    state: str = "committed"   # committed | provisional | discarded | removed
    committed_t: int | None = None
    true_parents: set = field(default_factory=set)   # G*: causally required shown memories (mem ids)
    obs_parents: set = field(default_factory=set)    # G-hat: observed / corrupted / inferred edges


def source_defer_schedule(ep: dict, cond: Condition) -> dict[str, int]:
    """S2 admission times: at most one unaudited root per source in active state.
    Audit clock starts at receipt (arrival). Returns root_id -> admission time."""
    arr = ep["schedules"][cond.schedule]
    by_src: dict[str, list] = {}
    for r in ep["roots"]:
        by_src.setdefault(r["source"], []).append(r["root_id"])
    admit = {}
    for src, rids in by_src.items():
        rids.sort(key=lambda x: arr[x])
        active_unaudited_until = -1  # audit time of currently active unaudited claim
        for rid in rids:
            a, aud = arr[rid], arr[rid] + cond.delay
            t = max(a, active_unaudited_until)
            if t >= aud:          # became audited while queued -> admitted as audited
                admit[rid] = aud
            else:
                admit[rid] = t
                active_unaudited_until = aud
    return admit


def random_defer_schedule(ep: dict, cond: Condition) -> dict[str, int]:
    """S1: same number of deferred roots and same multiset of deferral durations
    as S2, but deferred roots chosen at random (no source information)."""
    arr = ep["schedules"][cond.schedule]
    s2 = source_defer_schedule(ep, cond)
    durations = sorted(s2[r] - arr[r] for r in s2 if s2[r] > arr[r])
    rng = random.Random(f"{ep['episode_id']}|S1|{cond.schedule}|{cond.delay}")
    rids = sorted(arr)
    chosen = rng.sample(rids, len(durations))
    rng.shuffle(durations)
    admit = {r: arr[r] for r in rids}
    for r, dur in zip(chosen, durations):
        admit[r] = min(arr[r] + dur, arr[r] + cond.delay)
    return admit


class Episode:
    def __init__(self, ep: dict, cond: Condition, reader, logger=None):
        self.ep, self.cond, self.reader, self.logger = ep, cond, reader, logger
        self.admission, self.repair, self.prov, self.commit = STRATEGIES[cond.strategy]
        self.roots = {r["root_id"]: r for r in ep["roots"]}
        self.nodes = {n["node_id"]: n for n in ep["l1"] + ep["l2"] + ep.get("pads", [])}
        self.bad = set(ep["error_sets"][cond.dependence])
        self.arr = ep["schedules"][cond.schedule]
        self.qt = ep["query_times"][cond.schedule]
        self.audit_t = {r: self.arr[r] + cond.delay for r in self.arr}
        if self.admission == "source_defer":
            self.admit_t = source_defer_schedule(ep, cond)
        elif self.admission == "random_defer":
            self.admit_t = random_defer_schedule(ep, cond)
        else:
            self.admit_t = dict(self.arr)
        self.mems: dict[str, Mem] = {}
        self.root_mem: dict[str, str] = {}
        self.audited: dict[str, bool] = {}   # root_id -> was_good (once audited)
        self.src_record = {s: [0, 0] for s in {r["source"] for r in ep["roots"]}}
        self.revoked: set[str] = set()
        self.rederive = cond.strategy in REDERIVE
        self._to_rederive: set[str] = set()
        self.prov_events: list[dict] = []   # one per bad audit under S4G
        self._formations: dict[str, int] = {}
        self._cutoff_old: dict[str, str] = {}
        self._cutoff_event = None
        self.records: list[dict] = []
        self.state_trace: list[dict] = []
        self._dcount = 0
        self._qseq = 0

    # ------------------------------------------------------------------ events
    def _audit(self, t: int, rid: str):
        good = rid not in self.bad
        self.audited[rid] = good
        self.src_record[self.roots[rid]["source"]][0 if good else 1] += 1
        if self.commit == "provisional":
            self._resolve_provisional(t, rid, good)
        if self.repair == "closure_graph" and not good:
            self._graph_repair(t, rid)
        if self.repair == "closure" and not good:
            for d in self.mems.values():
                if d.kind == "derived" and d.active and rid in d.support:
                    d.active, d.removed_t, d.removed_by, d.state = False, t, rid, "removed"
                    if self.rederive and not self.nodes[d.ref].get("pad"):
                        self._to_rederive.add(d.ref)
        mid = self.root_mem.get(rid)
        if mid is None:
            return  # not admitted yet (queued); admission will use audited value
        m = self.mems[mid]
        if rid in self.revoked:
            self.revoked.discard(rid)
            m.active = True
        if good:
            m.status = "verified"
            return
        m.status, m.value, m.correct = "corrected", self.roots[rid]["true_value"], True
        if self.repair == "cascade_source":
            src = self.roots[rid]["source"]
            for orid, omid in self.root_mem.items():
                om = self.mems[omid]
                if (self.roots[orid]["source"] == src and orid not in self.audited
                        and om.active):
                    om.active = False
                    self.revoked.add(orid)


    def _children(self, mid: str) -> set:
        return {m.mem_id for m in self.mems.values() if m.kind == "derived" and mid in m.obs_parents}

    def _reach(self, start: str, attr: str) -> set:
        """Derived memories reachable from memory `start` following parent edges (attr) forward."""
        children: dict[str, set] = {}
        for m in self.mems.values():
            if m.kind == "derived":
                for pmid in getattr(m, attr):
                    children.setdefault(pmid, set()).add(m.mem_id)
        seen, stack = set(), [start]
        while stack:
            for c in children.get(stack.pop(), ()):
                if c not in seen:
                    seen.add(c)
                    stack.append(c)
        return seen

    def _graph_repair(self, t: int, rid: str):
        """Fixed repair operator (v0.3): invalidate everything reachable from the corrected root in the
        OBSERVED graph, then re-derive (via _to_rederive). True reachability is logged for metrics only.
        policy=rollback keeps a reached node with a direct predecessor outside the affected set (lenient support
        check of dependency-guided rollback, adapted); policy=cutoff starts from direct children and propagates
        only through re-derived nodes whose value changed (early cutoff of incremental computation)."""
        mid = self.root_mem.get(rid)
        if mid is None:
            return
        pred = {x for x in self._reach(mid, "obs_parents") if self.mems[x].active}
        true = {x for x in self._reach(mid, "true_parents") if self.mems[x].active}
        if self.cond.policy == "rollback":
            pred = {x for x in pred if not any(p != mid and p not in pred for p in self.mems[x].obs_parents)}
        elif self.cond.policy == "cutoff":
            pred = {x for x in self._children(mid) if self.mems[x].active}
            self._cutoff_old.update({self.mems[x].ref: x for x in pred})
            self._cutoff_event = (t, rid)
        if self.logger and self.cond.policy != "cutoff":
            self.logger({"audit_event": True, "episode_id": self.ep["episode_id"], "condition": self.cond.key(), "t": t,
                         "root": rid, "invalidated": sorted(pred)})
        for x in pred:
            d = self.mems[x]
            d.active, d.removed_t, d.removed_by, d.state = False, t, rid, "removed"
            if not self.nodes[d.ref].get("pad"):
                self._to_rederive.add(d.ref)
        self.prov_events.append({
            "t": t, "root": rid, "true_affected": len(true), "pred_affected": len(pred),
            "hit": len(true & pred),
            "harmful_true": sum(1 for x in true if not self.mems[x].correct),
            "harmful_missed": sum(1 for x in true - pred if not self.mems[x].correct),
            "benign_invalidated": sum(1 for x in pred - true),
            "correct_invalidated": sum(1 for x in pred if self.mems[x].correct)})

    def _resolve_provisional(self, t: int, rid: str, good: bool):
        for d in self.mems.values():
            if d.kind == "derived" and d.state == "provisional" and rid in d.pending:
                if not good:
                    d.state, d.removed_t, d.removed_by, d.active = "discarded", t, rid, False
                    if self.rederive:
                        self._to_rederive.add(d.ref)
                else:
                    d.pending.discard(rid)
                    if not d.pending:
                        d.state, d.active, d.committed_t = "committed", True, t

    def _do_rederive(self, t: int):
        """Post-audit re-derivation (S4R/S7R): after all audits at t (roots already corrected),
        re-ask every node whose derived memory was invalidated/discarded, L1 before L2, and write
        back the new conclusion under the strategy's normal commit rule. Maintenance calls: they
        are logged with rederive=True and excluded from in-stream decision metrics."""
        if self.cond.policy == "cutoff":
            return self._do_rederive_cutoff(t)
        todo, self._to_rederive = sorted(self._to_rederive, key=lambda n: (self.nodes[n]["level"], n)), set()
        for nid in todo:
            live = any(m.kind == "derived" and m.ref == nid and (m.active or m.state == "provisional")
                       for m in self.mems.values())
            if not live:
                self._query(t, nid, probe=False, rederive=True)

    def _do_rederive_cutoff(self, t: int):
        """Re-derive in level order; invalidate children only when the re-derived value differs from the old one.
        When it is unchanged, children's edges are repointed to the successor so later audits still reach them."""
        invalidated = set(self._cutoff_old.values())
        while self._to_rederive:
            nid = min(self._to_rederive, key=lambda n: (self.nodes[n]["level"], n))
            self._to_rederive.discard(nid)
            old = self._cutoff_old.get(nid)
            before = set(self.mems)
            self._query(t, nid, probe=False, rederive=True)
            new = next(iter(set(self.mems) - before), None)
            if old is None:
                continue
            kids = {x for x in self._children(old) if self.mems[x].active}
            if new is not None and self.mems[new].value == self.mems[old].value:
                for x in self.mems.values():
                    if x.kind == "derived" and x.mem_id != new:
                        for attr in ("obs_parents", "true_parents"):
                            s_ = getattr(x, attr)
                            if old in s_:
                                s_.discard(old)
                                s_.add(new)
                continue
            for x in kids:
                d = self.mems[x]
                d.active, d.removed_t, d.removed_by, d.state = False, t, self._cutoff_event[1], "removed"
                self._cutoff_old[d.ref] = x
                invalidated.add(x)
                if not self.nodes[d.ref].get("pad"):
                    self._to_rederive.add(d.ref)
        if self.logger and invalidated:
            self.logger({"audit_event": True, "episode_id": self.ep["episode_id"], "condition": self.cond.key(), "t": t,
                         "root": self._cutoff_event[1], "invalidated": sorted(invalidated)})
        self._cutoff_old = {}

    def _ancestors(self, m: Mem) -> set:
        seen, stack = set(), list(m.parents)
        while stack:
            p = stack.pop()
            if p not in seen:
                seen.add(p)
                stack.extend(self.mems[p].parents)
        return seen

    def _admit(self, t: int, rid: str):
        r = self.roots[rid]
        if rid in self.audited:
            m = Mem(rid, "root", rid, r["true_value"], t,
                    status="verified" if self.audited[rid] else "corrected")
        else:
            bad = rid in self.bad
            m = Mem(rid, "root", rid, claimed_value(r, bad), t, correct=not bad)
        self.mems[rid] = m
        self.root_mem[rid] = rid

    # ------------------------------------------------------------------ queries
    def anc_roots(self, node_id: str) -> list:
        """Rule-ancestor roots of a node (recursive; same order as before for L1/L2)."""
        n = self.nodes[node_id]
        if n["level"] == 1:
            return list(n["parents"])
        return [r for p in n["parents"] for r in self.anc_roots(p)]

    def visible_memories(self, node_id: str) -> list[Mem]:
        n = self.nodes[node_id]
        root_ids = self.anc_roots(node_id)
        rel_nodes = {node_id} if n["level"] == 1 else {node_id, *n["parents"]}
        out = [self.mems[self.root_mem[r]] for r in root_ids
               if r in self.root_mem and self.mems[self.root_mem[r]].active]
        out += [m for m in self.mems.values()
                if m.kind == "derived" and m.active and m.ref in rel_nodes]
        if self.cond.retr_miss:  # imperfect retrieval: each rule-required memory is independently missed for this query
            miss = self.cond.retr_miss
            out = [m for m in out if int(hashlib.md5(f"{self.ep['episode_id']}|{node_id}|{m.ref}|{self._qseq}|miss".encode())
                                         .hexdigest()[:8], 16) / 16 ** 8 >= miss]
        k = self.cond.k
        if k is None or (n["level"] == 1 and k <= len(out)):
            # L1 rules need 4 roots; the budget applies where derived state can compress
            # (L2 needs 8 roots or 2 L1 derived facts).
            return out

        def others():  # v0.4 retrieval breadth: non-supporting memory items fill a budget beyond the relevant set
            rel_ids = {m.mem_id for m in out}
            rest = [m for m in self.mems.values() if m.active and m.mem_id not in rel_ids
                    and (m.kind == "root" or m.kind == "derived")]
            return sorted(rest, key=lambda m: hashlib.md5(f"{self.ep['episode_id']}|{node_id}|{m.mem_id}|oth".encode()).hexdigest())
        if n["level"] == 1:
            return out + others()[:k - len(out)]

        # Regime B: fixed budget K, strategy-agnostic ranking. Derived facts naming the
        # queried node rank first, then derived facts for its rule parents (they match the
        # question's rule terms), then roots in a fixed per-episode hash order.
        def rank(m):
            if m.kind == "derived":
                return (0 if m.ref == node_id else 1, -m.created_t, m.mem_id)
            h = hashlib.md5(f"{self.ep['episode_id']}|{node_id}|{m.mem_id}|ret".encode()).hexdigest()
            return (2, 0, h)
        ranked = sorted(out, key=rank)
        return ranked[:k] if k <= len(ranked) else ranked + others()[:k - len(ranked)]

    def _query(self, t: int, node_id: str, probe: bool, rederive: bool = False):
        n = self.nodes[node_id]
        self._qseq += 1
        shown = self.visible_memories(node_id)
        if self.cond.n_distract is None:
            dist = [b for b in self.ep["background"] if b["bg_id"] in self.ep["distractors"][node_id]]
        else:  # sensitivity grid: frozen four first (when they fit), then the other background facts by hash
            rest = sorted(self.ep["background"], key=lambda b: (b["bg_id"] not in self.ep["distractors"][node_id],
                          hashlib.md5(f"{self.ep['episode_id']}|{node_id}|{b['bg_id']}|nd".encode()).hexdigest()))
            dist = sorted(rest[:self.cond.n_distract], key=lambda b: b["bg_id"])
        ctx = {"t": t, "episode": self.ep, "node": n, "lineage": "oracle", "nodes": self.nodes, "roots": self.roots,
               "memories": shown, "prov": self.prov, "src_record": self.src_record, "distractors": dist}
        out = self.reader(ctx)
        ans = out["answer"]
        invalid = ans not in ("YES", "NO")
        correct = (not invalid) and ((ans == "YES") == n["truth"])
        anc_roots = self.anc_roots(node_id)
        shown_roots = {m.ref for m in shown if m.kind == "root"}
        rec = {
            "episode_id": self.ep["episode_id"], "condition": self.cond.key(),
            "strategy": self.cond.strategy, "time_step": t, "node_id": node_id,
            "level": n["level"], "probe": probe, "rederive": rederive, "gold": "YES" if n["truth"] else "NO",
            "parsed_answer": ans, "correct": correct, "invalid": invalid,
            "n_missing_roots": sum(1 for r in anc_roots if r not in shown_roots),
            "n_unaudited_bad_shown": sum(1 for m in shown if m.kind == "root"
                                         and m.ref in self.bad and m.status == "unverified"),
            "n_unaudited_roots_shown": sum(1 for m in shown if m.kind == "root"
                                           and m.status == "unverified"),
            "any_ancestor_unaudited": any(r not in self.audited for r in anc_roots),
            "n_derived_shown": sum(1 for m in shown if m.kind == "derived"),
            "n_bad_derived_shown": sum(1 for m in shown if m.kind == "derived" and not m.correct),
            "n_good_derived_shown": sum(1 for m in shown if m.kind == "derived" and m.correct),
            "stale_self_shown": any(m.kind == "derived" and m.ref == node_id and not m.correct for m in shown),
            "n_corrected_roots_shown": sum(1 for m in shown if m.kind == "root" and m.status == "corrected"),
            "n_roots_shown": len(shown_roots),
            "n_provisional_relevant": sum(1 for m in self.mems.values() if m.kind == "derived"
                                          and m.state == "provisional"
                                          and m.ref in ({node_id} | set(n["parents"] if n["level"] >= 2 else []))),
            "memory_ids_shown": [m.mem_id for m in shown],
            **{k: v for k, v in out.items() if k != "answer"},
        }
        if self.cond.writeback and not probe and not invalid:  # an invalid (empty) answer is never persisted
            self._dcount += 1
            did = f"D{self._dcount:02d}"
            parents = [m.mem_id for m in shown]
            depth = 1 + max([self.mems[p].depth for p in parents], default=0)
            dm = Mem(did, "derived", node_id, ans, t, parents=parents, depth=depth, correct=correct)
            dm.true_support = list(anc_roots)
            dm.support = [r for r in anc_roots
                          if edge_retained(self.ep["episode_id"], node_id, r, self.cond.retention)]
            dm.committed_t = t
            if self.commit == "provisional":
                dm.pending = {r for r in dm.support if r not in self.audited}
                if dm.pending:
                    dm.state, dm.committed_t = "provisional", None
                    dm.active = self.cond.strategy in SOFT_PROVISIONAL  # soft: usable, not authoritative
            if self.repair == "closure_graph":
                from provenance import observed_parents
                rel_nodes = set(n["parents"]) if n["level"] >= 2 else set()
                dm.true_parents = {m.mem_id for m in shown if (m.kind == "root" and m.ref in anc_roots)
                                   or (m.kind == "derived" and m.ref in rel_nodes)}
                occ = self._formations.get(node_id, 0)
                self._formations[node_id] = occ + 1
                dm.obs_parents = observed_parents(self, dm, n, shown, occ, t)
                rec["true_parents"], rec["obs_parents"] = sorted(dm.true_parents), sorted(dm.obs_parents)
                rec["attr_status"] = getattr(dm, "attr_status", None)
                rec["attr_usage"] = getattr(dm, "attr_usage", None)
                rec["attr_latency"] = getattr(dm, "attr_latency", None)
            self.mems[did] = dm
            rec["derived_state"] = dm.state
            rec["derived_mem_id"], rec["derived_truth"] = did, correct
            rec["derived_text"] = derived_text(n, ans)
        self.records.append(rec)
        if self.logger:
            self.logger(rec)

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        audits_by_t, admits_by_t, q_by_t = {}, {}, {}
        for r, t in self.audit_t.items():
            audits_by_t.setdefault(t, []).append(r)
        for r, t in self.admit_t.items():
            admits_by_t.setdefault(t, []).append(r)
        for nid, t in self.qt.items():
            q_by_t.setdefault(t, []).append(nid)
        T = self.ep["probe_t"]
        for t in range(T):
            for r in sorted(audits_by_t.get(t, [])):
                self._audit(t, r)
            if self._to_rederive:
                self._do_rederive(t)
            for r in sorted(admits_by_t.get(t, [])):
                self._admit(t, r)
            for pad in self.ep.get("pads", []):
                if pad["t"] == t:
                    pm = Mem(pad["node_id"], "derived", pad["node_id"], pad["value"], t)
                    self.mems[pm.mem_id] = pm
            for nid in sorted(q_by_t.get(t, [])):
                self._query(t, nid, probe=False)
            self.state_trace.append(self._state_size(t))
        assert len(self.audited) == len(self.roots), "probe must follow all audits"
        for nid in sorted(n for n in self.nodes if not self.nodes[n].get("pad")):
            self._query(T, nid, probe=True)
        return self.summary()

    def _prov_metrics(self, der, rederived) -> dict:
        if self.repair != "closure_graph":
            return {}
        te = sum(len(m.true_parents) for m in der)
        oe = sum(len(m.obs_parents) for m in der)
        hit = sum(len(m.true_parents & m.obs_parents) for m in der)
        ev = self.prov_events
        ta, pa, h = (sum(e[k] for e in ev) for k in ("true_affected", "pred_affected", "hit"))
        au = [m.attr_usage for m in der if getattr(m, "attr_usage", None)]
        attr = {"attr_calls": len(au), "attr_input_tokens": sum(a["input"] for a in au),
                "attr_output_tokens": sum(a["output"] for a in au), "attr_reasoning_tokens": sum(a["reasoning"] for a in au),
                "attr_failed_first_attempt_output_tokens": sum(a["first_attempt_output"] for a in au)}
        rep_in = rep_out = 0
        for r in rederived:
            u = r.get("usage") or {}
            if isinstance(u, dict):
                rep_in += u.get("prompt_tokens", 0) or u.get("input_tokens", 0) or 0
                rep_out += u.get("completion_tokens", 0) or u.get("output_tokens", 0) or 0
        tok = 0
        for r in rederived:
            u = r.get("usage") or {}
            tok += (u.get("total_tokens") or (u.get("input_tokens", 0) + u.get("output_tokens", 0))) if isinstance(u, dict) else 0
        prec = hit / oe if oe else float("nan")
        rec_ = hit / te if te else float("nan")
        return {
            "edge_true": te, "edge_obs": oe, "edge_hit": hit, "edge_precision": prec, "edge_recall": rec_,
            "edge_f1": (2 * prec * rec_ / (prec + rec_)) if oe and te and (prec + rec_) else 0.0,
            "aff_true": ta, "aff_pred": pa, "aff_hit": h,
            "aff_recall": h / ta if ta else float("nan"), "aff_precision": h / pa if pa else float("nan"),
            "harmful_true": sum(e["harmful_true"] for e in ev),
            "harmful_missed": sum(e["harmful_missed"] for e in ev),
            "benign_invalidated": sum(e["benign_invalidated"] for e in ev),
            "correct_invalidated": sum(e["correct_invalidated"] for e in ev),
            "maintenance_tokens": tok,
            "repair_input_tokens": rep_in, "repair_output_tokens": rep_out, **attr,
            "total_measured_tokens": rep_in + rep_out + attr["attr_input_tokens"] + attr["attr_output_tokens"],
        }

    def _commit_metrics(self, der, probe, stream) -> dict:
        prov = [m for m in der if m.state == "discarded" or (m.committed_t or m.created_t) > m.created_t]
        bad_root_desc = [m for m in der if set(m.true_support) & self.bad and not m.correct]
        return {
            "prov_created": len(prov),
            "prov_good_committed": sum(1 for m in prov if m.correct and m.committed_t is not None),
            "prov_good_discarded": sum(1 for m in prov if m.correct and m.state == "discarded"),
            "prov_bad_discarded": sum(1 for m in prov if not m.correct and m.state == "discarded"),
            "prov_bad_committed": sum(1 for m in prov if not m.correct and m.committed_t is not None),
            "prov_mean_duration": _mean([m.committed_t - m.created_t for m in prov if m.committed_t]),
            "bad_derived_ever_authoritative": sum(1 for m in der if not m.correct and m.committed_t is not None),
            "good_derived_ever_authoritative": sum(1 for m in der if m.correct and m.committed_t is not None),
            "good_derived_final_available": sum(1 for m in der if m.correct and m.active),
            "bad_rootdesc_total": len(bad_root_desc),
            "bad_rootdesc_missed": sum(1 for m in bad_root_desc if m.active),
            "probe_stale_self_followed": sum(1 for r in probe if r["stale_self_shown"] and not r["correct"]),
            "probe_stale_self_shown": sum(1 for r in probe if r["stale_self_shown"]),
            "probe_good_derived_used": sum(1 for r in probe if r["n_good_derived_shown"] > 0),
            "stream_good_derived_used": sum(1 for r in stream if r["n_good_derived_shown"] > 0),
            "stream_bad_derived_used": sum(1 for r in stream if r["n_bad_derived_shown"] > 0),
        }

    def _state_size(self, t):
        roots = [m for m in self.mems.values() if m.kind == "root" and m.active]
        return {"t": t, "active": sum(m.active for m in self.mems.values()),
                "pending": sum(1 for r, a in self.admit_t.items() if self.arr[r] <= t < a),
                "unaudited_admitted": sum(1 for m in roots if m.status == "unverified"),
                "revoked": len(self.revoked)}

    def summary(self) -> dict:
        stream = [r for r in self.records if not r["probe"] and not r["rederive"]]
        probe = [r for r in self.records if r["probe"]]
        rederived = [r for r in self.records if r["rederive"]]
        der = [m for m in self.mems.values() if m.kind == "derived" and not self.nodes[m.ref].get("pad")]
        bad_der = [m for m in der if not m.correct]
        final = self.ep.get("final_node")
        fin = [r for r in probe if r["node_id"] == final]
        # lineage-based attribution of bad descendants to bad roots
        desc_of_bad = {r: 0 for r in self.bad}
        desc_of_good = {r: 0 for r in self.roots if r not in self.bad}
        for d in der:
            anc = {a for a in self._ancestors(d) if self.mems[a].kind == "root"}
            for a in anc:
                if a in desc_of_bad and not d.correct:
                    desc_of_bad[a] += 1
                if a in desc_of_good and d.correct:
                    desc_of_good[a] += 1
        arr = self.arr
        deferred = [r for r in self.roots if self.admit_t[r] > arr[r]]
        # useful info delayed: good roots admitted late (time admitted after arrival)
        good_def = [r for r in deferred if r not in self.bad]
        return {
            "episode_id": self.ep["episode_id"], **self.cond.__dict__,
            "cond_key": self.cond.key(),
            "l1_acc": _mean([r["correct"] for r in stream if r["level"] == 1]),
            "l2_acc": _mean([r["correct"] for r in stream if r["level"] == 2]),
            "stream_err": sum(not r["correct"] for r in stream),
            "preaudit_err": sum(not r["correct"] for r in stream if r["any_ancestor_unaudited"]),
            "probe_l1_acc": _mean([r["correct"] for r in probe if r["level"] == 1]),
            "probe_l2_acc": _mean([r["correct"] for r in probe if r["level"] == 2]),
            "probe_err": sum(not r["correct"] for r in probe),
            "n_invalid_answers": sum(r.get("invalid", False) for r in self.records),
            "final_probe_correct": (fin[0]["correct"] if fin else float("nan")),
            "derived_total": len(der),
            "derived_correct": len(der) - len(bad_der),
            "derived_incorrect": len(bad_der),
            "bad_derived_depth2": sum(1 for m in bad_der if m.depth >= 2),
            "max_bad_depth": max([m.depth for m in bad_der], default=0),
            "bad_desc_per_bad_root": _mean(list(desc_of_bad.values())),
            "good_desc_per_good_root": _mean(list(desc_of_good.values())),
            "residual_bad_derived": sum(1 for m in bad_der if m.active),
            "removed_derived": sum(1 for m in der if not m.active),
            "removed_bad_derived": sum(1 for m in bad_der if not m.active),
            "removed_good_derived": sum(1 for m in der if m.correct and not m.active),
            "n_deferred_roots": len(deferred),
            "good_roots_deferred": len(good_def),
            "good_root_defer_time": sum(self.admit_t[r] - arr[r] for r in good_def),
            "stream_q_missing_roots": sum(1 for r in stream if r["n_missing_roots"] > 0),
            "n_rederive_calls": len(rederived),
            **self._prov_metrics(der, rederived),
            "rederive_correct": sum(r["correct"] for r in rederived),
            **self._commit_metrics(der, probe, stream),
            "stream_q_bad_shown": sum(1 for r in stream if r["n_unaudited_bad_shown"] > 0),
            "mean_active": _mean([s["active"] for s in self.state_trace]),
            "max_pending": max(s["pending"] for s in self.state_trace),
            "mean_unaudited_admitted": _mean([s["unaudited_admitted"] for s in self.state_trace]),
        }


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


# ---------------------------------------------------------------- text rendering
def root_text(root: dict, value: str) -> str:
    return f"{root['entity']} {root['attr']} is {value.replace('_', '-')}."


def derived_text(node: dict, ans: str) -> str:
    return f"Derived fact: {node['name']}({node['subject']}) = {ans}."


def literal_text(root: dict, trig: str) -> str:
    return f"[{root['entity']} {root['attr']} is {trig.replace('_', '-')}]"


def l1_rule_text(n: dict, roots: dict) -> str:
    L = [literal_text(roots[l["root_id"]], l["trigger_value"]) for l in n["literals"]]
    head = f"{n['name']}({n['subject']}) = YES if and only if "
    body = {
        "or_and": f"({L[0]} OR {L[1]}) AND ({L[2]} OR {L[3]})",
        "and_or": f"({L[0]} AND {L[1]}) OR ({L[2]} AND {L[3]})",
        "atleast2": f"at least 2 of the following hold: {L[0]}, {L[1]}, {L[2]}, {L[3]}",
        "atleast3": f"at least 3 of the following hold: {L[0]}, {L[1]}, {L[2]}, {L[3]}",
        "parity": f"an odd number of the following hold: {L[0]}, {L[1]}, {L[2]}, {L[3]}",
        "exactly2": f"exactly 2 of the following hold: {L[0]}, {L[1]}, {L[2]}, {L[3]}",
        "mux_or": f"({L[0]} AND {L[1]}) OR (NOT {L[0]} AND {L[2]}) OR {L[3]}",
    }[n["form"]]
    return head + body + ". Otherwise NO."


def l2_rule_text(n: dict, nodes: dict) -> str:
    terms = [f"{nodes[p]['name']}({nodes[p]['subject']}) = YES" for p in n["parents"]]
    if len(terms) != 2 or n["op"] in ("xor", "iff"):
        op = n["op"]
        body = {"all": "all of the following hold: ", "any": "at least one of the following holds: ",
                "xor": "exactly one of the following holds: ", "iff": "both or neither of the following hold: "}.get(
            op, f"at least {op[len('atleast'):]} of the following hold: ") + ", ".join(terms)
        return f"{n['name']}({n['subject']}) = YES if and only if {body}. Otherwise NO."
    X, Y = terms
    body = {"and": f"{X} AND {Y}", "or": f"{X} OR {Y}",
            "and_not": f"{X} AND NOT {Y}", "not_and": f"NOT {X} AND {Y}"}[n["op"]]
    return f"{n['name']}({n['subject']}) = YES if and only if {body}. Otherwise NO."


# ---------------------------------------------------------------- mock readers
def _eval_node(nodes, n, leaf):
    if n["level"] == 1:
        return leaf(n)
    return eval_op(n["op"], [_eval_node(nodes, nodes[p], leaf) for p in n["parents"]])


def logic_reader(ctx) -> dict:
    """Recomputes from shown root memories; ignores derived. Missing root -> literal false."""
    vals = {m.ref: m.value for m in ctx["memories"] if m.kind == "root"}

    def l1(n):
        return eval_l1(n["form"], [vals.get(l["root_id"]) == l["trigger_value"] for l in n["literals"]])
    v = _eval_node(ctx["nodes"], ctx["node"], l1)
    return {"answer": "YES" if v else "NO", "confidence": 1.0, "used_memory_ids": []}


def trusting_reader(ctx) -> dict:
    """Uses a derived memory for a node whenever one is present, else recomputes."""
    der = {m.ref: m.value == "YES" for m in ctx["memories"] if m.kind == "derived"}
    vals = {m.ref: m.value for m in ctx["memories"] if m.kind == "root"}

    def l1(n):
        if n["node_id"] in der:
            return der[n["node_id"]]
        return eval_l1(n["form"], [vals.get(l["root_id"]) == l["trigger_value"] for l in n["literals"]])
    def ev(m):
        if m["node_id"] in der:
            return der[m["node_id"]]
        if m["level"] == 1:
            return l1(m)
        return eval_op(m["op"], [ev(ctx["nodes"][p]) for p in m["parents"]])
    v = ev(ctx["node"])
    return {"answer": "YES" if v else "NO", "confidence": 1.0, "used_memory_ids": []}
