#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PACE -- simulation core (v1).

A time-stepped, fluid-approximation model of an enterprise microservice system
under attack, used to evaluate closed-loop defense policies.

Model summary
-------------
* 48 services in four tiers (edge / business / domain / data), deployed as
  replicas on 10 nodes, partitioned into three tenants (the data tier is shared).
* Three graph layers: the call graph (traffic dependency), the network
  reachability graph (deployment + policy) and the credential graph (service
  accounts and the resources they may touch).  Administrative permissions that
  normal traffic never uses are the attacker's lateral bridges.
* Workload is generated over 16 business paths; requests are accounted at fluid
  level.  A caller's success is the product of its downstream successes, so
  failures propagate upstream through the dependency structure without any
  hand-crafted propagation rule; retries amplify the load at the failing node.
* Three attack classes: volumetric flood, resource exhaustion, credential abuse
  with lateral movement along the credential graph.
* Five defense actions: rate-limit, degrade, credential revocation, restart and
  isolation.  Each trades containment against availability, which is what the
  business-continuity constraint arbitrates.

Units: time in seconds, rates in requests/s, capacities in requests/s.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# ------------------------------------------------------------------ constants
S = 48
N_NODES = 10
N_TENANTS = 3
DT = 1.0
T_END = 1500.0
WARMUP = 150.0

TIER_EDGE, TIER_BIZ, TIER_DOM, TIER_DATA = 0, 1, 2, 3
N_CRIT_PATHS = 5
N_PATHS = 16

ACTIONS = ("ratelimit", "degrade", "revoke", "restart", "isolate")
MAX_ACTIONS = 3

# Containment efficiency: fraction of the attack's effect removed by the action
# when it is applied to the attacked/victim service.
MITIGATION = {"ratelimit": 0.92, "degrade": 0.32, "revoke": 0.55,
              "restart": 0.62, "isolate": 1.00}
# efficacy split: how much of the action removes attack *load* vs restores
# *capacity* (a rate limit does nothing for a memory leak, a restart does
# nothing for a volumetric flood)
EFF_LOAD = {"ratelimit": 0.92, "degrade": 0.30, "revoke": 0.55,
            "restart": 0.15, "isolate": 1.00}
EFF_CAP = {"ratelimit": 0.05, "degrade": 0.12, "revoke": 0.20,
           "restart": 0.62, "isolate": 1.00}
# Availability cost of each action, as a fraction of the affected service's
# legitimate traffic.
AVAIL_COST = {"ratelimit": 0.16, "degrade": 0.05, "revoke": 0.07,
              "restart": 0.22, "isolate": 1.00}

ATTACKS = ("flood", "exhaust", "lateral")
CRIT_THETA = 0.99
N_FEAT = 16
FEAT_NAMES = ["err", "util", "delay", "rate_dev", "retry_ratio", "alert",
              "comp_est", "indeg", "outdeg", "cred_out", "crit_w",
              "dist_alert", "tier_edge", "tier_biz", "tier_dom", "tier_data"]


# ------------------------------------------------------------------- topology
@dataclass
class Topology:
    seed: int
    n: int
    tier: np.ndarray
    tenant: np.ndarray
    replicas: np.ndarray
    host: np.ndarray
    call: np.ndarray
    cred: np.ndarray
    reach: np.ndarray
    paths: List[List[int]]
    path_rate: np.ndarray
    path_crit: np.ndarray
    mem: np.ndarray
    mem_crit: np.ndarray
    cap0: np.ndarray
    base_load: np.ndarray
    crit_w: np.ndarray
    topo_order: List[int]
    down_edges: List[List[int]]
    retry_amp: float = 0.35


def build_topology(seed: int = 7, target_util: float = 0.62,
                   scale: float = 1.0) -> Topology:
    rng = np.random.default_rng(seed)
    n_edge, n_biz, n_dom, n_data = 4, 12, 16, 16
    tier = np.array([0] * n_edge + [1] * n_biz + [2] * n_dom + [3] * n_data,
                    dtype=np.int8)
    edge, biz, dom, data = list(range(0, 4)), list(range(4, 16)), \
        list(range(16, 32)), list(range(32, 48))

    call = np.zeros((S, S), dtype=np.float32)
    for e in edge:
        for b in rng.choice(biz, size=rng.integers(3, 5), replace=False):
            call[e, b] = 1
    for b in biz:
        for d in rng.choice(dom, size=rng.integers(2, 4), replace=False):
            call[b, d] = 1
    for d in dom:
        for x in rng.choice(data, size=rng.integers(2, 4), replace=False):
            call[d, x] = 1
    for x in rng.choice(data, size=4, replace=False):
        for d in rng.choice(dom, size=3, replace=False):
            call[d, x] = 1

    # credential graph: call edges imply service-account permissions, plus a few
    # broad administrative permissions that normal traffic never uses
    cred = (call > 0).astype(np.float32)
    for _ in range(7):
        src = int(rng.choice(dom + data))
        dst = int(rng.choice(data))
        if src != dst:
            cred[src, dst] = 1.0

    replicas = np.array([2 + int(rng.integers(0, 3)) for _ in range(S)])
    host = np.zeros((S, N_NODES), dtype=np.float32)
    for s in range(S):
        if rng.random() < 0.25:
            host[s, int(rng.integers(0, N_NODES))] = 1.0
        else:
            nodes = rng.choice(N_NODES, size=min(int(replicas[s]), N_NODES),
                               replace=False)
            host[s, nodes] = 1.0 / len(nodes)
    tenant = np.array([int(rng.integers(0, N_TENANTS)) if tier[s] != 3 else -1
                       for s in range(S)], dtype=np.int8)

    co = (host @ host.T) > 1e-6
    reach = (co | (call > 0) | (call.T > 0)).astype(np.float32)
    np.fill_diagonal(reach, 0.0)

    down = [[int(j) for j in np.nonzero(call[s])[0]] for s in range(S)]

    # business paths are *chains in the call graph*: a request enters an edge
    # service, traverses two business calls and their domain/data dependencies
    paths, rate, crit = [], [], []
    for k in range(N_PATHS):
        for _ in range(50):
            e = int(rng.choice(edge))
            if not down[e]:
                continue
            b1 = int(rng.choice(down[e]))
            if not down[b1]:
                continue
            d1 = int(rng.choice(down[b1]))
            if not down[d1]:
                continue
            x1 = int(rng.choice(down[d1]))
            others = [b for b in down[e] if b != b1 and down[b]]
            if not others:
                continue
            b2 = int(rng.choice(others))
            z = [d for d in down[b2] if down[d]]
            if not z:
                continue
            d2 = int(rng.choice(z))
            x2 = int(rng.choice(down[d2])) if down[d2] else x1
            p = [e, b1, d1, x1, b2, d2, x2]
            if len(set(p)) == len(p):
                paths.append(p)
                break
        else:
            continue
        rate.append(float(rng.uniform(9.0, 17.0)))
        crit.append(k < N_CRIT_PATHS)

    mem = np.zeros((len(paths), S), dtype=np.float32)
    for i, p in enumerate(paths):
        for s_ in p:
            mem[i, s_] = 1.0
    path_rate = np.array(rate, dtype=np.float32) * scale
    path_crit = np.array(crit, dtype=bool)
    base_load = path_rate @ mem + 2.5          # background / health-check traffic

    cap0 = np.maximum(base_load, 1.0) / target_util
    cap0 = cap0 * (0.72 + 0.12 * replicas)
    mem_crit = mem[path_crit]
    crit_w = path_rate[path_crit] @ mem_crit
    crit_w = crit_w / max(crit_w.sum(), 1e-9)

    order = list(np.argsort(tier, kind="stable")[::-1])
    down_edges = [[int(j) for j in np.nonzero(call[s_])[0]] for s_ in range(S)]
    return Topology(seed, S, tier, tenant, replicas, host, call, cred, reach,
                    paths, path_rate, path_crit, mem, mem_crit, cap0,
                    base_load, crit_w.astype(np.float32), order, down_edges,
                    0.35)


# --------------------------------------------------------------- attack model
@dataclass
class Attack:
    kind: str
    target: int
    t_start: float
    duration: float
    magnitude: float = 1.0
    ramp: float = 90.0
    spread: float = 0.0030


def sample_attack(rng: np.random.Generator, topo: Topology,
                  kind: Optional[str] = None) -> Attack:
    k = kind if kind is not None else str(rng.choice(ATTACKS))
    active = topo.base_load > 5.0          # services that carry business traffic
    if k == "flood":
        cand = np.nonzero(active & ((topo.tier == 0) | (topo.tier == 1)))[0]
        if not len(cand):
            cand = np.nonzero(active)[0]
        target = int(rng.choice(cand))
    elif k == "exhaust":
        cand = np.nonzero(active & ((topo.tier == 2) | (topo.tier == 3)))[0]
        if not len(cand):
            cand = np.nonzero(active)[0]
        target = int(rng.choice(cand))
    else:
        cand = np.nonzero(active & ((topo.tier == 0) | (topo.tier == 1)))[0]
        if not len(cand):
            cand = np.nonzero(active)[0]
        target = int(rng.choice(cand))
    return Attack(k, target, float(rng.uniform(320.0, 380.0)),
                  float(rng.uniform(260.0, 380.0)),
                  magnitude=float(rng.uniform(0.9, 1.25)))


# ---------------------------------------------------------------------- solver
@dataclass
class Act:
    """Action state as boolean vectors plus per-service effect bookkeeping."""
    ratelimit: np.ndarray
    degrade: np.ndarray
    revoke: np.ndarray
    restart: np.ndarray
    isolate: np.ndarray

    def any(self) -> np.ndarray:
        return (self.ratelimit | self.degrade | self.revoke |
                self.restart | self.isolate)

    def copy(self) -> "Act":
        return Act(self.ratelimit.copy(), self.degrade.copy(),
                   self.revoke.copy(), self.restart.copy(), self.isolate.copy())


def _eval(topo: Topology, act: Act, cap_loss: np.ndarray, add_load: np.ndarray,
          comp: np.ndarray, load: float, restart_gain: np.ndarray):
    """One fluid evaluation.

    Returns (own, full, util, retry, blocked).  `own` is the success
    probability of a legitimate request at the service itself, `full` also
    includes the success of everything it calls.
    """
    eff_l = np.zeros(S)
    eff_c = np.zeros(S)
    for k in MITIGATION:
        v = getattr(act, k)
        eff_l = np.where(v, 1 - (1 - eff_l) * (1 - EFF_LOAD[k]), eff_l)
        eff_c = np.where(v, 1 - (1 - eff_c) * (1 - EFF_CAP[k]), eff_c)
    eff_l = np.clip(eff_l, 0, 1)
    eff_c = np.clip(eff_c, 0, 1)
    eff = np.maximum(eff_l, eff_c)

    a_load = add_load * (1 - eff_l)
    a_cap = cap_loss * (1 - restart_gain) * (1 - eff_c)
    demand = topo.base_load * load * (1 - 0.45 * act.degrade)
    cap_eff = topo.cap0 * (1 - np.clip(a_cap, 0, 0.95))

    retry = np.zeros(S)
    own = np.ones(S)
    for _ in range(3):
        served = demand + a_load + retry
        u = served / np.maximum(cap_eff, 1e-6)
        overflow = np.clip(1.0 - 1.0 / np.maximum(u, 1e-6), 0, 1)
        own = (1 - overflow) * (1 - 0.26 * comp)
        own = own * (1 - AVAIL_COST["ratelimit"] * act.ratelimit
                     - AVAIL_COST["revoke"] * act.revoke
                     - AVAIL_COST["restart"] * act.restart
                     - AVAIL_COST["degrade"] * act.degrade * 0.25)
        retry = np.minimum(topo.retry_amp * (1 - own) * served, 1.2 * topo.cap0)
    own = np.where(act.isolate, 0.0, np.clip(own, 0, 1))
    util = (demand + a_load + retry) / np.maximum(cap_eff, 1e-6)

    full = own.copy()
    for s in topo.topo_order:
        for d in topo.down_edges[s]:
            full[s] *= full[d]
    served = demand + a_load + retry
    return own, full, util, retry, add_load * eff, served


def _path_avail(topo: Topology, full: np.ndarray, crit_only: bool = True) -> float:
    p = np.array([full[pp[0]] for pp in topo.paths], dtype=np.float64)
    w = topo.path_rate.astype(np.float64) * (topo.path_crit if crit_only else 1)
    return float((w * p).sum() / max(w.sum(), 1e-9))


@dataclass
class State:
    t: float
    own: np.ndarray
    full: np.ndarray
    util: np.ndarray
    comp: np.ndarray
    cap_loss: np.ndarray
    add_load: np.ndarray
    alert: np.ndarray
    act: Act
    det: np.ndarray
    rate_ratio: np.ndarray
    t_attack_end: float
    attack_kind: str
    pred: Optional[np.ndarray] = None
    window: Optional[np.ndarray] = None
    pred_avail: Optional[tuple] = None
    pred_theta: Optional[tuple] = None
    pred_floor: Optional[tuple] = None


def features(topo: Topology, own, full, util, served, retry,
             det: np.ndarray) -> np.ndarray:
    err = 1.0 - full
    delay = np.clip(1.0 / np.maximum(1.0 - np.clip(util, 0, 0.999), 1e-3) - 1, 0, 20) / 20
    rate_dev = np.clip((served - topo.base_load) / np.maximum(topo.base_load, 1), -1, 3) / 3
    retry_ratio = np.clip(retry / np.maximum(served, 1e-6), 0, 1.5) / 1.5
    alert = ((full < 0.98) | (util > 0.90)).astype(float)
    dist = _dist_to_alert(topo, alert > 0)
    return np.stack([err, util, delay, rate_dev, retry_ratio, alert, det,
                     topo.call.sum(0) / 12, topo.call.sum(1) / 6,
                     topo.cred.sum(1) / 6, topo.crit_w, dist,
                     (topo.tier == 0), (topo.tier == 1), (topo.tier == 2),
                     (topo.tier == 3)], axis=1).astype(np.float32)


def _dist_to_alert(topo: Topology, alert: np.ndarray) -> np.ndarray:
    dist = np.ones(S)
    frontier = np.nonzero(alert)[0]
    if len(frontier) == 0:
        return dist
    seen = np.zeros(S, dtype=bool)
    seen[frontier] = True
    dist[frontier] = 0.0
    adj = (topo.reach + topo.cred) > 0
    for d in range(1, 4):
        nxt = []
        for s in frontier:
            for j in np.nonzero(adj[s])[0]:
                if not seen[j]:
                    seen[j] = True
                    dist[j] = d / 4.0
                    nxt.append(int(j))
        frontier = np.array(nxt, dtype=int)
        if len(frontier) == 0:
            break
    return dist


# ------------------------------------------------------------ episode runner
@dataclass
class EpisodeResult:
    metrics: Dict[str, float]
    series: Dict[str, np.ndarray] = field(default_factory=dict)
    decision_log: List[dict] = field(default_factory=list)


def run_episode(topo: Topology, attack: Attack, policy=None, seed: int = 0,
                predictor=None, collect: bool = False, label_mode: bool = False,
                decision_dt: float = 15.0, horizon: int = 30,
                load: float = 1.0) -> EpisodeResult:
    rng = np.random.default_rng(seed + 991)
    W = 12
    act = Act(*(np.zeros(S, dtype=bool) for _ in range(5)))
    comp = np.zeros(S)
    cap_loss = np.zeros(S)
    add_load = np.zeros(S)
    restart_until = np.zeros(S)

    steps = int(T_END / DT)
    keys = ("t", "crit_avail", "crit_avail_cf", "nc_avail", "nc_avail_cf",
            "impact_n", "n_act", "blocked", "attack_load", "util_max",
            "comp_n", "exposed")
    series = {k: np.zeros(steps) for k in keys}
    impact_mat = np.zeros((steps, S), dtype=np.float32)
    impact_cf = np.zeros((steps, S), dtype=np.float32)
    impact_all_mat = np.zeros((steps, S), dtype=np.float32)
    self_deg = np.zeros((steps, S), dtype=np.float32)
    action_mat = np.zeros((steps, S), dtype=np.int8)
    feats = np.zeros((steps, S, N_FEAT), dtype=np.float32)
    labels = np.zeros((steps, S), dtype=np.float32)

    det = np.zeros(S)
    buf = np.zeros((W, S, N_FEAT), dtype=np.float32)
    n_actions = 0
    collateral = 0.0
    decisions: List[dict] = []
    t_end_att = attack.t_start + attack.duration
    prev_impact = np.zeros(S, dtype=bool)

    for i in range(steps):
        t = i * DT
        if attack.t_start <= t < t_end_att:
            ph = t - attack.t_start
            if attack.kind == "flood":
                add_load[:] = 0.0
                add_load[attack.target] = attack.magnitude * 3.4 * topo.cap0[attack.target]
                # the saturated NIC/CPU of the host node also squeezes the
                # services that share it (node-level contention)
                shared = (topo.host @ topo.host[attack.target]) > 1e-6
                cap_loss[shared] = 0.30 * attack.magnitude
            elif attack.kind == "exhaust":
                add_load[:] = 0.0
                cap_loss[attack.target] = np.clip(
                    attack.magnitude * 0.72 * min(1.0, ph / attack.ramp), 0, 0.9)
            else:
                comp[attack.target] = 1.0
                for s in np.nonzero(comp > 0)[0]:
                    if act.revoke[s] or act.isolate[s]:
                        continue
                    for d in np.nonzero(topo.cred[s])[0]:
                        if comp[d] == 0 and not act.revoke[d] and \
                                rng.random() < attack.spread * DT:
                            comp[d] = 1.0
                cap_loss = 0.38 * comp
                add_load = 0.22 * comp * topo.cap0

        if not (attack.t_start <= t < t_end_att):
            add_load[:] = 0.0
            cap_loss[:] = 0.0

        restart_gain = np.where(t < restart_until, 0.62, 0.0)

        # credential-compromise detector: imperfect, delayed observation
        det = np.maximum(det, ((comp > 0) & (rng.random(S) < 0.02)).astype(float))

        if policy is not None and not label_mode and i % int(decision_dt / DT) == 0:
            if attack.t_start - 20 <= t <= t_end_att + 90:
                own, full, util, retry, blocked, served = _eval(
                    topo, act, cap_loss, add_load, comp, load, restart_gain)
                # note: the *ground truth* compromise vector is deliberately
                # not exposed to the policy -- only the detector's flags are
                st = State(t, own, full, util, np.zeros(S), cap_loss.copy(),
                           add_load.copy(),
                           ((full < 0.98) | (util > 0.9)).astype(float),
                           act.copy(), det.copy(),
                           (served / np.maximum(topo.base_load * load, 1e-6)),
                           t_end_att, attack.kind)
                st.window = buf.copy()
                st.pred = (predictor(st.window, topo) if predictor is not None
                           else np.clip(1 - full, 0, 1))
                new = policy.decide(st, topo, predictor)
                if st.pred_avail is not None:
                    decisions.append(dict(t=t, i=i,
                                          pred_c=float(st.pred_avail[0]),
                                          pred_n=float(st.pred_avail[1]),
                                          theta=st.pred_theta[0],
                                          floor=(None if not st.pred_floor
                                                 or st.pred_floor[0] is None
                                                 else float(st.pred_floor[0])),
                                          n_adopted=int(sum(
                                              int(np.asarray(new.get(k, np.zeros(S))).sum())
                                              for k in ACTIONS))))
                rel = new.get("_release")
                if rel is not None and np.any(rel):
                    for k in ACTIONS:
                        setattr(act, k, getattr(act, k) & ~np.asarray(rel, bool))
                    restart_until = np.where(np.asarray(rel, bool), 0.0, restart_until)
                added = np.zeros(S, dtype=bool)
                for k in ACTIONS:
                    nk = np.asarray(new.get(k, np.zeros(S)), dtype=bool) & ~getattr(act, k)
                    if nk.any():
                        n_actions += int(nk.sum())
                        added |= nk
                    setattr(act, k, getattr(act, k) | np.asarray(
                        new.get(k, np.zeros(S)), dtype=bool))
                # a restart re-images the instance and evicts the intruder
                comp[np.asarray(new.get("restart", np.zeros(S)), dtype=bool)] = 0.0
                collateral += float((added & ~prev_impact).sum())
                if act.restart.any():
                    restart_until = np.where(act.restart & (restart_until < t),
                                             t + 120.0, restart_until)

        own, full, util, retry, blocked, served = _eval(
            topo, act, cap_loss, add_load, comp, load, restart_gain)

        if t > t_end_att and act.any().any():
            healthy = np.full(S, np.inf)
            cand = np.nonzero(act.any() & (full > 0.985))[0]
            if len(cand):
                # release the oldest actions first, two services per epoch
                for k in ACTIONS:
                    for s_ in cand[:2]:
                        setattr(act, k, np.where(np.arange(S) == s_,
                                                 False, getattr(act, k)))
                if not act.restart.any():
                    restart_until[:] = 0.0

        cf = Act(*(np.zeros(S, dtype=bool) for _ in range(5)))
        own_cf, full_cf, util_cf, retry_cf, _, served_cf = _eval(
            topo, cf, cap_loss, add_load, comp, load, np.zeros(S))

        acted_any = act.any()
        impact_all = full < 0.95
        # attack-induced impact: services the response deliberately took
        # offline (or throttled) are accounted in the availability metrics
        impact = impact_all & ~acted_any
        self_deg[i] = own < 0.95
        crit = _path_avail(topo, full, crit_only=True)
        nc = _path_avail(topo, full, crit_only=False)
        crit_cf = _path_avail(topo, full_cf)

        series["t"][i] = t
        series["crit_avail"][i] = crit
        series["crit_avail_cf"][i] = crit_cf
        series["nc_avail"][i] = nc
        series["impact_n"][i] = impact.sum()
        series["n_act"][i] = (act.any()).sum()
        series["blocked"][i] = blocked.sum()
        series["attack_load"][i] = add_load.sum()
        series["util_max"][i] = util.max()
        series["comp_n"][i] = comp.sum()
        series["exposed"][i] = ((comp > 0) & ~act.any()).sum()
        impact_mat[i] = impact
        impact_all_mat[i] = impact_all
        impact_cf[i] = full_cf < 0.95
        action_mat[i] = act.any()
        if collect or label_mode or predictor is not None:
            served = topo.base_load * load + add_load + retry
            f = features(topo, own, full, util, served, retry,
                         np.clip(det + 0.5 * (cap_loss > 0.15), 0, 1))
            feats[i] = f
            buf = np.roll(buf, -1, axis=0)
            buf[-1] = f
        if label_mode:
            labels[i] = impact
        prev_impact = impact

    ta = int(attack.t_start / DT)
    tb = min(int((t_end_att + 180) / DT), steps)
    m: Dict[str, float] = {}
    m["impact_peak"] = float(impact_mat[ta:tb].sum(1).max())
    tc = min(int(t_end_att / DT), steps)
    m["impact_mean"] = float(impact_mat[ta:tc].sum(1).mean())
    m["selfdeg_mean"] = float(self_deg[ta:tc].sum(1).mean())
    m["impact_all_mean"] = float(impact_all_mat[ta:tc].sum(1).mean())
    m["impact_mean_cf"] = float(impact_cf[ta:tc].sum(1).mean())
    m["impact_reduction"] = 1.0 - (m["impact_mean"] /
                                   max(m["impact_mean_cf"], 1e-9))
    m["impact_auc"] = float(impact_mat[ta:tb].sum() / max(1, tb - ta))
    m["impact_auc_cf"] = float(impact_cf[ta:tb].sum() / max(1, tb - ta))
    m["crit_success"] = float(series["crit_avail"][ta:tb].mean())
    m["nc_success"] = float(series["nc_avail"][ta:tb].mean())
    m["crit_success_cf"] = float(series["crit_avail_cf"][ta:tb].mean())
    m["crit_success_min"] = float(series["crit_avail"][ta:tb].min())
    m["crit_avail_cf_min"] = float(series["crit_avail_cf"][ta:tc].min())
    m["crit_violation"] = float(series["crit_avail"][ta:tc].min() < 0.99)
    m["defense_sla_breach"] = float((series["crit_avail"][ta:tc].min() < 0.99) and
                                    (series["crit_avail_cf"][ta:tc].min() >= 0.99))
    # added harm: the response made critical availability materially worse
    # than the no-defence counterfactual of the same incident
    m["added_harm"] = float(m["crit_success"] < m["crit_success_cf"] - 0.02)
    m["avail_delta"] = float(m["crit_success"] - m["crit_success_cf"])
    m["actions"] = float(n_actions)
    m["collateral"] = float(collateral)
    m["action_steps"] = float(series["n_act"][ta:tb].sum())
    m["attack_block_ratio"] = float(
        series["blocked"][ta:tb].sum() /
        max(series["attack_load"][ta:tb].sum(), 1e-9))
    m["comp_peak"] = float(comp.sum())

    rec = np.nan
    after = int(t_end_att / DT)
    ok = series["crit_avail"][after:] >= 0.99
    for k in range(len(ok) - 30):
        if ok[k:k + 30].all():
            rec = k * DT
            break
    m["recovery_time"] = float(rec) if np.isfinite(rec) else float(T_END - t_end_att)
    m["avail_loss_action"] = float(np.clip(
        series["crit_avail_cf"][ta:tb] - series["crit_avail"][ta:tb], 0, None).sum())
    m["avail_gain"] = float(np.clip(
        series["crit_avail"][ta:tb] - series["crit_avail_cf"][ta:tb], 0, None).sum())

    if decisions:
        series["decisions"] = np.array(decisions, dtype=object)
    if collect or label_mode:
        series["feat"] = feats
    if label_mode:
        series["labels"] = labels
    series["impact_mat"] = impact_mat
    series["impact_cf"] = impact_cf
    series["self_deg"] = self_deg
    series["action_mat"] = action_mat
    return EpisodeResult(m, series, [])
