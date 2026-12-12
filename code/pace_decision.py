#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PACE -- defense decision layer.

A policy sees only what an operations team can see at decision time: per-service
success probability and utilisation, the credential-anomaly detector's flags,
the currently active actions, and -- for forecast-based policies -- the predicted
impact probability of every service.

Constraint (business continuity)
-------------------------------
Two availability floors are enforced *on the predicted post-action state*:
critical business paths theta_c = 0.99 and non-critical paths theta_n = 0.95.
When the attack has already pushed a tier below its floor, the floor is relaxed
to "no worse than the predicted no-action state", otherwise no admissible action
would exist and the controller would freeze.

Objective
--------
Residual forecast risk, weighted by business importance, plus the weighted
availability cost of the actions:  J = sum w_s r_s (1-mit_s) + lam sum w_s c_s.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from pace_sim import (AVAIL_COST, EFF_CAP, EFF_LOAD, S, Act, State, Topology)

THETA_C = 0.99
THETA_N = 0.95
LAMBDA = 0.60
RISK_FLOOR = 0.30
MAX_CONCURRENT = 6
ISOLATE_FULL_MAX = 0.50   # mask: isolation only for services already failing badly
CALIBRATION_KAPPA = 1.0   # E4: <1 makes the surrogate conservative (shrinks predicted survival)
ACT_NAMES = ("ratelimit", "degrade", "revoke", "restart", "isolate")


# --------------------------------------------------------------- action model
def _mit_cost(add: Dict[str, np.ndarray], ch=None):
    mit_l = np.zeros(S)
    mit_c = np.zeros(S)
    cost = np.zeros(S)
    for k in ACT_NAMES:
        v = add.get(k)
        if v is None:
            continue
        mit_l = np.where(v, 1 - (1 - mit_l) * (1 - EFF_LOAD[k]), mit_l)
        mit_c = np.where(v, 1 - (1 - mit_c) * (1 - EFF_CAP[k]), mit_c)
        cost = np.where(v, 1 - (1 - cost) * (1 - AVAIL_COST[k]), cost)
    if ch is not None:
        # how much of the action's efficacy applies given what the service is
        # actually short of: attack load, or capacity.  A rate limit does not
        # repair a memory leak, whatever its nominal efficacy.
        pi_load, pi_cap = ch
        mit_l = mit_l * pi_load
        mit_c = mit_c * pi_cap
    return mit_l, mit_c, cost


def channel(st: State):
    """Attribution of a service's distress to attack load versus lost
    capacity, from the observed request rate relative to nominal."""
    rr = np.clip(getattr(st, "rate_ratio", np.ones(S)), 0, 4)
    pi_load = np.clip((rr - 1.0) / 0.5, 0, 1)
    pi_cap = 1.0 - pi_load
    return pi_load, pi_cap


def _avail(topo: Topology, own: np.ndarray, risk: np.ndarray,
           add: Dict[str, np.ndarray], ch=None):
    """Predicted (critical, non-critical) business availability."""
    mit_l, mit_c, cost = _mit_cost(add, ch)
    mit = 1 - (1 - mit_l) * (1 - mit_c)
    # the forecast risk *is* the degradation estimate: with no action the
    # survival is 1 - risk (which equals the observed success when no forecast
    # is used), and an action removes mit of that risk at cost c
    surv = (1 - risk * (1 - mit)) * (1 - cost) * CALIBRATION_KAPPA
    iso = add.get("isolate")
    if iso is not None:
        surv = np.where(iso, 1e-6, surv)
    loga = np.log(np.clip(surv, 1e-6, 1.0))
    pl = np.array([loga[p].sum() for p in topo.paths])
    w = topo.path_rate.astype(np.float64)
    wc, wn = w * topo.path_crit, w * (~topo.path_crit)
    Ac = float(np.exp((wc * pl).sum() / max(wc.sum(), 1e-9)))
    An = float(np.exp((wn * pl).sum() / max(wn.sum(), 1e-9)))
    return Ac, An


def objective(topo: Topology, risk: np.ndarray, add: Dict[str, np.ndarray],
              w: np.ndarray, ch=None) -> float:
    """Expected business loss after the action.

    A service's post-action survival is (1 - residual forecast risk) times
    (1 - availability cost).  Formatting the objective as expected *loss*
    rather than as "risk removed minus cost" is what stops the greedy from
    isolating nodes that are already down: there is nothing left to save there,
    but there is an availability price to pay.
    """
    mit_l, mit_c, cost = _mit_cost(add, ch)
    mit = 1 - (1 - mit_l) * (1 - mit_c)
    # calibration (E4) deliberately does NOT scale the objective: it is a
    # statement about the availability *test*, not about the loss ranking
    surv = (1 - risk * (1 - mit)) * (1 - cost)
    iso = add.get("isolate")
    if iso is not None:
        surv = np.where(iso, 0.0, surv)
    return float((w * (1.0 - surv)).sum())


def applicability(st: State) -> Dict[str, np.ndarray]:
    """Which action is plausible given the observed signature.  This is the
    playbook an analyst would apply: rate limits for load, restarts for
    capacity decay, credential revocation for intrusions."""
    u = st.util
    det = getattr(st, "det", np.zeros(S))
    return {
        "ratelimit": u > 0.85,
        "degrade": (u > 0.75) | (st.full < 0.90),
        "restart": (u > 0.70) | (det > 0.5),
        "revoke": det > 0.5,
        # isolation is admitted only for a credential-flagged service that is
        # already failing badly: taking down a service that is still serving is
        # a decision operators are reluctant to delegate (see Sec. 7.4)
        "isolate": (det > 0.5) & (st.full < ISOLATE_FULL_MAX),
    }


def containment_credit(topo, st, add, rate: float = 0.003,
                       horizon: float = 60.0) -> float:
    """Business-weighted expected infections avoided by an action set.

    Uses only what the controller may observe: the credential-detector flags
    (`st.det`) and the credential graph.  A contained node is assumed to stop
    infecting its credential neighbours for `horizon` seconds at `rate` per
    neighbour-second.  This is the term Section 7.3 says the per-service
    surrogate is missing; E3 adds it and measures what changes.
    """
    det = getattr(st, "det", np.zeros(S))
    contained = np.zeros(S, dtype=bool)
    for k in ("revoke", "isolate"):
        v = add.get(k)
        if v is not None:
            contained |= np.asarray(v, dtype=bool)
    nodes = contained & (np.asarray(det) > 0.5)
    if not nodes.any():
        return 0.0
    deg = topo.cred.sum(1) * rate * horizon          # expected infections per node
    w = topo.crit_w.astype(np.float64) + 0.02
    mean_w = float(w.mean())
    return float((deg[nodes] * mean_w).sum())


def _as_add(merged: Dict[str, np.ndarray], base: Act) -> Dict[str, np.ndarray]:
    return {k: merged[k] & ~getattr(base, k) for k in merged}


def _current(st: State) -> Dict[str, np.ndarray]:
    return {k: getattr(st.act, k) for k in ACT_NAMES}


def observed_risk(st: State) -> np.ndarray:
    """Attack-attributable self-degradation.

    The observed success includes the availability cost of the actions already
    in force; dividing that cost out prevents the controller from treating its
    own side effects as attack damage and 'rescuing' the same service forever.
    """
    _, _, cost = _mit_cost(_current(st))
    own = np.clip(st.own, 0, 1)
    return np.clip(1.0 - own / np.clip(1.0 - cost, 1e-3, 1.0), 0, 1)


def _count(merged) -> int:
    return int(np.any([merged[k] for k in ACT_NAMES], axis=0).sum())


# --------------------------------------------------------------------- greedy
def greedy_select(topo: Topology, st: State, risk: np.ndarray,
                  constraint: bool = True, theta_c: float = THETA_C,
                  theta_n: float = THETA_N, max_new: int = 2,
                  risk_floor: float = RISK_FLOOR,
                  cap: int = MAX_CONCURRENT,
                  credit_gamma: float = 0.0, credit_rate: float = 0.003):
    w = topo.crit_w.astype(np.float64) + 0.02
    cur = {k: getattr(st.act, k).copy() for k in ACT_NAMES}
    zero = {k: np.zeros(S, bool) for k in ACT_NAMES}
    ch = channel(st)
    # availability is predicted from what is *observed*; the forecast only
    # re-ranks candidates and may pre-empt.  Mixing the two makes the
    # availability estimate as unreliable as the forecast itself.
    risk_a = observed_risk(st)

    A0c, A0n = _avail(topo, st.own, risk_a, zero, ch)
    # Availability budget: while the estate is healthy the floor is absolute;
    # once the attack has pushed it below the floor, the response may still
    # spend at most DELTA of the remaining availability -- a budget, not a
    # free hand.  A pure "do not make it worse" rule is vacuous in practice,
    # because any incident drives the predicted availability below the floor
    # and every action then looks admissible.
    DELTA = 0.03
    fc = (theta_c if A0c >= theta_c else max(A0c - DELTA, 1e-6)) if constraint else -1.0
    fn = (theta_n if A0n >= theta_n else max(A0n - DELTA, 1e-6)) if constraint else -1.0

    cand = [int(s) for s in np.argsort(-risk * w)[:16] if risk[s] > risk_floor]
    app = applicability(st)
    chosen = {k: np.zeros(S, bool) for k in ACT_NAMES}
    # release an action once the service it protects has recovered: holding a
    # rate limit on a healthy service is pure availability loss
    release = np.zeros(S, bool)
    for k in ACT_NAMES:
        cand_rel = cur[k] & (risk < 0.15)
        if np.any(cand_rel):
            cur[k] &= ~cand_rel
            release |= cand_rel
    n_new, n_cur = 0, _count(cur)
    for _ in range(max_new):
        best, best_pair = objective(topo, risk, _as_add(cur, st.act), w, ch), None
        for s in cand:
            if any(cur[k][s] or chosen[k][s] for k in ACT_NAMES):
                continue
            for k in ACT_NAMES:
                if not app[k][s]:
                    continue
                trial = {kk: v.copy() for kk, v in chosen.items()}
                trial[k][s] = True
                merged = {kk: cur[kk] | trial[kk] for kk in ACT_NAMES}
                if _count(merged) > cap:
                    continue
                add = _as_add(merged, st.act)
                J = objective(topo, risk, add, w, ch)
                if credit_gamma:
                    J -= credit_gamma * containment_credit(
                        topo, st, add, rate=credit_rate)
                if not (J < best - 2e-3):
                    continue
                if constraint:
                    Ac, An = _avail(topo, st.own, risk_a, add, ch)
                    if Ac < fc or An < fn:
                        continue
                best, best_pair = J, (k, s)
        if best_pair is None:
            break
        k, s = best_pair
        chosen[k][s] = True
        cur[k][s] = True
        n_new += 1
        n_cur += 1
    # audit hook: the prediction the controller acted on (P0-3)
    try:
        add_final = {k: (cur[k] | chosen[k]) & ~getattr(st.act, k) for k in ACT_NAMES}
        st.pred_avail = _avail(topo, st.own, risk, add_final, ch)
        st.pred_theta = (theta_c, theta_n) if constraint else (None, None)
        st.pred_floor = (fc, fn) if constraint else (None, None)
    except Exception:
        st.pred_avail = (float("nan"), float("nan"))
        st.pred_theta = (None, None)

    if np.any(release):
        chosen["_release"] = release
    return chosen


# ------------------------------------------------------------------- policies
class RulePolicy:
    """A: static thresholds on the current state (textbook playbook)."""
    name = "A-rule"

    def decide(self, st: State, topo: Topology, predictor=None):
        out = {k: np.zeros(S, bool) for k in ACT_NAMES}
        for s in np.argsort(st.full)[:2]:
            if st.full[s] < 0.60 and st.det[s] > 0.5:
                out["isolate"][s] = True
            elif st.full[s] < 0.95 and st.util[s] > 0.85:
                out["ratelimit"][s] = True
            elif st.full[s] < 0.95:
                out["degrade"][s] = True
        return out


class ScorePolicy:
    """E: weighted severity score, top-k above a threshold, no constraint."""
    name = "E-score"

    def decide(self, st: State, topo: Topology, predictor=None):
        out = {k: np.zeros(S, bool) for k in ACT_NAMES}
        sev = np.clip(1 - st.full, 0, 1)
        score = 2.2 * st.alert + 1.4 * sev + 0.5 * np.clip(st.util, 0, 3) / 3 \
            + 0.3 * topo.call.sum(0) / 12 + 1.2 * st.det - 0.30
        for s in np.argsort(-score)[:MAX_CONCURRENT]:
            if score[s] < 1.0:
                continue
            if st.det[s] > 0.5 and st.full[s] < 0.6:
                out["isolate"][s] = True
            elif st.util[s] > 1.0:
                out["ratelimit"][s] = True
            elif st.det[s] > 0.5:
                out["revoke"][s] = True
            elif st.own[s] < 0.75:
                out["restart"][s] = True
            else:
                out["degrade"][s] = True
        return out


class ForecastPolicy:
    """B / D: forecast-driven greedy containment; constraint optional."""

    credit_gamma: float = 0.0
    credit_rate: float = 0.003

    def __init__(self, constraint: bool, name: str, theta_c: float = THETA_C,
                 theta_n: float = THETA_N, max_new: int = 1,
                 risk_floor: float = RISK_FLOOR, credit_gamma: float = 0.0):
        self.constraint = constraint
        self.name = name
        self.theta_c = theta_c
        self.theta_n = theta_n
        self.max_new = max_new
        self.risk_floor = risk_floor

    def _risk(self, st):
        """Forecast where it is confident, observed self-degradation
        otherwise: a controller must not ignore a service that is failing
        right now merely because the forecast is under-confident."""
        cur = observed_risk(st)
        if st.pred is None:
            return cur
        pred = np.clip(np.asarray(st.pred, float), 0, 1)
        # the forecast may only *pre-empt*: a service that is not degrading now
        # is a candidate only if the forecast is confident, and the resulting
        # risk never falls below the observed one
        pred = np.where(pred >= 0.5, pred, 0.0)
        return np.clip(np.maximum(pred, cur), 0, 1)

    def decide(self, st: State, topo: Topology, predictor=None):
        return greedy_select(topo, st, self._risk(st),
                             constraint=self.constraint, theta_c=self.theta_c,
                             theta_n=self.theta_n, max_new=self.max_new,
                             risk_floor=self.risk_floor,
                             credit_gamma=self.credit_gamma)


class StatePolicy(ForecastPolicy):
    """C: same optimiser, but the risk input is the current state."""

    def __init__(self, name: str = "C-state+bc", **kw):
        super().__init__(True, name, **kw)

    def _risk(self, st):
        # only a service that is degrading *itself* can be helped by an action;
        # a caller that fails because its dependency failed cannot
        return observed_risk(st)


class EmergencyPolicy(ForecastPolicy):
    """D+: PACE with the two-mode switch.  If no action is admissible, fall
    back to the action that best preserves predicted availability while still
    removing risk (containment without a feasibility guarantee)."""

    def decide(self, st: State, topo: Topology, predictor=None):
        risk = self._risk(st)
        act = greedy_select(topo, st, risk, constraint=True,
                            theta_c=self.theta_c, theta_n=self.theta_n,
                            max_new=self.max_new, risk_floor=self.risk_floor)
        if any(v.any() for v in act.values()):
            return act
        ch = channel(st)
        A0c, A0n = _avail(topo, st.own, risk,
                          {k: np.zeros(S, bool) for k in ACT_NAMES}, ch)
        best, best_act = 0.01, None
        cur = {k: getattr(st.act, k).copy() for k in ACT_NAMES}
        app = applicability(st)
        w = topo.crit_w + 0.02
        for s in [int(x) for x in np.argsort(-risk * w)[:10]
                  if risk[x] > self.risk_floor]:
            for k in ("revoke", "restart", "ratelimit", "degrade"):
                if not app[k][s] or cur[k][s]:
                    continue
                merged = {kk: cur[kk].copy() for kk in ACT_NAMES}
                merged[k][s] = True
                add = _as_add(merged, st.act)
                Ac, An = _avail(topo, st.own, risk, add, ch)
                gain = (Ac + An) - (A0c + A0n)
                if gain > best:
                    best, best_act = gain, {kk: np.zeros(S, bool)
                                            for kk in ACT_NAMES}
                    best_act[k][s] = True
        return best_act if best_act is not None else act


POLICIES = {
    "A-rule": lambda: RulePolicy(),
    "B-forecast": lambda: ForecastPolicy(False, "B-forecast"),
    "C-state+bc": lambda: StatePolicy(),
    "D-pace": lambda: ForecastPolicy(True, "D-pace"),
    "D-emergency": lambda: EmergencyPolicy(True, "D-emergency"),
    "E-score": lambda: ScorePolicy(),
}
