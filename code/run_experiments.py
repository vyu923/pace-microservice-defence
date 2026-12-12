#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PACE -- experiment driver.

Stages
------
1. predictor training on three deployments (ST-GCN and two ablations)
2. prediction quality on three *unseen* deployments (domain + spill-over)
3. closed-loop defense: 7 policies x 3 attack classes x 12 paired seeds
4. constraint sensitivity (theta), load sensitivity, unseen-topology check
5. tables + results.json

Run:  python3 run_experiments.py [--quick] [--stage all]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pace_data as D
import pace_decision as DEC
import pace_model as M
import pace_sim as P

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

TRAIN_TOPO = [100, 101, 102]
VAL_TOPO = [103]
TEST_TOPO = [900, 901, 902]

POLICIES = ["none", "A-rule", "E-score", "C-state+bc", "B-forecast",
            "D-pace", "D-emergency"]
LABEL = {"none": "No defense", "A-rule": "A: rule thresholds",
         "E-score": "E: weighted score", "C-state+bc": "C: state + BC",
         "B-forecast": "B: forecast, no BC", "D-pace": "D: PACE",
         "D-emergency": "D$^+$: PACE + emergency"}


# ------------------------------------------------------------------ predictor
class Predictor:
    """Wraps a fitted model for use inside the simulator."""

    def __init__(self, model: M.STGCN, T: int = D.T_SNAP):
        self.model = model
        self.T = T
        self._cache = {}

    def _adj(self, topo):
        k = id(topo)
        if k not in self._cache:
            self._cache[k] = M.build_adj(topo)
        return self._cache[k]

    def __call__(self, win: np.ndarray, topo) -> np.ndarray:
        x = win[::D.SNAP_STRIDE][None].astype(np.float64)
        return self.model.predict(x, self._adj(topo))[0].astype(np.float64)


class StatePredictor:
    """Zero-horizon control: risk = current state (no forecast)."""

    def __call__(self, win, topo):
        err = win[-1, :, 0]
        return np.clip(err, 0, 1).astype(np.float64)


# --------------------------------------------------------------- model train
def _groups(seeds_base: int, topos, n_per_class: int, stride: int = 5):
    groups, meta = [], []
    for ti, tp in enumerate(topos):
        eps = []
        for ci, k in enumerate(P.ATTACKS):
            for j in range(n_per_class):
                seed = seeds_base + 100 * ti + 10 * ci + j
                eps.append(D.episode_arrays(seed, tp, k, stride=stride))
        X, Y, Y2 = D.stack2(eps)
        groups.append((X, Y, eps[0].adj))
        meta.append((tp, eps))
    return groups, meta


MODEL_CFG = {
    "ST-GCN": lambda q, sd: M.Config(model="stgcn", epochs=8 if q else 45,
                                     pos_weight=2.0, lr=3e-3, seed=sd),
    "ST-GCN-static": lambda q, sd: M.Config(model="static", epochs=8 if q else 45,
                                            pos_weight=2.0, lr=3e-3, seed=sd),
    "MLP": lambda q, sd: M.Config(model="mlp", epochs=8 if q else 45,
                                  pos_weight=2.0, lr=3e-3, seed=sd),
}


def train_for_topo(tp: int, quick: bool = False, name: str = "ST-GCN",
                   n_per: int | None = None, seed: int = 0):
    """Train a predictor on historical incidents of one deployment."""
    n_per = n_per or (2 if quick else 4)
    tr, _ = _groups(2000, [tp], n_per)
    va, _ = _groups(3000, [tp], 1)
    mdl = M.STGCN(MODEL_CFG[name](quick, seed))
    mdl.fit_multi(tr, va, verbose=False)
    return mdl


def train_all(quick: bool = False):
    """One predictor per evaluated deployment (+ ablations on the first one)."""
    t0 = time.time()
    models = {}
    for tp in TEST_TOPO:
        models[tp] = {"ST-GCN": train_for_topo(tp, quick, "ST-GCN", seed=0)}
        models[tp]["ST-GCN"].save(os.path.join(RES, f"model_ST-GCN_{tp}.npz"))
        print(f"[train] {tp} ST-GCN ({time.time()-t0:.1f}s)", flush=True)
    base = TEST_TOPO[0]
    for name in ("ST-GCN-static", "MLP"):
        models[base][name] = train_for_topo(base, quick, name, seed=1)
        models[base][name].save(os.path.join(RES, f"model_{name}_{base}.npz"))
        print(f"[train] {base} {name} ({time.time()-t0:.1f}s)", flush=True)
    return models


def transfer_study(models, quick: bool = False):
    """Train on one deployment, test on the others (out-of-distribution)."""
    out = {}
    n = 1 if quick else 2
    base = TEST_TOPO[0]
    mdl = models[base]["ST-GCN"]
    for tp in TEST_TOPO[1:]:
        for kind in P.ATTACKS:
            for j in range(n):
                ep = D.episode_arrays(8100 + 10 * j, tp, kind, stride=5)
                p = mdl.predict(ep.X, ep.adj)
                out.setdefault(f"{base}->{tp}|{kind}", []).append(
                    M.metrics(p, ep.Y, thr=getattr(mdl, "thr", 0.5))["ap"])
    return {k: float(np.mean(v)) for k, v in out.items()}


# ------------------------------------------------------------ prediction eval
def eval_predictions(models, quick: bool = False):
    n = 1 if quick else 3
    out = defaultdict(list)
    lead = defaultdict(list)
    for tp in TEST_TOPO:
        for ci, kind in enumerate(P.ATTACKS):
            for j in range(n):
                seed = 7000 + 100 * ci + j
                ep = D.episode_arrays(seed, tp, kind, stride=5)
                for name, mdl in models[tp].items():
                    p = mdl.predict(ep.X, ep.adj)
                    m1 = M.metrics(p, ep.Y, thr=getattr(mdl, 'thr', 0.5))
                    m2 = M.metrics(p, ep.Y2, thr=getattr(mdl, 'thr', 0.5))
                    m2["recall"] = m2["recall"]  # spill-over recall
                    for k, v in m1.items():
                        out[(name, kind, "domain")].append((k, v))
                    out[(name, kind, "spill")].append(("recall", m2["recall"]))
                    out[(name, kind, "spill")].append(("f1", m2["f1"]))
                # lead time of the ST-GCN (steps before a service is hit)
                pred = models[tp]["ST-GCN"].predict(ep.X, ep.adj)
                T = ep.meta["times"]
                k_hit = np.argmax(ep.Y > 0.5, axis=0)  # first future hit
                for s in range(P.S):
                    t_hit = np.nonzero(ep.Y[:, s] > 0.5)[0]
                    if len(t_hit) == 0:
                        continue
                    early = np.nonzero(pred[:t_hit[0], s] >= 0.5)[0]
                    if len(early):
                        lead[kind].append((t_hit[0] - early[0]) * 5.0)
    return out, lead


# --------------------------------------------------------------- defense runs
def _paired_attacks(topo, kind, seed):
    rng = np.random.default_rng(seed * 7919 + zlib.crc32(kind.encode()) % 1000)
    return P.sample_attack(rng, topo, kind)


def defense_suite(models, quick: bool = False, n_seed: int | None = None,
                  policies=None, topo_ids=None, thetas=None,
                  loads=None, tag: str = "main"):
    n_seed = n_seed or (2 if quick else 10)
    policies = policies or POLICIES
    topo_ids = topo_ids or TEST_TOPO
    loads = loads or [1.0]
    rows = []
    for tp in topo_ids:
        topo = P.build_topology(tp)
        pred = Predictor(models[tp]["ST-GCN"])
        for kind in P.ATTACKS:
            for si in range(n_seed):
                seed = 11 * si + 3
                atk = _paired_attacks(topo, kind, seed)
                for pol_name in policies:
                    for load in loads:
                        th = (thetas or [DEC.THETA_C])[0]
                        if pol_name == "none":
                            pol = None
                        else:
                            pol = DEC.POLICIES[pol_name]()
                            if hasattr(pol, "theta_c"):
                                pol.theta_c = th
                        t0 = time.time()
                        r = P.run_episode(topo, atk, policy=pol, seed=seed,
                                          predictor=pred, load=load)
                        mm = dict(r.metrics)
                        mm.update(dict(policy=pol_name, kind=kind, seed=seed,
                                       topo=tp, load=load, theta=th,
                                       wall=time.time() - t0, tag=tag))
                        rows.append(mm)
    return rows


def ablation_suite(models, quick: bool = False):
    rows = []
    n = 2 if quick else 8
    for tp in TEST_TOPO[:1]:
        topo = P.build_topology(tp)
        mset = models[tp] if isinstance(models.get(tp), dict) else models
        for kind in P.ATTACKS:
            for si in range(n):
                seed = 11 * si + 3
                atk = _paired_attacks(topo, kind, seed)
                for th in (0.975, 0.99, 0.995):
                    for pol_name in ("D-pace", "C-state+bc"):
                        pol = DEC.POLICIES[pol_name]()
                        pol.theta_c = th
                        r = P.run_episode(topo, atk, policy=pol, seed=seed,
                                          predictor=Predictor(mset["ST-GCN"]))
                        mm = dict(r.metrics)
                        mm.update(dict(policy=pol_name, kind=kind, seed=seed,
                                       topo=tp, theta=th, tag="theta"))
                        rows.append(mm)
                # forecast quality ablation: state-only risk inside PACE
                for pname, pobj in (("D-state-risk", StatePredictor()),
                                    ("D-static-forecast", Predictor(mset["ST-GCN-static"])),
                                    ("D-mlp-forecast", Predictor(mset["MLP"]))):
                    pol = DEC.POLICIES["D-pace"]()
                    r = P.run_episode(topo, atk, policy=pol, seed=seed,
                                      predictor=pobj)
                    mm = dict(r.metrics)
                    mm.update(dict(policy=pname, kind=kind, seed=seed,
                                   topo=tp, theta=DEC.THETA_C, tag="forecast"))
                    rows.append(mm)
    return rows


# -------------------------------------------------------------------- summary
def summarise(rows, keys=("policy", "kind")):
    agg = defaultdict(list)
    for r in rows:
        agg[(r["policy"], r["kind"])].append(r)
    out = []
    for (pol, kind), rs in sorted(agg.items()):
        d = dict(policy=pol, kind=kind, n=len(rs))
        for m in ("impact_auc", "impact_mean", "impact_mean_cf",
                  "impact_reduction", "crit_success", "crit_success_cf",
                  "actions", "collateral", "attack_block_ratio",
                  "recovery_time", "action_steps", "comp_peak", "avail_gain",
                  "defense_sla_breach", "crit_violation", "avail_loss_action"):
            v = np.array([r[m] for r in rs], dtype=float)
            d[m] = float(v.mean())
            d[m + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        out.append(d)
    return out


def paired_tests(rows, ref="D-emergency"):
    by = defaultdict(dict)
    for r in rows:
        by[(r["kind"], r["seed"])][r["policy"]] = r
    tests = {}
    for metric in ("impact_auc", "crit_success", "collateral"):
        for other in POLICIES:
            if other == ref:
                continue
            a, b = [], []
            for k, d in by.items():
                if ref in d and other in d:
                    a.append(d[ref][metric])
                    b.append(d[other][metric])
            if len(a) < 8:
                continue
            a, b = np.array(a), np.array(b)
            try:
                from scipy.stats import wilcoxon
                stat, p = wilcoxon(a, b)
            except Exception:
                stat, p = float("nan"), float("nan")
            delta = float(a.mean() - b.mean())
            rel = delta / max(abs(b.mean()), 1e-9)
            tests[f"{metric}|{ref}|{other}"] = dict(
                n=len(a), mean_ref=float(a.mean()), mean_other=float(b.mean()),
                delta=delta, rel=rel, stat=float(stat), p=float(p))
    return tests


def write_tables(summary, tests, pred_rows, path):
    lines = []
    lines.append("# Results tables (auto-generated)\n")
    pol_order = POLICIES
    for kind in P.ATTACKS:
        lines.append(f"\n## Attack class: {kind}\n")
        lines.append("| Policy | impact domain (mean) | critical avail. | "
                     "actions | collateral | recovery (s) |")
        lines.append("|---|---|---|---|---|---|")
        for pol in pol_order:
            rs = [s for s in summary if s["policy"] == pol and s["kind"] == kind]
            if not rs:
                continue
            s = rs[0]
            lines.append(f"| {LABEL.get(pol, pol)} | {s['impact_auc']:.2f} | "
                         f"{s['crit_success']:.4f} | {s['actions']:.1f} | "
                         f"{s['collateral']:.1f} | {s['recovery_time']:.0f} |")
    lines.append("\n## Paired tests (Wilcoxon signed-rank, D^+ vs baseline)\n")
    lines.append("| metric | baseline | mean(D+) | mean(base) | delta | rel | p |")
    lines.append("|---|---|---|---|---|---|---|")
    for k, t in tests.items():
        metric, ref, other = k.split("|")
        lines.append(f"| {metric} | {other} | {t['mean_ref']:.4f} | "
                     f"{t['mean_other']:.4f} | {t['delta']:+.4f} | "
                     f"{t['rel']*100:+.1f}% | {t['p']:.2e} |")
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stage", default="all")
    args = ap.parse_args()

    t0 = time.time()
    models = train_all(quick=args.quick)
    pred_rows, lead = eval_predictions(models, quick=args.quick)
    transfer = transfer_study(models, quick=args.quick)

    rows = defense_suite(models, quick=args.quick, tag="main")
    print(f"[main] {len(rows)} episodes ({time.time()-t0:.0f}s)", flush=True)
    abl = ablation_suite(models, quick=args.quick)
    print(f"[ablation] {len(abl)} episodes ({time.time()-t0:.0f}s)", flush=True)

    # load sensitivity + unseen topology
    load_rows = defense_suite(models, quick=args.quick, n_seed=2 if args.quick else 6,
                              policies=["none", "A-rule", "C-state+bc", "D-pace"],
                              loads=[0.85, 1.0, 1.15], tag="load")
    gen_rows = defense_suite(models, quick=args.quick, n_seed=2 if args.quick else 6,
                             policies=["none", "A-rule", "E-score",
                                       "C-state+bc", "B-forecast", "D-pace"],
                             topo_ids=[901, 902], tag="gen")
    print(f"[extra] {len(load_rows)+len(gen_rows)} episodes "
          f"({time.time()-t0:.0f}s)", flush=True)

    summary = summarise(rows)
    tests = paired_tests(rows)
    summary_abl = summarise(abl)
    summary_load = summarise(load_rows) if load_rows else []
    summary_gen = summarise(gen_rows) if gen_rows else []

    # prediction summary
    pred_sum = defaultdict(dict)
    for (name, kind, task), vals in pred_rows.items():
        for k, v in vals:
            pred_sum[(name, kind, task)].setdefault(k, []).append(v)
    pred_out = {f"{a}|{b}|{c}": {k: float(np.mean(v)) for k, v in d.items()}
                for (a, b, c), d in pred_sum.items()}
    lead_out = {k: dict(mean_lead=float(np.mean(v)), n=len(v))
                for k, v in lead.items() if v}

    res = dict(summary=summary, tests=tests, ablation=summary_abl,
               load=summary_load, gen=summary_gen, prediction=pred_out,
               raw_load=load_rows, raw_gen=gen_rows,
               lead_time=lead_out, transfer=transfer, raw=rows, raw_ablation=abl,
               config=dict(train_topo=TRAIN_TOPO, val_topo=VAL_TOPO,
                           test_topo=TEST_TOPO, theta=DEC.THETA_C,
                           policies=POLICIES))
    with open(os.path.join(RES, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    write_tables(summary, tests, pred_out, os.path.join(RES, "tables.md"))
    print(f"[done] {time.time()-t0:.0f}s -> results/results.json", flush=True)


if __name__ == "__main__":
    main()
