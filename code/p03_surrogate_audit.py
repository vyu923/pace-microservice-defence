#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P0-3 -- audit of the post-action availability surrogate.

Question the audit answers: when the controller admits an action set because
its surrogate says "predicted availability stays above the floor", how often is
that prediction wrong in the simulator?

Method
------
For every decision epoch we record
  * what the surrogate predicted for the action set the policy actually adopted
    (critical and non-critical availability, `st.pred_avail`),
  * what the simulator then measured, at t + DELTA1 and t + DELTA2.

From those pairs we report, per attack class and overall:
  MAE, RMSE, bias (predicted - realised);
  false-safe rate: among epochs that adopted actions with predicted critical
  availability above the floor, the fraction whose realised availability fell
  below it;
  coverage: the fraction of such epochs that did meet the floor.

Usage
-----
    python3 p03_surrogate_audit.py            # full run (~5 min)
    python3 p03_surrogate_audit.py --quick    # 1 deployment, 3 seeds
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pace_decision as DEC
import pace_model as M
import pace_sim as P

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
DELTAS = (15, 45)
THETA_C, THETA_N = 0.99, 0.95
POLICIES = ("C-state+bc", "D-pace", "D-emergency")


def audit_episode(topo, atk, policy_name, seed, model, adj):
    class Pred:
        def __call__(self, win, topo_):
            return model.predict(win[::2][None], adj)[0]

    pol = DEC.POLICIES[policy_name]()
    res = P.run_episode(topo, atk, policy=pol, seed=seed, predictor=Pred())
    dec = res.series.get("decisions")
    if dec is None:
        return []
    ac = res.series["crit_avail"]
    an = res.series["nc_avail"]
    out = []
    for d in dec:
        i = d["i"]
        rec = dict(policy=policy_name, seed=seed, kind=atk.kind, t=d["t"],
                   pred_c=d["pred_c"], pred_n=d["pred_n"], theta=d["theta"],
                   floor=d.get("floor"), adopted=d["n_adopted"])
        for dt in DELTAS:
            j = min(i + dt, len(ac) - 1)
            rec[f"real_c_{dt}"] = float(ac[j])
            rec[f"real_n_{dt}"] = float(an[j])
        out.append(rec)
    return out


def stats(rows):
    if not rows:
        return {}
    out = {}
    for dt in DELTAS:
        pc = np.array([r["pred_c"] for r in rows])
        rc = np.array([r[f"real_c_{dt}"] for r in rows])
        pn = np.array([r["pred_n"] for r in rows])
        rn = np.array([r[f"real_n_{dt}"] for r in rows])
        err = pc - rc
        adm = np.array([r["adopted"] > 0 for r in rows])
        floors = np.array([np.nan if r.get("floor") is None else r["floor"]
                           for r in rows], dtype=float)
        # the admission test in force at the epoch: absolute floor while the
        # estate is healthy, otherwise the explicit availability budget
        eff = np.where(np.isnan(floors), THETA_C, floors)
        above = adm & (pc >= eff - 1e-9)
        false_safe = float(np.mean(rc[above] < eff[above])) if above.any() else float("nan")
        out[f"mae_crit_{dt}"] = float(np.mean(np.abs(err)))
        out[f"rmse_crit_{dt}"] = float(np.sqrt(np.mean(err ** 2)))
        out[f"bias_crit_{dt}"] = float(np.mean(err))
        out[f"mae_nc_{dt}"] = float(np.mean(np.abs(pn - rn)))
        out[f"false_safe_{dt}"] = false_safe
        out[f"coverage_{dt}"] = float(np.mean(rc[above] >= eff[above])) if above.any() else float("nan")
        out[f"n_admitted_{dt}"] = int(above.sum())
        out[f"nominal_{dt}"] = int(np.sum(adm & (pc >= THETA_C - 1e-9)))
    out["n_decisions"] = len(rows)
    out["n_with_actions"] = int(sum(r["adopted"] > 0 for r in rows))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    topo_ids = [900] if args.quick else [900, 901, 902]
    seeds = range(3) if args.quick else range(10)
    rows = []
    for tp in topo_ids:
        topo = P.build_topology(tp)
        model = M.STGCN.load(os.path.join(RES, f"model_ST-GCN_{tp}.npz"),
                             M.Config(model="stgcn"))
        adj = M.build_adj(topo)
        for kind in P.ATTACKS:
            for si in seeds:
                seed = 11 * si + 3
                rng = np.random.default_rng(seed * 7919 + zlib.crc32(kind.encode()) % 1000)
                atk = P.sample_attack(rng, topo, kind)
                for pol in POLICIES:
                    rows.extend(audit_episode(topo, atk, pol, seed, model, adj))
        print(f"  deployment {tp}: cumulative records {len(rows)}", flush=True)

    out = {"per_class": {}, "overall": stats(rows), "rows": rows,
           "config": dict(topo=topo_ids, seeds=len(list(seeds)),
                          policies=list(POLICIES), deltas=list(DELTAS))}
    for kind in P.ATTACKS:
        out["per_class"][kind] = stats([r for r in rows if r["kind"] == kind])
    for pol in POLICIES:
        out["per_class"][f"__policy__{pol}"] = stats([r for r in rows if r["policy"] == pol])

    suffix = "_quick" if args.quick else ""
    path = os.path.join(RES, f"p03_surrogate_audit{suffix}.json")
    with open(path, "w") as f:
        json.dump({k: v for k, v in out.items() if k != "rows"}, f, indent=1)
    np.save(os.path.join(RES, f"p03_rows{suffix}.npy"), np.array(rows, dtype=object))

    def show(tag, d, dt=15):
        if not d or f"mae_crit_{dt}" not in d:
            return
        print(f"{tag:22s} n={d['n_decisions']:4d} act={d['n_with_actions']:4d} | "
              f"MAE_c {d[f'mae_crit_{dt}']:.4f} RMSE {d[f'rmse_crit_{dt}']:.4f} "
              f"bias {d[f'bias_crit_{dt}']:+.4f} | false-safe {100*d[f'false_safe_{dt}']:5.1f}% "
              f"(n={d[f'n_admitted_{dt}']}) | cov {100*d[f'coverage_{dt}']:5.1f}% "
              f"| nominal {d[f'nominal_{dt}']}")

    print("\n=== surrogate audit (delta = 15 s unless noted) ===")
    show("overall", out["overall"])
    for kind in P.ATTACKS:
        show(kind, out["per_class"][kind])
    for pol in POLICIES:
        show(pol, out["per_class"][f"__policy__{pol}"])
    print()
    show("overall @45s", out["overall"], dt=45)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
