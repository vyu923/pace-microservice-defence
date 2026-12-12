#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E5 -- does the paper's conclusion survive a different action-cost matrix?

Design (chosen by the author, not by the tool):
  * perturbation : every entry of AVAIL_COST multiplied by a common factor
                   (0.5 and 1.5 around the released 1.0)
  * metric       : the paired difference in mean critical availability between
                   D (forecast + constraint) and B (forecast, no constraint),
                   per incident; the hypothesis holds if that difference stays
                   positive across cost scales
  * scale        : three deployments x ten seeds x three attack classes

The tool only runs the matrix and prints the numbers; the verdict is the
author's to write.

    python3 e5_cost.py --scales 0.5 1.0 1.5
    python3 e5_cost.py --scales 0.5 --seeds 10          # one scale at a time
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pace_decision as DEC
import pace_model as M
import pace_sim as P
import run_mini as R

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
BASE_COST = dict(P.AVAIL_COST)
POLICIES = ["none", "B-forecast", "C-state+bc", "D-pace"]


def set_cost_scale(scale: float) -> None:
    """Mutate the shared dict in place so both the simulator and the decision
    module see the same numbers."""
    for k, v in BASE_COST.items():
        P.AVAIL_COST[k] = v * scale
        DEC.AVAIL_COST[k] = v * scale


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", type=float, nargs="*", default=[0.5, 1.0, 1.5])
    ap.add_argument("--deployments", type=int, nargs="*", default=[900, 901, 902])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(RES, "e5_cost.json"))
    args = ap.parse_args()

    models = {}
    for tp in args.deployments:
        models[tp] = R.train_or_load(tp, retrain=False)

    rows = []
    t0 = time.time()
    for scale in args.scales:
        set_cost_scale(scale)
        for tp in args.deployments:
            topo = P.build_topology(tp)
            pred = R.Pred(models[tp], M.build_adj(topo))
            for kind in P.ATTACKS:
                for si in range(args.seeds):
                    seed = 11 * si + 3
                    atk = R.paired_incidents(topo, kind, seed)
                    for pol in POLICIES:
                        p = None if pol == "none" else DEC.POLICIES[pol]()
                        r = P.run_episode(topo, atk, policy=p, seed=seed,
                                          predictor=pred)
                        m = dict(r.metrics)
                        m.update(scale=scale, topo=tp, kind=kind, seed=seed,
                                 policy=pol)
                        rows.append(m)
            print(f"  scale {scale:.1f} deployment {tp} done "
                  f"({time.time()-t0:.0f}s)", flush=True)
    set_cost_scale(1.0)

    # paired D-B difference per incident
    key = lambda r: (r["scale"], r["topo"], r["kind"], r["seed"])
    by = {}
    for r in rows:
        by.setdefault(key(r), {})[r["policy"]] = r

    out = {}
    for scale in args.scales:
        pairs = [(d["D-pace"], d["B-forecast"]) for k, d in by.items()
                 if k[0] == scale and "D-pace" in d and "B-forecast" in d]
        if not pairs:
            continue
        diffs = np.array([a["crit_success"] - b["crit_success"] for a, b in pairs])
        out[f"{scale:.2f}"] = dict(
            n=len(pairs),
            d_minus_b_mean=float(diffs.mean()),
            d_minus_b_min=float(diffs.min()),
            d_minus_b_max=float(diffs.max()),
            frac_positive=float(np.mean(diffs > 0)),
            frac_negative=float(np.mean(diffs < 0)),
            frac_tie=float(np.mean(diffs == 0)),
            D_crit=float(np.mean([a["crit_success"] for a, _ in pairs])),
            B_crit=float(np.mean([b["crit_success"] for _, b in pairs])),
            D_impact=float(np.mean([a["impact_mean"] for a, _ in pairs])),
            B_impact=float(np.mean([b["impact_mean"] for _, b in pairs])),
        )

    print(f"\n{'cost x':>7s} {'n':>4s} {'D-B mean':>9s} {'[min,max]':>18s} "
          f"{'>0':>6s} {'=0':>6s} {'<0':>6s} {'D':>7s} {'B':>7s} {'D imp':>7s}")
    for k, v in out.items():
        print(f"{k:>7s} {v['n']:4d} {v['d_minus_b_mean']:+9.4f} "
              f"[{v['d_minus_b_min']:+.3f},{v['d_minus_b_max']:+.3f}] "
              f"{100*v['frac_positive']:5.1f}% {100*v['frac_tie']:5.1f}% "
              f"{100*v['frac_negative']:5.1f}% {v['D_crit']:7.3f} {v['B_crit']:7.3f} "
              f"{v['D_impact']:7.2f}")

    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out} in {time.time()-t0:.0f}s")
    print("\n判定权在你：按预注册的规则（D-B 可用性差是否保持为正）逐行判断，"
          "把结论写进 author_round1/实验记录.md。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
