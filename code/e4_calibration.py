#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E4 -- can calibration trade false-safe admissions for action coverage?

Section 6.8 reports a 46.1% false-safe rate: in that share of admitted action
sets the realised availability fell below the floor the surrogate had just
certified.  E4 makes the surrogate conservative by a factor kappa < 1 (it
shrinks the predicted post-action survival, so the admission test becomes
stricter) and measures what that buys and what it costs:

    false-safe   should fall
    coverage     should fall (more actions rejected)
    impact       should rise slightly (less containment)

The calibration applies only to the availability test, not to the loss
ranking -- see pace_decision.objective.

    python3 e4_calibration.py --seeds 10 --kappas 1.0 0.97 0.95 0.90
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
THETA = DEC.THETA_C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deployment", type=int, default=900)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--kappas", type=float, nargs="*", default=[1.0, 0.97, 0.95, 0.90])
    ap.add_argument("--policy", default="D-pace")
    ap.add_argument("--out", default=os.path.join(RES, "e4_calibration.json"))
    args = ap.parse_args()

    topo = P.build_topology(args.deployment)
    adj = M.build_adj(topo)
    model = R.train_or_load(args.deployment, retrain=False)
    pred = R.Pred(model, adj)

    rows = []
    t0 = time.time()
    for kappa in args.kappas:
        DEC.CALIBRATION_KAPPA = kappa
        for kind in P.ATTACKS:
            for si in range(args.seeds):
                seed = 11 * si + 3
                atk = R.paired_incidents(topo, kind, seed)
                pol = DEC.POLICIES[args.policy]()
                r = P.run_episode(topo, atk, policy=pol, seed=seed, predictor=pred)
                ac = r.series["crit_avail"]
                dec = r.series.get("decisions")
                if dec is None:
                    dec = []
                for d in dec:
                    j = min(d["i"] + 15, len(ac) - 1)
                    floor = d.get("floor")
                    eff = THETA if floor is None else float(floor)
                    rows.append(dict(kappa=kappa, kind=kind, seed=seed,
                                     adopted=d["n_adopted"], pred=d["pred_c"],
                                     real=float(ac[j]), eff=eff))
                m = dict(r.metrics)
                m.update(kappa=kappa, kind=kind, seed=seed)
                rows.append(dict(**{k: v for k, v in m.items() if k in
                                    ("impact_mean", "crit_success", "actions")},
                                 kappa=kappa, kind=kind, seed=seed, episode=1))
        print(f"  kappa={kappa:.2f} done ({time.time()-t0:.0f}s)", flush=True)

    DEC.CALIBRATION_KAPPA = 1.0

    dec_rows = [r for r in rows if "pred" in r]
    ep_rows = [r for r in rows if r.get("episode")]

    def stats(kappa):
        d = [r for r in dec_rows if r["kappa"] == kappa and r["adopted"] > 0]
        e = [r for r in ep_rows if r["kappa"] == kappa]
        if not d:
            return None
        pred = np.array([r["pred"] for r in d]); real = np.array([r["real"] for r in d])
        eff = np.array([r["eff"] for r in d])
        adm = pred >= eff - 1e-9
        fs = float(np.mean(real[adm] < eff[adm])) if adm.any() else float("nan")
        cov = float(np.mean(real[adm] >= eff[adm])) if adm.any() else float("nan")
        return dict(n_action_decisions=len(d), n_admitted=int(adm.sum()),
                    false_safe=fs, coverage=cov,
                    impact=float(np.mean([r["impact_mean"] for r in e])),
                    crit=float(np.mean([r["crit_success"] for r in e])),
                    actions=float(np.mean([r["actions"] for r in e])))

    out = {f"{k:.2f}": stats(k) for k in args.kappas}
    print(f"\n{'kappa':>6s} {'action dec':>11s} {'admitted':>9s} {'false-safe':>11s} "
          f"{'coverage':>9s} {'impact':>7s} {'A_crit':>7s} {'actions':>8s}")
    for k, v in out.items():
        if v:
            print(f"{k:>6s} {v['n_action_decisions']:11d} {v['n_admitted']:9d} "
                  f"{100*v['false_safe']:10.1f}% {100*v['coverage']:8.1f}% "
                  f"{v['impact']:7.2f} {v['crit']:7.3f} {v['actions']:8.1f}")

    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out} in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
