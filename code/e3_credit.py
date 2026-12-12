#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E3 -- does crediting avoided infections change what the constraint does?

Section 7.3 claims the surrogate is myopic because it prices an action only by
what happens to the acted-on service.  E3 tests that claim directly: it adds an
explicit "expected infections avoided" term to the objective (computed from
observable evidence only: credential-detector flags + the credential graph) and
measures the effect on lateral-movement containment and on floods.

    python3 e3_credit.py --deployment 901 --seeds 10
    python3 e3_credit.py --gammas 0 0.5 1.0 2.0 --seeds 10

Output: results/e3_credit.json and a table on stdout.
Supports H3 if gamma > 0 closes most of the gap to the severity heuristic on
lateral movement without hurting availability on floods.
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deployment", type=int, default=901)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--gammas", type=float, nargs="*", default=[0.0, 1.0])
    ap.add_argument("--no-constraint", action="store_true",
                    help="drop the availability constraint (diagnostic: localises the veto)")
    ap.add_argument("--mask", choices=["strict", "relaxed"], default="strict",
                    help="strict: isolation only for services with success < 0.5; "
                         "relaxed: any detector-flagged service")
    ap.add_argument("--out", default=None,
                    help="default: results/e3_credit_<mask>[_noconstraint].json")
    args = ap.parse_args()

    if args.out is None:
        tag = args.mask + ("_noconstraint" if args.no_constraint else "")
        args.out = os.path.join(RES, f"e3_credit_{tag}.json")
    DEC.ISOLATE_FULL_MAX = 0.50 if args.mask == "strict" else 0.999
    print(f"isolation mask: {args.mask} (ISOLATE_FULL_MAX={DEC.ISOLATE_FULL_MAX})")
    t0 = time.time()
    topo = P.build_topology(args.deployment)
    adj = M.build_adj(topo)
    model = R.train_or_load(args.deployment, retrain=False)
    pred = R.Pred(model, adj)

    rows = []
    for gamma in args.gammas:
        for kind in P.ATTACKS:
            for si in range(args.seeds):
                seed = 11 * si + 3
                atk = R.paired_incidents(topo, kind, seed)
                pol = DEC.POLICIES["D-pace"]()
                pol.credit_gamma = gamma
                if args.no_constraint:
                    pol.constraint = False
                r = P.run_episode(topo, atk, policy=pol, seed=seed, predictor=pred)
                m = dict(r.metrics)
                m.update(gamma=gamma, kind=kind, seed=seed)
                rows.append(m)
        print(f"  gamma={gamma:4.1f} done ({time.time()-t0:.0f}s)", flush=True)

    # reference: no defence, and the aggressive severity heuristic
    ref, heur = [], []
    for kind in P.ATTACKS:
        for si in range(args.seeds):
            seed = 11 * si + 3
            atk = R.paired_incidents(topo, kind, seed)
            ref.append(dict(kind=kind, seed=seed,
                            **P.run_episode(topo, atk, seed=seed).metrics))
            heur.append(dict(kind=kind, seed=seed,
                             **P.run_episode(topo, atk, policy=DEC.POLICIES["E-score"](),
                                             seed=seed, predictor=pred).metrics))

    def agg(rs, kind):
        sel = [r for r in rs if r["kind"] == kind]
        return (float(np.mean([r["impact_mean"] for r in sel])),
                float(np.mean([r["crit_success"] for r in sel])),
                float(np.mean([r["actions"] for r in sel])))

    base = {k: agg(ref, k) for k in P.ATTACKS}
    print(f"\n{'config':16s} {'lateral impact':>14s} {'red.':>7s} {'A_crit':>8s} "
          f"{'flood impact':>13s} {'A_crit':>8s} {'actions':>8s}")
    print(f"{'no defence':16s} {base['lateral'][0]:14.2f} {'—':>7s} {base['lateral'][1]:8.3f} "
          f"{base['flood'][0]:13.2f} {base['flood'][1]:8.3f} {'0.0':>8s}")
    h = agg(heur, "lateral")
    hf = agg(heur, "flood")
    print(f"{'E heuristic':16s} {h[0]:14.2f} "
          f"{100*(1-h[0]/max(base['lateral'][0],1e-9)):6.1f}% {h[1]:8.3f} "
          f"{hf[0]:13.2f} {hf[1]:8.3f} {h[2]:8.1f}")
    for gamma in args.gammas:
        l = agg([r for r in rows if r["gamma"] == gamma], "lateral")
        f = agg([r for r in rows if r["gamma"] == gamma], "flood")
        red = 100 * (1 - l[0] / max(base["lateral"][0], 1e-9))
        print(f"{'D gamma=%.1f' % gamma:16s} {l[0]:14.2f} {red:6.1f}% {l[1]:8.3f} "
              f"{f[0]:13.2f} {f[1]:8.3f} {l[2]:8.1f}")

    json.dump(dict(rows=rows, baseline=base), open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out} in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
