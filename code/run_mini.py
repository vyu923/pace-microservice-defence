#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_mini.py -- a scaled-down, self-contained version of the paper's experiment.

Why this exists
---------------
The full study is 630 episodes plus ablations and needs roughly 20 minutes of
CPU.  This script reproduces the *same comparison* with fewer seeds, so that it
can be run end-to-end on an ordinary laptop (no GPU, no cluster, no network) and
inspected by hand.

What it does
------------
1. Trains (or loads) one impact-domain predictor per deployment.
2. Replays the same incidents under four policies: no defence, B (forecast, no
   constraint), C (current state + constraint), D (PACE).
3. Prints the headline table, writes JSON/CSV/markdown and one figure.
4. Repeats the P0-3 surrogate audit so the admission test's reliability is
   checked on your machine, not taken on trust.

Usage
-----
    python3 run_mini.py                 # default: ~6-10 min on a laptop CPU
    python3 run_mini.py --minutes 20    # spend a bigger budget (more seeds)
    python3 run_mini.py --deployments 900   # one deployment only
    python3 run_mini.py --no-train      # reuse results/model_ST-GCN_<id>.npz

Everything is pure numpy + matplotlib; no network access is required.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pace_decision as DEC
import pace_data as DAT
import pace_model as M
import pace_sim as P

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

POLICIES = ["none", "B-forecast", "C-state+bc", "D-pace"]
LABEL = {"none": "no defence", "B-forecast": "B forecast, no constraint",
         "C-state+bc": "C state + constraint", "D-pace": "D PACE"}
THETA_C = DEC.THETA_C


# --------------------------------------------------------------------- helpers
def train_or_load(topo_id: int, retrain: bool = False, epochs: int = 45):
    path = os.path.join(RES, f"model_ST-GCN_{topo_id}.npz")
    if os.path.exists(path) and not retrain:
        print(f"  loading predictor for deployment {topo_id} from {os.path.basename(path)}")
        return M.STGCN.load(path, M.Config(model="stgcn"))
    print(f"  training predictor for deployment {topo_id} ({epochs} epochs, ~1 min)")
    groups = []
    for ci, kind in enumerate(P.ATTACKS):
        eps = [DAT.episode_arrays(2000 + 10 * ci + j, topo_id, kind, stride=5)
               for j in range(4)]
        X, Y, _ = DAT.stack2(eps)
        groups.append((X, Y, eps[0].adj))
    val = []
    for ci, kind in enumerate(P.ATTACKS):
        eps = [DAT.episode_arrays(3000 + ci, topo_id, kind, stride=5)]
        X, Y, _ = DAT.stack2(eps)
        val.append((X, Y, eps[0].adj))
    mdl = M.STGCN(M.Config(model="stgcn", epochs=epochs, pos_weight=2.0,
                           lr=3e-3, seed=0))
    mdl.fit_multi(groups, val, verbose=False)
    mdl.save(path)
    return mdl


class Pred:
    def __init__(self, model, adj):
        self.model, self.adj = model, adj

    def __call__(self, win, topo):
        return self.model.predict(win[::2][None], self.adj)[0]


def paired_incidents(topo, kind, seed):
    rng = np.random.default_rng(seed * 7919 + zlib.crc32(kind.encode()) % 1000)
    return P.sample_attack(rng, topo, kind)


# ------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=25.0,
                    help="wall-clock budget; the paper's 10 seeds per cell need "
                         "about 15-20 min on a laptop CPU")
    ap.add_argument("--deployments", type=int, nargs="*", default=[900, 901, 902])
    ap.add_argument("--decision-dt", type=float, default=15.0,
                    help="decision epoch in seconds (paper: 15; E1 tests 30 and 60)")
    ap.add_argument("--retrain", action="store_true",
                    help="retrain the predictor even if a saved model exists "
                         "(default: load the released model)")
    ap.add_argument("--out", default=os.path.join(RES, "mini"))
    args = ap.parse_args()

    t0 = time.time()
    print("PACE mini-experiment")
    print(f"  deployments : {args.deployments}")
    print(f"  budget      : {args.minutes:.0f} min")
    print(f"  policies    : {', '.join(POLICIES)}")

    rows, audit = [], []
    per_episode = 1.0                      # seconds, refined after the first case
    seeds_done = 0

    for tp in args.deployments:
        topo = P.build_topology(tp)
        adj = M.build_adj(topo)
        model = train_or_load(tp, retrain=args.retrain)
        pred = Pred(model, adj)

        # how many seeds still fit the budget?
        spent = time.time() - t0
        remaining = max(0.0, args.minutes * 60 - spent)
        seeds_left = max(1, min(10, int(remaining / (per_episode * 3 * len(POLICIES)))))

        for kind in P.ATTACKS:
            for si in range(seeds_left):
                seed = 11 * si + 3
                atk = paired_incidents(topo, kind, seed)
                for pol_name in POLICIES:
                    t1 = time.time()
                    pol = None if pol_name == "none" else DEC.POLICIES[pol_name]()
                    r = P.run_episode(topo, atk, policy=pol, seed=seed,
                                      predictor=pred, decision_dt=args.decision_dt)
                    m = dict(r.metrics)
                    m.update(dict(policy=pol_name, kind=kind, seed=seed, topo=tp))
                    rows.append(m)
                    per_episode = 0.7 * per_episode + 0.3 * (time.time() - t1)
                    # surrogate audit, from the same episode
                    dec = r.series.get("decisions")
                    if dec is not None:
                        ac = r.series["crit_avail"]
                        for d in dec:
                            j = min(d["i"] + 15, len(ac) - 1)
                            audit.append(dict(policy=pol_name, kind=kind,
                                              pred=d["pred_c"], real=float(ac[j]),
                                              floor=(None if d.get("floor") is None
                                                     else float(d["floor"])),
                                              adopted=d["n_adopted"]))
                seeds_done = max(seeds_done, si + 1)
            print(f"  {tp} {kind:8s}: {seeds_done} seeds x {len(POLICIES)} policies "
                  f"({time.time()-t0:.0f}s elapsed)", flush=True)

    # ------------------------------------------------------------- aggregate
    ref = {(r["topo"], r["kind"], r["seed"]): r for r in rows if r["policy"] == "none"}
    table = {}
    for pol in POLICIES:
        for kind in list(P.ATTACKS) + ["all"]:
            sel = [r for r in rows if r["policy"] == pol
                   and (kind == "all" or r["kind"] == kind)]
            if not sel:
                continue
            red, dA, harm = [], [], []
            for r in sel:
                b = ref.get((r["topo"], r["kind"], r["seed"]))
                if b is None:
                    continue
                red.append(1 - r["impact_mean"] / max(b["impact_mean"], 1e-9))
                dA.append(r["crit_success"] - b["crit_success"])
                harm.append(1.0 if r["crit_success"] < b["crit_success"] - 0.02 else 0.0)
            table[f"{pol}|{kind}"] = dict(
                n=len(sel),
                impact=float(np.mean([r["impact_mean"] for r in sel])),
                reduction=float(np.mean(red)) if red else float("nan"),
                crit=float(np.mean([r["crit_success"] for r in sel])),
                dA=float(np.mean(dA)) if dA else float("nan"),
                harm=float(np.mean(harm)) if harm else float("nan"),
                actions=float(np.mean([r["actions"] for r in sel])),
            )

    # ------------------------------------------------------------- audit stats
    acts = [a for a in audit if a["adopted"] > 0]
    def fs(sel):
        if not sel:
            return float("nan"), 0
        eff = np.array([THETA_C if s["floor"] is None else s["floor"] for s in sel])
        pred = np.array([s["pred"] for s in sel])
        real = np.array([s["real"] for s in sel])
        m = pred >= eff - 1e-9
        return (float(np.mean(real[m] < eff[m])) if m.any() else float("nan")), int(m.sum())
    fs_all, n_all = fs(acts)
    fs_kind = {k: fs([a for a in acts if a["kind"] == k]) for k in P.ATTACKS}

    # ------------------------------------------------------------------ output
    def fmt(v, p=3):
        return "—" if v != v else f"{v:.{p}f}"

    lines = []
    lines.append("| policy | class | n | impact | reduction | A_crit | dA | harm | actions |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for pol in POLICIES:
        for kind in list(P.ATTACKS) + ["all"]:
            d = table.get(f"{pol}|{kind}")
            if not d:
                continue
            lines.append(f"| {LABEL[pol]} | {kind} | {d['n']} | {d['impact']:.2f} | "
                         f"{100*d['reduction']:+.1f}% | {d['crit']:.3f} | "
                         f"{100*d['dA']:+.1f} pp | {100*d['harm']:.1f}% | {d['actions']:.1f} |")
    table_md = "\n".join(lines)

    summary = dict(table=table, audit=dict(false_safe=fs_all, n_admitted=n_all,
                                           per_class={k: v[0] for k, v in fs_kind.items()}),
                   config=dict(deployments=args.deployments, seeds=seeds_done,
                               policies=POLICIES, decision_dt=args.decision_dt,
                               seconds=time.time() - t0))
    with open(args.out + "_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(args.out + "_table.md", "w") as f:
        f.write("# Mini-experiment results\n\n" + table_md + "\n")

    print("\n" + table_md)
    if seeds_done < 10:
        print(f"\nNOTE: {seeds_done} seeds per cell (the paper uses 10 x 3 deployments). "
              "With this few, a single incident can move a cell by several services; "
              "read the signs, not the second decimal.")
    print(f"\nsurrogate audit: {n_all} admitted action epochs, "
          f"false-safe rate {100*fs_all:.1f}%")
    for k, (v, n) in fs_kind.items():
        print(f"  {k:8s} false-safe {100*v:5.1f}%  (n={n})")
    print(f"\nwrote {args.out}_summary.json and {args.out}_table.md "
          f"in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
