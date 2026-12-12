#!/usr/bin/env python3
"""Draw sensitivity: replay the headline comparison on independent incident draws.

The incident for (deployment, class, seed) is drawn from a seeded RNG; shifting
the seed offset gives an independent draw of the same 90-incident suite.  This
script reports, per draw, the three quantities the paper's first claim rests on.
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pace_model as M, pace_decision as DEC, pace_sim as P, run_experiments as R

RES = R.RES
POLS = ["none", "B-forecast", "C-state+bc", "D-pace", "D-emergency"]
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--draws", type=int, default=5, help="independent incident draws")
_args, _ = _ap.parse_known_args()
DRAWS = list(range(_args.draws))

models = {}
for tp in R.TEST_TOPO:
    models[tp] = {"ST-GCN": M.STGCN.load(os.path.join(RES, f"model_ST-GCN_{tp}.npz"),
                                         M.Config(model="stgcn"))}
out = {}
for off in DRAWS:
    t0 = time.time()
    rows = []
    for tp in R.TEST_TOPO:
        topo = P.build_topology(tp)
        pred = R.Predictor(models[tp]["ST-GCN"])
        for kind in P.ATTACKS:
            for si in range(10):
                seed = 11 * si + 3 + 1000 * off
                rng = np.random.default_rng(seed * 7919 + __import__("zlib").crc32(kind.encode()) % 1000)
                atk = P.sample_attack(rng, topo, kind)
                for pol in POLS:
                    p = None if pol == "none" else DEC.POLICIES[pol]()
                    r = P.run_episode(topo, atk, policy=p, seed=seed, predictor=pred)
                    m = dict(r.metrics); m.update(policy=pol, kind=kind, seed=seed, topo=tp)
                    rows.append(m)
    ref = {(r["topo"], r["kind"], r["seed"]): r for r in rows if r["policy"] == "none"}
    cell = {}
    for pol in POLS:
        for kind in P.ATTACKS + ("all",):
            sel = [r for r in rows if r["policy"] == pol and (kind == "all" or r["kind"] == kind)]
            red, dA, harm = [], [], []
            for r in sel:
                b = ref.get((r["topo"], r["kind"], r["seed"]))
                if not b: continue
                red.append(1 - r["impact_mean"] / max(b["impact_mean"], 1e-9))
                dA.append(r["crit_success"] - b["crit_success"])
                harm.append(1.0 if r["crit_success"] < b["crit_success"] - 0.02 else 0.0)
            cell[f"{pol}|{kind}"] = dict(red=float(np.mean(red)), dA=float(np.mean(dA)),
                                         harm=float(np.mean(harm)))
    out[off] = cell
    print(f"draw {off}: {len(rows)} episodes in {time.time()-t0:.0f}s", flush=True)

json.dump(out, open(os.path.join(RES, f"draw_sensitivity_{len(DRAWS)}.json"), "w"), indent=1)
print("\n=== floods: containment / dA / harm, per draw ===")
for off in DRAWS:
    c = out[off]
    line = "  draw %d: " % off
    for pol in ("B-forecast", "C-state+bc", "D-pace", "D-emergency"):
        v = c[f"{pol}|flood"]
        line += f"{pol.split('-')[0]}: {100*v['red']:+5.1f}% {100*v['dA']:+5.1f}pp {100*v['harm']:4.1f}% | "
    print(line)
