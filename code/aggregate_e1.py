#!/usr/bin/env python3
"""Aggregate several run_mini outputs into the E1 table (forecast value vs cadence).

    python3 run_mini.py --minutes 12 --deployment 900 ... --out results/e1_dt15
    python3 aggregate_e1.py results/e1_dt15 results/e1_dt30 results/e1_dt60
"""
import json, sys, re, os
import numpy as np

def load(path):
    with open(path if path.endswith(".json") else path + "_summary.json") as f:
        return json.load(f)

rows = []
for p in sys.argv[1:]:
    d = load(p)
    cfg = d.get("config", {})
    t = d["table"]
    def get(pol, kind, key):
        v = t.get(f"{pol}|{kind}")
        return np.nan if v is None else v[key]
    rows.append(dict(label=os.path.basename(p.rstrip("/")),
                     dt=cfg.get("decision_dt", np.nan),
                     n=cfg.get("seeds", 0),
                     D=get("D-pace", "all", "reduction"),
                     C=get("C-state+bc", "all", "reduction"),
                     Df=get("D-pace", "flood", "reduction"),
                     Cf=get("C-state+bc", "flood", "reduction"),
                     Dl=get("D-pace", "lateral", "reduction"),
                     Cl=get("C-state+bc", "lateral", "reduction"),
                     fs=d["audit"]["false_safe"]))

print(f"{'run':18s} {'dt':>4s} {'seeds':>5s} {'D−C all':>9s} {'D−C flood':>10s} "
      f"{'D−C lateral':>12s} {'false-safe':>11s}")
for r in rows:
    print(f"{r['label']:18s} {r['dt']:4.0f} {r['n']:5d} "
          f"{100*(r['D']-r['C']):+9.1f} {100*(r['Df']-r['Cf']):+10.1f} "
          f"{100*(r['Dl']-r['Cl']):+12.1f} {100*r['fs']:10.1f}%")
