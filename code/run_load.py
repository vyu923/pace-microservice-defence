import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pace_model as M
import run_experiments as R

RES = R.RES
models = {}
for tp in R.TEST_TOPO:
    models[tp] = {"ST-GCN": M.STGCN.load(os.path.join(RES, f"model_ST-GCN_{tp}.npz"),
                                         M.Config(model="stgcn"))}
t0 = time.time()
rows = R.defense_suite(models, n_seed=6,
                       policies=["none", "A-rule", "C-state+bc", "D-pace"],
                       topo_ids=[R.TEST_TOPO[0]],
                       loads=[0.85, 1.0, 1.15], tag="load")
with open(os.path.join(RES, "results.json")) as f:
    d = json.load(f)
d["raw_load"] = rows
with open(os.path.join(RES, "results.json"), "w") as f:
    json.dump(d, f, indent=1)
print(f"load rows {len(rows)} in {time.time()-t0:.0f}s")
