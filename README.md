# PACE — business-continuity constrained response for microservice defence

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25140173.svg)](https://doi.org/10.5281/zenodo.25140173)

Reproduction package for the manuscript

> *Business-Continuity Constraints in Closed-Loop Microservice Defence:
> A Reproducible Simulation Study of What Helps and What Does Not*

Everything in this repository is deterministic: the incident draws are seeded by
a stable digest of the attack class, so re-running any script reproduces the
numbers reported in the paper bit for bit.

## Requirements

Python 3.9 or newer, plus `numpy`, `scipy` and `matplotlib`.
No GPU, no network access, under 1 GB of memory.

```
pip install -r requirements.txt
```

## Quick check (about 3 minutes)

```
cd code
python3 run_mini.py --minutes 2 --deployments 900
```

Prints a policy-by-attack table and a surrogate-audit summary. If `D PACE` shows
a higher `A_crit` than `no defence`, the pipeline is working.

## Full reproduction (about 20 minutes on a laptop CPU)

```
cd code
python3 run_experiments.py     # writes results/results.json
python3 analysis.py            # writes results/summary.json and tables.md
python3 make_figures.py        # writes the six figures to figures/
```

`run_experiments.py` retrains the predictors and takes roughly 20 minutes.
If the saved models in `results/model_ST-GCN_*.npz` are present, the scripts
that only evaluate (`run_mini.py`, `e3_credit.py`, `e4_calibration.py`,
`e5_cost.py`) load them instead of retraining.

## Validation experiments (Sections 6.2, 6.8, 7.3–7.5)

```
cd code
python3 draw_sensitivity.py --draws 15          # 15 independent incident draws (about 45 min)
python3 e4_calibration.py --seeds 10            # conservative admission (about 1 min)
python3 e5_cost.py --scales 0.5 1.0 1.5         # action-cost sensitivity (about 8 min)
python3 e3_credit.py --seeds 10 --gammas 0 20 50 --mask strict   # credit term (about 2 min)
python3 run_mini.py --minutes 40 --decision-dt 15 --out ../results/dt15   # decision epoch sweep (Section 7.2)
python3 run_mini.py --minutes 40 --decision-dt 30 --out ../results/dt30
python3 run_mini.py --minutes 40 --decision-dt 60 --out ../results/dt60
python3 aggregate_e1.py ../results/dt15 ../results/dt30 ../results/dt60
```

Each writes a JSON file under `results/` and prints its own verdict table.
The decision thresholds used for these four experiments are recorded in the
manuscript's validation record; they were fixed before the runs.

## Gradients

The spatio-temporal graph predictor is written from scratch in NumPy. Its
analytic gradients are checked against finite differences:

```
cd code
python3 test_gradcheck.py      # prints RESULT: PASS
```

## Layout

```
code/        simulator, policies, predictor, experiment drivers, figure scripts
results/     released models and every JSON produced by the experiments
figures/     the six figures as PNG
```

## Licence

Code is released under the MIT licence (see `LICENSE`).
Data, results and figures are released under CC BY 4.0.
