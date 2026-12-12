#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gradient check for the hand-written spatio-temporal graph convolution.

The predictor in pace_model.py is implemented from scratch in NumPy, with an
explicit backward pass.  This script verifies that backward pass against central
finite differences of the loss, parameter by parameter.

    python3 test_gradcheck.py            # checks 2 coordinates per tensor
    python3 test_gradcheck.py --thorough # 6 coordinates per tensor

Exit status is 0 when every relative error is below TOL, 1 otherwise, so the
script can be used directly in a submission-reproducibility check.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pace_model as M

TOL = 1e-4
EPS = 1e-6
TENSORS = ("W1", "W2", "W3", "w4", "b1", "b2", "b3", "b4")


def build_case(seed: int = 0, T: int = 3, N: int = 48, F: int = M.N_FEAT,
               B: int = 3):
    rng = np.random.default_rng(seed)
    cfg = M.Config(T=T, h1=6, h2=5, h3=7, epochs=1, batch=B)
    model = M.STGCN(cfg)
    X = rng.normal(size=(B, T, N, F))
    A = M.normalize_adj((rng.random((N, N)) < 0.06).astype(float))
    # fixed standardisation so that loss() is deterministic across perturbations
    model.mu = X.reshape(-1, F).mean(0)
    model.sd = X.reshape(-1, F).std(0) + 1e-6
    Y = (rng.random((B, N)) < 0.3).astype(float)
    return model, X, A, Y


def loss(model, Xn, A, Y):
    p, _ = model._forward(Xn, A)
    return float(-(Y * np.log(p + 1e-9) + (1 - Y) * np.log(1 - p + 1e-9)).mean())


def check(model, Xn, A, Y, coords_per_tensor: int = 2, rng=None):
    out, cache = model._forward(Xn, A)
    grads = model._backward((out - Y) / (Xn.shape[0] * Xn.shape[2]), cache)
    rng = rng or np.random.default_rng(0)
    worst = 0.0
    failed = []
    for name in TENSORS:
        param = model.p[name]
        for _ in range(coords_per_tensor):
            idx = tuple(int(rng.integers(0, d)) for d in param.shape)
            orig = param[idx]
            param[idx] = orig + EPS
            lp = loss(model, Xn, A, Y)
            param[idx] = orig - EPS
            lm = loss(model, Xn, A, Y)
            param[idx] = orig
            num = (lp - lm) / (2 * EPS)
            ana = float(grads[name][idx])
            rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
            worst = max(worst, rel)
            if rel > TOL:
                failed.append((name, idx, num, ana, rel))
    return worst, failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thorough", action="store_true")
    args = ap.parse_args()
    coords = 6 if args.thorough else 2

    model, X, A, Y = build_case()
    Xn = (X - model.mu) / model.sd
    worst, failed = check(model, Xn, A, Y, coords)

    print(f"grad-check: {len(TENSORS)} tensors x {coords} coordinates, "
          f"T={model.T}, N={Xn.shape[2]}, F={Xn.shape[3]}")
    print(f"worst relative error = {worst:.3e} (tolerance {TOL:.0e})")
    for name, idx, num, ana, rel in failed:
        print(f"  FAIL {name}{idx}: numeric={num:+.6e} analytic={ana:+.6e} "
              f"rel={rel:.2e}")
    if failed:
        print("RESULT: FAIL")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
