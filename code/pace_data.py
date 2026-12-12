#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PACE -- dataset construction.

Training data are produced by running the testbed in label-only mode (no
defense): per-service evidence is recorded every second, and the label of a
snapshot is whether the service enters the observed impact set within the next
`horizon` seconds.  Snapshots are taken every `stride` seconds, which decorrelates
neighbouring samples without changing the marginal distribution.

Splits are made by *scenario*, not by sample: a topology/attack combination is
used in exactly one split, so no node, edge or scenario is shared between
training and test.
"""

from __future__ import annotations

import itertools
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

import pace_model as M
import pace_sim as P

T_SNAP = 6          # snapshots fed to the model
SNAP_STRIDE = 2     # seconds between snapshots


@dataclass
class EpisodeData:
    X: np.ndarray          # (M, T_SNAP, S, F)
    Y: np.ndarray          # (M, S)  domain label: impacted at t+H
    adj: np.ndarray
    meta: Dict
    Y2: np.ndarray | None = None   # (M, S)  spill-over label: newly impacted


def episode_arrays(seed: int, topo_seed: int, kind: str, horizon: int = 45,
                   stride: int = 5, scale: float = 1.0,
                   target_util: float = 0.62) -> EpisodeData:
    topo = P.build_topology(topo_seed, target_util=target_util, scale=scale)
    rng = np.random.default_rng(seed)
    atk = P.sample_attack(rng, topo, kind=kind)
    res = P.run_episode(topo, atk, seed=seed, label_mode=True)
    feat = res.series["feat"]           # (T,S,F)
    imp = res.series["impact_mat"]      # (T,S) observed impact domain
    T = feat.shape[0]
    W = T_SNAP * SNAP_STRIDE
    xs, ys, y2s, ts = [], [], [], []
    for t in range(W - 1, T - horizon - 1, stride):
        win = feat[t - W + 1:t + 1:SNAP_STRIDE]        # (T_SNAP, S, F)
        if win.shape[0] != T_SNAP:
            continue
        lab = imp[t + horizon].astype(np.float32)                    # domain
        spill = ((imp[t + 1:t + 1 + horizon].sum(0) > 0) &
                 (imp[t] < 0.5)).astype(np.float32)                  # expansion
        xs.append(win)
        ys.append(lab)
        y2s.append(spill)
        ts.append(t)
    X = np.stack(xs) if xs else np.zeros((0, T_SNAP, P.S, P.N_FEAT), np.float32)
    Y = np.stack(ys) if ys else np.zeros((0, P.S), np.float32)
    Y2 = np.stack(y2s) if y2s else np.zeros((0, P.S), np.float32)
    return EpisodeData(X, Y, M.build_adj(topo),
                       dict(seed=seed, topo_seed=topo_seed, kind=kind,
                            target=atk.target, t_start=atk.t_start,
                            duration=atk.duration, times=np.array(ts)), Y2)


def build_dataset(cfg_list: List[Tuple[int, int, str]], cache: str | None = None,
                  **kw) -> List[EpisodeData]:
    out = []
    for seed, topo_seed, kind in cfg_list:
        ep = episode_arrays(seed, topo_seed, kind, **kw)
        if len(ep.X):
            out.append(ep)
    if cache:
        np.savez_compressed(cache,
                            **{f"X{i}": e.X for i, e in enumerate(out)},
                            **{f"Y{i}": e.Y for i, e in enumerate(out)},
                            **{f"A{i}": e.adj for i, e in enumerate(out)},
                            meta=json.dumps([e.meta for e in out]))
    return out


def stack(eps: List[EpisodeData]) -> Tuple[np.ndarray, np.ndarray]:
    return (np.concatenate([e.X for e in eps], 0),
            np.concatenate([e.Y for e in eps], 0))


def stack2(eps: List[EpisodeData]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (np.concatenate([e.X for e in eps], 0),
            np.concatenate([e.Y for e in eps], 0),
            np.concatenate([e.Y2 for e in eps], 0))


def load_dataset(path: str) -> List[EpisodeData]:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    out = []
    for i, m in enumerate(meta):
        m["times"] = np.array(m["times"])
        out.append(EpisodeData(z[f"X{i}"], z[f"Y{i}"], z[f"A{i}"], m))
    return out


def scenario_grid(prefix: str, n: int, topo_base: int) -> List[Tuple[int, int, str]]:
    """Deterministic scenario list: n episodes spread over the three attack
    classes and n/3 topologies."""
    out = []
    kinds = list(P.ATTACKS)
    for i in range(n):
        out.append((1000 * (topo_base + 1) + i,
                    topo_base * 100 + (i % 3),
                    kinds[i % 3]))
    return out
