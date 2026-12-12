#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PACE -- impact-domain predictor.

Spatio-temporal graph convolution implemented from scratch in NumPy (forward and
backward passes), so that the whole artifact runs with numpy/scipy only.

Model (ST-GCN):
    H_t = ReLU(A_hat X_t W1 + b1)           shared spatial encoder
    G_t = A_hat H_t W2 + b2                 t = 1..T  (T snapshots)
    Z   = [G_1 ; ... ; G_T]                 (N, T*h2)
    p   = sigmoid(MLP(Z))                   per-service impact probability

Variants produced by the same code: `model="mlp"` removes the graph (A_hat = I)
and `model="static"` uses a single snapshot (T = 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

N_FEAT = 16


# ------------------------------------------------------------------ utilities
def normalize_adj(adj: np.ndarray) -> np.ndarray:
    a = (adj > 0).astype(np.float64)
    a = a + np.eye(a.shape[0])
    d = a.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-9))
    return (a * dinv[:, None]) * dinv[None, :]


def build_adj(topo, relations=("call", "cred", "reach")) -> np.ndarray:
    a = np.zeros((topo.n, topo.n))
    if "call" in relations:
        a = np.maximum(a, topo.call)
        a = np.maximum(a, topo.call.T)
    if "cred" in relations:
        a = np.maximum(a, topo.cred)
        a = np.maximum(a, topo.cred.T)
    if "reach" in relations:
        a = np.maximum(a, topo.reach)
    return normalize_adj(a)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


# ---------------------------------------------------------------------- model
@dataclass
class Config:
    T: int = 6
    h1: int = 32
    h2: int = 32
    h3: int = 64
    lr: float = 3e-3
    wd: float = 2e-4
    epochs: int = 45
    batch: int = 32
    steps_per_epoch: int = 40
    pos_weight: float = 1.0
    model: str = "stgcn"          # stgcn | mlp | static
    seed: int = 0


class STGCN:
    def __init__(self, cfg: Config, n_feat: int = N_FEAT):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        f, h1, h2, h3 = n_feat, cfg.h1, cfg.h2, cfg.h3
        T = cfg.T if cfg.model != "static" else 1
        self.T = T
        self.p = {
            "W1": rng.normal(0, np.sqrt(2.0 / f), (f, h1)),
            "b1": np.zeros(h1),
            "W2": rng.normal(0, np.sqrt(2.0 / h1), (h1, h2)),
            "b2": np.zeros(h2),
            "W3": rng.normal(0, np.sqrt(2.0 / (T * h2)), (T * h2, h3)),
            "b3": np.zeros(h3),
            "w4": rng.normal(0, np.sqrt(1.0 / h3), h3),
            "b4": np.zeros(1),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0
        self.mu = None
        self.sd = None

    # ------------------------------------------------------------- forward
    def _forward(self, X, A):
        """X: (B,T,N,F) or (B,N,F). Returns p (B,N), cache."""
        p = self.p
        if X.ndim == 3:
            X = X[:, None, :, :]
        if self.cfg.model == "static" and X.shape[1] > 1:
            X = X[:, -1:, :, :]        # zero-horizon control: latest snapshot only
        B, T, N, F = X.shape
        h2 = p["W2"].shape[1]
        Xf = X.transpose(0, 1, 3, 2).reshape(B * T, F, N)          # (BT,F,N)
        pre1 = (np.einsum("fi,bfn->bni", p["W1"], Xf) + p["b1"]).reshape(
            B, T, N, -1)                                            # (B,T,N,h1)
        H = np.maximum(pre1, 0.0)
        AH = np.einsum("ij,btjf->btif", A, H)                       # (B,T,N,h1)
        pre2 = np.einsum("btnf,fi->btni", AH, p["W2"]) + p["b2"]    # (B,T,N,h2)
        G = pre2
        Z = G.transpose(0, 2, 1, 3).reshape(B, N, T * h2)
        pre3 = Z @ p["W3"] + p["b3"]                               # (B,N,h3)
        L = np.maximum(pre3, 0.0)
        logit = L @ p["w4"] + p["b4"][0]
        out = sigmoid(logit)
        cache = dict(Xf=Xf, A=A, pre1=pre1, H=H, AH=AH, pre2=pre2, Z=Z,
                     pre3=pre3, L=L, B=B, T=T, N=N)
        return out, cache

    def _backward(self, dlogit, cache):
        p = self.p
        G = {}
        B, T, N = cache["B"], cache["T"], cache["N"]
        L, Z = cache["L"], cache["Z"]
        h1, h2 = p["W2"].shape
        G["w4"] = np.einsum("bnh,bn->h", L, dlogit)
        G["b4"] = np.array([dlogit.sum()])
        dpre3 = (dlogit[:, :, None] * p["w4"][None, None, :]) * (cache["pre3"] > 0)
        G["W3"] = np.einsum("bnf,bnh->fh", Z, dpre3)
        G["b3"] = dpre3.sum((0, 1))
        dZ = dpre3 @ p["W3"].T                                     # (B,N,T*h2)
        dZt = dZ.reshape(B, N, T, h2).transpose(0, 2, 1, 3)        # (B,T,N,h2)
        H = cache["H"]                                             # (B,T,N,h1)
        G["W2"] = np.einsum("btni,btnj->ij", cache["AH"], dZt)
        G["b2"] = dZt.sum((0, 1, 2))
        dAH = np.einsum("btnj,ij->btni", dZt, p["W2"])             # (B,T,N,h1)
        dH = np.einsum("ji,btjf->btif", cache["A"], dAH)
        dpre1 = dH * (cache["pre1"] > 0)                           # (B,T,N,h1)
        dpre1f = dpre1.transpose(0, 1, 3, 2).reshape(B * T, -1, N)  # (BT,h1,N)
        G["W1"] = np.einsum("bfn,bmn->fm", cache["Xf"], dpre1f)
        G["b1"] = dpre1.sum((0, 1, 2))
        return G

    # -------------------------------------------------------------- fitting
    def fit_multi(self, groups, val_groups=None, verbose=False):
        """Train on several deployments; each mini-batch comes from one
        deployment so that its adjacency is exact."""
        cfg = self.cfg
        allX = np.concatenate([g[0] for g in groups], 0)
        self.mu = allX.reshape(-1, allX.shape[-1]).mean(0)
        self.sd = allX.reshape(-1, allX.shape[-1]).std(0) + 1e-6
        rng = np.random.default_rng(cfg.seed + 1)
        hist, best, best_state, bad = [], -1.0, None, 0
        for ep in range(cfg.epochs):
            tot, nb = 0.0, 0
            for _ in range(cfg.steps_per_epoch):
                Xi, Yi, Ai = groups[rng.integers(0, len(groups))]
                b = rng.integers(0, len(Xi), size=min(cfg.batch, len(Xi)))
                xb = (Xi[b] - self.mu) / self.sd
                out, cache = self._forward(xb, Ai)
                yb = Yi[b]
                eps = 1e-7
                w = cfg.pos_weight
                loss = -(w * yb * np.log(out + eps) +
                         (1 - yb) * np.log(1 - out + eps))
                tot += loss.mean()
                nb += 1
                dlogit = ((out - yb) * np.where(yb > 0.5, w, 1.0)) / (
                    len(b) * Ai.shape[0])
                self._adam(self._backward(dlogit, cache))
            hist.append(tot / max(nb, 1))
            if val_groups is not None:
                f1 = float(np.mean([self.f1(x, y, a) for x, y, a in val_groups]))
                if f1 > best + 1e-4:
                    best, best_state, bad = f1, {k: v.copy() for k, v in self.p.items()}, 0
                else:
                    bad += 1
                if verbose:
                    print(f"  epoch {ep:3d} loss {hist[-1]:.4f} valF1 {f1:.4f}", flush=True)
                if bad >= 10:
                    break
        if best_state is not None:
            self.p = best_state
        self.thr = 0.5
        return hist

    def fit(self, X, Y, A, Xv=None, Yv=None, verbose=False):
        cfg = self.cfg
        N = A.shape[0]
        self.mu = X.reshape(-1, X.shape[-1]).mean(0)
        self.sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        Xn = (X - self.mu) / self.sd
        Xvn = None if Xv is None else (Xv - self.mu) / self.sd
        rng = np.random.default_rng(cfg.seed + 1)
        hist = []
        best, best_state, bad = -1.0, None, 0
        for ep in range(cfg.epochs):
            idx = rng.permutation(len(Xn))
            tot, nb = 0.0, 0
            for i in range(0, len(idx), cfg.batch):
                b = idx[i:i + cfg.batch]
                out, cache = self._forward(Xn[b], A)
                yb = Y[b]
                eps = 1e-7
                w = cfg.pos_weight
                loss = -(w * yb * np.log(out + eps) + (1 - yb) * np.log(1 - out + eps))
                tot += loss.mean()
                nb += 1
                dlogit = ((out - yb) * np.where(yb > 0.5, w, 1.0)) / (len(b) * N)
                self._adam(self._backward(dlogit, cache))
            hist.append(tot / max(nb, 1))
            if Xvn is not None:
                f1 = self.f1(Xv, Yv, A)
                if f1 > best + 1e-4:
                    best, best_state, bad = f1, {k: v.copy() for k, v in self.p.items()}, 0
                else:
                    bad += 1
                if verbose:
                    print(f"  epoch {ep:3d} loss {hist[-1]:.4f} valF1 {f1:.4f}", flush=True)
                if bad >= 8:
                    break
        if best_state is not None:
            self.p = best_state
        self.thr = 0.5
        return hist

    def _adam(self, g):
        cfg = self.cfg
        self.t += 1
        b1, b2 = 0.9, 0.999
        for k in self.p:
            gk = g.get(k)
            if gk is None:
                continue
            gk = gk + cfg.wd * self.p[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= cfg.lr * mh / (np.sqrt(vh) + 1e-8)

    # ------------------------------------------------------------ inference
    def predict(self, X, A):
        if self.mu is None:
            raise RuntimeError("model not fitted")
        Xn = (X - self.mu) / self.sd
        out, _ = self._forward(Xn, A)
        return out

    def f1(self, X, Y, A, thr=0.5):
        return metrics(self.predict(X, A), Y)["f1"]

    def save(self, path):
        np.savez(path, mu=self.mu, sd=self.sd, T=self.T,
                 **{f"p_{k}": v for k, v in self.p.items()})

    @classmethod
    def load(cls, path, cfg: Config):
        z = np.load(path)
        m = cls(cfg)
        m.mu, m.sd = z["mu"], z["sd"]
        for k in m.p:
            m.p[k] = z[f"p_{k}"]
        return m


# -------------------------------------------------------------------- metrics
def metrics(p: np.ndarray, y: np.ndarray, thr: float = 0.5) -> Dict[str, float]:
    p = np.asarray(p).ravel()
    y = np.asarray(y).ravel().astype(bool)
    pr = p >= thr
    tp = float((pr & y).sum())
    fp = float((pr & ~y).sum())
    fn = float((~pr & y).sum())
    prec = tp / max(tp + fp, 1e-9)
    rec = tp / max(tp + fn, 1e-9)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    iou = tp / max(tp + fp + fn, 1e-9)
    npos, nneg = float(y.sum()), float(len(y) - y.sum())
    auc = _auc(p, y) if (npos and nneg) else float("nan")
    ap = _ap(p, y) if (npos and nneg) else float("nan")
    return {"precision": prec, "recall": rec, "f1": f1, "iou": iou,
            "auc": auc, "ap": ap}


def _auc(p: np.ndarray, y: np.ndarray) -> float:
    """Rank-based AUC with proper handling of ties (average ranks)."""
    order = np.argsort(p, kind="mergesort")
    sp = p[order]
    ranks = np.empty(len(p), dtype=float)
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    npos, nneg = float(y.sum()), float(len(y) - y.sum())
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def _ap(p: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(-p, kind="mergesort")
    sy = y[order]
    tp = np.cumsum(sy)
    prec = tp / np.arange(1, len(sy) + 1)
    return float((prec * sy).sum() / max(sy.sum(), 1e-9))
