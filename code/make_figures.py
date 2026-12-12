#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the figures of the PACE manuscript."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, HERE)

import pace_decision as DEC
import pace_model as M
import pace_sim as P

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

C = {"none": "#9AA0A6", "A-rule": "#8FAE6B", "E-score": "#E0A458",
     "C-state+bc": "#7FA6C9", "B-forecast": "#5B8DB8", "D-pace": "#C1432E",
     "D-emergency": "#7B1E10"}
LAB = {"none": "no defence", "A-rule": "A rule", "E-score": "E score",
       "C-state+bc": "C state+BC", "B-forecast": "B forecast",
       "D-pace": "D PACE", "D-emergency": "D+ PACE+emerg"}
ORDER = ["none", "A-rule", "E-score", "C-state+bc", "B-forecast", "D-pace",
         "D-emergency"]


# ---------------------------------------------------------------- fig. 1
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.3)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, tfs=7.8, bfs=6.2, ls=1.3):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.05,rounding_size=0.10",
                                    fc=fc, ec="#333333", lw=0.7))
        ax.text(x + w / 2, y + h - 0.11, title, ha="center", va="top",
                fontsize=tfs, fontweight="bold", linespacing=1.1)
        ax.text(x + w / 2, y + h - 0.44, body, ha="center", va="top",
                fontsize=bfs, linespacing=ls)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=8, lw=0.7, color="#333333",
                                     shrinkA=1, shrinkB=1))

    box(0.08, 4.55, 3.10, 1.55, "1  Estate under test",
        "48 services / 4 tiers / 10 nodes\n3 tenants, shared data tier\n16 business paths (5 critical)",
        "#EAF1F8")
    box(3.45, 4.55, 3.10, 1.55, "2  Evidence",
        "success, utilisation, delay,\nretries, alarms, credential\ndetector flags",
        "#EAF1F8")
    box(6.82, 4.55, 3.10, 1.55, "3  Three graph layers",
        "call · reachability\ncredential (accounts)\nunion, symmetrised",
        "#EAF1F8")

    box(0.08, 2.35, 4.55, 1.75, "4  Impact-domain forecast",
        "spatio-temporal graph convolution\n2 graph-conv layers, temporal stack\n"
        "$p_s=\\mathrm{P}(s$ in impact domain at $t{+}45$s$)$",
        "#FBEEE8", bfs=6.0, ls=1.6)
    box(4.90, 2.35, 5.02, 1.75, "5  Constrained action selection",
        "surrogate $\\hat\\sigma=(1-r(1-m))(1-c)$\n"
        "floors $A_{\\mathrm{crit}}\\geq0.99$,\u2009$A_{\\mathrm{nc}}\\geq0.95$\n"
        "minimise $J(a)=\\sum_s w_s(1-\\hat\\sigma_s(a))$",
        "#E8F3EA", bfs=5.9, ls=1.75)

    box(0.08, 0.40, 4.55, 1.55, "6  Actions (5, per service)",
        "rate limit · degrade · revoke\nrestart/re-image · isolate\n"
        "load vs capacity efficacy, priced cost",
        "#F2F2F2")
    box(4.90, 0.40, 5.02, 1.55, "7  Testbed dynamics",
        "fluid capacity + retry amplification,\ndependency-inherited failure:\n"
        "cascades emerge, never stipulated",
        "#F2F2F2")

    arrow(1.63, 4.55, 1.63, 4.15)
    arrow(5.00, 4.55, 5.00, 4.15)
    arrow(8.37, 4.55, 8.37, 4.15)
    arrow(3.10, 2.72, 4.90, 2.72)
    arrow(2.35, 2.35, 2.35, 1.95)
    arrow(7.41, 2.35, 7.41, 1.95)
    arrow(4.63, 1.18, 4.90, 1.18)
    # closed loop, drawn in the right margin, labelled outside the boxes
    ax.add_patch(FancyArrowPatch((9.96, 1.18), (9.96, 5.30), arrowstyle="-|>",
                                 mutation_scale=8, lw=0.8, color="#C1432E",
                                 shrinkA=0, shrinkB=0))
    ax.add_patch(FancyArrowPatch((9.96, 5.30), (9.60, 5.35), arrowstyle="-",
                                 lw=0.8, color="#C1432E"))
    ax.text(9.90, 0.12, "closed loop: the estate is re-observed after every action",
            fontsize=6.0, color="#C1432E", ha="right", va="bottom")
    fig.savefig(os.path.join(FIG, "fig1_architecture.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig. 2
def fig2_validation():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4))
    ax = axes[0, 0]
    rho = np.linspace(0.4, 3.2, 120)
    base = np.where(rho > 1, 1 - 1 / rho, 0.0)
    # retry fixed point as implemented in the testbed
    own = np.ones_like(rho)
    retry = np.zeros_like(rho)
    for _ in range(4):
        served = rho + retry
        ov = np.clip(1 - 1 / np.maximum(served, 1e-6), 0, 1)
        own = 1 - ov
        retry = np.minimum(0.35 * ov * served, 1.2)
    ax.plot(rho, base, "-", color="#333333", lw=1.0,
            label="M/M/1 overflow, no retries")
    ax.plot(rho, own, "--", color="#C1432E", lw=1.2,
            label="testbed (retries, capped)")
    ax.set_xlabel("offered load / capacity")
    ax.set_ylabel("own success probability")
    ax.set_title("(a) loss model vs queueing theory", fontsize=8)
    ax.legend(fontsize=6.2, loc="lower left")

    ax = axes[0, 1]
    mags = [0.6, 0.8, 1.0, 1.2, 1.5, 1.8]
    topo = P.build_topology(900)
    vals = []
    for m_ in mags:
        peak = []
        for s_ in range(4):
            atk = P.sample_attack(np.random.default_rng(100 + s_), topo, "flood")
            atk.magnitude = m_
            peak.append(P.run_episode(topo, atk, seed=100 + s_).metrics["impact_mean"])
        vals.append((np.mean(peak), np.std(peak)))
    v = np.array(vals)
    ax.errorbar(mags, v[:, 0], yerr=v[:, 1], marker="o", ms=3.2, lw=1.0,
                capsize=2, color="#C1432E")
    ax.set_xlabel("flood magnitude (× nominal capacity)")
    ax.set_ylabel("impact domain (services)")
    ax.set_title("(b) monotone in attack strength", fontsize=8)

    ax = axes[1, 0]
    spreads = [0.0, 0.0015, 0.003, 0.0045, 0.006]
    vals = []
    for sp in spreads:
        peak = []
        for s_ in range(4):
            atk = P.sample_attack(np.random.default_rng(200 + s_), topo, "lateral")
            atk.spread = sp
            peak.append(P.run_episode(topo, atk, seed=200 + s_).metrics["impact_mean"])
        vals.append((np.mean(peak), np.std(peak)))
    v = np.array(vals)
    ax.errorbar(spreads, v[:, 0], yerr=v[:, 1], marker="s", ms=3.0, lw=1.0,
                capsize=2, color="#5B8DB8")
    ax.set_xlabel("credential spread rate (per second)")
    ax.set_ylabel("impact domain (services)")
    ax.set_title("(c) monotone in spread", fontsize=8)

    ax = axes[1, 1]
    for j, kind in enumerate(P.ATTACKS):
        ys = []
        for s_ in range(10):
            atk = P.sample_attack(np.random.default_rng(300 + s_), topo, kind)
            ys.append(P.run_episode(topo, atk, seed=300 + s_).metrics["impact_mean"])
        ax.scatter(np.full(len(ys), j) + np.random.default_rng(1).normal(0, 0.05, len(ys)),
                   ys, s=6, color=["#C1432E", "#5B8DB8", "#8FAE6B"][j], alpha=.7)
        ax.hlines(np.mean(ys), j - .25, j + .25, color="#333333", lw=1.0)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["flood", "exhaust", "lateral"], fontsize=7)
    ax.set_ylabel("impact domain (services)")
    ax.set_title("(d) seed-to-seed variability", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_validation.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig. 3
def fig3_prediction(summ):
    pred = summ["prediction"]
    models = ["ST-GCN", "ST-GCN-static", "MLP"]
    kinds = list(P.ATTACKS)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axes[0]
    w = 0.26
    for i, mdl in enumerate(models):
        ap = [pred.get(f"{mdl}|{k}|domain", {}).get("ap", np.nan) for k in kinds]
        ax.bar(np.arange(3) + (i - 1) * w, ap, width=w,
               color=["#C1432E", "#E0A458", "#7FA6C9"][i],
               label=mdl, edgecolor="white", lw=.4)
    ax.set_xticks(range(3))
    ax.set_xticklabels(kinds, fontsize=7)
    ax.set_ylabel("average precision")
    ax.set_title("(a) impact-domain forecast, unseen incidents", fontsize=8)
    ax.legend(fontsize=6.2, ncol=3, loc="upper left")

    ax = axes[1]
    for i, mdl in enumerate(models):
        f1 = [pred.get(f"{mdl}|{k}|domain", {}).get("f1", np.nan) for k in kinds]
        ax.bar(np.arange(3) + (i - 1) * w, f1, width=w,
               color=["#C1432E", "#E0A458", "#7FA6C9"][i],
               label=mdl, edgecolor="white", lw=.4)
    ax.set_xticks(range(3))
    ax.set_xticklabels(kinds, fontsize=7)
    ax.set_ylabel("F1 at the tuned threshold")
    ax.set_title("(b) F1", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_prediction.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig. 4
def fig4_tradeoff(summ):
    cells = summ["cells"]
    pols = [p for p in ORDER if p != "none"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    w = 0.26
    ax = axes[0]
    for i, kind in enumerate(P.ATTACKS):
        vals = [100 * cells.get(f"{p}|{kind}", {}).get("red_vs_nodef", (np.nan,))[0]
                for p in pols]
        ax.bar(np.arange(len(pols)) + (i - 1) * w, vals, width=w,
               color=["#C1432E", "#5B8DB8", "#8FAE6B"][i], label=kind,
               edgecolor="white", lw=.4)
    ax.axhline(0, color="#333333", lw=.6)
    ax.set_xticks(range(len(pols)))
    ax.set_xticklabels([LAB[p] for p in pols], rotation=25, ha="right", fontsize=6.4)
    ax.set_ylabel("impact-domain reduction vs no defence (%)")
    ax.set_title("(a) containment", fontsize=8)
    ax.legend(fontsize=6.2, ncol=3, loc="upper left")

    ax = axes[1]
    for i, kind in enumerate(P.ATTACKS):
        vals = [100 * cells.get(f"{p}|{kind}", {}).get("dA_vs_nodef", (np.nan,))[0]
                for p in pols]
        ax.bar(np.arange(len(pols)) + (i - 1) * w, vals, width=w,
               color=["#C1432E", "#5B8DB8", "#8FAE6B"][i], label=kind,
               edgecolor="white", lw=.4)
    ax.axhline(0, color="#333333", lw=.8)
    ax.set_xticks(range(len(pols)))
    ax.set_xticklabels([LAB[p] for p in pols], rotation=25, ha="right", fontsize=6.4)
    ax.set_ylabel("critical availability change (pp)")
    ax.set_title("(b) price paid", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_tradeoff.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig. 5
def fig5_sensitivity(summ):
    abl, load = summ["ablation"], summ["load"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axes[0]
    ths = [0.975, 0.99, 0.995]
    cols = {"flood": "#C1432E", "exhaust": "#5B8DB8", "lateral": "#8FAE6B"}
    for pol, ls in (("D-pace", "-"), ("C-state+bc", "--")):
        for kind, col in cols.items():
            ys = []
            for th in ths:
                v = abl.get(f"{pol}|{kind}|{th}")
                ys.append(v["impact_mean"][0] if v else np.nan)
            ax.plot(ths, ys, ls, marker="o", ms=3, lw=1.0, color=col,
                    label=f"{LAB[pol].split()[0]}, {kind}")
    ax.set_xlabel("critical floor $\\theta_c$")
    ax.set_ylabel("impact domain (services)")
    ax.set_title("(a) the floor barely binds", fontsize=8)
    ax.legend(fontsize=5.2, ncol=2, loc="center left")

    ax = axes[1]
    for pol in ("none", "A-rule", "C-state+bc", "D-pace"):
        pts = []
        for k, v in load.items():
            p_, kind, ld = k.split("|")
            try:
                ldf = float(ld)
            except ValueError:
                continue
            if p_ == pol and kind == "exhaust":
                pts.append((ldf, v["impact_mean"][0]))
        if pts:
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=3.2,
                    lw=1.0, color=C[pol], label=LAB[pol])
    ax.set_xlabel("offered load (× nominal)")
    ax.set_ylabel("impact domain (services)")
    ax.set_title("(b) load sensitivity (exhaustion)", fontsize=8)
    ax.legend(fontsize=6.0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_sensitivity.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig. 6
def fig6_timeline():
    topo = P.build_topology(901)
    mdl = M.STGCN.load(os.path.join(RES, "model_ST-GCN_901.npz"),
                       M.Config(model="stgcn"))
    adj = M.build_adj(topo)

    class Pred:
        def __call__(self, win, topo_):
            return mdl.predict(win[::2][None], adj)[0]

    atk = P.sample_attack(np.random.default_rng(41), topo, "flood")
    runs = {}
    for pol in ("none", "A-rule", "D-pace"):
        p_ = None if pol == "none" else DEC.POLICIES[pol]()
        runs[pol] = P.run_episode(topo, atk, policy=p_, seed=41, predictor=Pred())
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.4), sharex=True)
    ax = axes[0]
    for pol in runs:
        ax.plot(runs[pol].series["t"], runs[pol].series["impact_n"], lw=1.0,
                color=C[pol], label=LAB[pol])
    ax.axvspan(atk.t_start, atk.t_start + atk.duration, color="#F2D9D4", zorder=0)
    ax.set_ylabel("impact domain (services)")
    ax.legend(fontsize=6.2, ncol=3, loc="upper left")
    ax.set_title(f"volumetric flood, deployment 901 (entry service {atk.target})",
                 fontsize=8)
    ax = axes[1]
    for pol in runs:
        ax.plot(runs[pol].series["t"], runs[pol].series["crit_avail"], lw=1.0,
                color=C[pol])
    ax.axhline(0.99, color="#333333", ls=":", lw=.7)
    ax.set_ylabel("critical availability")
    ax.set_xlabel("time (s)")
    ax.set_xlim(300, 900)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_timeline.png"))
    plt.close(fig)


def main():
    with open(os.path.join(RES, "summary.json")) as f:
        summ = json.load(f)
    fig1_architecture()
    fig2_validation()
    fig3_prediction(summ)
    fig4_tradeoff(summ)
    fig5_sensitivity(summ)
    fig6_timeline()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
