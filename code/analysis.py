#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PACE -- analysis of a completed run.

Reads results/results.json (raw episode rows) and produces the summary tables,
the paired statistical tests and the numbers quoted in the manuscript.

    python3 analysis.py
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")

POLICY_ORDER = ["none", "A-rule", "E-score", "C-state+bc", "B-forecast",
                "D-pace", "D-emergency"]
LABEL = {"none": "No defence", "A-rule": "A rule", "E-score": "E score",
         "C-state+bc": "C state+BC", "B-forecast": "B forecast",
         "D-pace": "D PACE", "D-emergency": "D+ PACE+emerg"}
KINDS = ["flood", "exhaust", "lateral"]
METRICS = ["impact_mean", "impact_mean_cf", "impact_reduction",
           "crit_success", "crit_success_cf", "nc_success", "actions",
           "collateral", "recovery_time", "attack_block_ratio",
           "defense_sla_breach", "crit_violation", "avail_gain", "added_harm",
           "avail_delta", "impact_all_mean",
           "avail_loss_action", "selfdeg_mean"]


def load():
    with open(os.path.join(RES, "results.json")) as f:
        return json.load(f)


def cell(rows, policy, kind, topo=None):
    return [r for r in rows
            if r["policy"] == policy and r["kind"] == kind
            and (topo is None or r["topo"] == topo)]


def agg(rs, m):
    v = np.array([r[m] for r in rs if m in r], dtype=float)
    if not len(v):
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def paired(rows, ref, other, metric):
    """Paired by (topology, incident seed, class)."""
    key = lambda r: (r["topo"], r["kind"], r["seed"])
    a = {key(r): r[metric] for r in rows if r["policy"] == ref}
    b = {key(r): r[metric] for r in rows if r["policy"] == other}
    ks = sorted(set(a) & set(b))
    return np.array([a[k] for k in ks]), np.array([b[k] for k in ks])


def cliff_delta(x, y):
    """Probability that a random paired difference is positive."""
    d = np.asarray(x) - np.asarray(y)
    d = d[d != 0]
    if not len(d):
        return 0.0
    pos = (d > 0).sum()
    return float(pos / len(d))


def main():
    d = load()
    rows = d["raw"]
    out = {"cells": {}, "tests": {}, "overall": {}}

    # ---------------- per (policy, kind) and per (policy, kind, topo)
    for pol in POLICY_ORDER:
        for kind in KINDS:
            rs = cell(rows, pol, kind)
            if not rs:
                continue
            out["cells"][f"{pol}|{kind}"] = {
                m: agg(rs, m) for m in METRICS if m in rs[0]}
            out["cells"][f"{pol}|{kind}"]["n"] = len(rs)
            for tp in sorted({r["topo"] for r in rs}):
                rt = cell(rows, pol, kind, tp)
                out["cells"][f"{pol}|{kind}|{tp}"] = {
                    m: agg(rt, m) for m in ("impact_mean", "crit_success",
                                            "impact_reduction")}

    # ---------------- paired reduction / added harm vs no defence
    ref = {}
    for r in rows:
        if r["policy"] == "none":
            ref[(r["topo"], r["kind"], r["seed"])] = r
    for pol in POLICY_ORDER:
        if pol == "none":
            continue
        for kind in KINDS:
            rs = cell(rows, pol, kind)
            red, harm, dA = [], [], []
            for r in rs:
                b = ref.get((r["topo"], r["kind"], r["seed"]))
                if b is None:
                    continue
                red.append(1 - r["impact_mean"] / max(b["impact_mean"], 1e-9))
                harm.append(1.0 if r["crit_success"] < b["crit_success"] - 0.02 else 0.0)
                dA.append(r["crit_success"] - b["crit_success"])
            key = f"{pol}|{kind}"
            if key in out["cells"] and red:
                out["cells"][key]["red_vs_nodef"] = (float(np.mean(red)),
                                                     float(np.std(red, ddof=1)))
                out["cells"][key]["harm_vs_nodef"] = (float(np.mean(harm)),
                                                      float(np.std(harm, ddof=1)))
                out["cells"][key]["dA_vs_nodef"] = (float(np.mean(dA)),
                                                    float(np.std(dA, ddof=1)))

    # ---------------- overall (all classes)
    for pol in POLICY_ORDER:
        rs = [r for r in rows if r["policy"] == pol]
        if rs:
            out["overall"][pol] = {m: agg(rs, m) for m in METRICS if m in rs[0]}

    # ---------------- paired tests
    from scipy.stats import wilcoxon
    for metric in ("impact_mean", "crit_success", "collateral",
                   "defense_sla_breach"):
        for ref in ("D-emergency", "D-pace"):
            for other in POLICY_ORDER:
                if other == ref or other == "none":
                    continue
                a, b = paired(rows, ref, other, metric)
                if len(a) < 8:
                    continue
                try:
                    stat, p = wilcoxon(a, b)
                except Exception:
                    stat, p = float("nan"), float("nan")
                out["tests"][f"{metric}|{ref}|{other}"] = dict(
                    n=int(len(a)), mean_ref=float(a.mean()),
                    mean_other=float(b.mean()),
                    delta=float(a.mean() - b.mean()),
                    rel=float((a.mean() - b.mean()) / max(abs(b.mean()), 1e-9)),
                    cliff=cliff_delta(b, a), p=float(p))

    # ---------------- ablation / sensitivity blocks
    out["ablation"] = _group(d.get("raw_ablation", []), "theta")
    out["load"] = _group(d.get("raw_load", d.get("load", [])), "load")
    out["gen"] = _group(d.get("raw_gen", d.get("gen", [])), "topo")
    out["prediction"] = d.get("prediction", {})
    out["transfer"] = d.get("transfer", {})
    out["lead_time"] = d.get("lead_time", {})

    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    _tables(out)
    print("wrote results/summary.json and results/tables.md")


def _group(rows, keyf):
    g = defaultdict(list)
    for r in rows:
        g[(r["policy"], r["kind"], r.get(keyf))].append(r)
    out = {}
    for (pol, kind, k), rs in g.items():
        out[f"{pol}|{kind}|{k}"] = {
            m: agg(rs, m) for m in ("impact_mean", "crit_success",
                                    "defense_sla_breach", "recovery_time")
            if m in rs[0]}
    return out


def _tables(out):
    L = ["# PACE results", ""]
    L.append("## T-DEFENSE. Defence outcome by policy and attack class "
             "(mean over deployments and seeds)")
    L.append("")
    L.append("| Policy | class | impact | impact_cf | red. % | A_crit | "
             "A_nc | breach | actions | collateral | recovery s |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for kind in KINDS:
        for pol in POLICY_ORDER:
            c = out["cells"].get(f"{pol}|{kind}")
            if not c:
                continue
            L.append(
                f"| {LABEL[pol]} | {kind} | {c['impact_mean'][0]:.2f} | "
                f"{c['impact_mean_cf'][0]:.2f} | "
                f"{100*c['impact_reduction'][0]:.1f} | "
                f"{c['crit_success'][0]:.4f} | "
                f"{c.get('nc_success',(float('nan'),))[0]:.3f} | "
                f"{100*c['defense_sla_breach'][0]:.1f}% | "
                f"{c['actions'][0]:.1f} | {c['collateral'][0]:.1f} | "
                f"{c['recovery_time'][0]:.0f} |")
    L.append("")
    L.append("## T-TESTS. Paired Wilcoxon tests")
    L.append("")
    L.append("| metric | reference | baseline | mean ref | mean base | delta | "
             "rel % | Cliff | p |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for k, t in out["tests"].items():
        metric, ref, other = k.split("|")
        L.append(f"| {metric} | {LABEL[ref]} | {LABEL[other]} | "
                 f"{t['mean_ref']:.4f} | {t['mean_other']:.4f} | "
                 f"{t['delta']:+.4f} | {100*t['rel']:+.1f} | "
                 f"{t['cliff']:.2f} | {t['p']:.2e} |")
    L.append("")
    L.append("## T-PRED. Forecast quality (impact domain at t+45 s)")
    L.append("")
    L.append("| model | class | P | R | F1 | IoU | AUC | AP |")
    L.append("|---|---|---|---|---|---|---|---|")
    for key in sorted(out["prediction"]):
        model, kind, task = key.split("|")
        if task != "domain":
            continue
        v = out["prediction"][key]
        L.append(f"| {model} | {kind} | {v['precision']:.3f} | "
                 f"{v['recall']:.3f} | {v['f1']:.3f} | {v['iou']:.3f} | "
                 f"{v['auc']:.3f} | {v.get('ap', float('nan')):.3f} |")
    L.append("")
    L.append("## T-THETA. Constraint threshold sweep")
    L.append("")
    L.append("| policy | theta | impact | A_crit | breach |")
    L.append("|---|---|---|---|---|")
    for k, v in out["ablation"].items():
        pol, kind, th = k.split("|")
        L.append(f"| {LABEL.get(pol,pol)} | {th} | {v['impact_mean'][0]:.2f} | "
                 f"{v['crit_success'][0]:.4f} | "
                 f"{100*v['defense_sla_breach'][0]:.1f}% |")
    L.append("")
    L.append("## T-LOAD. Load sensitivity")
    L.append("")
    L.append("| policy | load | impact | A_crit | breach |")
    L.append("|---|---|---|---|---|")
    for k, v in out["load"].items():
        pol, kind, ld = k.split("|")
        L.append(f"| {LABEL.get(pol,pol)} | {ld} | {v['impact_mean'][0]:.2f} | "
                 f"{v['crit_success'][0]:.4f} | "
                 f"{100*v['defense_sla_breach'][0]:.1f}% |")
    L.append("")
    L.append("## T-TRANSFER. Cross-deployment transfer (AP)")
    L.append("")
    for k, v in out["transfer"].items():
        L.append(f"- {k}: {v:.3f}")
    with open(os.path.join(RES, "tables.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
