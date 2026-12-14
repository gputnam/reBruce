#!/usr/bin/env python3
"""Validation plots for osc_sterile_ic2024_sb3bin.

osc_sterile_ic2024_sb3bin (fakedata/calculators/osc_sterile.py) gives every
event the tabulated weight of its TRUE three-bin signal-box category
(sb3_true_category: nu_mu / nu_mu-bar CC with exactly one / two or more
protons above 50 MeV KE and true_delp_psum50 in [0, 0.3) / [0.3, 0.6) /
[0, 0.6), else "other"). The table is the ICARUS reco three-bin oscillation
signature unfolded onto those categories (scripts/build_osc_ic2024_sb3bin.py,
on the rewgted-29 GUMPLE .df files).

This script runs the calculator on the sbn-rewgted-25 GUMP (n_pfp == 2) and
MAPLEMP (n_pfp > 2) CV MC sBruce files. Those are independent of the build
inputs, and need sBruce >= rewgted-25 for true_delp_psum50. Per detector,
cvwgt-weighted, it draws:

  domain        w != 1 by flavour x CC/NC x mode
  weight_hists  weight distributions
  categories    true-category population per reco three-bin channel
  reco3bin      reco three-bin spectrum (GUMP del_p < 0.3 / 0.3-0.6, MAPLEMP
                del_p < 0.6): null, the exact oscillation (per-event P at the
                event's own baseline) and the fake-data weight; ratio to null

Checks:
  - calculator == an independent category + table lookup
  - the 50 MeV proton count is consistent with true_delp_psum50 (no proton
    above threshold -> del_p unfilled)
  - the weight takes exactly the table values
  - ICARUS closure: fake-data / exact reco ratio within 0.5% per bin (WARN:
    the rewgted-25 selection is not the rewgted-29 SB3_CUT the table was
    built at)

Writes validation/plots/osc_sterile_sb3bin/*.png, osc_sterile_sb3bin.pdf and
summary.txt.

Usage: ./venv/bin/python validation/osc_sterile/validate_osc_sb3bin.py
           [--max-files N] [files...]
"""

import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))

import common                                                # noqa: E402
from common import C, INK, INK2, NOM_COLOR, plt              # noqa: E402

from fakedata.calculator import build                        # noqa: E402
from fakedata.calculators.osc_sterile import (               # noqa: E402
    POINTS, SB3_CATEGORIES, SB3_WEIGHTS, numu_survival)

DEFAULT_DIR = "/Users/gputnam/Work/osc/sbn-rewgted-25"
DEFAULT_GLOBS = [f"{s}/{g}" for s in ("GUMP", "MAPLEMP")
                 for g in ("SBNDMCCV_*_sbruce.root",
                           "ICARUSRun*_SpringMCOverlay_rewgt_*_sbruce.root")]
BRANCHES = ["true_pdg", "true_isnc", "genie_mode", "true_E", "baseline",
            "cvwgt", "true_p_p", "true_p2_p", "true_delp_psum50", "n_pfp",
            "del_p"]
M_P = 0.938272
RECO_LABELS = ["1p dp<0.3", "1p 0.3-0.6", "Mp dp<0.6"]


def process(sb):
    a = sb.arrays(BRANCHES)
    d = {k: np.asarray(a[k]) for k in BRANCHES}
    d["cvwgt"] = d["cvwgt"].astype(np.float64)
    w = build({"type": "osc_sterile_ic2024_sb3bin"}).compute(sb)
    for p in POINTS:
        d[f"w_{p}"] = w[f"fdwgt_osc_ic2024_sb3_{p}"]
    return d


def independent_category(d):
    """Re-derivation, written separately from sb3_true_category: KE from
    E - m, sentinels by explicit comparison."""
    def n_above(p):
        p = d[p].astype(np.float64)
        good = (p > -900) & ~np.isnan(p)
        e = np.hypot(np.where(good, p, 0.0), M_P)
        return good & (e - M_P > 0.05)
    n50 = n_above("true_p_p").astype(int) + n_above("true_p2_p").astype(int)
    dp = d["true_delp_psum50"].astype(np.float64)
    okdp = (dp > -900) & ~np.isnan(dp)
    cc = ((d["true_pdg"] == 14) | (d["true_pdg"] == -14)) & (d["true_isnc"] == 0)
    cat = np.full(len(dp), 3)
    cat[cc & okdp & (n50 == 1) & (dp < 0.3)] = 0
    cat[cc & okdp & (n50 == 1) & (dp >= 0.3) & (dp < 0.6)] = 1
    cat[cc & okdp & (n50 == 2) & (dp < 0.6)] = 2
    return cat, n50


def reco_bin(d):
    r = np.full(len(d["n_pfp"]), -1)
    one, many = d["n_pfp"] == 2, d["n_pfp"] > 2
    dp = d["del_p"].astype(np.float64)
    r[one & (dp >= 0) & (dp < 0.3)] = 0
    r[one & (dp >= 0.3) & (dp < 0.6)] = 1
    r[many & (dp >= 0) & (dp < 0.6)] = 2
    return r


def p_exact(d, label):
    dm2, s22 = POINTS[label]
    e, l_m = d["true_E"].astype(np.float64), d["baseline"].astype(np.float64)
    m = np.isin(d["true_pdg"], (14, -14)) & (e > 0) & (l_m > 0)
    p = np.ones(len(e))
    p[m] = numu_survival(e[m], dm2, s22, l_m[m] / 1000.0)
    return p


def h3(r, w):
    s = r >= 0
    return np.bincount(r[s], weights=w[s], minlength=3)[:3]


def fig_categories(d, cat, r, det):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(3)
    bottom = np.zeros(3)
    tot = h3(r, d["cvwgt"])
    for k, name in enumerate(SB3_CATEGORIES):
        h = h3(r, d["cvwgt"] * (cat == k)) / tot
        ax.bar(x, h, 0.6, bottom=bottom, color=C[k] if k < 3 else C[5],
               edgecolor="white", linewidth=2, label=f"true {name}")
        bottom += h
    ax.set_xticks(x, RECO_LABELS)
    ax.set_ylabel("fraction of reco channel (cvwgt)")
    ax.set_title(f"{det}: true category per reco three-bin channel",
                 fontsize=10, color=INK)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return fig


def fig_reco3bin(d, r, det):
    x = np.arange(3)
    null = h3(r, d["cvwgt"])
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2, 1]))
    a0.stairs(null / null.sum(), np.arange(4) - 0.5, color=NOM_COLOR, lw=2,
              label="null")
    ratios = {}
    for k, p in enumerate(POINTS):
        ex = h3(r, d["cvwgt"] * p_exact(d, p))
        fk = h3(r, d["cvwgt"] * d[f"w_{p}"])
        a0.plot(x, ex / ex.sum(), "o", color=C[k], ms=8, label=f"{p}: exact")
        a0.plot(x, fk / fk.sum(), "s", color=C[k], ms=8, mfc="white", mew=2,
                label=f"{p}: fake-data weight")
        a1.plot(x, ex / null, "o-", color=C[k], ms=8)
        a1.plot(x, fk / null, "s--", color=C[k], ms=8, mfc="white", mew=2)
        ratios[p] = (ex / null, fk / null)
    a0.set_ylabel("area normalized")
    a0.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    a1.axhline(1, color=INK2, lw=0.8, ls=":")
    a1.set_ylabel("/ null (absolute)")
    a1.set_xticks(x, RECO_LABELS)
    fig.suptitle(f"{det}: reco three-bin box (rewgted-25 GUMP + MAPLEMP)",
                 color=INK)
    fig.tight_layout()
    return fig, ratios


def main():
    args = common.parse_args(__doc__.splitlines()[0])
    if not args.files:
        args.files = sorted(f for g in DEFAULT_GLOBS
                            for f in glob.glob(os.path.join(DEFAULT_DIR, g)))
    out = common.Output("osc_sterile_sb3bin", "osc_sterile_ic2024_sb3bin "
                        "(validation/osc_sterile/validate_osc_sb3bin.py)")
    for p, tab in SB3_WEIGHTS.items():
        out.text(f"table {p}: " + ", ".join(
            f"{c} {w:.5f}" for c, w in zip(SB3_CATEGORIES, tab)))

    for det, files in common.files_by_detector(args).items():
        out.text(f"\n== {det}: {len(files)} files")
        d = common.load(files, process)
        cv = d["cvwgt"]
        W = {p: d[f"w_{p}"] for p in POINTS}
        cat, n50 = independent_category(d)
        r = reco_bin(d)
        out.save(common.fig_domain(d, W, det, "osc_sterile_ic2024_sb3bin"),
                 f"domain_{det}")
        out.save(common.fig_weight_hists(W, det, "osc_sterile_ic2024_sb3bin"),
                 f"weight_hists_{det}")
        out.save(fig_categories(d, cat, r, det), f"categories_{det}")
        fig, ratios = fig_reco3bin(d, r, det)
        out.save(fig, f"reco3bin_{det}")

        for p in POINTS:
            common.weight_summary(out, W[p], cv, p)
            ref = SB3_WEIGHTS[p][cat]
            out.check(bool(np.array_equal(W[p], ref)),
                      f"{p}: calculator == independent category + table lookup")
            out.check(bool(np.all(np.isin(W[p], SB3_WEIGHTS[p]))),
                      f"{p}: weights take only the four table values")

        fr = np.bincount(cat, weights=cv, minlength=4) / cv.sum()
        out.text("  true-category cvwgt fractions: " + ", ".join(
            f"{c} {f:.3f}" for c, f in zip(SB3_CATEGORIES, fr)))
        dp = d["true_delp_psum50"].astype(np.float64)
        okdp = (dp > -900) & ~np.isnan(dp)
        out.check(not np.any(okdp & (n50 == 0)),
                  f"no true_delp_psum50 without a proton above 50 MeV "
                  f"({int(np.sum(okdp & (n50 == 0)))} rows)")
        sel = r >= 0
        out.text(f"  rows in the reco three-bin box: {sel.sum()} of {len(r)}")

        for p, (ex, fk) in ratios.items():
            out.text(f"  {p}: reco ratio exact {np.round(ex, 4)}  "
                     f"fake-data {np.round(fk, 4)}")
            if det == "ICARUS":
                dev = np.max(np.abs(fk / ex - 1))
                out.check(dev < 0.005, f"{p}: ICARUS fake-data reco ratio within "
                          f"0.5% of the exact oscillation (max {100 * dev:.2f}%)",
                          warn=True)
    sys.exit(out.close())


if __name__ == "__main__":
    main()
