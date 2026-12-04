#!/usr/bin/env python3
"""Validate the ar23_to_ar25_pmiss fake-data weight on the CV MC sBruce files.

The weight moves the CC QE struck-nucleon momentum (genie_pmiss) bulk below
0.3 GeV/c from GENIE AR23_20i_00_000 (LFG) to AR25_20i_00_000 (40Ar
spectral function), shape only (fakedata/calculators/ar23_to_ar25_pmiss.py).
The GENIE references are the fine histograms written by
scripts/build_ar23_to_ar25_pmiss_table.py into
AR23_AR25_pmiss/results/pmiss_hists.csv.

Per detector:

  domain        w != 1 by flavour x CC/NC x mode (CC QE only)
  weight_hists  weight distribution
  pmiss         cvwgt-weighted genie_pmiss of the selected CC QE nu_mu
                (nu_mu-bar) events, nominal and weighted, each as a unit-area
                shape, over the GENIE AR23 / AR25 references (AR25 scaled to
                AR23's yield below 0.3 GeV/c); bottom: weighted / nominal

Checks:
  - weights are finite, >= 0, and exactly 1 off CC QE, at pmiss >= 0.3 and
    for unfilled pmiss
  - every in-window CC QE weight is a table value (independent np.searchsorted
    lookup on the CSV)
  - QE yield below 0.3 GeV/c is conserved (cvwgt-weighted, within 2%; WARN).
    It is exact for the generator-level sample; the selection and cvwgt
    break it slightly.
  - the selected-sample AR23 pmiss shape agrees with the standalone GENIE AR23
    shape (max |ratio - 1| over the table's merged bins holding > 1% of the
    shape < 15%; WARN). The selection
    sculpts pmiss through the final-state nucleon, so this is a sanity check
    and not a closure test.
  - the weighted selected shape agrees with GENIE AR25 (same tolerance; WARN)

Writes validation/plots/ar23_to_ar25_pmiss/*.png, ar23_to_ar25_pmiss.pdf
and summary.txt.

Usage: ./venv/bin/python validation/ar23_to_ar25_pmiss/validate_ar23_to_ar25_pmiss.py
           [--max-files N] [files...]
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))

import common                                                # noqa: E402
from common import C, INK, INK2, NOM_COLOR, RW_COLOR, plt    # noqa: E402

from fakedata.calculator import build                        # noqa: E402
from fakedata.calculators.ar23_to_ar25_pmiss import load_table  # noqa: E402
from fakedata.sbruce import MODE_QE, valid                   # noqa: E402

NAME = "ar23_to_ar25_pmiss"
BRANCH = "fdwgt_ar23_to_ar25_pmiss"
BRANCHES = ["cvwgt", "genie_mode", "true_isnc", "true_pdg", "genie_pmiss"]
HISTS = os.path.join(HERE, "..", "..", "AR23_AR25_pmiss", "results",
                     "pmiss_hists.csv")
PMAX = 0.3


def process(sb):
    a = sb.arrays(BRANCHES)
    w = build({"type": NAME}).compute(sb)[BRANCH]
    d = {k: np.asarray(v) for k, v in a.items()}
    d["w"] = w
    return d


def genie_refs():
    return np.genfromtxt(HISTS, delimiter=",", names=True)


def ccqe(d, pdg):
    return ((d["genie_mode"] == MODE_QE) & (d["true_isnc"] == 0)
            & (d["true_pdg"] == pdg) & valid(d["genie_pmiss"]))


def merged_edges(tedges, w):
    """The table's merged bins: runs of equal weight on its 10 MeV/c rows."""
    keep = np.concatenate([[True], w[1:] != w[:-1], [True]])
    return tedges[keep]


def shapes_on(h, probe, tedges):
    """GENIE AR23 / AR25 unit-window shapes rebinned onto tedges."""
    lo = h["pmiss_lo"]
    out = {}
    for t in ("AR23", "AR25"):
        c = h[f"{t}_{probe}"]
        r = np.array([c[(lo >= tedges[i] - 1e-9) & (lo < tedges[i + 1] - 1e-9)].sum()
                      for i in range(len(tedges) - 1)])
        out[t] = r / r.sum()
    return out


def fig_pmiss(d, det, pdg, label, h):
    m = ccqe(d, pdg)
    if m.sum() < 50:
        return None
    probe = "nu" if pdg > 0 else "nubar"
    x, cv, w = d["genie_pmiss"][m], d["cvwgt"][m], d["w"][m]
    bins = np.round(np.arange(0, 0.5001, 0.02), 3)
    mev = 1e3 * bins
    bw = np.diff(mev)
    n0 = np.histogram(x, bins, weights=cv)[0]
    n1 = np.histogram(x, bins, weights=cv * w)[0]
    tot = n0.sum()
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(8, 6.2), sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1.2]))
    # GENIE references on the same 20 MeV bins
    lo = h["pmiss_lo"]
    g = {}
    for t in ("AR23", "AR25"):
        c = h[f"{t}_{probe}"]
        g[t] = np.array([c[(lo >= bins[i] - 1e-9) & (lo < bins[i + 1] - 1e-9)].sum()
                         for i in range(len(bins) - 1)], dtype=float)
    win = bins[:-1] < PMAX - 1e-9
    g23 = g["AR23"] / h[f"AR23_{probe}"].sum()
    g25 = g["AR25"] * g23[win].sum() / g["AR25"][win].sum()
    ax.stairs(g23 / bw, mev, color=C[0], lw=1.2, ls=":",
              label="GENIE AR23 (standalone)")
    ax.stairs(g25 / bw, mev, color=C[1], lw=1.2, ls=":",
              label="GENIE AR25 (standalone)")
    ax.stairs(n0 / tot / bw, mev, color=NOM_COLOR, lw=2,
              label="sBruce nominal (AR23)")
    ax.stairs(n1 / tot / bw, mev, color=RW_COLOR, lw=2, ls="--",
              label="sBruce weighted")
    ax.axvline(1e3 * PMAX, color=INK2, lw=1, ls=":")
    ax.set_ylabel("fraction / (MeV/c)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"{det}: selected {label} CC QE (N={m.sum()}), "
                 "cvwgt-weighted", fontsize=10, color=INK)
    r = np.divide(n1, n0, out=np.full(len(n0), np.nan), where=n0 > 0)
    axr.stairs(r, mev, color=RW_COLOR, lw=1.5, baseline=None)
    axr.axhline(1.0, color=INK2, lw=0.8, ls=":")
    axr.set_ylabel("weighted / nominal")
    axr.set_xlabel("genie_pmiss [MeV/c]")
    axr.set_xlim(0, mev[-1])
    fig.tight_layout()
    return fig


def main():
    args = common.parse_args(__doc__.splitlines()[0])
    out = common.Output(NAME, "ar23_to_ar25_pmiss "
                        f"(validation/{NAME}/validate_{NAME}.py)")
    tedges, w_nu, w_nubar = load_table()
    h = genie_refs()
    out.text(f"table: {len(tedges) - 1} bins on [{tedges[0]}, {tedges[-1]}) "
             f"GeV/c; w_nu in [{w_nu.min():.3f}, {w_nu.max():.3f}], "
             f"w_nubar in [{w_nubar.min():.3f}, {w_nubar.max():.3f}]")
    for det, files in common.files_by_detector(args).items():
        out.text(f"\n== {det}: {len(files)} files")
        d = common.load(files, process)
        cv, w = d["cvwgt"].astype(np.float64), d["w"]
        out.save(common.fig_domain(d, {NAME: w}, det, NAME), f"domain_{det}")
        out.save(common.fig_weight_hists({NAME: w}, det, NAME),
                 f"weight_hists_{det}")
        for pdg, lab in ((14, "numu"), (-14, "numubar")):
            out.save(fig_pmiss(d, det, pdg, lab, h),
                     f"pmiss_{lab}_{det}")
        common.weight_summary(out, w, cv, NAME)

        qe = ((d["genie_mode"] == MODE_QE) & (d["true_isnc"] == 0)
              & np.isin(d["true_pdg"], [14, -14, 12, -12]))
        p = d["genie_pmiss"].astype(np.float64)
        inwin = qe & valid(p) & (p < PMAX)
        out.check(bool(np.all(w[~inwin] == 1.0)),
                  f"weight exactly 1 off CC QE / pmiss >= {PMAX} / unfilled "
                  f"({np.sum(~inwin)} events)")
        # independent lookup
        i = np.searchsorted(tedges, p[inwin], side="right") - 1
        ref = np.where(d["true_pdg"][inwin] > 0, w_nu[i], w_nubar[i])
        out.check(bool(np.array_equal(ref, w[inwin])),
                  f"in-window CC QE weights equal the table lookup "
                  f"({inwin.sum()} events)")
        ratio = np.sum(cv[inwin] * w[inwin]) / np.sum(cv[inwin])
        out.check(abs(ratio - 1) < 0.02,
                  f"CC QE yield below {PMAX} GeV/c conserved: "
                  f"sum(cv w)/sum(cv) = {ratio:.4f} (needs within 2%)",
                  warn=True)

        for pdg, probe, lab in ((14, "nu", "numu"), (-14, "nubar", "numubar")):
            m = ccqe(d, pdg) & (p < PMAX)
            if m.sum() < 2000:
                out.text(f"  {lab}: {m.sum()} in-window CC QE events, "
                         "too few for the shape checks")
                continue
            me = merged_edges(tedges, w_nu if pdg > 0 else w_nubar)
            gs = shapes_on(h, probe, me)
            s0 = np.histogram(p[m], me, weights=cv[m])[0]
            s1 = np.histogram(p[m], me, weights=(cv * w)[m])[0]
            s0, s1 = s0 / s0.sum(), s1 / s1.sum()
            # skip the edge bins below 1% of the shape (low statistics)
            ok = gs["AR23"] > 0.01
            d23 = np.max(np.abs(s0[ok] / gs["AR23"][ok] - 1))
            d25 = np.max(np.abs(s1[ok] / gs["AR25"][ok] - 1))
            out.text(f"  {lab}: sBruce/GENIE shape per merged table bin, AR23: "
                     + " ".join(f"{v:.3f}" for v in s0 / gs["AR23"])
                     + "\n         weighted/AR25: "
                     + " ".join(f"{v:.3f}" for v in s1 / gs["AR25"]))
            out.check(d23 < 0.15, f"{lab}: selected AR23 pmiss shape vs GENIE "
                      f"AR23: max |ratio-1| = {d23:.3f} (< 0.15)", warn=True)
            out.check(d25 < 0.15, f"{lab}: weighted pmiss shape vs GENIE "
                      f"AR25: max |ratio-1| = {d25:.3f} (< 0.15)", warn=True)
    return out.close()


if __name__ == "__main__":
    sys.exit(main())
