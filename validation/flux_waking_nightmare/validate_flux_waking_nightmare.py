#!/usr/bin/env python3
"""Validate the flux_waking_nightmare fake-data weight on the CV MC sBruce files.

SBND unchanged; ICARUS nu_mu / nu_mu-bar scaled by 1 + r(E_nu)/100, r the
June R_SBND/R_ICARUS - 1 [%] of the beam position + spill-width study
(data/flux_waking_nightmare_june.csv; fakedata/calculators/flux.py).

Per detector:

  domain        w != 1 by flavour x CC/NC x mode
  weight_hists  weight distribution
  enu           cvwgt-weighted true E_nu of the selected nu_mu + nu_mu-bar,
                nominal and weighted; bottom: weighted / nominal with the
                table overlaid

Checks:
  - weights finite and >= 0
  - the detector split from `baseline` agrees with the file name (every
    filled baseline < 300 m in SBND files, > 300 m in ICARUS files)
  - SBND: every weight is exactly 1
  - ICARUS: exactly 1 off nu_mu / nu_mu-bar and for unfilled true_E /
    baseline; every other weight equals the table value of its E_nu bin
    (independent lookup, edge bins outside 0.2-1.5 GeV)
  - ICARUS: weighted / nominal per table bin equals 1 + r/100 (exact by
    construction: a per-bin constant weight)

Writes validation/plots/flux_waking_nightmare/*.png,
flux_waking_nightmare.pdf and summary.txt.

Usage: ./venv/bin/python validation/flux_waking_nightmare/validate_flux_waking_nightmare.py
           [--max-files N] [files...]
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))

import common                                                # noqa: E402
from common import C, INK, INK2, plt                         # noqa: E402

from fakedata.calculator import build                        # noqa: E402
from fakedata.calculators.flux import load_waking_nightmare  # noqa: E402
from fakedata.sbruce import valid                            # noqa: E402

NAME = "flux_waking_nightmare"
BRANCH = "fdwgt_flux_waking_nightmare"
BRANCHES = ["cvwgt", "genie_mode", "true_isnc", "true_pdg", "true_E",
            "baseline"]
ICARUS_MIN_BASELINE_M = 300.0


def process(sb):
    a = sb.arrays(BRANCHES)
    d = {k: np.asarray(v) for k, v in a.items()}
    d["w"] = build({"type": NAME}).compute(sb)[BRANCH]
    return d


def fig_enu(d, det, edges, tw):
    m = np.isin(d["true_pdg"], [14, -14]) & valid(d["true_E"])
    if m.sum() < 50:
        return None
    e, cv, w = d["true_E"][m], d["cvwgt"][m], d["w"][m]
    bins = np.concatenate([[0.0], edges, [2.0, 3.0]])
    n0 = np.histogram(e, bins, weights=cv)[0]
    n1 = np.histogram(e, bins, weights=cv * w)[0]
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(8, 6.2), sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1.2]))
    bw = np.diff(bins)
    ax.stairs(n0 / bw, bins, color=common.NOM_COLOR, lw=2, label="nominal")
    ax.stairs(n1 / bw, bins, color=common.RW_COLOR, lw=2, ls="--",
              label="weighted")
    ax.set_ylabel("events / GeV (cvwgt)")
    ax.legend(fontsize=8)
    ax.set_title(f"{det}: selected nu_mu + nu_mu-bar (N={m.sum()})",
                 fontsize=10, color=INK)
    r = np.divide(n1, n0, out=np.full(len(n0), np.nan), where=n0 > 0)
    axr.stairs(100 * (r - 1), bins, color=common.RW_COLOR, lw=1.5,
               baseline=None, label="weighted / nominal - 1")
    axr.stairs(100 * (tw - 1), edges, color=C[1], lw=1.0, ls=":",
               baseline=None, label="June R_SBND/R_ICARUS - 1")
    axr.axhline(0.0, color=INK2, lw=0.8, ls=":")
    axr.set_ylabel("change [%]")
    axr.set_xlabel("true E_nu [GeV]")
    axr.set_xlim(0, 3)
    axr.legend(fontsize=7)
    fig.tight_layout()
    return fig


def main():
    args = common.parse_args(__doc__.splitlines()[0])
    out = common.Output(NAME, "flux_waking_nightmare "
                        f"(validation/{NAME}/validate_{NAME}.py)")
    edges, tw = load_waking_nightmare()
    out.text("table (ICARUS weight per E_nu bin): " + "  ".join(
        f"[{edges[i]:.2f},{edges[i + 1]:.2f}) {tw[i]:.4f}"
        for i in range(len(tw))))
    for det, files in common.files_by_detector(args).items():
        out.text(f"\n== {det}: {len(files)} files")
        d = common.load(files, process)
        cv, w = d["cvwgt"].astype(np.float64), d["w"]
        out.save(common.fig_domain(d, {NAME: w}, det, NAME), f"domain_{det}")
        out.save(common.fig_weight_hists({NAME: w}, det, NAME),
                 f"weight_hists_{det}")
        out.save(fig_enu(d, det, edges, tw), f"enu_{det}")
        common.weight_summary(out, w, cv, NAME)

        base = d["baseline"].astype(np.float64)
        fb = valid(base)
        out.text(f"  baseline: {fb.sum()} filled, range "
                 f"[{base[fb].min():.1f}, {base[fb].max():.1f}] m")
        icarus = base > ICARUS_MIN_BASELINE_M
        if det == "SBND":
            out.check(not np.any(icarus),
                      "every filled baseline < 300 m (classified SBND)")
            out.check(bool(np.all(w == 1.0)), "every SBND weight exactly 1")
            continue
        out.check(bool(np.all(icarus[fb])),
                  "every filled baseline > 300 m (classified ICARUS)")
        e = d["true_E"].astype(np.float64)
        dom = (np.isin(d["true_pdg"], [14, -14]) & valid(e) & fb & icarus)
        out.check(bool(np.all(w[~dom] == 1.0)),
                  f"weight exactly 1 off nu_mu / nu_mu-bar and for unfilled "
                  f"E / baseline ({np.sum(~dom)} events)")
        i = np.clip(np.searchsorted(edges, e[dom], side="right") - 1,
                    0, len(tw) - 1)
        out.check(bool(np.array_equal(tw[i], w[dom])),
                  f"in-domain weights equal the table lookup ({dom.sum()} "
                  "events)")
        ratios = []
        for k in range(len(tw)):
            mk = dom & (e >= edges[k]) & (e < edges[k + 1])
            if mk.any():
                ratios.append(np.sum((cv * w)[mk]) / np.sum(cv[mk]))
            else:
                ratios.append(np.nan)
        ratios = np.array(ratios)
        out.text("  weighted/nominal - 1 [%] per table bin: " + " ".join(
            f"{100 * (r - 1):+.2f}" for r in ratios))
        ok = np.isfinite(ratios)
        out.check(bool(np.allclose(ratios[ok], tw[ok], rtol=0, atol=1e-6)),
                  "per-bin weighted/nominal equals 1 + r/100")
        tot = np.sum((cv * w)[dom]) / np.sum(cv[dom])
        out.text(f"  ICARUS nu_mu + nu_mu-bar total rate change: "
                 f"{100 * (tot - 1):+.3f} % (all E_nu)")
    return out.close()


if __name__ == "__main__":
    sys.exit(main())
