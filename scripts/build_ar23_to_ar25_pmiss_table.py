#!/usr/bin/env python3
"""Build data/ar23_to_ar25_pmiss.csv: the AR23 -> AR25 CC QE pmiss weight.

Inputs are GENIE gst files from AR23_AR25_pmiss/genie_job.sh (GENIE v3_06_02_sbn4,
tunes AR23_20i_00_000 and AR25_20i_00_000, CCQE on 40Ar in the BNB flux),
laid out as

    <gst_dir>/AR23_20i_00_000_numu/gst.*.root      (nu_mu,     hit neutron)
    <gst_dir>/AR23_20i_00_000_numubar/gst.*.root   (nu_mu-bar, hit proton)
    <gst_dir>/AR25_20i_00_000_numu/gst.*.root
    <gst_dir>/AR25_20i_00_000_numubar/gst.*.root

pmiss = |(pxn, pyn, pzn)|, the struck nucleon's initial momentum. This is the
same quantity as the sBruce branch genie_pmiss.

The weight only moves the SHAPE of the bulk, pmiss < PMAX = 0.3 GeV/c. In
that window both tunes' histograms are unit-normalised, and the weight is

    w = h25 / h23.

So sum_i h23_i w_i = sum_i h25_i = 1: weighting AR23 leaves the QE yield
below PMAX unchanged and reproduces the AR25 shape there. Events at
pmiss >= PMAX get weight 1. That is AR23's thin LFG edge (~0.2% of QE),
while AR25's spectral-function tail (~5%) is not modelled.

The table is written on a 10 MeV/c grid. For each probe, the grid bins are
merged left to right until both tunes have at least --min-count events, so
the weight's statistical error stays below about 1/sqrt(min_count) per
tune. A residual low-count last group joins its neighbour. Within a merged
group, the grid rows carry the same weight. Each probe is merged on its own
counts, because the hit proton's LFG Fermi edge (nu-bar) sits lower than
the hit neutron's.

nu (hit neutron) and nu-bar (hit proton) get separate columns, w_nu and
w_nubar. When their AR25/AR23 ratios agree within statistics (chi2/ndf below
--pool-chi2) the pooled ratio is written to both columns. The calculator
uses w_nu for nu_mu / nu_e and w_nubar for nu_mu-bar / nu_e-bar.

Also writes AR23_AR25_pmiss/results/pmiss_hists.csv (fine 10 MeV/c
histograms, 0-1 GeV/c, raw counts per sample), the plots
AR23_AR25_pmiss/ar23_ar25_pmiss_{numu,numubar}.{png,pdf}, and
AR23_AR25_pmiss/results/build_meta.json.

Usage:
  ./venv/bin/python scripts/build_ar23_to_ar25_pmiss_table.py <gst_dir>
      [--min-count 2000] [--pool-chi2 2.0]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

PMAX = 0.3                       # GeV/c: weighted window [0, PMAX)
FINE = np.round(np.arange(0.0, 1.0 + 1e-9, 0.01), 3)   # 10 MeV/c
TUNES = {"AR23": "AR23_20i_00_000", "AR25": "AR25_20i_00_000"}
PROBES = {"nu": "numu", "nubar": "numubar"}

OUT_TABLE = os.path.join(REPO, "data", "ar23_to_ar25_pmiss.csv")
OUT_DIR = os.path.join(REPO, "AR23_AR25_pmiss")


def load_pmiss(gst_dir, tune, probe):
    files = sorted(glob.glob(os.path.join(
        gst_dir, f"{TUNES[tune]}_{PROBES[probe]}", "gst.*.root")))
    if not files:
        raise SystemExit(f"no gst files for {tune} {probe} under {gst_dir}")
    parts = []
    n_tot = 0
    for f in files:
        a = uproot.open(f)["gst"].arrays(
            ["qel", "cc", "pxn", "pyn", "pzn", "hitnuc", "neu"], library="np")
        n_tot += len(a["qel"])
        # nucleon QE only (no hyperon production): hit n for nu, hit p for nu-bar
        hit = 2112 if probe == "nu" else 2212
        m = (a["qel"] == 1) & (a["cc"] == 1) & (a["hitnuc"] == hit)
        parts.append(np.sqrt(a["pxn"][m] ** 2 + a["pyn"][m] ** 2
                             + a["pzn"][m] ** 2))
    p = np.concatenate(parts)
    print(f"  {tune} {probe}: {len(files)} files, {n_tot} events, "
          f"{len(p)} CC nucleon QE")
    return p, len(files), n_tot


def merge_groups(c23, c25, min_count):
    """Greedy left-to-right merge of the fine window bins until both counts
    reach min_count; a short last group joins its neighbour. Returns a list
    of fine-bin index lists."""
    groups, cur = [], []
    for i in range(len(c23)):
        cur.append(i)
        if c23[cur].sum() >= min_count and c25[cur].sum() >= min_count:
            groups.append(cur)
            cur = []
    if cur:
        if groups:
            groups[-1] = groups[-1] + cur
        else:
            groups.append(cur)
    return groups


def group_ratio(c23, c25, groups):
    """Unit-normalised AR25/AR23 ratio per merged group, expanded back onto
    the fine bins (constant within a group), with its statistical error."""
    g23 = np.array([c23[g].sum() for g in groups], dtype=float)
    g25 = np.array([c25[g].sum() for g in groups], dtype=float)
    wg, eg = ratio(g23, g25)
    w, e = np.empty(len(c23)), np.empty(len(c23))
    for g, wv, ev in zip(groups, wg, eg):
        w[g], e[g] = wv, ev
    return w, e, wg, eg


def ratio(c23, c25):
    """Unit-normalised AR25/AR23 ratio and its statistical error."""
    n23, n25 = c23.sum(), c25.sum()
    w = (c25 / n25) / (c23 / n23)
    err = w * np.sqrt(1.0 / c25 + 1.0 / c23)
    return w, err


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gst_dir")
    ap.add_argument("--min-count", type=int, default=2000)
    ap.add_argument("--pool-chi2", type=float, default=2.0)
    args = ap.parse_args()

    p, meta = {}, {"inputs": {}}
    for t in TUNES:
        for pr in PROBES:
            p[t, pr], nf, nt = load_pmiss(args.gst_dir, t, pr)
            meta["inputs"][f"{t}_{pr}"] = dict(tune=TUNES[t], files=nf,
                                               events=nt, cc_qe=len(p[t, pr]))

    # fine histograms (raw counts) for the plot / validation
    fine = {k: np.histogram(v, FINE)[0] for k, v in p.items()}
    os.makedirs(os.path.join(OUT_DIR, "results"), exist_ok=True)
    with open(os.path.join(OUT_DIR, "results", "pmiss_hists.csv"), "w") as f:
        cols = [f"{t}_{pr}" for t in TUNES for pr in PROBES]
        f.write("pmiss_lo,pmiss_hi," + ",".join(cols) + "\n")
        for i in range(len(FINE) - 1):
            f.write(f"{FINE[i]:.3f},{FINE[i + 1]:.3f},"
                    + ",".join(str(fine[t, pr][i]) for t in TUNES
                               for pr in PROBES) + "\n")

    for k, v in p.items():
        meta["inputs"][f"{k[0]}_{k[1]}"]["frac_above_pmax"] = float(
            np.mean(v >= PMAX))

    nwin = int(round(PMAX / 0.01))
    edges = FINE[:nwin + 1]
    win = {k: v[:nwin] for k, v in fine.items()}

    # nu vs nu-bar: compare the ratios on common groups (merged on the
    # smaller count of the two probes) before deciding whether to pool
    cmin = {t: np.minimum(win[t, "nu"], win[t, "nubar"]) for t in TUNES}
    common_g = merge_groups(cmin["AR23"], cmin["AR25"], args.min_count)
    _, _, wn, en = group_ratio(win["AR23", "nu"], win["AR25", "nu"], common_g)
    _, _, wb, eb = group_ratio(win["AR23", "nubar"], win["AR25", "nubar"],
                               common_g)
    chi2 = float(np.sum((wn - wb) ** 2 / (en ** 2 + eb ** 2)))
    ndf = len(common_g) - 1       # one normalisation constraint
    pooled = chi2 / ndf < args.pool_chi2
    print(f"nu vs nu-bar AR25/AR23 shape ratio: chi2/ndf = {chi2:.1f}/{ndf}"
          f" -> {'pooled' if pooled else 'separate columns'}")

    # the weight itself: each probe merged on its own counts
    samples = ({"nu": ("nu", "nubar"), "nubar": ("nu", "nubar")} if pooled
               else {"nu": ("nu",), "nubar": ("nubar",)})
    w, e, groups = {}, {}, {}
    for pr, use in samples.items():
        c23 = sum(win["AR23", u] for u in use)
        c25 = sum(win["AR25", u] for u in use)
        groups[pr] = merge_groups(c23, c25, args.min_count)
        w[pr], e[pr], _, _ = group_ratio(c23, c25, groups[pr])
        # shape-only closure: sum h23 * w == 1 in the window
        assert abs(np.sum(c23 / c23.sum() * w[pr]) - 1.0) < 1e-9, pr
        print(f"  {pr}: {len(groups[pr])} merged bins, edges [MeV/c] "
              + " ".join(f"{1e3 * edges[g[0]]:.0f}" for g in groups[pr])
              + f" {1e3 * PMAX:.0f}")

    with open(OUT_TABLE, "w") as f:
        f.write("# AR23_20i_00_000 -> AR25_20i_00_000 CC QE pmiss shape weight "
                "(scripts/build_ar23_to_ar25_pmiss_table.py)\n")
        f.write("# pmiss in GeV/c; weight 1 at pmiss >= last pmiss_hi; "
                "adjacent rows with equal w are one merged bin\n")
        f.write("pmiss_lo,pmiss_hi,w_nu,w_nubar,err_nu,err_nubar\n")
        for i in range(nwin):
            f.write(f"{edges[i]:.3f},{edges[i + 1]:.3f},{w['nu'][i]:.6f},"
                    f"{w['nubar'][i]:.6f},{e['nu'][i]:.6f},{e['nubar'][i]:.6f}\n")
    print(f"wrote {OUT_TABLE} ({nwin} rows)")

    meta.update(pmax=PMAX, min_count=args.min_count,
                merged_edges={pr: [float(edges[g[0]]) for g in groups[pr]]
                              + [PMAX] for pr in groups},
                nu_nubar_chi2=chi2, ndf=ndf, pooled=bool(pooled),
                genie="v3_06_02_sbn4 (SBNSoftware/Generator tag)",
                splines={"AR23": "genie_xsec v3_06_00 AR2320i00000-k250-e1000",
                         "AR25": "genie_xsec v3_06_02_sbn2 AR2520i00000-k250-e1000"},
                flux="BNB may06 CV at MiniBooNE (sbndata v01_00 h103 / h104)")
    with open(os.path.join(OUT_DIR, "results", "build_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    plot(p, edges, w, pooled)


def plot(p, edges, w, pooled):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    COL = {"AR23": "#2a78d6", "AR25": "#eb6834", "rw": "#1baf7a"}
    plt.rcParams.update({
        "font.size": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": True, "axes.spines.right": True,
        "legend.frameon": False, "figure.dpi": 130})

    bins = FINE[FINE <= 0.5 + 1e-9]
    x = 1e3 * bins                                      # MeV/c
    bw = np.diff(x)
    for pr, stem in (("nu", "numu"), ("nubar", "numubar")):
        fig, (ax, axr) = plt.subplots(2, 1, figsize=(6.4, 6), sharex=True,
                                      gridspec_kw=dict(height_ratios=[3, 1.3]))
        a23, a25 = p["AR23", pr], p["AR25", pr]
        wi = np.ones(len(a23))
        inw = a23 < PMAX
        wi[inw] = w[pr][np.digitize(a23[inw], edges) - 1]
        # each curve as a probability density (per MeV/c), AR23 normalised to
        # 1; AR25 to the same yield below PMAX (shape-only weight)
        h23 = np.histogram(a23, bins)[0] / len(a23) / bw
        hrw = np.histogram(a23, bins, weights=wi)[0] / len(a23) / bw
        s25 = np.mean(a23 < PMAX) / np.sum(a25 < PMAX)
        h25 = np.histogram(a25, bins)[0] * s25 / bw
        ax.stairs(h23, x, color=COL["AR23"], lw=2, label="AR23 (LFG)")
        ax.stairs(h25, x, color=COL["AR25"], lw=2, label="AR25 (SF)")
        ax.stairs(hrw, x, color=COL["rw"], lw=2, ls="--", label="AR23 to AR25")
        ax.set_ylabel("Area Normalized")
        ax.legend(fontsize=11, loc="upper right")
        axr.stairs(np.append(w[pr], 1.0), 1e3 * np.append(edges, bins[-1]),
                   color=COL["rw"], lw=2, baseline=None)
        axr.axhline(1.0, color=INK2, lw=0.8, ls=":")
        axr.set_ylabel("Weight")
        axr.set_xlabel(r"$p_{miss}$ [MeV/c]")
        axr.set_xlim(0, 1e3 * bins[-1])
        fig.tight_layout()
        fig.subplots_adjust(hspace=0.02)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT_DIR, f"ar23_ar25_pmiss_{stem}.{ext}"))
        plt.close(fig)
        print(f"wrote {OUT_DIR}/ar23_ar25_pmiss_{stem}.png/.pdf")


if __name__ == "__main__":
    main()
