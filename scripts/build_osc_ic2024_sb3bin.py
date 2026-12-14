#!/usr/bin/env python3
"""Build the osc_sterile_ic2024_sb3bin weight table, and its MC-only plots.

The GUMPLE three-bin signal box {1p del_p < 0.3, 1p 0.3 <= del_p < 0.6,
Mp del_p < 0.6} (cafpyana mcdata_comparison_gumple.SB3_VAR at
mcdata_constraint_gumple.SB3_CUT = "PID 1p+Mp lt06dp") is filled from the
CV MC (+ dirt) of the sbn-rewgted-29 GUMPLE .df files, loaded with the cafpyana
GUMPLE loader exactly as mdc.prepare_detector loads its MC half. Data is never
loaded: no on-beam / off-beam file is opened and no POT normalization to data
is computed. Each MC sample is weighted cvwgt * 1e20 / its own POT.

For each IceCube 2024 point (fakedata.calculators.osc_sterile.POINTS):

  1. the reco three-bin spectrum of ICARUS Run 2 + Run 4, null and
     oscillated (numu_survival at each event's own `baseline` and true_E,
     nu_mu / nu_mu-bar CC and NC);
  2. the migration matrix N[reco bin, true category] of the same events, the
     true category from osc_sterile.sb3_true_category (protons > 50 MeV KE);
  3. D'Agostini unfolding (fakedata.unfold, prior = MC truth) of the
     oscillated reco spectrum, N_ITER iterations; the weight per true
     category is unfolded / null-truth (absolute).

The table is hard-coded in fakedata/calculators/osc_sterile.py between the
BEGIN/END SB3BIN TABLE markers.

Plots (MC only), in --plotdir: for SBND, ICARUS Run 2 and ICARUS Run 4, the
reco three-bin spectrum null vs the exact oscillation (per-event P at the
event's baseline) vs the fake-data weight (the table, by true category),
area-normalized, with the absolute and the shape ratio to null; and the table
vs the direct true-category ratio. ICARUS is blinded in normalization: nothing
here is normalized to ICARUS data and no POT is printed.

Two steps. --load runs in a python that can import the cafpyana GUMPLE code
(e.g. /Users/gputnam-local/Work/fitter/env/bin/python), one subprocess per
detector, and caches the selected rows as <cache-dir>/<det>.npz. Everything
else needs only numpy + matplotlib and reads the cache.

Usage:
    PY=/Users/gputnam-local/Work/fitter/env/bin/python
    $PY scripts/build_osc_ic2024_sb3bin.py --load        # all three detectors
    $PY scripts/build_osc_ic2024_sb3bin.py [--write | --check] [--n-iter 50]

--write replaces the table in osc_sterile.py; --check exits 1 if the table
there differs from a fresh build (by more than the printed precision).
"""

import argparse
import os
import re
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from fakedata.calculators import osc_sterile                     # noqa: E402
from fakedata.calculators.osc_sterile import (                   # noqa: E402
    POINTS, SB3_CATEGORIES, SB3_KE_THRESHOLD, numu_survival,
    sb3_true_category)
from fakedata.unfold import dagostini, refold                    # noqa: E402

MODULE = os.path.join(REPO, "fakedata", "calculators", "osc_sterile.py")
DEFAULT_CAFPYANA = "/Users/gputnam/Work/osc/cafpyana"
DEFAULT_DF_DIR = "/Users/gputnam/Work/osc/sbn-rewgted-29/"
DEFAULT_CACHE = os.path.join(REPO, "output", "sb3bin_build")
DEFAULT_PLOTDIR = os.path.join(REPO, "validation", "plots", "osc_sterile_sb3bin_build")

DETECTORS = ["SBND", "ICARUS Run2", "ICARUS Run4"]
TABLE_DETECTORS = ["ICARUS Run2", "ICARUS Run4"]
FLAVORS = (14, -14)
RECO_LABELS = ["1p $\\delta p<0.3$", "1p $0.3\\leq\\delta p<0.6$", "Mp $\\delta p<0.6$"]
TRUE_LABELS = ["1p $\\delta p<0.3$", "1p $0.3$-$0.6$", "Mp $\\delta p<0.6$", "other"]
# 50 (as osc_sterile_ic2024_unfolded); see the convergence printout
N_ITER = 50
DIGITS = 6
BEGIN = "# BEGIN SB3BIN TABLE"
END = "# END SB3BIN TABLE"


def cache_path(cache_dir, det):
    return os.path.join(cache_dir, det.replace(" ", "-") + ".npz")


# ---------------------------------------------------------------------------
# step 1: MC-only load (cafpyana python)
# ---------------------------------------------------------------------------

def load_one(det, args):
    """Load det's CV MC + dirt with the GUMPLE loader, build the stage cuts as
    mdc.prepare_detector does, and cache the rows at SB3_CUT."""
    gump = os.path.join(args.cafpyana, "analysis_village", "gump")
    for p in (gump, args.cafpyana):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(gump)
    import pandas as pd
    import loaddf
    import mcdata_comparison_gumple as mdc
    import mcdata_constraint_gumple as mcc

    mcc.add_union_stage()
    files = mdc.detector_files(det, args.df_dir)
    parts = []
    for kind, flist, kw in (("mc", files["MC_FILES"], dict(reweight_aFF=True, pot_univ=True)),
                            ("dirt", files["DIRT_FILES"], dict(include_syst=False))):
        if not flist:
            continue
        print(">>> %s: loading %s (%d files)" % (det, kind, len(flist)), flush=True)
        df, _, pot = loaddf.loadl(flist, njob=min(len(flist), args.njob), detector=det,
                                  preselection=mdc.FV, **kw)
        df["_w"] = df.cvwgt * (1e20 / pot)
        df["_dirt"] = kind == "dirt"
        parts.append(df)
    df = pd.concat(parts, ignore_index=True, sort=False)
    del parts
    for v, vname in zip(mdc.extravars, mdc.extravarnames):
        df[vname] = v(df)
    for c, cname in zip(mdc.STAGE_CUTS, mdc.STAGE_CUTNAMES):
        df[cname] = mdc._stage_mask(c, cname, df)
    mdc.add_dp_cuts(df)

    sel = df[df[mcc.SB3_CUT].astype(bool)]
    reco = np.floor(sel[mdc.SB3_VAR].to_numpy(dtype=np.float64)).astype(int)
    if np.any((reco < 0) | (reco > 2)):
        raise RuntimeError("rows at %s outside the three SB3 bins" % mcc.SB3_CUT)
    out = dict(
        reco=reco,
        w=sel["_w"].to_numpy(dtype=np.float64),
        dirt=sel["_dirt"].to_numpy(dtype=bool),
        true_E=sel["true_E"].to_numpy(dtype=np.float64),
        true_pdg=sel["true_pdg"].to_numpy(dtype=np.float64),
        true_isnc=sel["true_isnc"].to_numpy(dtype=np.float64),
        true_p_p=sel["true_p_p"].to_numpy(dtype=np.float64),
        true_p2_p=sel["true_p2_p"].to_numpy(dtype=np.float64),
        true_delp_psum50=sel["true_delp_psum50"].to_numpy(dtype=np.float64),
        baseline=sel["baseline"].to_numpy(dtype=np.float64),
        sb3_cut=np.array(mcc.SB3_CUT), df_dir=np.array(os.path.abspath(args.df_dir)),
        files=np.array([os.path.basename(f) for f in files["MC_FILES"] + files["DIRT_FILES"]]))
    os.makedirs(args.cache_dir, exist_ok=True)
    np.savez_compressed(cache_path(args.cache_dir, det), **out)
    print(">>> %s: cached %d selected rows (%d dirt) -> %s"
          % (det, len(reco), int(out["dirt"].sum()), cache_path(args.cache_dir, det)), flush=True)
    return 0


def load_all(args):
    rc = 0
    for det in args.detectors:
        cmd = [sys.executable, os.path.abspath(__file__), "--load-one", det,
               "--cafpyana", args.cafpyana, "--df-dir", args.df_dir,
               "--cache-dir", args.cache_dir, "--njob", str(args.njob)]
        r = subprocess.run(cmd)
        if r.returncode:
            print("!!! %s load FAILED (exit %d)" % (det, r.returncode), flush=True)
            rc = r.returncode
    return rc


# ---------------------------------------------------------------------------
# step 2: unfolding (numpy only)
# ---------------------------------------------------------------------------

def read_cache(cache_dir, det):
    p = cache_path(cache_dir, det)
    if not os.path.exists(p):
        sys.exit("no cache %s; run with --load first (in the cafpyana python)" % p)
    z = np.load(p)
    d = {k: z[k] for k in z.files}
    d["cat"] = sb3_true_category(d["true_pdg"], d["true_isnc"], d["true_p_p"],
                                 d["true_p2_p"], d["true_delp_psum50"])
    return d


def p_osc(d, label):
    """Per-event survival probability at the event's own baseline; 1 off
    nu_mu / nu_mu-bar and where true_E or baseline is unfilled."""
    dm2, s22 = POINTS[label]
    e, l_m = d["true_E"], d["baseline"]
    m = (np.isin(d["true_pdg"], FLAVORS) & np.isfinite(e) & (e > 0)
         & np.isfinite(l_m) & (l_m > 0))
    p = np.ones(len(e))
    p[m] = numu_survival(e[m], dm2, s22, l_m[m] / 1000.0)
    return p


def hist3(reco, w):
    return np.bincount(reco, weights=w, minlength=3)[:3]


def build(dets, n_iter):
    d = {k: np.concatenate([x[k] for x in dets]) for k in ("reco", "cat", "w")}
    mig = np.zeros((3, 4))
    np.add.at(mig, (d["reco"], d["cat"]), d["w"])
    null_reco, null_true = mig.sum(axis=1), mig.sum(axis=0)
    res = {}
    for label in POINTS:
        p = np.concatenate([p_osc(x, label) for x in dets])
        osc_reco = hist3(d["reco"], d["w"] * p)
        osc_true = np.bincount(d["cat"], weights=d["w"] * p, minlength=4)
        iters = dagostini(mig, osc_reco, n_iter)
        res[label] = dict(weights=iters[-1] / null_true, direct=osc_true / null_true,
                          reco_ratio=osc_reco / null_reco,
                          closure=[refold(mig, u) / osc_reco - 1 for u in iters],
                          trace=[u / null_true for u in iters])
    return res, dict(mig=mig, null_reco=null_reco, null_true=null_true)


def table_block(res, n_iter):
    lines = [
        f"{BEGIN} -- generated by scripts/build_osc_ic2024_sb3bin.py;",
        "# do not edit by hand (regenerate with --write).",
        f"#   input:  ICARUS Run2 + Run4 CV MC + dirt, sbn-rewgted-29 GUMPLE .df,",
        f"#           selected at 'PID 1p+Mp lt06dp', cvwgt * 1e20 / sample POT",
        f"#   true:   sb3_true_category, proton KE > {SB3_KE_THRESHOLD * 1e3:g} MeV;"
        f" columns {', '.join(SB3_CATEGORIES)}",
        f"#   D'Agostini iterations: {n_iter}",
        f"SB3_N_ITER = {n_iter}",
        "SB3_WEIGHTS = {",
    ]
    for label, r in res.items():
        vals = ", ".join(f"{x:.{DIGITS}f}" for x in r["weights"])
        lines.append(f'    "{label}": np.array([{vals}]),')
    lines += ["}", END]
    return "\n".join(lines) + "\n"


def report(res, info, n_iter):
    np.set_printoptions(linewidth=200, precision=5, suppress=True)
    mig = info["mig"]
    print("ICARUS Run2+Run4 selected MC (relative only; ICARUS is blinded in normalization)")
    print("  reco-bin fractions        : %s" % (info["null_reco"] / info["null_reco"].sum()))
    print("  true-category fractions   : %s  (%s)"
          % (info["null_true"] / info["null_true"].sum(), ", ".join(SB3_CATEGORIES)))
    print("  P(true | reco) rows = reco bins:")
    print(mig / mig.sum(axis=1, keepdims=True))
    for label, r in res.items():
        dm2, s22 = POINTS[label]
        print(f"\n== {label}: dm2 = {dm2} eV^2, sin^2(2th) = {s22}")
        print(f"  reco ratio osc/null       : {r['reco_ratio']}")
        print(f"  direct true ratio         : {r['direct']}")
        print(f"  unfolded weight (it {n_iter:2d})  : {r['weights']}")
        for i in sorted({1, 2, 5, 10, 20, n_iter // 2, n_iter}):
            if i <= n_iter:
                print(f"    iter {i:3d}: weight {r['trace'][i-1]}  "
                      f"refold-1 max {np.max(np.abs(r['closure'][i-1])):.2e}")


# ---------------------------------------------------------------------------
# plots (MC only)
# ---------------------------------------------------------------------------

def make_plots(all_dets, res, plotdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.join(REPO, "validation"))
    from common import C, INK, INK2

    os.makedirs(plotdir, exist_ok=True)
    labels = list(POINTS)
    x = np.arange(3)
    rows = []

    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(3, len(all_dets), figsize=(5 * len(all_dets), 9.2),
                             sharex=True, sharey="row",
                             gridspec_kw=dict(height_ratios=[1.3, 1, 1]))
    axes = axes.reshape(3, -1)
    for j, (det, d) in enumerate(all_dets.items()):
        null = hist3(d["reco"], d["w"])
        a0, a1, a2 = axes[:, j]
        frac = null / null.sum()
        bars = a0.bar(x, frac, 0.55, color="#c3c2b7")
        a0.bar_label(bars, labels=[f"{f:.3f}" for f in frac], color=INK2, fontsize=9, padding=2)
        a0.set_ylim(0, 0.62)
        for k, label in enumerate(labels):
            exact = hist3(d["reco"], d["w"] * p_osc(d, label))
            fake = hist3(d["reco"], d["w"] * osc_sterile.SB3_WEIGHTS_BUILT[label][d["cat"]])
            for ax, ex, fk in ((a1, exact / null, fake / null),
                               (a2, (exact / exact.sum()) / frac, (fake / fake.sum()) / frac)):
                ax.plot(x, ex, "o-", color=C[k], lw=2, ms=8)
                ax.plot(x, fk, "s--", color=C[k], lw=2, ms=8, mfc="white", mew=2)
            rows.append((det, label, exact / null, fake / null))
        a0.set_title(det, color=INK, fontsize=13, fontweight="bold")
        for ax in (a1, a2):
            ax.axhline(1, color=INK2, lw=1, ls=":")
        a2.set_xticks(x)
        a2.set_xticklabels(RECO_LABELS)
    axes[0, 0].set_ylabel("null MC, area normalized", color=INK2)
    axes[1, 0].set_ylabel("osc / null (absolute)", color=INK2)
    axes[2, 0].set_ylabel("osc / null (shape)", color=INK2)
    handles = [Line2D([], [], color=C[k], lw=2,
                      label=f"{lab}: $\\Delta m^2_{{41}}$ = {POINTS[lab][0]:g} eV$^2$, "
                            f"$\\sin^2 2\\theta_{{24}}$ = {POINTS[lab][1]:g}")
               for k, lab in enumerate(labels)]
    handles += [Line2D([], [], color=INK2, marker="o", lw=2, ms=8,
                       label="exact: per-event P at the event's own baseline"),
                Line2D([], [], color=INK2, marker="s", ls="--", lw=2, ms=8, mfc="white", mew=2,
                       label="fake-data weight: unfolded true-category table")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("GUMPLE three-bin signal box (PID 1p+Mp, $\\delta p<0.6$), MC only (CV + dirt): "
                 "IceCube 2024 3+1 points", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(plotdir, f"sb3bin_osc_mc.{ext}"), dpi=130)
    plt.close(fig)

    # the table vs the direct true-category ratio
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xt = np.arange(4)
    for k, label in enumerate(labels):
        ax.plot(xt, res[label]["weights"], "s-", color=C[k], lw=2, ms=8, label=f"{label}: unfolded (table)")
        ax.plot(xt, res[label]["direct"], "o:", color=C[k], lw=1.5, ms=7, mfc="white", mew=2,
                label=f"{label}: direct true ratio")
    ax.axhline(1, color=INK2, lw=1, ls=":")
    ax.set_xticks(xt)
    ax.set_xticklabels(TRUE_LABELS)
    ax.set_xlabel("True category (protons > 50 MeV KE)", color=INK2)
    ax.set_ylabel("Weight", color=INK2)
    ax.set_title("osc_sterile_ic2024_sb3bin table (ICARUS Run2+Run4)", color=INK)
    ax.grid(axis="y", color="#e6e5df", lw=0.8)
    ax.legend(fontsize=7.5, frameon=False, ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(plotdir, f"sb3bin_weights.{ext}"), dpi=130)
    plt.close(fig)

    tsv = os.path.join(plotdir, "sb3bin_osc_mc_ratios.tsv")
    with open(tsv, "w") as fo:
        fo.write("detector\tpoint\texact_1plodp\texact_1phidp\texact_Mp\t"
                 "fake_1plodp\tfake_1phidp\tfake_Mp\n")
        for det, label, ex, fk in rows:
            fo.write("%s\t%s\t%s\t%s\n" % (det, label, "\t".join("%.5f" % v for v in ex),
                                           "\t".join("%.5f" % v for v in fk)))
    print("\nreco three-bin ratio to null (absolute), exact vs fake-data weight:")
    for det, label, ex, fk in rows:
        print(f"  {det:12s} {label:8s} exact {ex}  fake {fk}")
    print(f"wrote {plotdir}/sb3bin_osc_mc.{{png,pdf}}, sb3bin_weights.{{png,pdf}}, {os.path.basename(tsv)}")


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--load", action="store_true", help="(re)load the MC into the cache")
    ap.add_argument("--load-one", metavar="DET", help=argparse.SUPPRESS)
    ap.add_argument("--detectors", nargs="+", default=DETECTORS)
    ap.add_argument("--cafpyana", default=DEFAULT_CAFPYANA)
    ap.add_argument("--df-dir", default=DEFAULT_DF_DIR)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--njob", type=int, default=4)
    ap.add_argument("--plotdir", default=DEFAULT_PLOTDIR)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--n-iter", type=int, default=N_ITER)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if args.load_one:
        return load_one(args.load_one, args)
    if args.load:
        return load_all(args)

    tab = [read_cache(args.cache_dir, det) for det in TABLE_DETECTORS]
    res, info = build(tab, args.n_iter)
    report(res, info, args.n_iter)
    block = table_block(res, args.n_iter)
    osc_sterile.SB3_WEIGHTS_BUILT = {k: r["weights"] for k, r in res.items()}

    if not args.no_plots:
        dets = {det: (tab[TABLE_DETECTORS.index(det)] if det in TABLE_DETECTORS
                      else read_cache(args.cache_dir, det)) for det in DETECTORS
                if os.path.exists(cache_path(args.cache_dir, det))}
        make_plots(dets, res, args.plotdir)

    if args.check:
        bad = [] if osc_sterile.SB3_N_ITER == args.n_iter else ["SB3_N_ITER"]
        for label, r in res.items():
            have = osc_sterile.SB3_WEIGHTS.get(label)
            if (have is None or have.shape != r["weights"].shape
                    or np.max(np.abs(have - r["weights"])) > 10 ** -DIGITS):
                bad.append(f"SB3_WEIGHTS[{label}]")
        if bad:
            print(f"\n--check: MISMATCH in {', '.join(bad)}; regenerate with --write")
            return 1
        print("\n--check: table in osc_sterile.py matches a fresh build")
        return 0
    if args.write:
        src = open(MODULE).read()
        pat = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n", re.S)
        if not pat.search(src):
            sys.exit(f"no {BEGIN} ... {END} block in {MODULE}")
        with open(MODULE, "w") as f:
            f.write(pat.sub(lambda _: block, src, count=1))
        print(f"\nwrote table to {MODULE}")
    else:
        print("\n" + block)
    return 0


if __name__ == "__main__":
    sys.exit(main())
