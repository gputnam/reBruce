#!/usr/bin/env python3
"""Validation plots for the mec_bdt calculator, the port of the nusystematics
ValenciaExc2p2hReweighter (release/sbn3; fcl
ValenciaExc2p2h_reweight.ToolConfig.fcl): AR23/SuSAv2 CC MEC -> exclusive-
Valencia 2p2h with one hep_ml GBReweighter BDT per pre-FSI nucleon pair (pp,
pn; Zihao Lin), weight = exp(BDT) * SCALE_FACTOR_{PP,PN}.

Features [N1 px, py, pz, N2 px, py, pz, mu py, mu pz] in the reaction frame
(nu +z, y_hat = -mu_T/|mu_T|, x_hat = (-y_hat_y, y_hat_x)); pp: N1 = higher-KE
proton; pn: N1 = proton, N2 = neutron. The calculator builds them from the
sBruce genie_prefsi_* momenta (nu/lepton frame: z = nu, y = lepton pT,
x = y cross z) by flipping the y components.

On the CV MC sBruce files this script runs the real calculator and checks /
plots, per detector (cvwgt-weighted):

  domain            w != 1 by flavour x CC/NC x mode, for mec_bdt and for
                    the stored SuSAToVal q0-binned knob product at label +1
  weight_hists      weight distributions (mec_bdt; knob +1)
  frame             sBruce lepton px / py in the stored frame (px == 0,
                    py >= 0) and transverse-momentum balance of the features
  features_{pp,pn}  the 8 BDT inputs as fed, per channel, over that channel's
                    training source (AR23 SuSAv2 C12, ICARUS BNB) and target
                    (Valencia) CSVs (area-normalized)
  ordering          pp |p_sub| / |p_lead| in sBruce and the training CSVs
  xflip             ln(w(px -> -px) / w), per channel
  weight_vs_kin     cvwgt-weighted mean weight (16-84% band) vs q0, q3, Enu,
                    W, p_mu, cos theta_mu, |p_N1|, per channel
  knob_compare      nominal, mec_bdt and SuSAToVal knob +1 distributions of
                    q0, q3, Enu, p_mu, cos theta_mu on numu CC MEC
  knob_q3q0         mean mec_bdt and knob +1 weight in (q3, q0)
  pairs             pre-FSI nucleon-pair content of CC numu / numubar / NC MEC

Checks:
  * nusystematics port: an independent, literal transcription of
    ValenciaExc2p2hReweighter::BDTFeaturesWrapper / GetEventResponse (general
    mu_T rotation; pp N1/N2 by kinetic energy, pn by pdg) and of
    utility/BDTReweighter_json.hh (per-event scalar tree walk, float32 feature
    vs float64 threshold, score = init + sum lr*leaf, exp), with the fcl
    scale factors, reproduces the calculator weight on every sBruce event;
  * each JSON reproduces its training-source CSV 'weight' column;
  * the fcl scale factors ~= N / sum(w) over the training-source CSVs (the
    tool's stated definition; it used 3M events, the CSVs are a subset);
  * stored frame; mask closure (w == 1 outside numu CC MEC pp/pn; numubar,
    NC, nn untouched); fraction at the driver clip; knob orientation.

The training CSVs live in TRAIN_DIR (copied from icarusgpvm:
/exp/icarus/data/users/zihaolin/MC_outputs/bdtreweighters_json/
bdt_train_2p2h_csv/); checks needing them are skipped if absent.

Writes validation/plots/mec_bdt/*.png, mec_bdt.pdf and summary.txt.

Usage: ./venv/bin/python validation/mec_bdt/validate_mec_bdt.py
           [--max-files N] [files...]
"""

import json
import math
import os
import struct
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
import numpy as np                                           # noqa: E402
from matplotlib.colors import TwoSlopeNorm                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))

import common                                                # noqa: E402
from common import C, INK, INK2, GRID, NOM_COLOR, RW_COLOR   # noqa: E402

from fakedata.bdt import GBReweighterJSON                    # noqa: E402
from fakedata.calculator import WEIGHT_CLIP                  # noqa: E402
from fakedata.calculators.mec_bdt import (                   # noqa: E402
    BRANCHES, MODEL_PN_PATH, MODEL_PP_PATH, SCALE_FACTOR_PN, SCALE_FACTOR_PP,
    MECBDTCalculator)
from fakedata.sbruce import MODE_MEC, valid                  # noqa: E402

TRAIN_DIR = "/Users/gputnam/Work/osc/MEC-BDT-JSON"
TRAIN_ROWS = 200000
CH = {
    "pp": dict(src="AR23SuSAv2_ICARUS_BNB_2p2h_pp_states.csv",
               tgt="newValencia_ICARUS_BNB_2p2h_pp_states.csv",
               n2="subleading_proton", model=MODEL_PP_PATH, sf=SCALE_FACTOR_PP,
               label=["p1 px", "p1 py", "p1 pz", "p2 px", "p2 py", "p2 pz",
                      "mu py", "mu pz"]),
    "pn": dict(src="AR23SuSAv2_ICARUS_BNB_2p2h_pn_states.csv",
               tgt="newValencia_ICARUS_BNB_2p2h_pn_states.csv",
               n2="leading_neutron", model=MODEL_PN_PATH, sf=SCALE_FACTOR_PN,
               label=["p px", "p py", "p pz", "n px", "n py", "n pz",
                      "mu py", "mu pz"]),
}
for _c in CH.values():
    _c["feats"] = ([f"leading_proton_p{x}" for x in "xyz"]
                   + [f"{_c['n2']}_p{x}" for x in "xyz"]
                   + ["leading_muon_py", "leading_muon_pz"])

KNOB = "multisigma_MECq0q3InterpWeighting_SBN_v3_SuSAToVal_MECResponse_q0bin{}"
Q0_EDGES = [0.0, 0.2, 0.4, 0.6, 10.0]
M_P, M_N = 0.938272, 0.939565
EXTRA = ["cvwgt", "genie_q0", "genie_q3", "genie_Enu", "genie_W"]


# ------------------------------------------------- nusystematics port

class NusystBDT:
    """Literal per-event port of nusystematics utility/BDTReweighter_json.hh
    (independent of fakedata.bdt)."""

    def __init__(self, path):
        with open(path) as f:
            m = json.load(f)
        assert m["format"] == "hep_ml_gb_reweighter" and m["format_version"] == 1
        assert m["input_precision"] == "float32"
        assert m["threshold_precision"] == "float64"
        assert m["non_finite_policy"] == "reject"
        self.n_features = m["n_features"]
        self.lr = m["learning_rate"]
        self.init = m["initial_step"]
        self.trees = [t["nodes"] for t in m["trees"]]

    @staticmethod
    def _f32(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    def predict_weight(self, features):
        assert len(features) == self.n_features
        assert all(math.isfinite(x) for x in features)
        fv = [self._f32(x) for x in features]
        score = self.init
        for nodes in self.trees:
            i = 0
            while not nodes[i]["is_leaf"]:
                nd = nodes[i]
                i = nd["left"] if fv[nd["feature"]] <= nd["threshold"] else nd["right"]
            score = score + self.lr * nodes[i]["value"]
        return math.exp(score)


def nusyst_features(mu, n1, n2):
    """ValenciaExc2p2hReweighter::BDTFeaturesWrapper, given N1, N2."""
    mu_py_new = -math.sqrt(mu[0] * mu[0] + mu[1] * mu[1])
    vy = (mu[0] / mu_py_new, mu[1] / mu_py_new)
    vx = (-vy[1], vy[0])
    return [n1[0] * vx[0] + n1[1] * vx[1], n1[0] * vy[0] + n1[1] * vy[1], n1[2],
            n2[0] * vx[0] + n2[1] * vx[1], n2[0] * vy[0] + n2[1] * vy[1], n2[2],
            mu_py_new, mu[2]]


def kin_e(p, m):
    return math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2 + m * m) - m


def nusyst_weight(models, ch, mu, a, b):
    """GetEventResponse full-variation (d = 1) weight. ch 'pp': a, b the two
    protons; 'pn': a the proton, b the neutron."""
    if ch == "pp":
        n1, n2 = (a, b) if kin_e(a, M_P) > kin_e(b, M_P) else (b, a)
        return models["pp"].predict_weight(nusyst_features(mu, n1, n2)) * SCALE_FACTOR_PP
    return models["pn"].predict_weight(nusyst_features(mu, a, b)) * SCALE_FACTOR_PN


# ------------------------------------------------------------- per file

def vec(a, s):
    return np.stack([a[f"genie_prefsi_{s}_p{c}"] for c in "xyz"],
                    axis=1).astype(np.float64)


def process(sb, models, port_models):
    a = sb.arrays(BRANCHES + EXTRA)
    n = sb.n_entries
    w = MECBDTCalculator().compute(sb)["fdwgt_mec_bdt"]

    v = {s: vec(a, s) for s in ("lep", "p", "p2", "n", "n2")}
    has = {s: valid(*[a[f"genie_prefsi_{s}_p{c}"] for c in "xyz"]) for s in v}
    mec = a["genie_mode"] == MODE_MEC
    numu = mec & (a["true_isnc"] == 0) & (a["true_pdg"] == 14) & has["lep"]
    pp = numu & has["p"] & has["p2"] & ~has["n"]
    pn = numu & has["p"] & has["n"] & ~has["p2"] & ~has["n2"]
    ch = np.where(pp, 1, np.where(pn, 2, 0))

    # features as the calculator feeds them (y flip), raw BDT, x-flip
    f = np.full((n, 8), np.nan)
    raw = np.ones(n)
    raw_xf = np.ones(n)
    w_port = np.ones(n)
    for code, key, partner in ((1, "pp", "p2"), (2, "pn", "n")):
        m = ch == code
        if not m.any():
            continue
        lep, n1, n2 = v["lep"][m], v["p"][m], v[partner][m]
        f[m] = np.column_stack([n1[:, 0], -n1[:, 1], n1[:, 2],
                                n2[:, 0], -n2[:, 1], n2[:, 2],
                                -lep[:, 1], lep[:, 2]])
        raw[m] = models[key].predict_weights(f[m])
        fx = f[m].copy()
        fx[:, [0, 3]] *= -1
        raw_xf[m] = models[key].predict_weights(fx)
        # independent nusystematics port, event by event
        w_port[m] = [nusyst_weight(port_models, key, mu, x, y)
                     for mu, x, y in zip(lep.tolist(), n1.tolist(), n2.tolist())]

    k = {}
    for s in (1.0, -1.0, 2.0):
        prod = np.ones(n)
        for b in range(4):
            prod *= np.nan_to_num(common.knob(sb, KNOB.format(b), s), nan=1.0)
        k[s] = prod

    lep, p1 = v["lep"], v["p"]
    return dict(genie_mode=a["genie_mode"], true_isnc=a["true_isnc"],
                true_pdg=a["true_pdg"], cvwgt=a["cvwgt"].astype(np.float64),
                w=w, w_port=w_port, raw=raw, raw_xf=raw_xf, ch=ch,
                mec=mec, numu=numu,
                **{f"has_{s}": has[s] for s in has},
                lep_px=a["genie_prefsi_lep_px"], lep_py=a["genie_prefsi_lep_py"],
                lep_p=np.linalg.norm(lep, axis=1),
                cos_mu=lep[:, 2] / np.linalg.norm(lep, axis=1),
                p1=np.linalg.norm(p1, axis=1), p2=np.linalg.norm(v["p2"], axis=1),
                q0=a["genie_q0"], q3=a["genie_q3"], enu=a["genie_Enu"],
                W=a["genie_W"],
                **{f"f{i}": f[:, i] for i in range(8)},
                k1=k[1.0], km1=k[-1.0], k2=k[2.0])


def load_csv(path, rows=TRAIN_ROWS, usecols=None):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        head = fh.readline().strip().split(",")
    if usecols is not None:
        idx = [head.index(u) for u in usecols]
        arr = np.loadtxt(path, delimiter=",", skiprows=1, max_rows=rows,
                         usecols=idx, ndmin=2)
        return {u: arr[:, i] for i, u in enumerate(usecols)}
    arr = np.loadtxt(path, delimiter=",", skiprows=1, max_rows=rows)
    return {h: arr[:, i] for i, h in enumerate(head)}


def csv_feats(c, ch):
    return np.stack([c[k] for k in CH[ch]["feats"]], axis=1)


def csv_pmag(c, which):
    return np.sqrt(sum(c[f"{which}_p{x}"] ** 2 for x in "xyz"))


# ---------------------------------------------------------------- plots

def fig_frame(d, det):
    h = d["has_lep"]
    m = d["ch"] > 0
    cv = d["cvwgt"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axs[0]
    ax.hist(d["lep_px"][h], np.linspace(-1e-6, 1e-6, 81), color=C[0])
    ax.set_xlabel("genie_prefsi_lep_px [GeV] (stored)")
    ax.set_title(f"lep px: max |px| = {np.max(np.abs(d['lep_px'][h])):.1e}",
                 fontsize=10, color=INK)
    ax = axs[1]
    ax.hist(d["lep_py"][h], np.linspace(-0.2, 1.5, 86), color=C[0])
    ax.set_xlabel("genie_prefsi_lep_py [GeV] (stored)")
    ax.set_title(f"lep py: fraction < 0 = {np.mean(d['lep_py'][h] < 0):.1e}",
                 fontsize=10, color=INK)
    ax = axs[2]
    bins = np.linspace(-1.2, 1.2, 61)
    for j, (code, lab) in enumerate(((1, "pp"), (2, "pn"))):
        s = d["ch"] == code
        if not s.any():
            continue
        sy = d["f1"][s] + d["f4"][s] + d["f6"][s]
        ax.hist(sy, bins, weights=cv[s], density=True, histtype="step", lw=2,
                color=C[j], label=f"{lab}: sum py (BDT frame), mean "
                f"{np.average(sy, weights=cv[s]):+.3f}")
    ax.set_xlabel("N1 + N2 + mu transverse y component, BDT frame [GeV]")
    ax.set_title(f"pre-FSI transverse balance ({m.sum()} events)", fontsize=10,
                 color=INK)
    ax.legend(fontsize=7)
    fig.suptitle(f"{det}: sBruce pre-FSI frame", color=INK)
    fig.tight_layout()
    return fig


def fig_features(d, det, ch, src, tgt):
    code = 1 if ch == "pp" else 2
    m = d["ch"] == code
    cv = d["cvwgt"][m]
    spec = CH[ch]
    fig, axs = plt.subplots(2, 4, figsize=(15, 7))
    rng = [(-0.8, 0.8), (-0.6, 1.6), (-0.8, 1.6), (-0.6, 0.6), (-0.6, 0.8),
           (-0.6, 0.8), (-1.6, 0.05), (-0.2, 2.2)]
    for i, ax in enumerate(axs.flat):
        bins = np.linspace(*rng[i], 61)
        ax.hist(d[f"f{i}"][m], bins, weights=cv, density=True, histtype="step",
                lw=2, color=C[0], label=f"sBruce {det} (as fed)")
        ax.hist(d[f"f{i}"][m], bins, weights=cv * d["w"][m], density=True,
                histtype="step", lw=1.2, color=C[2], label=f"sBruce {det} x mec_bdt")
        if src is not None:
            ax.hist(src[spec["feats"][i]], bins, density=True, histtype="step",
                    lw=1.5, color=INK2, ls="--", label="train source (SuSAv2 C12)")
            ax.hist(src[spec["feats"][i]], bins, weights=src["weight"], density=True,
                    histtype="step", lw=1.2, color=C[4], ls="--",
                    label="train source x BDT")
        if tgt is not None:
            ax.hist(tgt[spec["feats"][i]], bins, weights=tgt["weight"], density=True,
                    histtype="step", lw=1.5, color=C[1], label="train target (Valencia)")
        ax.set_xlabel(spec["label"][i] + " [GeV]")
        ax.set_yticks([])
    axs[0, 0].legend(fontsize=6)
    fig.suptitle(f"{det}: {ch} BDT input features (area-normalized, N={m.sum()})",
                 color=INK)
    fig.tight_layout()
    return fig


def fig_ordering(d, det, src, tgt):
    m = d["ch"] == 1
    cv = d["cvwgt"][m]
    r = d["p2"][m] / d["p1"][m]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axs[0]
    bins = np.linspace(0, 3, 61)
    ax.hist(r, bins, weights=cv, density=True, histtype="step", lw=2, color=C[0],
            label=f"sBruce {det}")
    if src is not None:
        rs = csv_pmag(src, "subleading_proton") / csv_pmag(src, "leading_proton")
        ax.hist(rs, bins, density=True, histtype="step", lw=1.5, ls="--",
                color=INK2, label=f"train source: frac > 1 = {np.mean(rs > 1):.3f}")
    if tgt is not None:
        rt = csv_pmag(tgt, "subleading_proton") / csv_pmag(tgt, "leading_proton")
        ax.hist(rt, bins, weights=tgt["weight"], density=True, histtype="step",
                lw=1.5, color=C[1],
                label=f"train target: frac > 1 = {np.average(rt > 1, weights=tgt['weight']):.3f}")
    ax.axvline(1, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("|p_subleading| / |p_leading|")
    ax.set_title("pp 'leading' / 'subleading' ordering", fontsize=10, color=INK)
    ax.legend(fontsize=8)
    ax = axs[1]
    prof(ax, r, d["w"][m], cv, np.linspace(0, 1, 21), C[0], "mec_bdt (pp)")
    ax.set_xlabel("|p_subleading| / |p_leading| (sBruce)")
    ax.set_ylabel("weight")
    ax.set_yscale("log")
    ax.set_title("weight vs momentum ratio", fontsize=10, color=INK)
    ax.legend(fontsize=8)
    fig.suptitle(f"{det}: proton ordering", color=INK)
    fig.tight_layout()
    return fig


def prof(ax, x, w, cv, bins, color, label):
    idx = np.digitize(x, bins) - 1
    mean = np.full(len(bins) - 1, np.nan)
    lo = np.full(len(bins) - 1, np.nan)
    hi = np.full(len(bins) - 1, np.nan)
    for i in range(len(bins) - 1):
        s = idx == i
        if s.sum() >= 5:
            mean[i] = np.average(w[s], weights=cv[s])
            lo[i], hi[i] = np.percentile(w[s], [16, 84])
    xc = 0.5 * (bins[1:] + bins[:-1])
    ax.fill_between(xc, lo, hi, color=color, alpha=0.15, lw=0)
    ax.plot(xc, mean, "o-", color=color, ms=3, lw=1.5, label=label)
    ax.axhline(1, color=INK2, lw=0.8, ls=":")


KIN = [("q0", "q0 [GeV]", np.linspace(0, 1.2, 25)),
       ("q3", "q3 [GeV]", np.linspace(0, 1.6, 33)),
       ("enu", "E_nu [GeV]", np.linspace(0, 3, 31)),
       ("W", "W [GeV]", np.linspace(0.8, 2.0, 25)),
       ("lep_p", "p_mu (pre-FSI) [GeV]", np.linspace(0, 2.5, 26)),
       ("cos_mu", "cos theta_mu (nu frame)", np.linspace(-1, 1, 21)),
       ("p1", "|p_N1| [GeV]", np.linspace(0, 1.5, 31))]


def fig_weight_vs_kin(d, det):
    cv = d["cvwgt"]
    fig, axs = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, (key, xl, bins) in zip(axs.flat, KIN):
        for j, (code, lab) in enumerate(((1, "mec_bdt pp"), (2, "mec_bdt pn"))):
            m = d["ch"] == code
            if m.any():
                prof(ax, d[key][m], d["w"][m], cv[m], bins, C[j], lab)
        m = d["ch"] > 0
        prof(ax, d[key][m], d["k1"][m], cv[m], bins, C[2], "SuSAToVal knob +1")
        ax.set_xlabel(xl)
        ax.set_ylim(0, 4)
    ax = axs.flat[-1]
    m = d["ch"] > 0
    ax.hist(d["q0"][m], KIN[0][2], weights=cv[m], color=GRID)
    ax.set_xlabel("q0 [GeV] (domain events)")
    for e in Q0_EDGES[1:-1]:
        ax.axvline(e, color=INK2, lw=0.8, ls=":")
    axs[0, 0].legend(fontsize=8)
    axs[0, 0].set_ylabel("cvwgt-weighted mean weight (16-84%)")
    fig.suptitle(f"{det}: weight vs kinematics (numu CC MEC pp / pn)", color=INK)
    fig.tight_layout()
    return fig


def fig_knob_compare(d, det):
    m = d["numu"] & d["mec"]
    cv = d["cvwgt"][m]
    specs = [KIN[0], KIN[1], KIN[2], KIN[4], KIN[5]]
    fig, axs = plt.subplots(2, 5, figsize=(18, 6.5), sharex="col",
                            gridspec_kw=dict(height_ratios=[2.5, 1]))
    for c, (key, xl, bins) in enumerate(specs):
        x = d[key][m]
        h0, _ = np.histogram(x, bins, weights=cv)
        hb, _ = np.histogram(x, bins, weights=cv * d["w"][m])
        hk, _ = np.histogram(x, bins, weights=cv * d["k1"][m])
        ax, axr = axs[0, c], axs[1, c]
        ax.stairs(h0, bins, color=NOM_COLOR, lw=2, label="nominal (SuSAv2)")
        ax.stairs(hb, bins, color=RW_COLOR, lw=2, label="mec_bdt")
        ax.stairs(hk, bins, color=C[1], lw=2, label="SuSAToVal knob +1")
        for h, col in ((hb, RW_COLOR), (hk, C[1])):
            r = np.divide(h, h0, out=np.full(len(h0), np.nan), where=h0 > 0)
            axr.stairs(r, bins, color=col, lw=1.5, baseline=None)
        axr.axhline(1, color=INK2, lw=0.8, ls=":")
        axr.set_ylim(0.2, 2.5)
        axr.set_xlabel(xl)
    axs[0, 0].legend(fontsize=7)
    axs[0, 0].set_ylabel("events")
    axs[1, 0].set_ylabel("/ nominal")
    fig.suptitle(f"{det}: mec_bdt vs nusystematics SuSAv2->Valencia (q3,q0) knob, "
                 "numu CC MEC (rate + shape)", color=INK)
    fig.tight_layout()
    return fig


def fig_knob_q3q0(d, det):
    m = d["numu"] & d["mec"]
    cv = d["cvwgt"][m]
    b3, b0 = np.linspace(0, 1.4, 15), np.linspace(0, 1.0, 11)
    h0, _, _ = np.histogram2d(d["q3"][m], d["q0"][m], [b3, b0], weights=cv)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    norm = TwoSlopeNorm(vmin=0.2, vcenter=1.0, vmax=4.0)
    for ax, (lab, w) in zip(axs, (("mec_bdt", d["w"][m]),
                                   ("SuSAToVal knob +1", d["k1"][m]))):
        h1, _, _ = np.histogram2d(d["q3"][m], d["q0"][m], [b3, b0], weights=cv * w)
        r = np.where(h0 > 0, h1 / np.where(h0 > 0, h0, 1), np.nan)
        im = ax.pcolormesh(b3, b0, r.T, cmap="RdBu_r", norm=norm)
        for i in range(len(b3) - 1):
            for j in range(len(b0) - 1):
                if np.isfinite(r[i, j]) and h0[i, j] > 0.002 * h0.sum():
                    ax.text(0.5 * (b3[i] + b3[i + 1]), 0.5 * (b0[j] + b0[j + 1]),
                            f"{r[i, j]:.2f}", ha="center", va="center", fontsize=6)
        ax.set_xlabel("q3 [GeV]")
        ax.set_ylabel("q0 [GeV]")
        ax.set_title(lab, fontsize=10, color=INK)
        ax.grid(False)
    fig.colorbar(im, ax=axs, label="mean weight")
    fig.suptitle(f"{det}: mean weight in (q3, q0), numu CC MEC", color=INK)
    return fig


def pair_class(d, sel):
    pp = sel & d["has_p2"]
    nn = sel & d["has_n2"] & ~d["has_p2"]
    np_ = sel & d["has_p"] & d["has_n"] & ~d["has_p2"] & ~d["has_n2"]
    other = sel & ~(pp | nn | np_)
    return [("pp", pp), ("np", np_), ("nn", nn), ("other", other)]


def fig_pairs(d, det):
    rows = [("numu CC MEC", d["mec"] & (d["true_isnc"] == 0) & (d["true_pdg"] == 14)),
            ("numubar CC MEC", d["mec"] & (d["true_isnc"] == 0) & (d["true_pdg"] == -14)),
            ("NC MEC", d["mec"] & (d["true_isnc"] == 1))]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    cv = d["cvwgt"]
    for i, (lab, sel) in enumerate(rows):
        left = 0.0
        tot = cv[sel].sum()
        for j, (pl, m) in enumerate(pair_class(d, sel)):
            f = cv[m].sum() / tot if tot > 0 else 0
            ax.barh(i, f, left=left, color=C[j], label=pl if i == 0 else None)
            if f > 0.04:
                ax.text(left + f / 2, i, f"{f:.2f}", ha="center", va="center",
                        fontsize=8, color="white")
            left += f
    ax.set_yticks(range(len(rows)), [f"{lab} (N={s.sum()})" for lab, s in rows])
    ax.set_xlim(0, 1)
    ax.set_xlabel("cvwgt fraction (pre-FSI nucleon pair)")
    ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title(f"{det}: MEC pre-FSI pair content (BDT applies to numu CC pp, np)",
                 fontsize=10, color=INK, pad=24)
    fig.tight_layout()
    return fig


def fig_xflip(d, det):
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for j, (code, lab) in enumerate(((1, "pp"), (2, "pn"))):
        m = d["ch"] == code
        if not m.any():
            continue
        lr = np.log(d["raw_xf"][m]) - np.log(d["raw"][m])
        ax.hist(lr, np.linspace(-1.5, 1.5, 121), weights=d["cvwgt"][m],
                histtype="step", lw=2, color=C[j], label=f"{lab}: rms {np.std(lr):.3f}")
    ax.set_yscale("log")
    ax.set_xlabel("ln( w(N1x, N2x -> -N1x, -N2x) / w )")
    ax.legend(fontsize=8)
    ax.set_title(f"{det}: x-flip sensitivity", fontsize=10, color=INK)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- summary

def summarize(out, d, det, nfiles, csv_checks, srcs, tgts):
    cv = d["cvwgt"]
    w = d["w"]
    dom = d["ch"] > 0
    out.text(f"== {det}: {nfiles} files, {len(w)} slices")
    wn = d["w_noclip"]
    common.weight_summary(out, wn, cv, "mec_bdt (before driver clip)")
    common.weight_summary(out, w, cv, "mec_bdt (as written, after driver clip)")
    h = d["has_lep"]
    out.check(bool(np.all(np.abs(d["lep_px"][h]) < 1e-6)),
              f"stored frame: |genie_prefsi_lep_px| < 1e-6 GeV (max {np.max(np.abs(d['lep_px'][h])):.1e})")
    out.check(bool(np.all(d["lep_py"][h] >= 0)),
              f"stored frame: genie_prefsi_lep_py >= 0 ({np.sum(d['lep_py'][h] < 0)} negative)")
    # nusystematics port
    for code, lab in ((1, "pp"), (2, "pn")):
        m = d["ch"] == code
        rel = float(np.max(np.abs(wn[m] / d["w_port"][m] - 1))) if m.any() else 0.0
        out.check(m.any() and rel < 1e-12,
                  f"{lab}: calculator == independent nusystematics ValenciaExc2p2hReweighter "
                  f"port (KE/pdg ordering, mu_T rotation, scalar tree walk, x SF) on "
                  f"{m.sum()} events, max rel diff {rel:.1e}")
    out.check(bool(np.all(d["w_port"][~dom] == 1.0)),
              "nusystematics port gives 1 outside pp/pn (by construction)")
    for lab, (rel, nrow, sf_csv, sf_fcl, nall) in csv_checks.items():
        out.check(rel < 1e-12,
                  f"{lab}: JSON BDT reproduces training-source CSV 'weight' "
                  f"(max rel diff {rel:.1e} on {nrow} rows)")
        out.check(abs(sf_csv / sf_fcl - 1) < 0.02,
                  f"{lab}: fcl SCALE_FACTOR {sf_fcl} vs N / sum(w) over the "
                  f"{nall}-row training source {sf_csv:.4f} ({sf_csv / sf_fcl - 1:+.2%})")
    for code, lab in ((1, "pp"), (2, "pn")):
        m = d["ch"] == code
        if not m.any():
            continue
        out.text(f"  {lab}: N={m.sum()}, cvwgt-weighted mean w (clipped) "
                 f"{np.average(w[m], weights=cv[m]):.4f}, median {np.median(wn[m]):.3f}, "
                 f"max unclipped {wn[m].max():.4g}; above clip {np.sum(wn[m] > WEIGHT_CLIP[1])}, "
                 f"above 100 {np.sum(wn[m] > 100)}")
        top = np.argsort(wn[m])[::-1][:3]
        for t in top:
            fv = " ".join(f"{d[f'f{i}'][m][t]:+.3f}" for i in range(8))
            out.text(f"    largest: w {wn[m][t]:.4g}  features [{fv}]  "
                     f"q0 {d['q0'][m][t]:.3f} q3 {d['q3'][m][t]:.3f} Enu {d['enu'][m][t]:.3f}")
        src, tgt = srcs.get(lab), tgts.get(lab)
        if src is not None:
            for i, k in enumerate(CH[lab]["feats"]):
                out.text(f"    feature {k:22s} mean sBruce {np.average(d[f'f{i}'][m], weights=cv[m]):+.3f}"
                         f"  train source {src[k].mean():+.3f}"
                         + (f"  target {np.average(tgt[k], weights=tgt['weight']):+.3f}"
                            if tgt is not None else ""))
    # independent mask closure
    out.check(bool(np.all(w[~dom] == 1.0)),
              "w == 1 exactly outside numu CC MEC with a pp / pn pre-FSI pair")
    out.check(bool(np.mean(w[dom] != 1.0) > 0.999),
              f"w != 1 inside the domain ({np.mean(w[dom] != 1.0):.4f})")
    for lab, s in (("numubar CC MEC", d["mec"] & (d["true_isnc"] == 0) & (d["true_pdg"] == -14)),
                   ("NC MEC", d["mec"] & (d["true_isnc"] == 1)),
                   ("nue/nuebar MEC", d["mec"] & (np.abs(d["true_pdg"]) == 12))):
        out.check(bool(np.all(w[s] == 1.0)), f"{lab} excluded by design: w == 1 (N={s.sum()})")
    nclip = np.sum(wn[dom] > WEIGHT_CLIP[1])
    out.check(nclip / max(dom.sum(), 1) < 0.01,
              f"{nclip} of {dom.sum()} domain events above the driver clip "
              f"{WEIGHT_CLIP[1]} (max {wn[dom].max():.4g}; no cap in nusystematics); "
              f"cvwgt-weighted mean w over domain after clip "
              f"{np.average(w[dom], weights=cv[dom]):.4f}", warn=True)
    numu_mec = d["mec"] & (d["true_isnc"] == 0) & (d["true_pdg"] == 14)
    for lab, s in pair_class(d, numu_mec):
        out.text(f"  numu CC MEC pair {lab:5s}: {cv[s].sum() / cv[numu_mec].sum():.3f} of cvwgt")
    nod = numu_mec & ~dom
    out.text(f"  numu CC MEC NOT reweighted: {cv[nod].sum() / cv[numu_mec].sum():.4f} of cvwgt")
    out.text(f"  numu CC MEC rate change (cvwgt-weighted mean clipped w): "
             f"{np.average(w[numu_mec], weights=cv[numu_mec]):.4f}; knob +1 "
             f"{np.average(d['k1'][numu_mec], weights=cv[numu_mec]):.4f}")
    for code, lab in ((1, "pp"), (2, "pn")):
        m = d["ch"] == code
        if m.any():
            lr = np.log(d["raw_xf"][m]) - np.log(d["raw"][m])
            out.text(f"  {lab} x-flip sensitivity: rms ln(w_xflip/w) = {np.std(lr):.3f}")
    # knob orientation and domain
    k1, km1 = d["k1"], d["km1"]
    act = np.abs(k1 - 1) > 1e-6
    n_pos = np.sum(act & (np.abs(km1 - 0.1) < 1e-6) & (k1 > 1.9 + 1e-4))
    n_neg = np.sum(act & (np.abs(k1 - 0.1) < 1e-6) & (km1 > 1.9 + 1e-4))
    out.check(n_pos > 0 and n_neg == 0,
              f"SuSAToVal knob orientation: label +1 = d +1 = full SuSAv2->Valencia shift "
              f"(w(-1) floored at 0.1 with w(+1) > 1.9: {n_pos}; reverse: {n_neg})")
    out.check(np.sum(act & ~d["mec"]) == 0, "knob responds only to MEC")
    cvm = cv[numu_mec]
    for lo, hi in zip(Q0_EDGES[:-1], Q0_EDGES[1:]):
        s = (d["q0"][numu_mec] >= lo) & (d["q0"][numu_mec] < hi)
        if s.any():
            out.text(f"    q0 [{lo:.1f},{hi:.1f}) frac {cvm[s].sum() / cvm.sum():.3f}: "
                     f"mean mec_bdt {np.average(w[numu_mec][s], weights=cvm[s]):.3f}  "
                     f"mean knob +1 {np.average(k1[numu_mec][s], weights=cvm[s]):.3f}")
    for key, xl, bins in (KIN[0], KIN[1], KIN[2], KIN[4], KIN[5]):
        x = d[key][numu_mec]
        h0, _ = np.histogram(x, bins, weights=cvm)
        hb, _ = np.histogram(x, bins, weights=cvm * w[numu_mec])
        hk, _ = np.histogram(x, bins, weights=cvm * k1[numu_mec])
        ok = h0 > 0.01 * h0.max()
        rb, rk = hb[ok] / h0[ok], hk[ok] / h0[ok]
        corr = np.corrcoef(rb, rk)[0, 1] if ok.sum() > 2 else np.nan
        out.text(f"    ratio vs {key:6s}: mec_bdt range [{rb.min():.2f},{rb.max():.2f}], "
                 f"knob range [{rk.min():.2f},{rk.max():.2f}], corr {corr:+.2f}")
    out.text("")


def main():
    args = common.parse_args(__doc__.splitlines()[0])
    by_det = common.files_by_detector(args)
    out = common.Output("mec_bdt", "mec_bdt validation (validation/mec_bdt/validate_mec_bdt.py)")
    models = {k: GBReweighterJSON(c["model"]) for k, c in CH.items()}
    port_models = {k: NusystBDT(c["model"]) for k, c in CH.items()}
    srcs, tgts, csv_checks = {}, {}, {}
    for k, c in CH.items():
        srcs[k] = load_csv(os.path.join(TRAIN_DIR, c["src"]))
        tgts[k] = load_csv(os.path.join(TRAIN_DIR, c["tgt"]))
        if srcs[k] is None:
            out.text(f"  ({c['src']} not found under {TRAIN_DIR}: CSV checks skipped)")
            continue
        nchk = 50000
        wp = models[k].predict_weights(csv_feats(srcs[k], k)[:nchk])
        rel = float(np.max(np.abs(wp / srcs[k]["weight"][:nchk] - 1)))
        wall = load_csv(os.path.join(TRAIN_DIR, c["src"]), rows=None,
                        usecols=["weight"])["weight"]
        csv_checks[k] = (rel, nchk, len(wall) / wall.sum(), c["sf"], len(wall))
    for det, files in by_det.items():
        d = common.load(files, process, models, port_models)
        # descriptive plots / stats use the weight as written (driver clip);
        # the nusystematics-port check uses the unclipped calculator output
        d["w_noclip"] = d["w"]
        d["w"] = np.clip(d["w"], *WEIGHT_CLIP)
        out.save(common.fig_domain(d, {"mec_bdt": d["w"], "SuSAToVal +1": d["k1"]},
                                   det, "mec_bdt"), f"domain_{det}")
        out.save(common.fig_weight_hists({"mec_bdt": d["w"], "SuSAToVal knob +1": d["k1"]},
                                         det, "mec_bdt", d["cvwgt"]), f"weight_hists_{det}")
        out.save(fig_frame(d, det), f"frame_{det}")
        for k in CH:
            out.save(fig_features(d, det, k, srcs[k], tgts[k]), f"features_{k}_{det}")
        out.save(fig_ordering(d, det, srcs["pp"], tgts["pp"]), f"ordering_{det}")
        out.save(fig_xflip(d, det), f"xflip_{det}")
        out.save(fig_weight_vs_kin(d, det), f"weight_vs_kin_{det}")
        out.save(fig_knob_compare(d, det), f"knob_compare_{det}")
        out.save(fig_knob_q3q0(d, det), f"knob_q3q0_{det}")
        out.save(fig_pairs(d, det), f"pairs_{det}")
        summarize(out, d, det, len(files), csv_checks, srcs, tgts)
    return out.close()


if __name__ == "__main__":
    sys.exit(main())
