"""MEC BDT reweight: AR23/SuSAv2 CCMEC -> exclusive-Valencia 2p2h, a port of
the nusystematics ValenciaExc2p2hReweighter (release/sbn3,
src/nusystematics/systproviders/ValenciaExc2p2hReweighter_tool.cc, fcl
fcl/ValenciaExc2p2h_reweight.ToolConfig.fcl), evaluated on GENIE pre-FSI
kinematics.

Two hep_ml GBReweighter BDTs (Zihao Lin, see data/README.md), one per pre-FSI
nucleon-pair channel, each on 8 features in the "reaction frame" (neutrino
along +z, y_hat = -mu_T/|mu_T|, x_hat = (-y_hat_y, y_hat_x)):

    [N1_px, N1_py, N1_pz, N2_px, N2_py, N2_pz, mu_py, mu_pz]

    pp (GENIE cluster 2000000202): N1 = higher-KE proton, N2 = other proton
    pn (GENIE cluster 2000000201): N1 = proton,           N2 = neutron

The sBruce genie_prefsi_* momenta are stored in a nu/lepton frame with the
lepton pT along +y and x_hat = y_hat x z_hat; in that frame the reaction-frame
transform is exactly x' = x, y' = -y (a sign flip of the y components). The
pair channel is read from the pre-FSI nucleon content: pp = two pre-FSI
protons (genie_prefsi_p2 filled, no neutron); pn = one proton and one neutron
(genie_prefsi_p and _n filled, no p2 / n2). sBruce orders protons by |p|,
which for equal masses is the tool's kinetic-energy ordering.

Weight (as in the tool; no cap, no per-file normalization):
    w = exp(BDT_channel(features)) * SCALE_FACTOR_channel
with the fcl scale factors SCALE_FACTOR_PP = 2.4642, SCALE_FACTOR_PN = 1.6863
(chosen by the BDT authors so that sum(w) = N over the SuSAv2 training
events of each channel). The tool's dial response 1 + d (w - 1), d in [0, 1],
is the two-knot cv/ps1 dial this repo writes. The driver WEIGHT_CLIP still
applies afterwards, as for every calculator.

Mask (weight = 1 outside): genie_mode == 10 (MEC), true_isnc == 0,
true_pdg == 14, genie_prefsi_lep filled, and a pp or pn pre-FSI pair.

Known difference from nusystematics: the tool builds features from the GHEP
record in detector coordinates, so its z is the detector z axis rather than
the neutrino direction (a sub-degree rotation for the BNB at SBND/ICARUS).
sBruce stores the momenta in the neutrino frame, which is also the frame of
the training samples; that is what is used here.
"""

import os

import numpy as np

from ..bdt import GBReweighterJSON
from ..calculator import Calculator, register
from ..sbruce import MODE_MEC, valid

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")
MODEL_PP_PATH = os.path.join(DATA_DIR, "mec_bdt_valencia_exc2p2h_pp.json")
MODEL_PN_PATH = os.path.join(DATA_DIR, "mec_bdt_valencia_exc2p2h_pn.json")

# ValenciaExc2p2h_reweight.ToolConfig.fcl SCALE_FACTOR_PP / SCALE_FACTOR_PN
SCALE_FACTOR_PP = 2.4642
SCALE_FACTOR_PN = 1.6863

PARTICLES = ["lep", "p", "p2", "n", "n2"]
BRANCHES = ["genie_mode", "true_isnc", "true_pdg"] + [
    f"genie_prefsi_{s}_p{c}" for s in PARTICLES for c in "xyz"
]


def _vec(a, s, mask):
    return np.stack([a[f"genie_prefsi_{s}_p{c}"][mask] for c in "xyz"],
                    axis=1).astype(np.float64)


def features(lep, n1, n2):
    """BDT features from (n, 3) nu/lepton-frame momenta: flip y."""
    return np.column_stack([
        n1[:, 0], -n1[:, 1], n1[:, 2],
        n2[:, 0], -n2[:, 1], n2[:, 2],
        -lep[:, 1], lep[:, 2],
    ])


def pair_masks(a):
    """(pp, pn) masks over numu CC MEC events with a filled pre-FSI lepton."""
    def has(s):
        return valid(*[a[f"genie_prefsi_{s}_p{c}"] for c in "xyz"])

    base = ((a["genie_mode"] == MODE_MEC) & (a["true_isnc"] == 0)
            & (a["true_pdg"] == 14) & has("lep"))
    hp, hp2, hn, hn2 = has("p"), has("p2"), has("n"), has("n2")
    pp = base & hp & hp2 & ~hn
    pn = base & hp & hn & ~hp2 & ~hn2
    return base, pp, pn


@register("mec_bdt")
class MECBDTCalculator(Calculator):
    def __init__(self, branch="fdwgt_mec_bdt", model_pp=None, model_pn=None,
                 scale_factor_pp=SCALE_FACTOR_PP, scale_factor_pn=SCALE_FACTOR_PN):
        self.branch = branch
        self.model_pp = GBReweighterJSON(model_pp or MODEL_PP_PATH)
        self.model_pn = GBReweighterJSON(model_pn or MODEL_PN_PATH)
        self.scale_factor_pp = float(scale_factor_pp)
        self.scale_factor_pn = float(scale_factor_pn)

    def branches_needed(self):
        return list(BRANCHES)

    def compute(self, sbruce):
        a = sbruce.arrays(self.branches_needed())
        n = sbruce.n_entries
        base, pp, pn = pair_masks(a)
        self.report_coverage(self.branch, pp | pn, n)
        n_other = int(np.sum(base & ~pp & ~pn))
        print(f"    [{self.branch}] pp {int(pp.sum())}, pn {int(pn.sum())}"
              + (f", {n_other} numu CC MEC with another pre-FSI pair (w = 1)"
                 if n_other else ""))

        weights = self.ones(n)
        for mask, model, sf, partner in (
                (pp, self.model_pp, self.scale_factor_pp, "p2"),
                (pn, self.model_pn, self.scale_factor_pn, "n")):
            if np.any(mask):
                f = features(_vec(a, "lep", mask), _vec(a, "p", mask),
                             _vec(a, partner, mask))
                weights[mask] = model.predict_weights(f) * sf
        return {self.branch: weights}
