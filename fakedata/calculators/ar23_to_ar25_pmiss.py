"""AR23 -> AR25 CC QE missing-momentum (pmiss) shape weight.

GENIE AR23_20i_00_000 models the 40Ar ground state as a local Fermi gas with
a "spectral-function-like" removal energy. Its struck-nucleon momentum
pmiss stops at the LFG Fermi momentum, ~0.28-0.31 GeV/c. AR25_20i_00_000,
the SBN tune on the SBNSoftware/Generator v3_06_02_sbn4 branch, uses the
JLab-based 40Ar spectral function instead. That puts more of the bulk at
low pmiss and adds an SRC-like tail.

This weight moves the bulk, pmiss < 0.3 GeV/c, from the AR23 shape to the
AR25 shape:

    w(pmiss) = h_AR25(pmiss) / h_AR23(pmiss)

Both histograms are unit-normalised in [0, 0.3) GeV/c, so the weight
changes the shape only: the CC QE yield below 0.3 GeV/c is unchanged.
The AR25 tail above 0.3 GeV/c (~5% of AR25 QE) is neglected, and AR23
events there (~0.2%) get weight 1.

The table, data/ar23_to_ar25_pmiss.csv, is built by
scripts/build_ar23_to_ar25_pmiss_table.py from GENIE v3_06_02_sbn4 CCQE
samples on 40Ar in the BNB flux (AR23_AR25_pmiss/README.md). It has a
column for nu (hit neutron) and one for nu-bar (hit proton); nu_e /
nu_e-bar use the nu_mu / nu_mu-bar column, since they hit the same
nucleon.

Domain: CC QE (genie_mode == 0, true_isnc == 0), true_pdg in `flavors`,
filled genie_pmiss (GeV/c, struck-nucleon |p|) below the table's last
edge. Weight 1 elsewhere.

Known limitation: there is no target-nucleus branch, so every QE event is
treated as being on argon. Non-argon QE (cryostat / dirt) is a small part of
the in-volume sample.
"""

import os

import numpy as np

from ..calculator import Calculator, register
from ..sbruce import MODE_QE, valid

BRANCHES = ["genie_mode", "true_isnc", "true_pdg", "genie_pmiss"]
DEFAULT_TABLE = os.path.join(os.path.dirname(__file__), "..", "..", "data",
                             "ar23_to_ar25_pmiss.csv")
FLAVORS = (14, -14, 12, -12)


def load_table(path=None):
    """(edges[GeV/c], w_nu, w_nubar) from the CSV."""
    path = path or DEFAULT_TABLE
    with open(path) as f:
        rows = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    cols = rows[0].split(",")
    vals = np.array([[float(x) for x in r.split(",")] for r in rows[1:]],
                    ndmin=2)
    t = {c: vals[:, i] for i, c in enumerate(cols)}
    lo, hi = t["pmiss_lo"], t["pmiss_hi"]
    if not np.allclose(lo[1:], hi[:-1]) or np.any(hi <= lo):
        raise ValueError(f"{path}: pmiss bins are not contiguous/increasing")
    edges = np.append(lo, hi[-1])
    return edges, t["w_nu"], t["w_nubar"]


@register("ar23_to_ar25_pmiss")
class AR23ToAR25Pmiss(Calculator):
    def __init__(self, branch="fdwgt_ar23_to_ar25_pmiss", table=None,
                 flavors=FLAVORS):
        self.branch = branch
        self.flavors = [int(f) for f in flavors]
        self.edges, self.w_nu, self.w_nubar = load_table(table)

    def branches_needed(self):
        return list(BRANCHES)

    def weight(self, pdg, pmiss):
        """Table weight for in-domain (CC QE) events; 1 outside the table."""
        pmiss = np.asarray(pmiss, dtype=np.float64)
        pdg = np.asarray(pdg)
        w = np.ones(len(pmiss))
        inr = (pmiss >= self.edges[0]) & (pmiss < self.edges[-1])
        i = np.digitize(pmiss[inr], self.edges) - 1
        w[inr] = np.where(pdg[inr] > 0, self.w_nu[i], self.w_nubar[i])
        return w

    def compute(self, sbruce):
        a = sbruce.arrays(self.branches_needed())
        n = sbruce.n_entries
        mask = ((a["genie_mode"] == MODE_QE)
                & (a["true_isnc"] == 0)
                & np.isin(a["true_pdg"], self.flavors)
                & valid(a["genie_pmiss"]))
        weights = self.ones(n)
        weights[mask] = self.weight(a["true_pdg"][mask], a["genie_pmiss"][mask])
        self.report_coverage(self.branch, mask & (weights != 1.0), n)
        self.report_coverage(f"{self.branch} pmiss above table (weight 1)",
                             mask & (a["genie_pmiss"] >= self.edges[-1]), n)
        return {self.branch: weights}
