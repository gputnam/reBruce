"""BNB flux variations: horn focusing and hadron production.

Both weights are looked up in maps binned in the neutrino's flux ancestry
(see fakedata/fluxmap.py and data/README.md for the map files):

  flux_horn_current       horn current 174 kA (CV) -> 171.5 kA
      w = weight2[parent](|p_parent|, theta_parent)
      Flavour-independent by construction, but the maps are validated for
      nu_mu only (per-bin closure 0.1% on SBND/ICARUS nu_mu, ~1% rms on
      nu_mu-bar; nu_e / nu_e-bar fail on statistics, their parents are ~0.3%
      of the decays in the flux files). Default: applied to nu_mu and
      nu_mu-bar, weight 1 for nu_e / nu_e-bar (`flavors` option).
      The raw maps reach ~100 in low-statistics mu+- cells; the driver's
      WEIGHT_CLIP bounds those.

  flux_horn_nightmare     horn "nightmare": 174 -> 175.5 kA plus 1% of the
      current flowing along the Be target (uniform over its 0.476 cm
      radius, full horn length); otherwise the G4BNB CV
      w = weight2[parent](|p_parent|, theta_parent), pi+- and K+- only
      (K0L, mu+- and any other parent: 1). The target current defocuses
      forward pi-: nu_mu-bar -12% (up to -34% above 1.5 GeV at ICARUS),
      nu_mu +4%. Validated for nu_mu / nu_mu-bar only; same `flavors`
      default as flux_horn_current. Map cells need >= 10 effective CV
      parents; per-event weights span ~0.7-2.4 (pi+ map max 7.9).

  flux_hadron_production  Sanford-Wang pi+ production, universe 387
      w = <flavor>/<parent>/weight3(E_nu, |p_parent|, theta_parent)
      (`map` option: 'weight' drops theta, 'weight_E' keeps E_nu only)
      A single throw of the pi+ production uncertainty, not a +1 sigma
      shift: the nu_mu / pi+ weights average ~0.8, so this is a large
      normalization change as well as a shape change.

  flux_waking_nightmare   BNB beam position + spill width, June period:
      SBND unchanged; ICARUS nu_mu / nu_mu-bar scaled by the measured
      far/near flux ratio change, w = 1 + r(E_nu)/100 with r the June
      R_SBND/R_ICARUS - 1 [%] (data/flux_waking_nightmare_june.csv, six
      E_nu bins 0.2-1.5 GeV; edge bins below / above the range):
          0.2-0.4 -0.09   0.4-0.6 -0.07   0.6-0.8 -0.00
          0.8-1.0 +0.91   1.0-1.25 +1.45  1.25-1.5 +1.14
      The detector is read from the per-event `baseline` branch (metres;
      SBND 77-132, ICARUS 537-604): ICARUS is baseline > 300 m. Needs only
      true_pdg, true_E and baseline -- no flux ancestry, so it runs on
      sBruce schema 20 without --test-shim. Unfilled baseline / E: 1.

Parents with a map: pi+-, K+-, K0L, mu+-. Any other parent, a neutrino
without truth (cosmic / unmatched slice), and a flavour with no map get
weight 1.

Variables needed for a meaningful weight
----------------------------------------
Per matched true neutrino, all of it flux ancestry GENIE copies from the
flux entry into the CAF (rec.mc.nu.*, or rec.slc.truth.* for a slice):

  CAF field                     sBruce branch (default option value)   used by
  rec.mc.nu.parent_pdg          true_parent_dcy_pdg        (int)           both
  rec.mc.nu.parent_dcy_mom.x    true_parent_dcy_mom_x  [GeV/c]         both
  rec.mc.nu.parent_dcy_mom.y    true_parent_dcy_mom_y  [GeV/c]         both
  rec.mc.nu.parent_dcy_mom.z    true_parent_dcy_mom_z  [GeV/c]         both
  rec.mc.nu.initpdg (or .pdg)   true_pdg               (int, -1 none)  both
  rec.mc.nu.E                   true_E                 [GeV]           hadprod

parent_dcy_mom is the parent's momentum AT THE DECAY POINT in beam
coordinates. true_pdg stands in for initpdg (identical without
oscillations in the MC). Nothing detector-dependent is read, so the same
maps serve SBND and ICARUS.

sBruce schema 20 does NOT carry the four parent branches (see
MISSING_INFO.md); every branch name above is a constructor option so a
future schema can be mapped in the config. On a schema-20 file these
calculators only run under `reweight.py --test-shim`, which fills the parent
branches with defaults (fakedata/shim.py) -- that output is a plumbing
test, not a flux variation.
"""

import csv
import os

import numpy as np

from ..calculator import Calculator, register
from ..fluxmap import (DATA_DIR, HORN_NIGHTMARE_PATH, HadronProductionMaps,
                       HornCurrentMaps)
from ..sbruce import valid

DEFAULT_BRANCHES = {
    "pdg_branch": "true_pdg",
    "energy_branch": "true_E",
    "parent_pdg_branch": "true_parent_dcy_pdg",
    "parent_px_branch": "true_parent_dcy_mom_x",
    "parent_py_branch": "true_parent_dcy_mom_y",
    "parent_pz_branch": "true_parent_dcy_mom_z",
}


class _FluxCalculator(Calculator):
    """Shared input handling: branch-name options and the truth mask."""

    uses_energy = True

    def __init__(self, branch, **branch_names):
        unknown = set(branch_names) - set(DEFAULT_BRANCHES)
        if unknown:
            raise TypeError(f"unknown option(s) {sorted(unknown)}")
        self.branch = branch
        self.names = {**DEFAULT_BRANCHES, **branch_names}

    def branches_needed(self):
        keys = ["pdg_branch", "energy_branch", "parent_pdg_branch",
                "parent_px_branch", "parent_py_branch", "parent_pz_branch"]
        if not self.uses_energy:
            keys.remove("energy_branch")
        return [self.names[k] for k in keys]

    def _load(self, sbruce):
        """(arrays keyed by option name, mask of events with filled truth)."""
        a = sbruce.arrays(self.branches_needed())
        a = {k: a[b] for k, b in self.names.items() if b in a}
        floats = [a["parent_px_branch"], a["parent_py_branch"],
                  a["parent_pz_branch"]]
        if self.uses_energy:
            floats.append(a["energy_branch"])
        mask = valid(*floats)
        for x in floats:
            mask &= np.isfinite(x)
        return a, mask


@register("flux_horn_current")
class FluxHornCurrent(_FluxCalculator):
    uses_energy = False

    def __init__(self, branch="fdwgt_flux_horn_171p5kA", table=None,
                 flavors=(14, -14), **branch_names):
        super().__init__(branch, **branch_names)
        self.flavors = [int(f) for f in flavors]
        self.maps = HornCurrentMaps(table)

    def compute(self, sbruce):
        a, mask = self._load(sbruce)
        n = sbruce.n_entries
        mask &= np.isin(a["pdg_branch"], self.flavors)
        weights = self.ones(n)
        weights[mask] = self.maps.weight(
            a["parent_pdg_branch"][mask], a["parent_px_branch"][mask],
            a["parent_py_branch"][mask], a["parent_pz_branch"][mask])
        self.report_coverage(self.branch, mask & (weights != 1.0), n)
        return {self.branch: weights}


@register("flux_horn_nightmare")
class FluxHornNightmare(FluxHornCurrent):
    def __init__(self, branch="fdwgt_flux_horn_nightmare", table=None,
                 flavors=(14, -14), **branch_names):
        super().__init__(branch, table or HORN_NIGHTMARE_PATH, flavors,
                         **branch_names)


@register("flux_hadron_production")
class FluxHadronProduction(_FluxCalculator):
    def __init__(self, branch="fdwgt_flux_hadprod_sw_piplus_u387",
                 table=None, map="weight3", **branch_names):
        super().__init__(branch, **branch_names)
        self.maps = HadronProductionMaps(table, map=map)

    def compute(self, sbruce):
        a, mask = self._load(sbruce)
        n = sbruce.n_entries
        weights = self.ones(n)
        weights[mask] = self.maps.weight(
            a["pdg_branch"][mask], a["parent_pdg_branch"][mask],
            a["energy_branch"][mask], a["parent_px_branch"][mask],
            a["parent_py_branch"][mask], a["parent_pz_branch"][mask])
        self.report_coverage(self.branch, mask & (weights != 1.0), n)
        return {self.branch: weights}


WAKING_NIGHTMARE_PATH = os.path.join(DATA_DIR,
                                     "flux_waking_nightmare_june.csv")


def load_waking_nightmare(path=None):
    """(bin edges [GeV], per-bin ICARUS weight 1 + r/100) from the CSV."""
    with open(path or WAKING_NIGHTMARE_PATH) as f:
        rows = list(csv.DictReader(l for l in f if not l.startswith("#")))
    lo = np.array([float(r["e_lo"]) for r in rows])
    hi = np.array([float(r["e_hi"]) for r in rows])
    if not np.allclose(lo[1:], hi[:-1]):
        raise ValueError("flux_waking_nightmare table bins are not contiguous")
    r = np.array([float(r["ratio_minus_1_pct"]) for r in rows])
    return np.append(lo, hi[-1]), 1.0 + r / 100.0


@register("flux_waking_nightmare")
class FluxWakingNightmare(Calculator):
    """SBND unchanged; ICARUS scaled by the June R_SBND/R_ICARUS ratio."""

    def __init__(self, branch="fdwgt_flux_waking_nightmare", table=None,
                 flavors=(14, -14), icarus_min_baseline_m=300.0,
                 pdg_branch="true_pdg", energy_branch="true_E",
                 baseline_branch="baseline"):
        self.branch = branch
        self.flavors = [int(f) for f in flavors]
        self.icarus_min_baseline_m = float(icarus_min_baseline_m)
        self.pdg_branch = pdg_branch
        self.energy_branch = energy_branch
        self.baseline_branch = baseline_branch
        self.edges, self.bin_weights = load_waking_nightmare(table)

    def branches_needed(self):
        return [self.pdg_branch, self.energy_branch, self.baseline_branch]

    def weight(self, e):
        """ICARUS weight at true E_nu [GeV]; edge bins outside the table."""
        i = np.searchsorted(self.edges, e, side="right") - 1
        return self.bin_weights[np.clip(i, 0, len(self.bin_weights) - 1)]

    def compute(self, sbruce):
        a = sbruce.arrays(self.branches_needed())
        e = a[self.energy_branch]
        base = a[self.baseline_branch]
        n = sbruce.n_entries
        mask = valid(e, base) & np.isfinite(e) & np.isfinite(base)
        mask &= np.isin(a[self.pdg_branch], self.flavors)
        mask &= base > self.icarus_min_baseline_m
        weights = self.ones(n)
        weights[mask] = self.weight(e[mask])
        self.report_coverage(self.branch, mask, n)
        return {self.branch: weights}
