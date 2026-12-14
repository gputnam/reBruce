"""Unit tests for the fake-data reweighter components.

Run from the repository root:  ./venv/bin/python -m pytest tests/ -v
"""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakedata.bba07 import sachs_ffs, MU_P, MU_N                     # noqa: E402
from fakedata.bdt import GBReweighterJSON                            # noqa: E402
from fakedata.nieves import NievesQEXSec, ws_density                 # noqa: E402
from fakedata.tercile import wmode_weights, W_MODES                  # noqa: E402
from fakedata.tki import (E_BNB, E_LE_MINERVA, minerva_pz_pt,        # noqa: E402
                          sig_minerva_qelike, sum_tp, tki_ptx_pty,
                          tki_vars)
from fakedata.xsec_table import (Table1D, TableGrid3D,               # noqa: E402
                                 load_minerva_3dqelike_table,
                                 load_t2k_table, load_ub_table,
                                 ub_observables)
from fakedata.zexp import COEFF_SETS, ZExpAxialFF                    # noqa: E402


# ---------------------------------------------------------------------------
# z-expansion
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(COEFF_SETS))
def test_zexp_fa0(name):
    ff = ZExpAxialFF.from_name(name)
    assert abs(ff(0.0) - ff.ga) < 1e-12


def test_zexp_deut_matches_genie_defaults():
    # GENIE Default coefficient set; check FA at a few Q2 against a dipole
    # with MA ~ 1 GeV to ~15% (sanity, not exactness)
    ff = ZExpAxialFF.from_name("deuterium")
    for q2 in [-0.2, -0.5, -1.0]:
        dipole = -1.267 / (1.0 - q2 / 1.0) ** 2
        assert abs(ff(q2) / dipole - 1.0) < 0.15


# ---------------------------------------------------------------------------
# BBA07
# ---------------------------------------------------------------------------

def test_bba07_q2_zero_limits():
    gep, gmp, gen, gmn = sachs_ffs(-1e-12)
    assert abs(gep - 1.0) < 1e-6
    assert abs(gmp - MU_P) < 1e-6
    assert abs(gen) < 1e-6
    assert abs(gmn - MU_N) < 1e-6


# ---------------------------------------------------------------------------
# BDT inference (regression fixture generated from the reference
# json_reweighter implementation in PROfit/MEC-BDT-WGT, on the legacy pp-only
# model kept in tests/ for that purpose)
# ---------------------------------------------------------------------------

def test_bdt_regression():
    with open(os.path.join(os.path.dirname(__file__), "bdt_fixture.json")) as f:
        fix = json.load(f)
    model = GBReweighterJSON(
        os.path.join(os.path.dirname(__file__), "mec_bdt_pp_legacy_model.json"))
    w = model.predict_weights(np.array(fix["features"]))
    assert np.array_equal(w, np.array(fix["weights"]))


def test_bdt_rejects_nonfinite():
    model = GBReweighterJSON(
        os.path.join(os.path.dirname(__file__), "mec_bdt_pp_legacy_model.json"))
    x = np.zeros((1, 8))
    x[0, 3] = np.nan
    with pytest.raises(ValueError):
        model.predict_weights(x)


# ---------------------------------------------------------------------------
# TKI
# ---------------------------------------------------------------------------

def test_tki_backtoback():
    # muon along +x, proton along -x, equal pT: deltaPT = 0
    vmu = np.array([[0.3, 0.0, 0.5]])
    vp = np.array([[-0.3, 0.0, 0.4]])
    dpt, dat, dphit = tki_vars(vmu, vp)
    assert abs(dpt[0]) < 1e-12
    # deltaPhiT = acos(-muT.hadT/...) = 0 for perfectly back-to-back
    assert abs(dphit[0]) < 1e-9


def test_tki_known_configuration():
    # muon pT along +x, hadron pT along +y (equal magnitude):
    # sumT at 45 deg; deltaAlphaT = angle between -muT and sumT = 135 deg
    vmu = np.array([[0.4, 0.0, 1.0]])
    vp = np.array([[0.0, 0.4, 0.5]])
    dpt, dat, dphit = tki_vars(vmu, vp)
    assert abs(dpt[0] - 0.4 * np.sqrt(2.0)) < 1e-12
    assert abs(dat[0] - 135.0) < 1e-9
    assert abs(dphit[0] - 90.0) < 1e-9
    ptx, pty = tki_ptx_pty(vmu, vp)
    # pty = -(muT.sumT)/|muT| = -0.4; ptx = (-muT_y sumT_x + muT_x sumT_y)/|muT|
    assert abs(pty[0] + 0.4) < 1e-12
    assert abs(ptx[0] - 0.4) < 1e-12


# ---------------------------------------------------------------------------
# Weight tables
# ---------------------------------------------------------------------------

def test_t2k_table_values():
    t = load_t2k_table()
    assert t.n_bins == 9
    # bin 2 of the release: costh [0.5,0.7], p [0.2,0.6], weight 1.6171
    x = np.array([0.3, 0.3, 5.0, 0.1])
    y = np.array([0.6, 0.95, 0.6, 0.6])
    w = t.weight(x, y)
    assert abs(w[0] - 1.6171) < 1e-9
    assert w[2] == 1.0   # outside measured p range
    assert w[3] == 1.0   # below measured p range


def test_ub_1d_table_padding():
    t = load_ub_table("ub_cc1p0pi_xsec.csv", "DeltaPT")
    assert t.n_bins == 13
    w = t.weight(np.array([-0.1, 0.02, 0.89, 0.95]))
    assert w[0] == 1.0            # below range
    assert abs(w[1] - 1.27403) < 1e-9
    assert abs(w[2] - 1.11825) < 1e-9
    assert w[3] == 1.0            # above range


def test_ub_2d_table():
    t = load_ub_table("ub_cc1p0pi_xsec.csv", "DeltaAlphaT_DeltaPT")
    assert t.n_bins == 21   # 3 DeltaPT slices x 7 DeltaAlphaT bins
    w = t.weight(np.array([0.5, 1.5]), np.array([170.0, 90.0]))
    assert w[0] != 1.0
    assert w[1] == 1.0      # DeltaPT outside slices


def test_ub_observable_lists():
    assert "DeltaPT" in ub_observables("ub_cc1p0pi_xsec.csv")
    assert "muon_mom" in ub_observables("ub_cc2p0pi_xsec.csv")
    assert "ThetaMuPi" in ub_observables("ub_ccpi_xsec.csv")


# ---------------------------------------------------------------------------
# W terciles
# ---------------------------------------------------------------------------

def test_tercile_closure():
    rng = np.random.default_rng(7)
    n = 3000
    bin_idx = rng.integers(-1, 3, n)
    bin_weights = np.array([1.4, 0.7, 1.1])
    W = rng.uniform(1.0, 2.0, n)
    w_valid = rng.random(n) < 0.8
    cv = rng.uniform(0.5, 1.5, n)

    nominal = np.where(bin_idx >= 0, bin_weights[np.maximum(bin_idx, 0)], 1.0)
    tot_nom = np.sum(cv * nominal)

    for mode in W_MODES:
        w = wmode_weights(bin_idx, 3, bin_weights, W, w_valid, cv, mode)
        # bin totals preserved
        for b in range(3):
            sel = bin_idx == b
            assert np.isclose(np.sum(cv[sel] * w[sel]),
                              bin_weights[b] * np.sum(cv[sel]))
        # outside bins untouched
        assert np.all(w[bin_idx < 0] == 1.0)
        # unknown-W events get the nominal bin weight
        unk = (bin_idx >= 0) & ~w_valid
        assert np.allclose(w[unk], nominal[unk])
        assert np.isclose(np.sum(cv * w), tot_nom)


def test_tercile_negative_clip():
    # strong downward bin weight: tercile weight would go negative, clip at 0
    n = 300
    rng = np.random.default_rng(3)
    bin_idx = np.zeros(n, dtype=int)
    W = rng.uniform(0.9, 2.1, n)
    cv = np.ones(n)
    w = wmode_weights(bin_idx, 1, np.array([0.5]), W, np.ones(n, bool), cv, "loW")
    assert w.min() == 0.0


def test_tercile_upper_clip():
    # huge upward bin weight: tercile weight capped at WEIGHT_CLIP[1]
    from fakedata.tercile import WEIGHT_CLIP
    n = 300
    rng = np.random.default_rng(5)
    bin_idx = np.zeros(n, dtype=int)
    W = rng.uniform(0.9, 2.1, n)
    cv = np.ones(n)
    # w_bin = 5 -> tercile weight ~ 1 + 3*4 = 13 > 10
    w = wmode_weights(bin_idx, 1, np.array([5.0]), W, np.ones(n, bool), cv, "loW")
    assert w.max() == WEIGHT_CLIP[1]


# ---------------------------------------------------------------------------
# Nieves
# ---------------------------------------------------------------------------

def _toy_qe_events(n=50, seed=11):
    rng = np.random.default_rng(seed)
    enu = rng.uniform(0.4, 2.5, n)
    # generate a plausible lepton: forward-ish, below enu
    el_frac = rng.uniform(0.3, 0.9, n)
    pl = enu * el_frac
    cth = rng.uniform(0.5, 1.0, n)
    sth = np.sqrt(1 - cth ** 2)
    phi = rng.uniform(0, 2 * np.pi, n)
    p_lep = np.stack([pl * sth * np.cos(phi), pl * sth * np.sin(phi), pl * cth], axis=1)
    # nucleon: q + fermi motion
    q3 = np.zeros_like(p_lep)
    q3[:, 2] = enu
    q3 -= p_lep
    pf = rng.uniform(0.0, 0.2, n)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    p_nf = q3 + pf[:, None] * u
    return enu, p_lep, p_nf


def test_nieves_identity_ratio():
    ff = ZExpAxialFF.from_name("deuterium")
    xs = NievesQEXSec(n_r=8)
    enu, p_lep, p_nf = _toy_qe_events()
    w = xs.weight_ratio(enu, p_lep, p_nf, ff, ff)
    assert np.allclose(w, 1.0)


def test_nieves_ratio_positive_finite():
    xs = NievesQEXSec(n_r=8)
    enu, p_lep, p_nf = _toy_qe_events()
    w = xs.weight_ratio(enu, p_lep, p_nf,
                        ZExpAxialFF.from_name("lqcd"),
                        ZExpAxialFF.from_name("minerva_nature"))
    assert np.all(np.isfinite(w))
    assert np.all(w > 0)


def test_ws_density_normalized():
    # integral of rho r^2 4pi dr == 1
    r = np.linspace(0, 20, 4000)
    rho = ws_density(r, 40)
    integral = np.trapezoid(4 * np.pi * rho * r ** 2, r)
    assert abs(integral - 1.0) < 1e-3


# ---------------------------------------------------------------------------
# hA2018 -> hA2025 pion FSI reweight
# ---------------------------------------------------------------------------

def test_ha2025_table_values():
    from fakedata.ha2025 import HA2025Reweighter, FATES
    rw = HA2025Reweighter()
    # first table row: KE=1 MeV, cex -> 0.4651438869139974 (from the CSV)
    w = rw.weight(np.array([1.0]), np.array([FATES.index("cex")]))
    assert abs(w[0] - 0.4651438869139974) < 1e-12
    # unmapped fate index -> exactly 1
    w = rw.weight(np.array([100.0, 500.0]), np.array([-1, -1]))
    assert np.all(w == 1.0)
    # clamping: below/above the table range uses the endpoints
    for f in range(4):
        lo = rw.weight(np.array([0.0]), np.array([f]))
        lo1 = rw.weight(np.array([1.0]), np.array([f]))
        assert lo[0] == lo1[0]


def test_ha2025_weights_reasonable():
    from fakedata.ha2025 import HA2025Reweighter
    rw = HA2025Reweighter()
    ke = np.linspace(1, 999, 500)
    for f in range(4):
        w = rw.weight(ke, np.full(500, f))
        assert np.all(np.isfinite(w))
        assert np.all(w >= 0)


def test_pi_fsi_code_mapping():
    # genie_prefsi_cpi_fsi is GENIE v3 INukeFateHA_t: 2 CEx, 3 Inelas,
    # 4 Abs, 7 PiProd; 1 (no interaction), -999 and no pion -> 1
    from fakedata.calculators.pi_fsi import PiFSIhA2025
    from fakedata.ha2025 import HA2025Reweighter, FATES
    codes = np.array([2.0, 3.0, 4.0, 7.0, 1.0, -999.0, 3.0])
    n = len(codes)
    pz = np.full(n, 0.5)
    pz[-1] = -999.0                       # no pre-FSI charged pion
    sb = _StubSBruce({"genie_prefsi_cpi_px": np.zeros(n),
                      "genie_prefsi_cpi_py": np.zeros(n),
                      "genie_prefsi_cpi_pz": pz,
                      "genie_prefsi_cpi_fsi": codes})
    w = PiFSIhA2025().compute(sb)["fdwgt_pi_fsi_ha2025"]
    ke = 1000.0 * (np.sqrt(0.25 + 0.13957018 ** 2) - 0.13957018)
    exp = HA2025Reweighter().weight(
        np.full(4, ke), np.array([FATES.index(f)
                                  for f in ("cex", "inel", "abs", "pipro")]))
    assert np.allclose(w[:4], exp)
    assert len(set(np.round(exp, 6))) == 4    # the four fates differ here
    assert np.all(w[4:] == 1.0)


# ---------------------------------------------------------------------------
# MicroBooNE CC1p0pi / CC2p0pi signal: proton window and soft-pion allowance
# from the leading particles, not the threshold-less counts
# ---------------------------------------------------------------------------

def _ub_events(p1, p2, cpi, np_count, npi):
    n = len(p1)
    f = lambda v: np.asarray(v, dtype=float)
    return {"true_isnc": np.zeros(n), "true_pdg": np.full(n, 14),
            "nu_E": np.full(n, 1.0), "true_mu_p": np.full(n, 0.5),
            "true_mu_dir_z": np.full(n, 0.9),
            "true_p_p": f(p1), "true_p_dir_z": np.full(n, 0.5),
            "true_p2_p": f(p2), "true_p2_dir_z": np.full(n, 0.5),
            "true_cpi_p": f(cpi), "true_np": f(np_count),
            "true_npi": f(npi), "true_npi0": np.zeros(n)}


def test_ub_cc1p0pi_signal_allows_subthreshold_particles():
    from fakedata.tki import sig_cc1p0pi
    U = -999.0
    a = _ub_events(
        p1=[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.2, 1.2],
        p2=[U, 0.2, 0.4, U, U, 0.3, U, 0.5],
        cpi=[U, U, U, 0.05, 0.08, U, U, U],
        np_count=[1, 3, 2, 1, 1, 2, 1, 2],
        npi=[0, 0, 0, 1, 1, 0, 0, 0])
    #      1p   +soft p  2p in win  soft pi  hard pi  p2 at edge  p1 low  p1 > 1
    assert list(sig_cc1p0pi(a)) == [True, True, False, True, False, True,
                                    False, False]


def test_ub_cc2p0pi_signal_ignores_proton_count():
    from fakedata.tki import sig_cc2p0pi
    U = -999.0
    a = _ub_events(
        p1=[0.6, 0.6, 0.6, 0.6, 0.6],
        p2=[0.4, 0.4, 0.2, 0.4, 0.4],
        cpi=[U, U, U, 0.06, 0.07],
        np_count=[2, 4, 3, 2, 2],
        npi=[0, 0, 0, 1, 1])
    #      2p   2p + soft  p2 low  soft pi  hard pi
    assert list(sig_cc2p0pi(a)) == [True, True, False, True, False]


def test_bdt_rejects_bad_header(tmp_path):
    with open(os.path.join(os.path.dirname(__file__),
                           "mec_bdt_pp_legacy_model.json")) as f:
        model = json.load(f)
    model["input_precision"] = "float64"
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(model))
    with pytest.raises(ValueError):
        GBReweighterJSON(str(p))


def test_mec_bdt_shipped_models_load():
    from fakedata.calculators.mec_bdt import MECBDTCalculator
    calc = MECBDTCalculator()
    for m in (calc.model_pp, calc.model_pn):
        assert m.n_features == 8
        w = m.predict_weights(np.zeros((1, 8)) + 0.1)
        assert np.all(np.isfinite(w)) and np.all(w > 0)
    assert calc.scale_factor_pp == 2.4642 and calc.scale_factor_pn == 1.6863


class _RecModel:
    """Stub BDT: weight = constant, records the features it was fed."""

    def __init__(self, w):
        self.w, self.seen = w, None

    def predict_weights(self, feats):
        self.seen = np.array(feats)
        return np.full(len(feats), self.w)


def _mec_arrays():
    """Events: 0 pp, 1 pn, 2 nn, 3 numubar pp, 4 NC pp, 5 QE pp, 6 pp no lep."""
    from fakedata.calculators.mec_bdt import PARTICLES
    n = 7
    a = {f"genie_prefsi_{s}_p{c}": np.full(n, -999.0)
         for s in PARTICLES for c in "xyz"}
    def put(i, s, v):
        for c, x in zip("xyz", v):
            a[f"genie_prefsi_{s}_p{c}"][i] = x
    for i in range(n):
        put(i, "lep", (0.0, 0.3, 0.5))
    for i in (0, 3, 4, 5, 6):
        put(i, "p", (0.1, 0.2, 0.4))
        put(i, "p2", (0.05, -0.1, 0.2))
    put(1, "p", (0.1, 0.2, 0.4))
    put(1, "n", (-0.2, 0.15, 0.3))
    put(2, "n", (0.1, 0.1, 0.1))
    put(2, "n2", (0.1, 0.1, 0.1))
    for c in "xyz":
        a[f"genie_prefsi_lep_p{c}"][6] = -999.0
    a.update(genie_mode=np.array([10, 10, 10, 10, 10, 0, 10], dtype=float),
             true_isnc=np.array([0, 0, 0, 0, 1, 0, 0]),
             true_pdg=np.array([14, 14, 14, -14, 14, 14, 14]))
    return a


def test_mec_bdt_channels_and_scale_factors():
    from fakedata.calculators.mec_bdt import MECBDTCalculator
    calc = MECBDTCalculator.__new__(MECBDTCalculator)
    calc.branch = "w"
    calc.model_pp, calc.model_pn = _RecModel(2.0), _RecModel(3.0)
    calc.scale_factor_pp, calc.scale_factor_pn = 2.4642, 1.6863
    w = calc.compute(_StubSBruce(_mec_arrays()))["w"]
    assert np.allclose(w, [2.0 * 2.4642, 3.0 * 1.6863, 1, 1, 1, 1, 1])
    # reaction-frame features: y flipped; pp = [p, p2, mu], pn = [p, n, mu]
    assert np.allclose(calc.model_pp.seen,
                       [[0.1, -0.2, 0.4, 0.05, 0.1, 0.2, -0.3, 0.5]])
    assert np.allclose(calc.model_pn.seen,
                       [[0.1, -0.2, 0.4, -0.2, -0.15, 0.3, -0.3, 0.5]])


def test_mec_bdt_features_match_tool_rotation():
    """The y flip equals the nusystematics BDTFeaturesWrapper rotation for any
    muon azimuth, once momenta are expressed in the nu/lepton frame."""
    from fakedata.calculators.mec_bdt import features
    rng = np.random.default_rng(1)
    mu, n1, n2 = (rng.normal(size=(50, 3)) for _ in range(3))
    phi = np.arctan2(mu[:, 1], mu[:, 0])

    def tool(mu, n1, n2):
        out = []
        for m, a, b in zip(mu, n1, n2):
            mpy = -np.hypot(m[0], m[1])
            vy = (m[0] / mpy, m[1] / mpy)
            vx = (-vy[1], vy[0])
            out.append([a[0] * vx[0] + a[1] * vx[1], a[0] * vy[0] + a[1] * vy[1], a[2],
                        b[0] * vx[0] + b[1] * vx[1], b[0] * vy[0] + b[1] * vy[1], b[2],
                        mpy, m[2]])
        return np.array(out)

    # rotate into the sBruce frame: lepton pT along +y, x = y cross z
    ang = np.pi / 2 - phi
    c, s = np.cos(ang), np.sin(ang)
    def rot(v):
        return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1],
                         v[:, 2]], axis=1)
    assert np.allclose(rot(mu)[:, 0], 0.0)
    assert np.allclose(features(rot(mu), rot(n1), rot(n2)), tool(mu, n1, n2))


# ---------------------------------------------------------------------------
# MINERvA LE/ME 3D QE-like table and signal definition
# ---------------------------------------------------------------------------

def _grid_2x2x2():
    # weights flattened in C order (x slowest, z fastest): index = 4i + 2j + k
    return TableGrid3D([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0],
                       np.arange(8, dtype=float))


def test_grid3d_interior_lookup():
    t = _grid_2x2x2()
    assert t.n_bins == 8 and t.shape == (2, 2, 2)
    for (i, j, k) in [(0, 0, 0), (1, 0, 1), (1, 1, 1), (0, 1, 0)]:
        x = np.array([i + 0.5]), np.array([j + 0.5]), np.array([k + 0.5])
        assert t.bin_index(*x)[0] == 4 * i + 2 * j + k
        assert t.weight(*x)[0] == 4 * i + 2 * j + k


def test_grid3d_out_of_range_each_axis():
    t = _grid_2x2x2()
    mid = np.array([0.5])
    # below the first edge and at/above the last edge, one axis at a time
    for lo, hi in [(-0.1, 2.0), (-0.1, 2.5)]:
        assert t.weight(np.array([lo]), mid, mid)[0] == 1.0
        assert t.weight(mid, np.array([lo]), mid)[0] == 1.0
        assert t.weight(mid, mid, np.array([lo]))[0] == 1.0
        assert t.weight(np.array([hi]), mid, mid)[0] == 1.0
        assert t.weight(mid, np.array([hi]), mid)[0] == 1.0
        assert t.weight(mid, mid, np.array([hi]))[0] == 1.0
    assert t.bin_index(np.array([-1.0]), mid, mid)[0] == -1
    # the last edge is exclusive, the first inclusive
    assert t.weight(np.array([0.0]), mid, mid)[0] == 0.0


def test_minerva_table_loads():
    t = load_minerva_3dqelike_table()
    assert t.shape == (5, 9, 10) and t.n_bins == 450
    np.testing.assert_allclose(t.x_edges, [1.5, 2.0, 2.5, 3.0, 3.5, 4.5])
    np.testing.assert_allclose(t.z_edges[-1], 0.799)
    # spot-check against MvA_LE_ME/results/weights_ptpzsumtp.csv
    def w(ipz, ipt, itp):
        return t.weights[(ipz * 9 + ipt) * 10 + itp]
    assert abs(w(0, 0, 0) - 2.056030984517805) < 1e-12
    assert w(0, 0, 2) == 0.0                       # clipped from -1.605
    assert abs(w(0, 1, 8) - 2.01285432734704) < 1e-12
    assert np.all(t.weights >= 0.0) and np.all(t.weights <= 10.0)
    assert np.count_nonzero(t.weights == 0.0) == 82
    assert np.count_nonzero(t.weights == 10.0) == 4


def test_minerva_excluded_bins_are_unity():
    import csv as _csv
    import os as _os
    path = _os.path.join(_os.path.dirname(__file__), "..", "data",
                         "minerva_3dqelike_bnb.csv")
    with open(path) as f:
        rows = [r for r in _csv.DictReader(x for x in f
                                           if not x.startswith("#"))]
    excluded = [r for r in rows if r["excluded"] == "True"]
    assert len(excluded) == 11
    assert all(float(r["weight"]) == 1.0 for r in excluded)


def _minerva_csv_rows():
    import csv as _csv
    import os as _os
    path = _os.path.join(_os.path.dirname(__file__), "..", "data",
                         "minerva_3dqelike_bnb.csv")
    with open(path) as f:
        return [r for r in _csv.DictReader(x for x in f
                                           if not x.startswith("#"))]


@pytest.mark.parametrize("beam, n_excluded", [("LE", 10), ("ME", 11)])
def test_minerva_unextrapolated_tables(beam, n_excluded):
    """LE / ME tables are the unclipped per-beam ratios, excluding only the
    bins unmeasured or without MC in that beam."""
    rows = _minerva_csv_rows()
    t = load_minerva_3dqelike_table(beam)
    assert t.shape == (5, 9, 10)
    ex = np.array([r[f"excluded_{beam}"] == "True" for r in rows])
    assert ex.sum() == n_excluded
    np.testing.assert_array_equal(t.excluded, ex)
    np.testing.assert_array_equal(
        t.weights[~ex], [float(r[f"w_{beam}"]) for r, e in zip(rows, ex)
                         if not e])
    assert np.all(t.weights[ex] == 1.0)
    # spot-check against MvA_LE_ME/results/weights_ptpzsumtp.csv
    w0 = {"LE": 2.5042892005895014, "ME": 2.9613367934469172}[beam]
    assert abs(t.weights[0] - w0) < 1e-12
    # no extrapolation: nothing is clipped and nothing goes negative
    assert np.all(t.weights > 0.0)


def test_minerva_le_keeps_bin_without_me_mc():
    """The one bin with LE MC but no ME MC is excluded from the extrapolated
    weight (it needs both beams) but carries its measured w_LE."""
    rows = _minerva_csv_rows()
    i = [n for n, r in enumerate(rows)
         if r["excluded"] == "True" and r["excluded_LE"] == "False"]
    assert len(i) == 1
    i = i[0]
    assert load_minerva_3dqelike_table("BNB").weights[i] == 1.0
    assert load_minerva_3dqelike_table("ME").weights[i] == 1.0
    w_le = load_minerva_3dqelike_table("LE").weights[i]
    assert w_le != 1.0 and abs(w_le - float(rows[i]["w_LE"])) < 1e-12


def test_minerva_table_unknown_beam():
    with pytest.raises(ValueError):
        load_minerva_3dqelike_table("NuMI")


def test_minerva_unextrapolated_calculators_frame_and_branches():
    from fakedata.tki import E_ME_MINERVA
    from fakedata.calculators.minerva_qelike import (MINERvA3DQELike,
                                                     MINERvA3DQELikeLE,
                                                     MINERvA3DQELikeME)
    bnb, le, me = MINERvA3DQELike(), MINERvA3DQELikeLE(), MINERvA3DQELikeME()
    assert bnb.branch == "fdwgt_minerva_3dqelike_bnb"
    assert le.branch == "fdwgt_minerva_3dqelike_le"
    assert me.branch == "fdwgt_minerva_3dqelike_me"
    # each beam's weight is applied in its own E_nu-relative p_z frame
    assert bnb.pz_scale == le.pz_scale == E_BNB / E_LE_MINERVA
    assert me.pz_scale == E_BNB / E_ME_MINERVA
    assert MINERvA3DQELikeME(pz_ref="LE").pz_scale == le.pz_scale


@pytest.mark.parametrize("beam", ["LE", "ME"])
def test_minerva_unextrapolated_known_event(beam):
    """A signal event placed in the centre of 3D bin (ipz, ipt, itp) in the
    beam's scaled frame gets that bin's w_beam; a non-signal copy gets 1;
    an all-unfilled (-999) event gets 1."""
    from fakedata.calculator import REGISTRY
    from fakedata.calculators.minerva_qelike import MARG_SUFFIX
    calc = REGISTRY[f"minerva_3dqelike_{beam.lower()}"]()
    t = calc.load_table()
    ipz, ipt, itp = 2, 1, 3
    pz = 0.5 * (t.x_edges[ipz] + t.x_edges[ipz + 1]) * calc.pz_scale
    pt = 0.5 * (t.y_edges[ipt] + t.y_edges[ipt + 1])
    tp = 0.5 * (t.z_edges[itp] + t.z_edges[itp + 1])
    mp = 0.938272081
    pp = np.sqrt((tp + mp) ** 2 - mp ** 2)
    p = np.hypot(pz, pt)
    n = 3
    a = {"true_isnc": np.array([0.0, 1.0, -999.0]),
         "true_pdg": np.array([14.0, 14.0, -999.0]),
         "true_mu_p": np.array([p, p, -999.0]),
         "true_mu_dir_x": np.array([0.0, 0.0, -999.0]),
         "true_mu_dir_y": np.array([pt / p, pt / p, -999.0]),
         "true_mu_dir_z": np.array([pz / p, pz / p, -999.0]),
         "true_p_p": np.array([pp, pp, -999.0]),
         "true_p2_p": np.full(n, -999.0), "true_np": np.array([1.0, 1.0, -999.0]),
         "true_npi": np.array([0.0, 0.0, -999.0]),
         "true_npi0": np.array([0.0, 0.0, -999.0]),
         "true_g_p": np.full(n, -999.0), "cvwgt": np.ones(n),
         "genie_W": np.full(n, -999.0)}
    out = calc.compute(_StubSBruce(a))
    expect = t.weights[(ipz * 9 + ipt) * 10 + itp]
    assert expect != 1.0
    w = out[calc.branch]
    assert abs(w[0] - expect) < 1e-12 and w[1] == 1.0 and w[2] == 1.0
    # one in-range event: the marginalized cell weight is that bin's weight
    wm = out[calc.branch + MARG_SUFFIX]
    assert abs(wm[0] - expect) < 1e-12 and wm[1] == 1.0 and wm[2] == 1.0


def test_minerva_pz_scaling():
    # p_z is treated relative to the neutrino energy: a measured edge p_z
    # corresponds at BNB to E_BNB * (p_z / E_LE)
    scale = E_BNB / E_LE_MINERVA
    assert abs(scale - 0.21538461538) < 1e-9
    assert abs(1.5 * scale - 0.32307692) < 1e-7
    # an event at the scaled first edge lands back on the measured first edge
    a = {"true_mu_p": np.array([1.5 * scale]),
         "true_mu_dir_x": np.array([0.0]), "true_mu_dir_y": np.array([0.0]),
         "true_mu_dir_z": np.array([1.0])}
    pz, pt = minerva_pz_pt(a, scale)
    assert abs(pz[0] - 1.5) < 1e-12 and pt[0] == 0.0


def test_sum_tp():
    a = {"true_p_p": np.array([0.5, 0.5, -999.0]),
         "true_p2_p": np.array([-999.0, 0.5, -999.0])}
    tp = sum_tp(a)
    one = np.sqrt(0.5 ** 2 + 0.938272081 ** 2) - 0.938272081
    assert abs(tp[0] - one) < 1e-12          # unfilled second proton -> 0
    assert abs(tp[1] - 2 * one) < 1e-12
    assert tp[2] == 0.0                      # no protons -> first bin


def _minerva_event(**over):
    scale = E_BNB / E_LE_MINERVA
    ev = {"true_isnc": 0, "true_pdg": 14,
          "true_mu_p": 0.6, "true_mu_dir_x": 0.0, "true_mu_dir_y": 0.05,
          "true_mu_dir_z": np.sqrt(1 - 0.05 ** 2),
          "true_p_p": 0.5, "true_p2_p": -999.0, "true_np": 1,
          "true_npi": 0, "true_npi0": 0, "true_g_p": -999.0}
    ev.update(over)
    return {k: np.array([v], dtype=float) for k, v in ev.items()}, scale


def test_sig_minerva_qelike_accepts_signal():
    a, scale = _minerva_event()
    assert sig_minerva_qelike(a, scale)[0]


@pytest.mark.parametrize("over", [
    {"true_isnc": 1},                    # NC
    {"true_pdg": -14},                   # numubar
    {"true_npi": 1},                     # charged pion
    {"true_npi0": 1},                    # pi0
    {"true_g_p": 0.020},                 # photon above 10 MeV
    {"true_mu_p": -999.0},               # unfilled muon
    {"true_mu_dir_y": 0.9,               # outside the scaled 20 deg cone
     "true_mu_dir_z": np.sqrt(1 - 0.9 ** 2), "true_mu_p": 1.5},
])
def test_sig_minerva_qelike_rejects(over):
    a, scale = _minerva_event(**over)
    assert not sig_minerva_qelike(a, scale)[0]


def test_sig_minerva_qelike_keeps_soft_photon():
    a, scale = _minerva_event(true_g_p=0.005)
    assert sig_minerva_qelike(a, scale)[0]


# ---------------------------------------------------------------------------
# MINERvA p_z-marginalized weight
# ---------------------------------------------------------------------------

class _StubSBruce:
    """Minimal SBruceFile stand-in for calculator.compute()-level tests."""

    def __init__(self, arrays):
        self._a = arrays
        self.n_entries = len(next(iter(arrays.values())))

    def arrays(self, branches):
        return {b: self._a[b] for b in branches}

    def has_branch(self, name):
        return name in self._a


def _minerva_sample(rng, n=4000):
    """Synthetic events spread over the measured (p_z, p_T, SumT_p) region
    and outside it, in the SCALED frame (so p_z is small at BNB)."""
    from fakedata.tki import E_BNB, E_LE_MINERVA
    scale = E_BNB / E_LE_MINERVA
    pz = rng.uniform(0.1, 1.2, n)               # scaled: 0.323-0.969 measured
    pt = rng.uniform(0.0, 0.5, n)
    p = np.hypot(pz, pt)
    a = {"true_isnc": np.zeros(n), "true_pdg": np.full(n, 14.0),
         "true_mu_p": p, "true_mu_dir_x": np.zeros(n),
         "true_mu_dir_y": pt / p, "true_mu_dir_z": pz / p,
         "true_p_p": rng.uniform(0.0, 0.9, n), "true_p2_p": np.full(n, -999.0),
         "true_np": np.ones(n), "true_npi": np.zeros(n),
         "true_npi0": np.zeros(n), "true_g_p": np.full(n, -999.0),
         "cvwgt": rng.uniform(0.5, 1.5, n), "genie_W": np.full(n, -999.0)}
    return _StubSBruce(a), scale


@pytest.mark.parametrize("type_name", [
    "minerva_3dqelike", "minerva_3dqelike_le", "minerva_3dqelike_me"])
def test_minerva_marginalized_reproduces_3d_yield_per_cell(type_name):
    """The spectrum-weighted p_z average must preserve, in every
    (p_T, SumT_p) cell, the total yield the 3D weight lookup would give over
    this branch's own in-p_z-range population (no-theta signal)."""
    from fakedata.tki import sig_minerva_qelike
    from fakedata.calculator import REGISTRY
    from fakedata.calculators.minerva_qelike import MARG_SUFFIX
    calc = REGISTRY[type_name]()
    sb, _ = _minerva_sample(np.random.default_rng(7))
    wm = calc.compute(sb)[calc.branch + MARG_SUFFIX]

    a = sb.arrays(calc.branches_needed())
    cv = a["cvwgt"]
    table = calc.load_table()
    sig = sig_minerva_qelike(a, calc.pz_scale, theta_cut=False)
    obs = calc.observable(a)
    ipz, ipt, itp = table.axis_indices(*(np.where(sig, o, -1e9) for o in obs))
    in3d = (ipz >= 0) & (ipt >= 0) & (itp >= 0)
    assert in3d.sum() > 100, "test sample must populate the measured region"
    w3d = table.weights.reshape(table.shape)

    for j in range(table.shape[1]):
        for k in range(table.shape[2]):
            m = in3d & (ipt == j) & (itp == k)
            if not m.any():
                continue
            lookup = w3d[ipz[m], ipt[m], itp[m]]
            np.testing.assert_allclose(np.sum(cv[m] * wm[m]),
                                       np.sum(cv[m] * lookup), rtol=1e-12)


def test_minerva_marginalized_drops_theta_cut():
    """The marginalized branch reaches large-angle muons the 3D branch's
    theta < 20 deg cut removes; the 3D branch still applies it."""
    from fakedata.tki import sig_minerva_qelike
    from fakedata.calculators.minerva_qelike import MARG_SUFFIX, MINERvA3DQELike
    calc = MINERvA3DQELike()
    sb, _ = _minerva_sample(np.random.default_rng(3))
    out = calc.compute(sb)
    a = sb.arrays(calc.branches_needed())

    with_th = sig_minerva_qelike(a, calc.pz_scale)
    no_th = sig_minerva_qelike(a, calc.pz_scale, theta_cut=False)
    assert np.all(with_th <= no_th)
    fails_theta = no_th & ~with_th
    assert fails_theta.sum() > 0, "sample must contain large-angle muons"

    # those events can only ever be weighted by the marginalized branch
    assert np.all(out[calc.branch][fails_theta] == 1.0)
    assert np.any(out[calc.branch + MARG_SUFFIX][fails_theta] != 1.0)


def test_minerva_marginalized_applies_outside_pz_window():
    """The marginalized weight is applied at any p_z, so it reaches strictly
    more events than the 3D weight, and is 1.0 outside the (p_T, SumT_p)
    measured region."""
    from fakedata.calculators.minerva_qelike import MARG_SUFFIX, MINERvA3DQELike
    calc = MINERvA3DQELike()
    sb, _ = _minerva_sample(np.random.default_rng(11))
    out = calc.compute(sb)
    w3, wm = out[calc.branch], out[calc.branch + MARG_SUFFIX]

    from fakedata.tki import sig_minerva_qelike
    a = sb.arrays(calc.branches_needed())
    table = calc.load_table()
    obs = calc.observable(a)
    marg_sig = sig_minerva_qelike(a, calc.pz_scale, theta_cut=False)
    imz, imt, imk = table.axis_indices(
        *(np.where(marg_sig, o, -1e9) for o in obs))
    in2d = (imt >= 0) & (imk >= 0)
    ipz, ipt, itp = table.axis_indices(
        *(np.where(calc.signal_mask(a), o, -1e9) for o in obs))
    in3d = (ipz >= 0) & (ipt >= 0) & (itp >= 0)

    assert in2d.sum() > in3d.sum()          # reaches beyond the p_z window
    assert np.all(wm[~in2d] == 1.0)
    assert np.all(w3[~in3d] == 1.0)
    # every weight stays inside the table's own range
    assert np.all(wm >= 0.0) and np.all(wm <= 10.0)


def test_minerva_marginalized_empty_cell_is_unity():
    """A (p_T, SumT_p) cell with no in-p_z-range events falls back to 1.0."""
    from fakedata.calculators.minerva_qelike import MARG_SUFFIX, MINERvA3DQELike
    calc = MINERvA3DQELike()
    n = 50
    # all muons well below the scaled p_z window -> no bin has a spectrum
    p = np.full(n, 0.05)
    a = {"true_isnc": np.zeros(n), "true_pdg": np.full(n, 14.0),
         "true_mu_p": p, "true_mu_dir_x": np.zeros(n),
         "true_mu_dir_y": np.zeros(n), "true_mu_dir_z": np.ones(n),
         "true_p_p": np.full(n, 0.3), "true_p2_p": np.full(n, -999.0),
         "true_np": np.ones(n), "true_npi": np.zeros(n),
         "true_npi0": np.zeros(n), "true_g_p": np.full(n, -999.0),
         "cvwgt": np.ones(n), "genie_W": np.full(n, -999.0)}
    out = calc.compute(_StubSBruce(a))
    assert np.all(out[calc.branch + MARG_SUFFIX] == 1.0)
    assert np.all(out[calc.branch] == 1.0)


# ---------------------------------------------------------------------------
# SPP low-Q2 enhancement x MINERvA Tpi suppression
# ---------------------------------------------------------------------------

def _landau_quadrature(z, umax=40.0, n=400001):
    """Landau density from its integral representation, for an independent
    check of the CERNLIB port: p(z) = 1/pi * int_0^inf e^{-u ln u - z u} sin(pi u) du.
    Composite Simpson on a fine grid (the integrand dies like u^-u)."""
    u = np.linspace(1e-14, umax, n)
    f = np.exp(-u * np.log(u) - z * u) * np.sin(np.pi * u)
    h = u[1] - u[0]
    return (h / 3.0) * (f[0] + f[-1] + 4.0 * f[1:-1:2].sum()
                        + 2.0 * f[2:-2:2].sum()) / np.pi


def test_landau_pdf_matches_integral_representation():
    from fakedata.landau import landau_pdf
    # the range the Tpi fit actually probes is z in [-2.14, 1.79]; check wider
    for z in (-3.0, -2.5, -2.13494, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.79, 4.9):
        assert landau_pdf(z) == pytest.approx(_landau_quadrature(z), rel=1e-6)


def test_landau_is_tmath_convention():
    """TMath::Landau(x, mpv, sigma) with norm=kFALSE has no 1/sigma factor."""
    from fakedata.landau import landau, landau_pdf
    assert landau(0.3, 0.1, 0.05) == pytest.approx(landau_pdf((0.3 - 0.1) / 0.05))


def test_spp_q2_reweight_template():
    """Values straight off NuMIXSecSysts.cxx:94-118."""
    from fakedata.calculators.spp_lowq2 import spp_q2_reweight
    q2 = np.array([-0.1, 0.0, 0.024, 0.025, 0.075, 0.15, 0.65, 1.5, 2.5, 3.0, 50.0])
    want = np.array([1.253255, 1.253255, 1.253255, 1.589738, 1.733869, 1.651728,
                     1.475510, 1.048199, 1.650489, 1.650489, 1.650489])
    assert np.allclose(spp_q2_reweight(q2), want)


def test_spp_tpi_reweight_template_and_fit():
    from fakedata.calculators.spp_lowq2 import spp_tpi_reweight
    # above the 225 MeV cutoff the binned template is used verbatim
    tpi = np.array([0.24, 0.26, 0.31, 0.34, 0.45, 0.8, 1.5, 5.0])
    want = np.array([0.755932, 0.638574, 0.391947, 0.323265, 0.594541,
                     0.658024, 0.873622, 0.873622])
    assert np.allclose(spp_tpi_reweight(tpi), want)
    # the Landau fit is continuous with the template at the cutoff
    assert spp_tpi_reweight(0.2249) == pytest.approx(0.755932, rel=2e-3)
    # and is a suppression at low Tpi, peaking near the MPV
    assert spp_tpi_reweight(0.0) < 0.3
    assert spp_tpi_reweight(0.12235454) > 1.1


def _spp_event(n=1, **over):
    """One in-signal SPP event per branch set; override to break the signal."""
    a = {"genie_q0": np.full(n, 0.3), "genie_q3": np.full(n, 0.5),
         # post-FSI: exactly one charged pion, no pi0, no photon
         "true_npi": np.ones(n), "true_npi0": np.zeros(n),
         "true_g_p": np.full(n, -999.0), "true_cpi_p": np.full(n, 0.25),
         # pre-FSI: a charged pion, no pi0, no photon
         "genie_prefsi_cpi_px": np.zeros(n), "genie_prefsi_cpi_py": np.zeros(n),
         "genie_prefsi_cpi_pz": np.full(n, 0.25),
         "genie_prefsi_pi0_px": np.full(n, -999.0),
         "genie_prefsi_pi0_py": np.full(n, -999.0),
         "genie_prefsi_pi0_pz": np.full(n, -999.0),
         "genie_prefsi_g_px": np.full(n, -999.0),
         "genie_prefsi_g_py": np.full(n, -999.0),
         "genie_prefsi_g_pz": np.full(n, -999.0)}
    a.update({k: np.full(n, v) for k, v in over.items()})
    return _StubSBruce(a)


def _spp_weights(**over):
    from fakedata.calculators.spp_lowq2 import (POSTFSI_SUFFIX, PREFSI_SUFFIX,
                                                SPPLowQ2PiEnhancement)
    calc = SPPLowQ2PiEnhancement()
    out = calc.compute(_spp_event(**over))
    return out[calc.branch + POSTFSI_SUFFIX], out[calc.branch + PREFSI_SUFFIX]


def test_spp_in_signal_reproduces_reference_product():
    """Q2 = 0.5^2 - 0.3^2 = 0.16 -> 1.651728;  Tpi(p=0.25) = 0.1481 GeV."""
    from fakedata.calculators.spp_lowq2 import spp_tpi_reweight
    tpi = np.sqrt(0.25 ** 2 + 0.13957018 ** 2) - 0.13957018
    want = 1.651728 * float(spp_tpi_reweight(tpi))
    post, pre = _spp_weights()
    assert post[0] == pytest.approx(want)
    assert pre[0] == pytest.approx(want)


@pytest.mark.parametrize("over,post_unity,pre_unity", [
    ({"true_npi": 2.0}, True, False),                    # 2 FS pions
    ({"true_npi": 0.0, "true_cpi_p": -999.0}, True, False),  # pion absorbed
    ({"true_npi0": 1.0}, True, False),                   # FS pi0
    ({"true_g_p": 0.05}, True, False),                   # FS photon > 10 MeV
    ({"true_g_p": 0.005}, False, False),                 # FS photon < 10 MeV: kept
    ({"genie_prefsi_pi0_pz": 0.2, "genie_prefsi_pi0_px": 0.0,
      "genie_prefsi_pi0_py": 0.0}, False, True),         # pre-FSI pi0
    ({"genie_prefsi_g_pz": 0.05, "genie_prefsi_g_px": 0.0,
      "genie_prefsi_g_py": 0.0}, False, True),           # pre-FSI photon > 10 MeV
    ({"genie_prefsi_cpi_pz": -999.0, "genie_prefsi_cpi_px": -999.0,
      "genie_prefsi_cpi_py": -999.0}, False, True),      # no pre-FSI pion
    ({"genie_q0": -999.0}, True, True),                  # no Q2
])
def test_spp_signal_definitions(over, post_unity, pre_unity):
    post, pre = _spp_weights(**over)
    assert bool(post[0] == 1.0) == post_unity
    assert bool(pre[0] == 1.0) == pre_unity


def test_spp_weights_are_finite_and_unclipped():
    """Over the whole (Q2, Tpi) plane the product stays inside WEIGHT_CLIP."""
    from fakedata.calculators.spp_lowq2 import spp_q2_reweight, spp_tpi_reweight
    q2 = np.linspace(0.0, 10.0, 2001)
    tpi = np.linspace(0.0, 5.0, 2001)
    w = np.outer(spp_q2_reweight(q2), spp_tpi_reweight(tpi))
    assert np.all(np.isfinite(w))
    assert w.min() >= 0.0 and w.max() < 10.0


# ---------------------------------------------------------------------------
# Branch declarations and preflight
# ---------------------------------------------------------------------------

def _all_calcs():
    """One instance of every registered calculator, with default options."""
    import fakedata.calculators  # noqa: F401  (importing registers them)
    from fakedata.calculator import REGISTRY

    return [cls() for cls in REGISTRY.values()]


def _full_branch_stub(n=8, **overrides):
    """A _StubSBruce carrying every branch the default calculators declare."""
    a = {b: np.full(n, -999.0) for c in _all_calcs()
         for b in c.branches_needed()}
    a.update(overrides)
    return _StubSBruce(a)


def test_every_registered_calculator_declares_branches():
    calcs = _all_calcs()
    assert len(calcs) == 20
    for c in calcs:
        b = c.branches_needed()
        assert isinstance(b, list) and b, c.type_name
        assert all(isinstance(x, str) for x in b), c.type_name


def test_branches_needed_is_deduplicated_and_stable():
    for c in _all_calcs():
        b = c.branches_needed()
        assert len(set(b)) == len(b), c.type_name
        # calling twice must not accumulate
        assert c.branches_needed() == b, c.type_name


def test_branches_needed_returns_a_copy():
    """A caller doing `branches_needed() + [...]` must not mutate a constant."""
    from fakedata.tki import POSTFSI_BRANCHES

    before = list(POSTFSI_BRANCHES)
    for c in _all_calcs():
        c.branches_needed().append("__scribble__")
    assert POSTFSI_BRANCHES == before
    for c in _all_calcs():
        assert "__scribble__" not in c.branches_needed()


def test_xsec_calculators_declare_cvwgt_and_genie_w():
    """compute() loads both unconditionally, so both must be declared."""
    from fakedata.calculator import REGISTRY

    for name in ("ub_cc1p0pi", "ub_cc2p0pi", "ub_ccpi", "t2k_nc1pi",
                 "minerva_3dqelike", "minerva_3dqelike_le",
                 "minerva_3dqelike_me"):
        needed = set(REGISTRY[name]().branches_needed())
        assert {"cvwgt", "genie_W"} <= needed, name


def test_divide_out_ff_declares_qe_branches():
    """Regression: divide_out_ff routes through deut_to_minerva_weight(),
    which reads QE_BRANCHES that no subclass declared before."""
    from fakedata.calculators.qe_zexp import QE_BRANCHES
    from fakedata.calculators.xsec_meas import UBCC1p0pi

    assert not set(QE_BRANCHES) <= set(UBCC1p0pi().branches_needed())
    assert set(QE_BRANCHES) <= set(
        UBCC1p0pi(divide_out_ff=True).branches_needed())


class _RecordingSBruce(_StubSBruce):
    """Stub that fails the test if compute() reads an undeclared branch."""

    def __init__(self, arrays, allowed):
        super().__init__(arrays)
        self._allowed = set(allowed)

    def arrays(self, branches):
        extra = [b for b in branches if b not in self._allowed]
        assert not extra, f"compute() read undeclared branches: {extra}"
        return super().arrays(branches)


@pytest.mark.parametrize("type_name", [
    "mec_bdt", "qe_zexp_mva_to_lqcd", "pi_fsi_ha2025",
    "jaesung_lowq2_pi_enhancement", "ub_cc1p0pi", "ub_cc2p0pi", "ub_ccpi",
    "t2k_nc1pi", "minerva_3dqelike", "minerva_3dqelike_le",
    "minerva_3dqelike_me",
    "flux_horn_current", "flux_horn_nightmare", "flux_hadron_production",
    "osc_sterile_ic2024", "osc_sterile_ic2024_unfolded", "ccqe_xsec_corr",
    "ar23_to_ar25_pmiss", "flux_waking_nightmare",
    "osc_sterile_ic2024_sb3bin",
])
def test_compute_reads_only_declared_branches(type_name):
    """The anti-drift test: what compute() loads must be what it declares.

    Every branch is at the -999 sentinel, so no calculator has any signal
    event; that exercises the load path without needing physical samples.
    """
    from fakedata.calculator import REGISTRY

    calc = REGISTRY[type_name]()
    needed = calc.branches_needed()
    sb = _RecordingSBruce({b: np.full(8, -999.0) for b in needed}, needed)
    out = calc.compute(sb)
    for w in out.values():
        assert len(w) == 8 and np.all(np.isfinite(w))


def test_compute_reads_only_declared_branches_divide_out_ff():
    from fakedata.calculators.xsec_meas import UBCC1p0pi

    calc = UBCC1p0pi(divide_out_ff=True)
    needed = calc.branches_needed()
    sb = _RecordingSBruce({b: np.full(8, -999.0) for b in needed}, needed)
    calc.compute(sb)


def test_check_branches_all_present():
    from fakedata.calculator import blocked, check_branches

    calcs = _all_calcs()
    report = check_branches(_full_branch_stub(), calcs)
    assert len(report) == len(calcs)
    assert all(missing == [] for _, missing in report)
    assert blocked(report) == []


def _drop(*branches):
    """A stub missing the named branches, otherwise complete."""
    sb = _full_branch_stub()
    for b in branches:
        del sb._a[b]
    return sb


def test_check_branches_reports_missing_in_declared_order():
    from fakedata.calculator import blocked, check_branches

    calcs = _all_calcs()
    sb = _drop("genie_prefsi_n_px", "true_cpi_p")
    report = check_branches(sb, calcs)
    bad = {c.type_name: missing for c, missing in blocked(report)}
    assert set(bad) == {"qe_zexp_mva_to_lqcd", "jaesung_lowq2_pi_enhancement",
                        "mec_bdt", "ub_cc1p0pi", "ub_cc2p0pi",
                        "ub_ccpi", "t2k_nc1pi", "ccqe_xsec_corr"}
    assert bad["qe_zexp_mva_to_lqcd"] == ["genie_prefsi_n_px"]
    assert bad["t2k_nc1pi"] == ["true_cpi_p"]
    # each missing list is a subsequence of that calculator's declaration
    for c, missing in report:
        decl = c.branches_needed()
        assert missing == [b for b in decl if b in set(missing)]


def test_check_branches_cvwgt_blocks_nearly_everything():
    """cvwgt is read by every calculator except the thirteen that need no
    per-file normalization or W-tercile population."""
    from fakedata.calculator import blocked, check_branches

    report = check_branches(_drop("cvwgt"), _all_calcs())
    runnable = {c.type_name for c, missing in report if not missing}
    assert runnable == {"pi_fsi_ha2025", "jaesung_lowq2_pi_enhancement",
                        "qe_zexp_mva_to_lqcd", "flux_horn_current",
                        "flux_horn_nightmare", "flux_hadron_production",
                        "osc_sterile_ic2024", "osc_sterile_ic2024_unfolded",
                        "ccqe_xsec_corr", "mec_bdt", "ar23_to_ar25_pmiss",
                        "flux_waking_nightmare", "osc_sterile_ic2024_sb3bin"}
    assert len(blocked(report)) == 7


def test_format_branch_report_names_branches_and_calculators():
    from fakedata.calculator import check_branches, format_branch_report

    calcs = _all_calcs()
    txt = format_branch_report(
        check_branches(_drop("genie_prefsi_n_px", "true_cpi_p"), calcs),
        "/some/file.root")
    assert "MISSING" in txt
    assert "genie_prefsi_n_px" in txt and "true_cpi_p" in txt
    assert "qe_zexp_mva_to_lqcd" in txt
    assert "blocked calculators (8 of 20)" in txt
    assert "/some/file.root" in txt

    ok = format_branch_report(check_branches(_full_branch_stub(), calcs), "f")
    assert "all present" in ok and "MISSING" not in ok


def test_sbruce_errors_are_readable(tmp_path):
    import uproot

    from fakedata import ReBruceError
    from fakedata.sbruce import SBruceError, SBruceFile

    assert issubclass(SBruceError, ReBruceError)

    with pytest.raises(SBruceError, match="not a readable ROOT file"):
        SBruceFile(os.path.join(os.path.dirname(__file__), "bdt_fixture.json"))

    with pytest.raises(SBruceError, match="cannot open input file"):
        SBruceFile(str(tmp_path / "does_not_exist.root"))

    other = str(tmp_path / "other.root")
    with uproot.recreate(other) as f:
        f["Events"] = {"x": np.arange(4, dtype=np.float64)}
    with pytest.raises(SBruceError, match="has no 'SelectedEvents' tree"):
        SBruceFile(other)


# ---------------------------------------------------------------------------
# output: cv/ps1 dial format
# ---------------------------------------------------------------------------

_DIAL_WEIGHTS = {
    "fdwgt_alpha": np.array([1.0, 0.5, 1.25, 2.0, 1.0]),
    "fdwgt_beta": np.array([0.75, 1.0, 1.0, 1.0, 3.5]),
}


def _make_input(tmp_path, n=5):
    """A minimal stand-in for an sBruce file: SelectedEvents with n entries."""
    import uproot

    path = str(tmp_path / "in.root")
    with uproot.recreate(path) as f:
        f.mktree("SelectedEvents", {"cvwgt": np.float64}, title="t")
        f["SelectedEvents"].extend({"cvwgt": np.ones(n)})
    return path


def _read_dials(path):
    """{branch: (knots, sigma)} as float64 (n, 2) arrays, either writer."""
    import awkward as ak
    import uproot

    from fakedata.output import SIGMA_SUFFIX

    out = {}
    with uproot.open(path) as f:
        tree = f["fakedataTree"]
        for key in tree.keys():
            if key.endswith(SIGMA_SUFFIX) or key.startswith("n"):
                continue
            rows = ak.to_numpy(ak.to_regular(tree[key].array()))
            sigma = ak.to_numpy(ak.to_regular(tree[key + SIGMA_SUFFIX].array()))
            out[key] = (np.asarray(rows, np.float64),
                        np.asarray(sigma, np.float64))
    return out


def test_dial_name_carries_routing_keyword():
    from fakedata.output import DIAL_PREFIX, dial_name

    assert dial_name("fdwgt_mec_bdt") == "multisigma_fdwgt_mec_bdt"
    # MakesBruceNew.C routes weight branches on this substring
    assert "multisigma" in DIAL_PREFIX
    assert "multisigma" in dial_name("fdwgt_mec_bdt")


def test_build_dials_puts_cv_first():
    from fakedata.output import build_dials

    dials = build_dials(_DIAL_WEIGHTS, 5)
    assert set(dials) == {"multisigma_fdwgt_alpha", "multisigma_fdwgt_beta"}
    for name, block in dials.items():
        assert block.shape == (5, 2)
        assert np.all(block[:, 0] == 1.0)
    np.testing.assert_array_equal(dials["multisigma_fdwgt_alpha"][:, 1],
                                  _DIAL_WEIGHTS["fdwgt_alpha"])


def test_write_output_dial_format(tmp_path):
    import uproot

    from fakedata.output import write_output

    n = 5
    src = _make_input(tmp_path, n)
    dst = str(tmp_path / "out.root")
    write_output(src, dst, _DIAL_WEIGHTS, n)

    with uproot.open(dst) as f:
        # the copied trees survive untouched
        assert f["SelectedEvents"].num_entries == n
        tree = f["fakedataTree"]
        assert tree.num_entries == n
        keys = set(tree.keys())
    # the flat scalar branches are gone -- replaced, not kept alongside
    assert not any(k.startswith("fdwgt_") for k in keys)
    assert {"multisigma_fdwgt_alpha", "multisigma_fdwgt_alpha_sigma",
            "multisigma_fdwgt_beta", "multisigma_fdwgt_beta_sigma"} <= keys

    dials = _read_dials(dst)
    assert set(dials) == {"multisigma_fdwgt_alpha", "multisigma_fdwgt_beta"}
    for branch, weights in _DIAL_WEIGHTS.items():
        knots, sigma = dials["multisigma_" + branch]
        assert np.all(sigma == np.array([0.0, 1.0]))     # cv, ps1
        assert np.all(knots[:, 0] == 1.0)                # cv is always 1
        np.testing.assert_array_equal(knots[:, 1], weights)


def test_write_output_rejects_bad_weights(tmp_path):
    from fakedata.output import write_output

    n = 5
    src = _make_input(tmp_path, n)
    dst = str(tmp_path / "bad.root")

    with pytest.raises(ValueError, match="expected 5"):
        write_output(src, dst, {"fdwgt_x": np.ones(4)}, n)

    w = np.ones(n)
    w[2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        write_output(src, dst, {"fdwgt_x": w}, n)


def test_write_output_stl_vectors(tmp_path):
    """--stl-vectors writes real std::vector<double>, same values as uproot."""
    import uproot

    pytest.importorskip("ROOT")
    from fakedata.output import write_output

    n = 5
    src = _make_input(tmp_path, n)
    plain = str(tmp_path / "plain.root")
    stl = str(tmp_path / "stl.root")
    write_output(src, plain, _DIAL_WEIGHTS, n)
    write_output(src, stl, _DIAL_WEIGHTS, n, stl_vectors=True)

    with uproot.open(stl) as f:
        assert f["SelectedEvents"].num_entries == n
        tree = f["fakedataTree"]
        assert tree.num_entries == n
        # no counter branches: PyROOT writes the vectors directly
        assert set(tree.keys()) == {
            "multisigma_fdwgt_alpha", "multisigma_fdwgt_alpha_sigma",
            "multisigma_fdwgt_beta", "multisigma_fdwgt_beta_sigma"}
        for key in tree.keys():
            assert tree[key].typename == "std::vector<double>"

    a, b = _read_dials(plain), _read_dials(stl)
    assert set(a) == set(b)
    for name in a:
        np.testing.assert_array_equal(a[name][0], b[name][0])
        np.testing.assert_array_equal(a[name][1], b[name][1])


# ---------------------------------------------------------------------------
# flux maps (horn current, hadron production) and the test shim
# ---------------------------------------------------------------------------

def _flux_stub(pdg, E, parent, px, py, pz):
    f32 = lambda x: np.asarray(x, dtype=np.float32)  # noqa: E731
    return _StubSBruce({
        "true_pdg": np.asarray(pdg, dtype=np.int32), "true_E": f32(E),
        "true_parent_pdg": np.asarray(parent, dtype=np.int32),
        "true_parent_dcy_mom_x": f32(px), "true_parent_dcy_mom_y": f32(py),
        "true_parent_dcy_mom_z": f32(pz)})


def test_binned_map_clamps_every_axis():
    from fakedata.fluxmap import BinnedMap

    m = BinnedMap(np.arange(6.0).reshape(2, 3), [[0, 1, 2], [0, 1, 2, 3]])
    assert m(0.5, 1.5) == 1.0
    # ROOT convention: bin is [lo, hi)
    assert m(1.0, 0.0) == 3.0
    # below / above either axis -> edge bin, never a flow value
    np.testing.assert_array_equal(m([-5, 9, -5, 9], [-1, -1, 99, 99]),
                                  [0.0, 3.0, 2.0, 5.0])


def test_horn_map_known_cells_and_zero_flow():
    """Inner bins come from the file; the zero flow bins are never read."""
    import uproot
    from fakedata.fluxmap import HORN_PATH, HornCurrentMaps

    maps = HornCurrentMaps()
    h = uproot.open(HORN_PATH)["piplus/weight2"]
    v, ep, et = h.values(), h.axes[0].edges(), h.axes[1].edges()
    assert np.all(h.values(flow=True)[0] == 0)      # why clamping matters
    # centre of cell (10, 4) along the beam plane
    p, th = 0.5 * (ep[10] + ep[11]), 0.5 * (et[4] + et[5])
    w = maps.weight([211], [p * np.sin(th)], [0.0], [p * np.cos(th)])
    assert w[0] == v[10, 4]
    # far above the top momentum edge: the edge cell, not 0
    w = maps.weight([211], [0.0], [0.0], [100.0])
    assert w[0] == v[-1, 0] and w[0] > 0
    # unknown parent
    assert maps.weight([2212], [0.0], [0.0], [2.0])[0] == 1.0


def test_horn_nightmare_map_parents_and_cells():
    """The nightmare file maps pi+- and K+- only: K0L and mu+- get 1 (as in
    the source horn_caf_weight.h); mapped parents read the inner bins."""
    import uproot
    from fakedata.fluxmap import HORN_NIGHTMARE_PATH, HornCurrentMaps

    maps = HornCurrentMaps(HORN_NIGHTMARE_PATH)
    assert set(maps.maps) == {211, -211, 321, -321}
    assert '"I":175.5' in maps.provenance and '"boreFrac":0.01' in maps.provenance
    np.testing.assert_array_equal(
        maps.weight([130, -13, 13], [0.0] * 3, [0.0] * 3, [2.0] * 3), 1.0)
    f = uproot.open(HORN_NIGHTMARE_PATH)
    for pdg, name in ((-211, "piminus"), (321, "kplus")):
        h = f[f"{name}/weight2"]
        v, ep, et = h.values(), h.axes[0].edges(), h.axes[1].edges()
        assert np.all(h.values(flow=True)[-1] == 0)  # zero flow: clamp
        p, th = 0.5 * (ep[20] + ep[21]), 0.5 * (et[6] + et[7])
        w = maps.weight([pdg], [0.0], [p * np.sin(th)], [p * np.cos(th)])
        assert w[0] == v[20, 6]
        assert maps.weight([pdg], [0.0], [0.0], [100.0])[0] == v[-1, 0]


def test_horn_maps_reject_file_without_maps(tmp_path):
    import uproot
    from fakedata.fluxmap import HornCurrentMaps

    path = str(tmp_path / "empty.root")
    with uproot.recreate(path) as f:
        f["provenance"] = "nothing here"
    with pytest.raises(ValueError, match="no <parent>/weight2"):
        HornCurrentMaps(path)


def test_hadprod_reproduces_source_readme_value():
    """First neutrino of the source README's sample-CAF printout."""
    from fakedata.fluxmap import HadronProductionMaps

    w = HadronProductionMaps().weight([14], [211], [0.946],
                                      [0.0071], [0.0420], [2.5711])
    assert w[0] == pytest.approx(1.0153, abs=5e-5)


def test_hadprod_map_option():
    import uproot
    from fakedata.fluxmap import HADPROD_PATH, HadronProductionMaps

    f = uproot.open(HADPROD_PATH)
    args = ([14], [211], [1.23], [0.0], [0.0], [2.34])
    w2 = HadronProductionMaps(map="weight").weight(*args)[0]
    h2 = f["numu/piplus/weight"]
    i = np.searchsorted(h2.axes[0].edges(), 1.23, side="right") - 1
    j = np.searchsorted(h2.axes[1].edges(), 2.34, side="right") - 1
    assert w2 == h2.values()[i, j]
    wE = HadronProductionMaps(map="weight_E").weight(*args)[0]
    assert wE == f["numu/weight_E"].values()[i]
    with pytest.raises(ValueError):
        HadronProductionMaps(map="weight4")


def test_flux_calculators_domain():
    """Outside the domain -> exactly 1: unknown parent / flavour, sentinel
    truth, non-finite momentum; nu_e is left alone by the horn weight."""
    from fakedata.calculator import REGISTRY

    sb = _flux_stub(
        pdg=[14, 14, 16, -1, 14, 12, -14],
        E=[1.0, 1.0, 1.0, -999.0, 1.0, 1.0, 1.0],
        parent=[211, 2212, 211, -1, 211, 321, -211],
        px=[0.0, 0.0, 0.0, -999.0, np.nan, 0.0, 0.0],
        py=[0.0] * 7, pz=[2.3, 2.3, 2.3, -999.0, 2.3, 2.3, 2.3])
    horn = REGISTRY["flux_horn_current"]().compute(sb)["fdwgt_flux_horn_171p5kA"]
    night = REGISTRY["flux_horn_nightmare"]().compute(sb)[
        "fdwgt_flux_horn_nightmare"]
    sw = REGISTRY["flux_hadron_production"]().compute(sb)[
        "fdwgt_flux_hadprod_sw_piplus_u387"]
    for w in (horn, night, sw):
        assert np.all(np.isfinite(w))
        assert w[0] != 1.0 and w[6] != 1.0
        assert np.all(w[1:5] == 1.0)
    assert horn[5] == 1.0 and night[5] == 1.0   # nu_e: not validated
    assert not np.array_equal(horn, night)
    # nu_e from K+: the hadprod map applies (this cell happens to be 1.0)
    from fakedata.fluxmap import HadronProductionMaps
    assert sw[5] == HadronProductionMaps().weight(
        [12], [321], [np.float32(1.0)], [0.0], [0.0], [np.float32(2.3)])[0]
    horn_all = REGISTRY["flux_horn_current"](flavors=[14, -14, 12, -12])
    assert horn_all.compute(sb)["fdwgt_flux_horn_171p5kA"][5] != 1.0


def test_flux_branch_name_options():
    from fakedata.calculator import REGISTRY

    c = REGISTRY["flux_horn_current"](parent_pdg_branch="nu_parent_pdg")
    assert "nu_parent_pdg" in c.branches_needed()
    assert "true_E" not in c.branches_needed()   # horn has no E axis
    with pytest.raises(TypeError):
        REGISTRY["flux_horn_current"](parent_branch="typo")


def test_shim_fills_only_missing_branches():
    from fakedata.shim import DefaultBranchShim

    base = _StubSBruce({"true_pdg": np.array([14, -14, 12, -12, -1]),
                        "true_E": np.array([0.854, 1.0, 1.0, 1.0, -999.0],
                                           dtype=np.float32)})
    sb = DefaultBranchShim(base)
    assert set(sb.shimmed) == {"true_parent_pdg", "true_parent_dcy_mom_x",
                               "true_parent_dcy_mom_y",
                               "true_parent_dcy_mom_z"}
    a = sb.arrays(["true_parent_pdg", "true_parent_dcy_mom_z", "true_E"])
    np.testing.assert_array_equal(a["true_parent_pdg"],
                                  [211, -211, 321, 130, -1])
    assert a["true_parent_dcy_mom_z"][0] == pytest.approx(2.0, rel=1e-6)
    assert a["true_parent_dcy_mom_z"][4] == -999.0

    # a real branch is never replaced
    real = np.full(5, 13, dtype=np.int32)
    sb = DefaultBranchShim(_StubSBruce({**base._a, "true_parent_pdg": real}))
    assert "true_parent_pdg" not in sb.shimmed
    assert sb.array("true_parent_pdg") is real


def test_shim_runs_flux_calculators():
    from fakedata.calculator import REGISTRY
    from fakedata.shim import DefaultBranchShim

    base = _StubSBruce({"true_pdg": np.array([14, -14, 12, -12, -1]),
                        "true_E": np.array([0.8, 1.2, 1.0, 1.0, -999.0],
                                           dtype=np.float32)})
    sb = DefaultBranchShim(base)
    for name in ("flux_horn_current", "flux_horn_nightmare",
                 "flux_hadron_production"):
        calc = REGISTRY[name]()
        assert all(sb.has_branch(b) for b in calc.branches_needed())
        (w,) = calc.compute(sb).values()
        assert np.all(np.isfinite(w)) and w[4] == 1.0 and w[0] != 1.0


# ---------------------------------------------------------------------------
# 3+1 sterile nu_mu disappearance (IceCube 2024 points)
# ---------------------------------------------------------------------------

def test_osc_points_match_documented_table():
    from fakedata.calculators.osc_sterile import BASELINE_KM, POINTS

    assert POINTS == {"dm2lo": (2.07, 0.116), "bestfit": (3.5, 0.16),
                      "dm2hi": (12.1, 0.187)}
    assert BASELINE_KM == 0.110


def test_osc_weights_match_formula_and_scope():
    """nu_mu and nu_mu-bar get P(mu->mu), CC and NC alike; nu_e, no-truth
    slices and unfilled true_E get exactly 1."""
    from fakedata.calculators.osc_sterile import POINTS, SterileIceCube2024

    pdg = np.array([14, 14, -14, -14, 12, -12, -1, 14])
    e = np.array([0.7, 0.7, 0.4, 1.3, 0.7, 0.7, 0.7, -999.0])
    isnc = np.array([0, 1, 0, 1, 0, 0, -128, 0])
    sb = _StubSBruce({"true_pdg": pdg, "true_E": e, "true_isnc": isnc})
    calc = SterileIceCube2024()
    out = calc.compute(sb)
    assert set(out) == {f"fdwgt_osc_ic2024_{k}" for k in POINTS}
    for label, (dm2, s22) in POINTS.items():
        w = out[f"fdwgt_osc_ic2024_{label}"]
        exp = 1 - s22 * np.sin(1.267 * dm2 * 0.110 / e[:4]) ** 2
        np.testing.assert_allclose(w[:4], exp, rtol=0, atol=1e-15)
        assert w[0] == w[1]                     # CC == NC
        assert np.all(w[:4] < 1) and np.all(w[:4] >= 1 - s22)
        assert np.all(w[4:] == 1.0)


def test_osc_limits():
    from fakedata.calculators.osc_sterile import OSC_CONST, numu_survival

    dm2, s22 = 3.5, 0.16
    assert numu_survival(1e12, dm2, s22) == pytest.approx(1.0, abs=1e-12)
    e_max = OSC_CONST * dm2 * 0.110 / (np.pi / 2)      # first maximum
    assert numu_survival(e_max, dm2, s22) == pytest.approx(1 - s22, abs=1e-14)


def test_osc_baseline_is_fixed():
    """The calculator never reads the per-event `baseline` branch: the
    oscillation is evaluated at 110 m for ICARUS files too."""
    from fakedata.calculators.osc_sterile import SterileIceCube2024

    calc = SterileIceCube2024()
    assert "baseline" not in calc.branches_needed()
    sb = _RecordingSBruce({"true_pdg": np.array([14]),
                           "true_E": np.array([0.7]),
                           "baseline": np.array([600.0])},
                          calc.branches_needed())
    w = calc.compute(sb)["fdwgt_osc_ic2024_bestfit"][0]
    assert w == pytest.approx(1 - 0.16 * np.sin(1.267 * 3.5 * 0.110 / 0.7) ** 2)


def test_osc_points_option():
    from fakedata.calculators.osc_sterile import SterileIceCube2024

    assert list(SterileIceCube2024(points=["bestfit"]).points) == ["bestfit"]
    c = SterileIceCube2024(points={"x": [1.0, 0.1]})
    assert c.points == {"x": (1.0, 0.1)}


def test_osc_unfolded_table_shape():
    from fakedata.calculators.osc_sterile import (POINTS, UNFOLD_N_ITER,
                                                  UNFOLD_TRUE_EDGES,
                                                  UNFOLD_WEIGHTS)

    assert set(UNFOLD_WEIGHTS) == set(POINTS)
    assert UNFOLD_N_ITER > 0
    assert UNFOLD_TRUE_EDGES[0] == 0 and np.isinf(UNFOLD_TRUE_EDGES[-1])
    assert np.all(np.diff(UNFOLD_TRUE_EDGES) > 0)
    for label, (_, s22) in POINTS.items():
        w = UNFOLD_WEIGHTS[label]
        assert w.shape == (len(UNFOLD_TRUE_EDGES) - 1,)
        # a disappearance: every bin depleted, by no more than the amplitude
        assert np.all(np.isfinite(w)) and np.all(w < 1) and np.all(w > 1 - s22)


def test_osc_unfolded_lookup_and_scope():
    """Piecewise constant in true E (bin edge belongs to the upper bin, last
    bin open); nu_e, no-truth and unfilled true_E get exactly 1."""
    from fakedata.calculators.osc_sterile import (
        UNFOLD_TRUE_EDGES as edges, UNFOLD_WEIGHTS, SterileIceCube2024Unfolded)

    e = np.array([0.1, edges[5], 0.5 * (edges[5] + edges[6]), 50.0,
                  0.7, 0.7, -999.0, 0.0])
    pdg = np.array([14, -14, 14, 14, 12, -1, 14, 14])
    calc = SterileIceCube2024Unfolded()
    assert calc.branches_needed() == ["true_pdg", "true_E"]
    out = calc.compute(_StubSBruce({"true_pdg": pdg, "true_E": e}))
    assert set(out) == {f"fdwgt_osc_ic2024_unf_{k}" for k in UNFOLD_WEIGHTS}
    for label, tab in UNFOLD_WEIGHTS.items():
        w = out[f"fdwgt_osc_ic2024_unf_{label}"]
        np.testing.assert_array_equal(w[:4], [tab[0], tab[5], tab[5], tab[-1]])
        assert np.all(w[4:] == 1.0)


def test_osc_unfolded_points_option():
    from fakedata.calculators.osc_sterile import SterileIceCube2024Unfolded

    assert SterileIceCube2024Unfolded(points=["dm2hi"]).points == ["dm2hi"]
    with pytest.raises(KeyError):
        SterileIceCube2024Unfolded(points=["nope"])


def _p_at_ke(ke):
    """Proton momentum [GeV/c] at kinetic energy ke [GeV]."""
    m = 0.938272
    return np.sqrt((ke + m) ** 2 - m ** 2)


def test_osc_sb3_true_category_edges():
    """1p / Mp at a strict 50 MeV KE threshold from the leading and
    subleading protons; del_p edges at 0.3 and 0.6 belong to the upper bin;
    NC, nu_e, no-truth, 0p, and unfilled del_p are "other" (3)."""
    from fakedata.calculators.osc_sterile import sb3_true_category

    hi, lo, at = _p_at_ke(0.2), _p_at_ke(0.03), _p_at_ke(0.05)
    rows = [  # pdg, isnc, p_lead, p_sub, delp, expected
        (14, 0, hi, -999.0, 0.1, 0),
        (-14, 0, hi, lo, 0.29999, 0),      # subleading below threshold -> 1p
        (14, 0, hi, -999.0, 0.3, 1),       # edge -> upper bin
        (14, 0, hi, -999.0, 0.59, 1),
        (14, 0, hi, -999.0, 0.6, 3),       # box edge
        (14, 0, hi, hi, 0.1, 2),
        (14, 0, hi, hi, 0.59, 2),
        (14, 0, hi, hi, 0.6, 3),
        (14, 0, at * (1 - 1e-6), -999.0, 0.1, 3),   # KE just below 50 MeV: 0p
        (14, 0, hi, at * (1 - 1e-6), 0.1, 0),       # subleading below: 1p
        (14, 0, hi, at * (1 + 1e-6), 0.1, 2),       # subleading above: Mp
        (14, 1, hi, -999.0, 0.1, 3),       # NC
        (12, 0, hi, -999.0, 0.1, 3),       # nu_e
        (-1, -128, -999.0, -999.0, -999.0, 3),      # no truth neutrino
        (14, 0, hi, -999.0, -999.0, 3),    # del_p unfilled
        (14, 0, hi, -999.0, np.nan, 3),
        (14, 0, np.nan, np.nan, 0.1, 3),
    ]
    a = np.array([r[:5] for r in rows], dtype=np.float64)
    cat = sb3_true_category(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4])
    np.testing.assert_array_equal(cat, [r[5] for r in rows])


def test_osc_sb3_table_shape():
    from fakedata.calculators.osc_sterile import (POINTS, SB3_CATEGORIES,
                                                  SB3_N_ITER, SB3_WEIGHTS)

    assert set(SB3_WEIGHTS) == set(POINTS)
    assert SB3_N_ITER > 0
    for label, (_, s22) in POINTS.items():
        w = SB3_WEIGHTS[label]
        assert w.shape == (len(SB3_CATEGORIES),)
        # a disappearance: no category above 1, none below 1 - amplitude
        assert np.all(np.isfinite(w)) and np.all(w <= 1) and np.all(w >= 1 - s22)


def test_osc_sb3_lookup_and_scope():
    """Every event of every file gets the table entry of its true category,
    whatever its flavour; the baseline branch is never read."""
    from fakedata.calculators.osc_sterile import (SB3_WEIGHTS,
                                                  SterileIceCube2024SB3Bin)

    hi = _p_at_ke(0.2)
    calc = SterileIceCube2024SB3Bin()
    needed = calc.branches_needed()
    assert needed == ["true_pdg", "true_isnc", "true_p_p", "true_p2_p",
                      "true_delp_psum50"]
    sb = _RecordingSBruce({
        "true_pdg": np.array([14, 14, -14, 14, 12, -1]),
        "true_isnc": np.array([0, 0, 0, 1, 0, -128]),
        "true_p_p": np.array([hi, hi, hi, hi, hi, -999.0]),
        "true_p2_p": np.array([-999.0, -999.0, hi, -999.0, -999.0, -999.0]),
        "true_delp_psum50": np.array([0.1, 0.4, 0.2, 0.1, 0.1, -999.0]),
        "baseline": np.full(6, 600.0)}, needed)
    out = calc.compute(sb)
    assert set(out) == {f"fdwgt_osc_ic2024_sb3_{k}" for k in SB3_WEIGHTS}
    for label, tab in SB3_WEIGHTS.items():
        np.testing.assert_array_equal(out[f"fdwgt_osc_ic2024_sb3_{label}"],
                                      tab[[0, 1, 2, 3, 3, 3]])


def test_osc_sb3_options():
    from fakedata.calculators.osc_sterile import SterileIceCube2024SB3Bin

    assert SterileIceCube2024SB3Bin(points=["dm2hi"]).points == ["dm2hi"]
    with pytest.raises(KeyError):
        SterileIceCube2024SB3Bin(points=["nope"])
    with pytest.raises(ValueError):
        SterileIceCube2024SB3Bin(ke_threshold_gev=0.03)


def test_dagostini_fixed_point_and_closure():
    """Unfolding the MC's own reco spectrum returns the MC truth; with a
    square, invertible migration it converges onto the exact inverse."""
    from fakedata.unfold import dagostini, refold

    mig = np.array([[8.0, 2.0, 0.0],
                    [2.0, 6.0, 3.0],
                    [0.0, 2.0, 7.0]])
    truth = mig.sum(axis=0)
    for u in dagostini(mig, mig.sum(axis=1), 5):
        np.testing.assert_allclose(u, truth, rtol=1e-12)
    data = refold(mig, truth * np.array([0.9, 1.0, 1.1]))
    u = dagostini(mig, data, 2000)[-1]
    np.testing.assert_allclose(u / truth, [0.9, 1.0, 1.1], rtol=1e-6)
    np.testing.assert_allclose(refold(mig, u), data, rtol=1e-9)


# ---------------------------------------------------------------------------
# ccqe_xsec_corr (nusystematics CCQEXSecCorr port)

def _ccqe_toy_maps(**kw):
    """Three grid points (0.20, 0.25, 0.30 GeV), 4 x 4 bins on [0, 4]^2.
    Map i holds i + 1 in every inner bin except bin (q3 1, q0 2) = 0 and
    bin (q3 4, q0 4) = 50; flow bins 0 (as in the real maps)."""
    from fakedata.ccqe_corr import Axis, CCQEXSecCorrMaps, WeightMap

    def loader(pdg, i):
        v = np.zeros((6, 6))
        v[1:5, 1:5] = i + 1.0
        v[1, 2] = 0.0
        v[4, 4] = 50.0
        return WeightMap(v, Axis(4, 0.0, 4.0), Axis(4, 0.0, 4.0))

    kw.setdefault("energy_grid", (0.20, 0.25, 0.30))
    kw.setdefault("enu_max", 0.30)
    return CCQEXSecCorrMaps(loader=loader, **kw)


def test_ccqe_axis_find_bin_is_root_convention():
    from fakedata.ccqe_corr import Axis

    ax = Axis(500, 0.0, 3.5)
    np.testing.assert_array_equal(
        ax.find_bin([-1e-9, 0.0, 0.007, 0.0069999, 3.4999, 3.5, 9.0]),
        [0, 1, 2, 1, 500, 501, 501])


def test_ccqe_energy_snap_and_blend():
    m = _ccqe_toy_maps()
    q = [2.5] * 6        # q3 bin 3, q0 bin 3: map i reads i + 1
    enu = [0.20, 0.2049, 0.225, 0.2451, 0.26, 0.30]
    np.testing.assert_allclose(m.weight([14] * 6, enu, q, q),
                               [1.0, 1.0, 1.5, 2.0, 2.2, 3.0])


def test_ccqe_energy_window_and_flavor():
    m = _ccqe_toy_maps()
    w = m.weight([14, 14, 14, 16, -12], [0.19, 0.2 - 5e-7, 0.31, 0.25, 0.25],
                 [2.5] * 5, [2.5] * 5)
    np.testing.assert_array_equal(w, [1.0, 1.0, 1.0, 1.0, 2.0])


def test_ccqe_bins_edges_and_clamp_match_tool():
    """coverage=False: the tool exactly, zeros and edge bins included."""
    m = _ccqe_toy_maps(coverage=False)
    n = 6
    #       q3 above range -> edge bin, q0 below -> edge bin,
    #       empty bin, empty bin in one blended map only, clamp 50 -> 30,
    #       exactly at the axis max -> ROOT overflow (0), as in the tool
    q3 = [99.0, 2.5, 0.5, 0.5, 3.5, 4.0]
    q0 = [2.5, -1.0, 1.5, 1.5, 3.5, 2.5]
    enu = [0.25, 0.25, 0.25, 0.225, 0.25, 0.25]
    w, unc = m.weight_and_coverage([14] * n, enu, q0, q3)
    np.testing.assert_array_equal(w, [2.0, 2.0, 0.0, 0.0, 30.0, 0.0])
    np.testing.assert_array_equal(unc, [1, 1, 1, 1, 0, 1])
    w = _ccqe_toy_maps(coverage=False, w_limits=(0.0, 100.0)).weight(
        [14], [0.25], [3.5], [3.5])
    assert w[0] == 50.0


def test_ccqe_coverage_default():
    """Off the axes, in an empty bin, or at the (empty) overflow edge:
    weight 1. The clamp still applies to covered bins."""
    m = _ccqe_toy_maps()
    q3 = [99.0, 2.5, 0.5, 0.5, 3.5, 4.0, 2.5]
    q0 = [2.5, -1.0, 1.5, 1.5, 3.5, 2.5, 2.5]
    enu = [0.25, 0.25, 0.25, 0.225, 0.25, 0.25, 0.1]
    w, unc = m.weight_and_coverage([14] * 7, enu, q0, q3)
    np.testing.assert_array_equal(w, [1.0, 1.0, 1.0, 1.0, 30.0, 1.0, 1.0])
    # E_nu off the grid is weight 1 but not "uncovered"
    np.testing.assert_array_equal(unc, [1, 1, 1, 1, 0, 1, 0])


def test_ccqe_coverage_one_map_empty_uses_the_other():
    """The blend partner is empty in one map only: that map's weight alone."""
    from fakedata.ccqe_corr import Axis, CCQEXSecCorrMaps, WeightMap

    def loader(pdg, i):
        v = np.zeros((6, 6))
        v[1:5, 1:5] = i + 1.0
        if i == 1:
            v[2, 2] = 0.0        # q3, q0 in [1, 2): empty at 0.25 GeV only
        return WeightMap(v, Axis(4, 0.0, 4.0), Axis(4, 0.0, 4.0))

    m = CCQEXSecCorrMaps(loader=loader, energy_grid=(0.20, 0.25, 0.30),
                         enu_max=0.30)
    w = m.weight([14, 14, 14], [0.225, 0.275, 0.225], [1.5, 1.5, 2.5],
                 [1.5, 1.5, 2.5])
    np.testing.assert_array_equal(w, [1.0, 3.0, 1.5])
    tool = CCQEXSecCorrMaps(loader=loader, energy_grid=(0.20, 0.25, 0.30),
                            enu_max=0.30, coverage=False)
    np.testing.assert_allclose(
        tool.weight([14, 14], [0.225, 0.275], [1.5, 1.5], [1.5, 1.5]),
        [0.5, 1.5], rtol=1e-14)


def _ccqe_calc(match_tool=False):
    from fakedata.calculators.ccqe_corr import CCQEXSecCorr

    calc = CCQEXSecCorr.__new__(CCQEXSecCorr)
    calc.branch, calc.flavors = "fdwgt_ccqe_xsec_corr", [14, -14, 12, -12]
    calc.match_tool = match_tool
    calc.maps = _ccqe_toy_maps(coverage=not match_tool)
    return calc


def test_ccqe_calculator_domain():
    from fakedata.calculators.ccqe_corr import CCQEXSecCorr

    #  QE nu_mu, RES, NC, nu_tau, sentinel q0, QE nu_e-bar,
    #  nu_mu-bar hyperon (no pre-FSI n), nu_mu without its pre-FSI p,
    #  nu_mu in an empty bin
    a = {"genie_mode": np.array([0, 1, 0, 0, 0, 0, 0, 0, 0.0]),
         "true_isnc": np.array([0, 0, 1, 0, 0, 0, 0, 0, 0]),
         "true_pdg": np.array([14, 14, 14, 16, 14, -12, -14, 14, 14]),
         "genie_Enu": np.full(9, 0.25),
         "genie_q0": np.array([2.5, 2.5, 2.5, 2.5, -999.0, 2.5, 2.5, 2.5,
                               1.5]),
         "genie_q3": np.array([2.5] * 8 + [0.5]),
         "genie_prefsi_p_px": np.array([0.1] * 7 + [-999.0, 0.1]),
         "genie_prefsi_n_px": np.array([0.1] * 6 + [-999.0, 0.1, 0.1])}
    calc = _ccqe_calc()
    sb = _RecordingSBruce(a, calc.branches_needed())
    w = calc.compute(sb)["fdwgt_ccqe_xsec_corr"]
    np.testing.assert_array_equal(w, [2.0, 1, 1, 1, 1, 2.0, 1, 1, 1])
    # match_tool: no recoil-nucleon requirement, empty bin -> 0
    tool = _ccqe_calc(match_tool=True)
    assert "genie_prefsi_n_px" not in tool.branches_needed()
    sb = _RecordingSBruce(a, tool.branches_needed())
    w = tool.compute(sb)["fdwgt_ccqe_xsec_corr"]
    np.testing.assert_array_equal(w, [2.0, 1, 1, 1, 1, 2.0, 2.0, 2.0, 0.0])
    with pytest.raises(ValueError):
        CCQEXSecCorr(flavors=[16])


def test_ccqe_vendored_maps():
    """The data file carries every map of the fcl grid, 500 x 500 on
    [0, 3.5]^2 with zero flow bins, and the lookup reads them."""
    import uproot
    from fakedata.ccqe_corr import (ENERGY_GRID, FLAVORS, MAPS_PATH,
                                    CCQEXSecCorrMaps)

    assert ENERGY_GRID[0] == 0.20 and ENERGY_GRID[-1] == 3.00
    assert len(ENERGY_GRID) == 57
    with uproot.open(MAPS_PATH) as f:
        meta = f["meta"].arrays(library="np")
        assert len(meta["flavor"]) == 4 * 57
        for fl in FLAVORS.values():
            h = f[f"{fl}/E0.70"]
            assert [(len(ax.edges()) - 1, ax.edges()[0], ax.edges()[-1])
                    for ax in h.axes] == [(500, 0.0, 3.5)] * 2
            v = h.values(flow=True)
            assert v[0].sum() == v[-1].sum() == v[:, 0].sum() == \
                v[:, -1].sum() == 0
        v = f["numu/E0.70"].values()
    maps = CCQEXSecCorrMaps()
    # bin (q3 60, q0 30), 0-based inner indices, at a grid point
    q3, q0 = 0.007 * 60.5, 0.007 * 30.5
    assert maps.weight([14], [0.70], [q0], [q3])[0] == min(v[60, 30], 30.0)


# ---------------------------------------------------------------------------
# ar23_to_ar25_pmiss (AR23 -> AR25 CC QE pmiss shape)

def _pmiss_toy_table(tmp_path):
    p = tmp_path / "pmiss.csv"
    p.write_text("# toy\npmiss_lo,pmiss_hi,w_nu,w_nubar,err_nu,err_nubar\n"
                 "0.00,0.10,1.50,2.00,0,0\n"
                 "0.10,0.20,1.20,1.10,0,0\n"
                 "0.20,0.30,0.50,0.40,0,0\n")
    return str(p)


def test_ar23_to_ar25_pmiss_toy_lookup_and_domain(tmp_path):
    from fakedata.calculators.ar23_to_ar25_pmiss import AR23ToAR25Pmiss

    calc = AR23ToAR25Pmiss(table=_pmiss_toy_table(tmp_path))
    a = {
        #                QE   QE   QE    QE   QE    QE  MEC  QE(NC) QE   QE   cosmic
        "genie_mode":  [0,   0,   0,    0,   0,    0,  10,  0,     0,   0,   -999],
        "true_isnc":   [0,   0,   0,    0,   0,    0,   0,  1,     0,   0,   0],
        "true_pdg":    [14,  14, -14,   12, -12,   14,  14, 14,    14,  16,  -1],
        "genie_pmiss": [0.05, 0.15, 0.25, 0.10, 0.0, 0.30, 0.15, 0.15, -999, 0.15, 0.15],
    }
    a = {k: np.array(v, dtype=np.float64) for k, v in a.items()}
    w = calc.compute(_StubSBruce(a))["fdwgt_ar23_to_ar25_pmiss"]
    np.testing.assert_array_equal(
        w, [1.5, 1.2, 0.4, 1.2, 2.0,     # nu / nu-bar columns, bin edges
            1.0,                         # at the 0.3 GeV/c edge: tail, weight 1
            1.0, 1.0, 1.0, 1.0, 1.0])    # MEC, NC, -999, nu_tau, cosmic


def test_ar23_to_ar25_pmiss_real_table_is_shape_only():
    """sum_i h23_i w_i == 1 over the window, using the AR23 fine histograms
    the table was built from (AR23_AR25_pmiss/results/pmiss_hists.csv)."""
    from fakedata.calculators.ar23_to_ar25_pmiss import (DEFAULT_TABLE,
                                                         load_table)

    edges, w_nu, w_nubar = load_table()
    assert edges[0] == 0.0 and abs(edges[-1] - 0.3) < 1e-9
    assert np.all(np.isfinite(w_nu)) and np.all(w_nu > 0)
    assert np.all(np.isfinite(w_nubar)) and np.all(w_nubar > 0)
    hist = os.path.join(os.path.dirname(DEFAULT_TABLE), "..",
                        "AR23_AR25_pmiss", "results", "pmiss_hists.csv")
    h = np.genfromtxt(hist, delimiter=",", names=True)
    meta = json.load(open(os.path.join(os.path.dirname(hist),
                                       "build_meta.json")))
    probes = (("all",) if meta["pooled"] else ("nu", "nubar"))
    for pr in probes:
        cols = ["AR23_nu", "AR23_nubar"] if pr == "all" else [f"AR23_{pr}"]
        c = sum(h[k] for k in cols)
        win = h["pmiss_lo"] < 0.3 - 1e-9
        merged = np.add.reduceat(c[win], np.searchsorted(
            np.round(h["pmiss_lo"][win], 3), np.round(edges[:-1], 3)))
        ww = w_nu if pr in ("all", "nu") else w_nubar
        assert abs(np.sum(merged / merged.sum() * ww) - 1.0) < 1e-4, pr


# --- flux_waking_nightmare ---------------------------------------------------

def _wake_stub(pdg, E, baseline):
    return _StubSBruce({
        "true_pdg": np.asarray(pdg, dtype=np.int32),
        "true_E": np.asarray(E, dtype=np.float32),
        "baseline": np.asarray(baseline, dtype=np.float32)})


def test_waking_nightmare_table_is_june_ratio():
    from fakedata.calculators.flux import load_waking_nightmare

    edges, w = load_waking_nightmare()
    np.testing.assert_allclose(edges, [0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5])
    np.testing.assert_allclose(
        w, 1 + np.array([-0.09, -0.07, 0.0, 0.91, 1.45, 1.14]) / 100)


def test_waking_nightmare_icarus_bins_and_clamp():
    from fakedata.calculator import REGISTRY

    E = [0.05, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 4.0, 0.2, 1.0]
    sb = _wake_stub([14] * 9 + [-14], E, [580.0] * 10)
    w = REGISTRY["flux_waking_nightmare"]().compute(sb)[
        "fdwgt_flux_waking_nightmare"]
    r = np.array([-0.09, -0.09, -0.07, 0.0, 0.91, 1.45, 1.14, 1.14,
                  -0.09, 1.45])
    np.testing.assert_allclose(w, 1 + r / 100)


def test_waking_nightmare_domain():
    """SBND, nu_e, no truth and unfilled baseline -> exactly 1."""
    from fakedata.calculator import REGISTRY

    sb = _wake_stub(
        pdg=[14, -14, 12, -12, -1, 14, 14, 14],
        E=[1.1, 1.1, 1.1, 1.1, -999.0, -999.0, 1.1, 1.1],
        baseline=[110.0, 95.0, 580.0, 580.0, -999.0, 580.0, -999.0, 300.0])
    calc = REGISTRY["flux_waking_nightmare"]()
    assert calc.branches_needed() == ["true_pdg", "true_E", "baseline"]
    w = calc.compute(sb)["fdwgt_flux_waking_nightmare"]
    np.testing.assert_array_equal(w, np.ones(8))
    w_all = REGISTRY["flux_waking_nightmare"](
        flavors=[14, -14, 12, -12]).compute(sb)["fdwgt_flux_waking_nightmare"]
    np.testing.assert_allclose(w_all[2:4], 1.0145)
    assert np.all(w_all[[0, 1, 4, 5, 6, 7]] == 1.0)
