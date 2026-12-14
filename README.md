# reBruce

Fake-data re-weighting for sBruce files (SBN oscillation analysis). A
configurable driver script evaluates per-event weight calculators on the
truth / GENIE-pre-FSI content of a sBruce file and writes the weights to a
new **friend TTree** (`fakedataTree`) in a byte-identical copy of the input
file, one two-knot systematic dial per calculator (and per W-mode).

Each dial is stored in the same shape the sBruce `multisigmaTree` uses for a
one-sided variation -- **cv** at sigma 0 and **ps1** at sigma 1, with a
companion `_sigma` knot list:

```
multisigma_fdwgt_mec_bdt        [1.0, 1.0234]     <- cv, ps1
multisigma_fdwgt_mec_bdt_sigma  [0.0, 1.0]
```

The cv knot is identically 1.0, matching the CV-normalized convention of every
stored sBruce weight, so a dial contributes nothing on top of `cvwgt` until
PROfit pulls it to +1 sigma. 35 of the file's GENIE knobs already use exactly
this grid (e.g. `GENIEReWeight_SBN_v1_multisigma_VecFFCCQEshape`).

## Setup

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
./venv/bin/python -m pytest tests/          # unit tests
```

No external python installs, ROOT, GENIE, or NUISANCE are needed at runtime --
with one optional exception. `--stl-vectors` (below) writes the dials through
PyROOT, which is not pip-installable and ships with ROOT itself:

```bash
brew install root                       # or: conda install -c conda-forge root
export PYTHONPATH=$(root-config --libdir)
./venv/bin/python -c "import ROOT; print(ROOT.gROOT.GetVersion())"   # 6.36.00
```

Without it the default uproot writer is unaffected.

### On a FNAL GPVM / build machine

The two commands above assume you supply python (and, for `--stl-vectors`,
ROOT) yourself. On an SBND GPVM or build node (AlmaLinux 9, no container),
`install_gpvm.sh` does the whole bootstrap from cvmfs instead -- run it once:

```bash
./install_gpvm.sh          # --force to rebuild, --no-tests to skip pytest
```

It sets up ROOT with PyROOT from cvmfs via spack (pinned to
`spack-fnal-v1.1.1` + `root@6.28.12`), builds an isolated `venv` from that
python, `pip install`s `requirements.txt`, verifies every import (including
`ROOT`), and runs the test suite. Then, in any shell:

```bash
source setup_gpvm.sh       # loads ROOT via spack + activates venv
```

Because `spack load` puts PyROOT on `PYTHONPATH`, the venv stays isolated
(pip owns numpy / uproot / ...) yet `import ROOT` still works, so
`--stl-vectors` runs without a separate ROOT install.

## Usage

```bash
./venv/bin/python reweight.py configs/all_calculators.yaml \
    --input  /path/to/FILE_sbruce.root \
    --output output/FILE_sbruce_fakedata.root
```

`--check-branches` verifies, without writing anything, that the input file
has every `SelectedEvents` branch the configured calculators declare, and
exits nonzero if not, naming the missing branches and the calculators each
one blocks. A normal run performs the same check first and fails fast rather
than dying part-way through with an uproot `KeyError`. `--skip-incomplete`
drops the calculators whose branches are absent and runs the rest -- useful
for older sBruce schemas, at the cost of an output with fewer weight
branches than its siblings.

`--test-shim` is for **testing only**. The flux calculators need the
neutrino's flux ancestry (`true_parent_pdg`, `true_parent_dcy_mom_{x,y,z}`),
which sBruce schema 20 does not export. The flag fills those branches, only
where the file lacks them, with non-physical defaults (`fakedata/shim.py`):
one parent per flavour, moving along the beam with `p = true_E / 0.427`.
Every calculator then runs and the full lookup path is exercised. The flux
weights produced this way are not a flux variation, so never feed them to a
fit. Without the flag, a schema-20 file fails the preflight on those four
branches; use `--skip-incomplete` to run the other twelve calculators.

`--stl-vectors` writes the dials as genuine `std::vector<double>` branches
using PyROOT. That is the type PROfit's `SetBranchAddress` binds to
(`PROcreate.cxx`, `eweight_type = double`), so it is what a file destined for a
PROfit fit needs. Without the flag the tree is written by uproot, which cannot
write STL vectors and emits an `int32` counter branch plus a `double[]` leaf
array instead -- readable by uproot and by `TTreeFormula`, and the same shape
`gump.py` hands to `MakesBruceNew.C`, but not bindable as a vector. Values are
identical either way.

### A whole production directory

`reweight.py` takes one file at a time. To run a full production directory
-- environment setup, working out which files are central-value MC,
preflighting the branches, running and validating -- use the `reweight-sbruce`
skill (`.claude/skills/reweight-sbruce/SKILL.md`):

```
/reweight-sbruce /Users/gputnam/Work/osc/sbn-rewgted-20-sBruce/sbn-rewgted-20
```

It defaults to `configs/all_calculators.yaml` and writes to
`output/<input-folder-name>/`.

The config lists the input (optional if given on the command line) and the
calculators to run:

```yaml
output_dir: output          # used if --output/output not given
calculators:
  - type: mec_bdt
  - type: qe_zexp_mva_to_lqcd
  - type: ccqe_xsec_corr                    # v3_04_02a -> v3_06_02 CCQE bugfix
    flavors: [14, -14, 12, -12]             # default: all four
  - type: ar23_to_ar25_pmiss                # CC QE pmiss shape, AR23 -> AR25
  - type: jaesung_lowq2_pi_enhancement       # 2 branches: _postfsi + _prefsi
  - type: ub_cc1p0pi
    variable: dpt_dat                       # default; any CSV observable works
    w_modes: [nominal, loW, midW, hiW]      # default: all four
    divide_out_ff: false                    # default
  - type: ub_cc2p0pi      # default variable: delta_PT
  - type: ub_ccpi         # default variable: PionMomentum
  - type: t2k_nc1pi       # single 2D (p_pi, cos_theta_pi) measurement
  - type: minerva_3dqelike                  # 2 branches: 3D + p_z-marginalized
    pz_ref: LE                              # default; p_z scaling reference
  - type: minerva_3dqelike_le               # unextrapolated w_LE (pz_ref: LE)
  - type: minerva_3dqelike_me               # unextrapolated w_ME (pz_ref: ME)
  - type: flux_hadron_production            # SW pi+ universe 387
    map: weight3                            # default: (E_nu, |p|, theta)
  - type: flux_horn_current                 # 174 -> 171.5 kA
    flavors: [14, -14]                      # default: nu_mu, nu_mu-bar only
  - type: flux_horn_nightmare               # 175.5 kA + 1% target current
    flavors: [14, -14]                      # default: nu_mu, nu_mu-bar only
  - type: flux_waking_nightmare             # June beam position + width: ICARUS only
    flavors: [14, -14]                      # default: nu_mu, nu_mu-bar only
    icarus_min_baseline_m: 300              # default: baseline > 300 m is ICARUS
  - type: osc_sterile_ic2024                # 3 branches: _dm2lo/_bestfit/_dm2hi
    points: [dm2lo, bestfit, dm2hi]         # default: all three
    baseline_km: 0.110                      # default: SBND, for every file
  - type: osc_sterile_ic2024_unfolded       # 3 branches: _unf_{dm2lo,bestfit,dm2hi}
    points: [dm2lo, bestfit, dm2hi]         # default: all three
  - type: osc_sterile_ic2024_sb3bin         # 3 branches: _sb3_{dm2lo,bestfit,dm2hi}
    points: [dm2lo, bestfit, dm2hi]         # default: all three; needs sBruce >= rewgted-25
```

Each calculator declares the `SelectedEvents` branches it reads in
`branches_needed()` -- that is the source of truth, and what
`--check-branches` verifies a file against. The header comment of
`reweight.py` carries the same list annotated with the physics meaning of
each branch.

The ps1 knot is exactly `1.0` outside each calculator's domain, so a dial is a
no-op there at any sigma. Declare the tree as a friend and list the dials on
the allowlist, exactly like any other spline systematic:

```xml
<friend treename="fakedataTree" />
...
<allowlist type="spline" tag="fakedata" plotname="MEC BDT">multisigma_fdwgt_mec_bdt</allowlist>
```

Both halves of the branch name are load-bearing: `multisigma` is the routing
keyword `MakesBruceNew.C` sorts weight branches on, and PROfit binds the knob
value list off the `_sigma` suffix, on friend trees as well as the main chain.

## Calculators

### `mec_bdt` -> branch `fdwgt_mec_bdt`
Port of the nusystematics `ValenciaExc2p2hReweighter` (release/sbn3, fcl
`ValenciaExc2p2h_reweight.ToolConfig.fcl`). It reweights numu CC MEC events
(`genie_mode == 10`) from AR23/SuSAv2 to the exclusive-Valencia 2p2h model
using one BDT for each pre-FSI nucleon pair (hep_ml GBReweighter, Zihao Lin).
Each BDT is evaluated on **GENIE pre-FSI** kinematics: the two nucleons and
the muon in the reaction frame (neutrino along +z, muon pT along -y).

- **pp** events (two pre-FSI protons): N1 is the higher-KE proton and N2 the
  other proton.
- **pn** events (one proton and one neutron): N1 is the proton and N2 the
  neutron.

The sBruce `genie_prefsi_*` momenta are already stored in a nu/lepton frame,
so the conversion to the BDT frame is a sign flip of the y components. The
weight is `exp(BDT) * SCALE_FACTOR`, using the fcl values
`scale_factor_pp: 2.4642` and `scale_factor_pn: 1.6863`. These were chosen by
the BDT authors so that sum(w) = N over the SuSAv2 training sample of each
channel, which means the reweight also changes the MEC rate. As in the tool,
there is no internal cap and no per-file normalization; the driver
`WEIGHT_CLIP` still applies.

Every other event gets weight 1, including numubar, NC and nue MEC. The
nusystematics response `1 + d (w - 1)` for d in [0, 1] is exactly the
two-knot cv/ps1 dial written here.

There is one known difference. nusystematics reads the GHEP record in
detector coordinates, while sBruce (and the training samples) use the
neutrino frame, a sub-degree rotation for the BNB.

Options: `model_pp`, `model_pn` (JSON paths), `scale_factor_pp`,
`scale_factor_pn`.

### `qe_zexp_mva_to_lqcd` -> branch `fdwgt_qe_zexp_mva_to_lqcd`
Reweights the axial form factor of numu and numubar CC QE events from the MINERvA
measurement (Nature 614 (2023) 48, z-expansion a1..a4 = {1.50, -1.2, -0.1,
0.2}, T0 = -0.75) to the LQCD average (a1..a2 = {1.721, -0.31}, T0 = -0.5,
Tcut = 0.161604), as defined by the GENIE tunes AR23_20i_01_001 and
AR23_20i_02_000 in SBNSoftware/Generator (z-expansions per
nusystematics/GENIE `ZExpAxialFormFactorModel`, including the Q4limit
constraint solve).

The weight is a **full ratio of Nieves/Valencia CCQE differential cross
sections** (`fakedata/nieves.py`, a numpy port of GENIE's
`NievesQELCCPXSec` as configured in AR23: RPA + Coulomb + local Fermi gas +
BBA07 vector form factors), evaluated at the event's true kinematics with
only the axial form factor swapped -- NOT an FA^2 ratio, which would ignore
the interference of FA with the other form factors and the RPA structure.
The per-event kinematics (struck-nucleon momentum, binding) are
reconstructed from `genie_Enu`, `genie_prefsi_lep_*` and the pre-FSI recoil
nucleon (`genie_prefsi_p_*` for neutrinos, `genie_prefsi_n_*` for
antineutrinos, sBruce schema >= 20); the unstored hit-nucleon radius is
marginalized over the vertex distribution (see MISSING_INFO.md). The port
is validated event-by-event against the GENIE-computed
`ZExpPCAWeighter_SBN_v3_MvA` dial weights stored in the sBruce
multisigmaTree: for neutrinos, agreement at all 24 sigma points to mean
1.0000, RMS <= 0.2% (`validation/validate_nieves.py`); for antineutrinos
the bulk agrees to ~2%, with rare high-Q2 outliers where the Valencia RPA
tensor crosses zero and the missing radius genuinely matters
(MISSING_INFO.md).

Option `ga_convention: tune` (default; each coefficient set uses its own
FA(0)) or `nusyst` (both use the AR23 CV FA(0) = -1.2670, the
nusystematics ZExpPCAWeighter convention).

### `ccqe_xsec_corr` -> branch `fdwgt_ccqe_xsec_corr`
The CCQE template bugfix: reweights CC QE events from GENIE v3_04_02a to
v3_06_02 ("sbn2"). It is a python port of the nusystematics
[`CCQEXSecCorr`][ccqecorr] tool with the settings of its
`fcl/CCQEXSecCorr.ToolConfig.fcl`:

    w = map[flavor, E_nu](q3, q0)

- **Maps:** one (q3, q0) map per flavor (nu_e, nu_e-bar, nu_mu, nu_mu-bar)
  per point of an E_nu grid, 0.20-3.00 GeV in 0.05 GeV steps. That is 228
  maps, each 500 x 500 on [0, 3.5]^2 GeV.
- **Energy:** the two maps around E_nu are blended linearly, or the grid
  point is used alone when E_nu is within 5 MeV of it.
- **Lookup:** nearest bin in each map. A (q3, q0) outside the axes takes the
  edge bin.
- **Clamp:** each map value and the blended weight are clamped to [0, 30].
  The driver's weight clip (0, 10) is then tighter.

**Domain:** CC QE (`genie_mode == 0`, `true_isnc == 0`) of the four flavors
(`flavors` option), with 0.20 <= E_nu <= 3.00 GeV. Weight 1 elsewhere.
`genie_q0` / `genie_q3` are the tool's q0 = E_nu - E_lep and q3 =
|p_nu - p_lep|. On schema 20 they match the values recomputed from
`genie_prefsi_lep_*` to < 3e-7 GeV.

**Departures from the tool (default).** Both push weights toward 1, never
toward 0. `match_tool: true` switches both off and reproduces the tool
exactly.

- **Nucleon QE only.** GENIE also files QE hyperon production (nu-bar p ->
  l+ Lambda / Sigma) under QE, so the tool's `IsQuasiElastic()` weights it,
  using maps built for nucleon QE. Its q0 lies far above the QE peak, in
  empty bins, so the tool mostly gives it weight 0. Here an event needs its
  pre-FSI recoil nucleon or it gets weight 1: `genie_prefsi_p_*` for a
  neutrino, `genie_prefsi_n_*` (schema >= 20) for an antineutrino.
- **Map coverage.** A map covers an event when (q3, q0) is inside its axes
  and in a non-empty bin; empty bins are ones the source MC never populated.
  - If both blended maps cover the event, the tool's blend is used.
  - If only one does, that map's weight is used alone. The tool blends in
    the empty map's 0 instead.
  - If neither does, the weight is 1. The tool gives 0, or the edge-bin
    value off the axes.

  One-map events are common. Near the kinematic edge, the lower-energy map
  often does not reach the event's (q3, q0), because that phase space is not
  open at the lower E_nu. The tool then scales the weight by the blend
  fraction, to 18-90% of the covered map's value.

  A bin whose source MC was populated but whose target MC was empty would
  also read 0 and count as uncovered. The maps do not distinguish the two
  cases.

The coverage printout counts the events of each kind.

**Data:** the maps come from the `NuSystematics/nusyst_data` release
`v01_00_00` (`QEFix.part01..04.tar.gz`, 5.7 GB, almost all of it per-event
trees the tool never reads). `scripts/build_ccqe_xsec_corr_maps.py` extracts
the 228 `h_weights_map` histograms unchanged into
`data/ccqe_xsec_corr_sbn2_maps.root`, after checking each tarball's sha256.
All 228 are bit-identical to the source files.

**Validation:** `validation/validate_ccqe_xsec_corr.py` needs PyROOT. It
compares the calculator event by event, in both modes, with a C++
transcription of the tool compiled by ROOT. The reference reads the vendored
maps with ROOT's own `FindBin` / `GetBinContent`, makes its own event
selection, and restates the two departures separately. On all 23
`sbn-rewgted-20` MC files (358k events, 216k CC QE) there are **0
mismatches** in either mode. Every event outside the domain has weight 1.

| sbn-rewgted-20, CC QE | `match_tool: true` | default |
|---|---|---|
| events at weight 0 | 94 (75 nu_mu-bar hyperons) | 0 |
| no recoil nucleon -> 1 | - | 102 (82 of 370 nu_mu-bar, 19 nu_mu, 1 nu_e-bar) |
| no map covers -> 1 | - | 18 |
| one map covers -> used alone | - | 6439 (3.0%) |
| cvwgt-weighted mean weight | 0.977 | 0.990 |

The mean moves by +0.013, almost all of it (+0.0126) from the one-map
events.

[ccqecorr]: https://github.com/NuSystematics/nusystematics/blob/develop/src/nusystematics/systproviders/CCQEXSecCorr_tool.cc

### `ar23_to_ar25_pmiss` -> branch `fdwgt_ar23_to_ar25_pmiss`
Reweights the CC QE struck-nucleon momentum distribution (`genie_pmiss`, GeV/c)
from GENIE **AR23_20i_00_000** to **AR25_20i_00_000**:

- AR23 models the 40Ar ground state as a local Fermi gas, with a
  spectral-function-like removal energy.
- AR25 is the SBN tune. It uses the JLab-based 40Ar spectral function.

Only the bulk is weighted, pmiss < 0.3 GeV/c, and only its **shape**:

    w(pmiss) = h_AR25(pmiss) / h_AR23(pmiss)

Both histograms are unit-normalised on [0, 0.3) GeV/c, so the CC QE yield
below 0.3 GeV/c is unchanged.

- **Above 0.3 GeV/c:** AR25's tail (about 4% of AR25 QE) is neglected.
  AR23 events there (0.15%) get weight 1.
- **Per nucleon:** ν (hit neutron) and ν̄ (hit proton) have separate
  weights; nu_e / nu_e-bar use the same columns.
- **ν weight:** about 1.35 at 100–150 MeV/c, falling to 0.44 at
  260–270 MeV/c.
- **ν̄ weight:** about 1.12 at 110–160 MeV/c, falling to 0.66 at
  240–250 MeV/c. Its last bin, 250–300 MeV/c, has w = 1.93. That bin holds
  AR25's yield past AR23's proton Fermi edge, which AR23 cannot reproduce
  bin by bin.

**Domain:** CC QE (`genie_mode == 0`, `true_isnc == 0`), `flavors` option
(default ±14, ±12), filled `genie_pmiss` < 0.3 GeV/c. Weight 1 elsewhere. There is no
target-nucleus branch, so every QE event is weighted as if on argon.

**Data:** `data/ar23_to_ar25_pmiss.csv` is built by
`scripts/build_ar23_to_ar25_pmiss_table.py` from GENIE samples:
- GENIE v3_06_02_sbn4, the `SBNSoftware/Generator` tag that contains the
  newest SBN branch.
- CCQE on 40Ar in the BNB flux, 200k nu_mu and 100k nu_mu-bar per tune.

`AR23_AR25_pmiss/README.md` has the provenance and the job scripts, and
`AR23_AR25_pmiss/ar23_ar25_pmiss_{numu,numubar}.png` show the AR23, AR25 and AR23-weighted
distributions.

**Validation:** `validation/ar23_to_ar25_pmiss/`. On the `sbn-rewgted-20` CV MC:
- Weights are exactly 1 outside the domain, and an independent table lookup
  matches the calculator.
- The cvwgt-weighted QE yield below 0.3 GeV/c changes by +1.0% (SBND) and
  +1.3% (ICARUS). It is not exactly conserved because the selection and
  cvwgt sculpt the selected sample.
- The selected AR23 `genie_pmiss` shape agrees with the standalone GENIE AR23
  sample, and the weighted shape with AR25, to within 14% per merged bin.
  The residual is the same selection sculpting in both comparisons.

### `pi_fsi_ha2025` -> branch `fdwgt_pi_fsi_ha2025`
Reweights the INTRANUKE pion FSI fate fractions from hA2018 to hA2025:
`w = frac_hA2025 / frac_hA2018` for the FSI fate of the event's leading
pre-FSI charged pion, at the pion's pre-FSI kinetic energy on Ar (A = 40).
The fate is the GENIE v3 hA code in `genie_prefsi_cpi_fsi` (2 cex, 3 inel,
4 abs, 7 pipro; `INukeFateHA_t` has no elastic fate), a mapping verified
against GENIE's own `Fr{CEx,Inel,Abs,PiProd}_pi` multisigma responses in
`validation/pion_fsi/`. Non-interacting pions and pion-less events get
weight 1. The fate-fraction information is
extracted from the `hA_TGraphs_2D/` ROOT TGraph2D files into
`data/ha_pion_fsi_weights_A40.csv` by `scripts/extract_ha_tgraphs.py`
using ROOT's own `TGraph2D::Interpolate` (the binary ROOT files stay out
of the repository); validated off-grid against the reference reweighter to
a mean |dw| ~ 6e-4 (up to ~1.6% locally at the steep pipro turn-on near
KE = 350 MeV).

### `jaesung_lowq2_pi_enhancement` -> branches `fdwgt_jaesung_lowq2_pi_enhancement_{postfsi,prefsi}`
The single-pion-production (SPP) central-value correction from the ICARUS NuMI
numu cross-section analysis (J. Kim), ported from
[`sbnana/SBNAna/Cuts/NuMIXSecSysts.cxx`][NuMIXSecSysts]: for events passing the
`IsSPP` definition (L14-L81), the low-`Q^2` SPP enhancement template
`GetSPPQ2Reweight` (L94-L118, 1.25 - 1.73, peaking at `Q^2 ~ 0.075 GeV^2`) times
the MINERvA untracked-pion `T_pi` suppression `GetSPPTpiMINERvAFittedReweight`
(L241-L265, a Landau fit below `T_pi = 225 MeV`, a binned template above). Their
product is `kTruth_NuMISPPCVCorrection`. The branch holds that correction
itself (AR23 -> corrected model), **not** the `1/CVCorr` "back to nominal"
orientation the `ISyst::Shift` methods in that file use. `Q^2` is
`genie_q3^2 - genie_q0^2` (there is no `genie_Q2` branch); events without it,
and all events outside the SPP definition, get weight 1.

**Two branches**, differing only in where the signal definition and the leading
pion's kinetic energy come from:

| branch | signal definition | `T_pi` |
|---|---|---|
| `_postfsi` | final state: `true_npi == 1`, `true_npi0 == 0`, no `true_g_p` above 10 MeV | `true_cpi_p` |
| `_prefsi` | initial state: a pre-FSI charged pion, no pre-FSI `pi0`, no pre-FSI photon above 10 MeV | `\|genie_prefsi_cpi_p\|` |

The reference's `IsSPP` loops over the G4 primary list, so `_postfsi` is its
direct analogue; `_prefsi` moves the same correction onto the GENIE event
record, and the difference between the two branches is the FSI sensitivity of
the correction. The pre-FSI signal is the wider of the two (13.4% vs 10.1% of
events on `SBNDMCCV_12`, since FSI absorbs pions); the two weights differ on
~10% of all events. The product stays within `[0.39, 2.10]`, so `WEIGHT_CLIP`
never engages.

The `pi0` and photon vetoes are **exact**: the stored particle is the leading
one by energy, so "the leading photon is above 10 MeV" is equivalent to "some
photon is above 10 MeV". Approximations (MISSING_INFO.md): no pion charge is
stored, so the reference's "exactly one `pi+`" becomes "exactly one charged
pion of either sign"; the `n_mesons == 1` requirement reduces to the `pi0` veto
(no kaon/eta information); only the *leading* pre-FSI pion is stored, so
`_prefsi` cannot veto events with more than one pre-FSI charged pion; and the
reference's `TargetA == 1` (hydrogen) veto is dropped, the SBN target being
argon. Following the reference, no CC / numu requirement is imposed -- `IsSPP`
is a final-state definition only.

`TMath::Landau` is reproduced by `fakedata/landau.py`, a numpy port of ROOT's
`ROOT::Math::landau_pdf` (CERNLIB G110 `denlan`), validated in the tests
against the Landau integral representation
`p(z) = 1/pi * int_0^inf exp(-u ln u - z u) sin(pi u) du` to a relative 1e-6.

[NuMIXSecSysts]: https://github.com/jedori0228/sbnana/blob/feature/jskim_NuMINumuXSec_v09_93_01_TrackSplitSystShiftTest_TestSaveOneTrack/sbnana/SBNAna/Cuts/NuMIXSecSysts.cxx#L14-L81

### Cross-section-measurement calculators
`ub_cc1p0pi`, `ub_cc2p0pi`, `ub_ccpi`, `t2k_nc1pi` -> branches
`fdwgt_<calc>_<variable>[_loW|_midW|_hiW]`

Reweight from the AR23 GENIE cross section to the measured cross section,
per bin of a configurable observable: `w(x) = sigma_data(x) /
sigma_AR23(x)` on the published bin edges, with `w = 1` outside the
measured range and in bins with no AR23 prediction (no caps). The per-bin
weights were derived in the `fake-data-studies` repository from the
official data releases and a 1M-event AR23_20i_00_000 GHEP sample, and are
stored self-contained in `data/*.csv` (see `data/README.md`), so this
repository has no dependency on those inputs.

| calc | measurement | default variable | other variables |
|---|---|---|---|
| `ub_cc1p0pi` | uB CC1mu1p0pi, PRL 131 101802 | `dpt_dat` (2D dAlphaT in dPT slices) | DeltaPT, DeltaAlphaT, DeltaPhiT, MuonCosTheta, ProtonCosTheta, MuonMomentum, ProtonMomentum, DeltaPtx, DeltaPty, ECal |
| `ub_cc2p0pi` | uB CC1mu2p0pi, PLB 872 140052 | `delta_PT` | muon/leading/recoil mom, costheta, phi; delta_alphaT, delta_phiT, opening angles |
| `ub_ccpi` | uB CC1pi+-, PRD 113 032007 | `PionMomentum` | MuonCosTheta, MuonMomentum, PionCosTheta, ThetaMuPi |
| `t2k_nc1pi` | T2K ND280 NC1pi, PRL 135 171803 | `p_costh` (2D, only option) | -- |

Signal definitions mirror the papers/NUISANCE, computed from post-FSI truth
(`true_mu_*`, `true_p_*`, `true_p2_*`, `true_cpi_*` [sBruce schema >= 20],
counts `true_np/true_npi/true_npi0`); the pion's charge is not stored, so
either charge is accepted (see MISSING_INFO.md). TKI variable formulas are
in `fakedata/tki.py`.

The counts have no momentum threshold, so `ub_cc1p0pi` and `ub_cc2p0pi` take
their proton window (0.3-1.0 GeV/c) and soft-pion allowance (pi+- below
70 / 65 MeV/c allowed) from the momentum-ordered leading particles instead,
as the AR23 table builders do:
- `ub_cc1p0pi`: leading proton in the window and the subleading one absent or
  below 0.3 GeV/c. This is exact, since the subleading proton bounds all
  others. Requiring `true_np == 1` instead lost ~21% of the paper signal
  (extra sub-threshold protons). Not recovered: events whose leading proton
  is above 1 GeV/c with another in the window (~0.2%).
- `ub_cc2p0pi`: both stored protons in the window, any `true_np`. A third
  proton is not stored and is assumed below 0.3 GeV/c, so events with a third
  proton in the window are accepted wrongly.

**W modes** (`w_modes: [nominal, loW, midW, hiW]`): in mode X the events in
the relevant cvwgt-weighted equal-population tercile of the `genie_W`
spectrum *of each measured bin* absorb the entire data-MC difference of
that bin: `w_X = 1 + (w_bin - 1) * (sum_bin cvwgt / sum_tercile cvwgt)`,
other terciles get 1. Per-bin reweighted yields are identical to the
nominal mode (verified in tests). Events without `genie_W` get the nominal
`w_bin` and the tercile split renormalizes within the valid-W population.
All weights are clipped to the module-level configuration
`fakedata.calculator.WEIGHT_CLIP`, default `(0, 10)` (see below). Where the
clip engages in a W mode (e.g. the 0.21 CC1p0pi 2D cell driving tercile
weights negative) the bin yield is preserved only up to the clipped amount
(<~2e-4 of the file total; reported by `validation/check_outputs.py`).

**divide_out_ff** (default `false`): divides the weight by the per-event
deuterium->MINERvA axial-form-factor weight (nusystematics ZExpPCAWeighter
CV convention: MINERvA a1..a4 and T0 = -0.75 with the CV FA(0)), computed
with the validated Nieves port. Use for input MC in which that reweight has
been applied to the CV weight, to avoid double-counting the QE form-factor
change when reweighting to data. (The sBruce multisigmaTree stores only
CV-normalized dial variations -- the sigma=0 entries are identically 1 --
so there is no stored branch to divide by; it must be computed.)

### `minerva_3dqelike` -> branch `fdwgt_minerva_3dqelike_bnb`
Reweights numu CC QE-like events from AR23 to the MINERvA triple-differential
QE-like measurement (D. Ruterbories *et al.*, [arXiv:2606.00745], d3sigma /
dp_z dp_T dSumT_p on hydrocarbon, LE and ME NuMI beams), after a per-bin
**linear extrapolation in effective neutrino energy to the BNB flux peak**:

    w_BNB = 1.9808 * w_LE - 0.9808 * w_ME,   clipped to [0, 10]

with each beam treated as a point at its flux peak (E_LE = 3.25 GeV,
E_ME = 5.85 GeV, E_BNB = 0.7 GeV). The derivation -- fluxes, the GENIE
v3_06_00 / AR23_20i_00_000 prediction, per-CH-nucleon normalization, and
plots -- is the standalone `MvA_LE_ME/` analysis; its 450-bin result is
copied into `data/minerva_3dqelike_bnb.csv` by
`scripts/build_minerva_3dqelike_table.py` so this repository stays
self-contained.

**The p_z axis is scaled relative to the neutrino energy**, not treated as
absolute momentum. A measured edge `p_z` corresponds at BNB to
`E_BNB * (p_z / E_LE)`, so an event's measurement-frame longitudinal
momentum is `p_z / pz_scale` with `pz_scale = E_BNB / E_LE = 0.2154`. This
matters: taken literally the measured window 1.5 <= p_z < 4.5 GeV/c is
essentially empty at BNB energies (0 of 15203 events in `SBNDMCCV_0`, 25 of
32650 in `ICARUSRun4_rewgt_0`) and the calculator would be a no-op; with the
scaling those edges map to 0.323 - 0.969 GeV/c, the bulk of the BNB muon
spectrum, and 28% (ICARUS) / 18% (SBND) of events by cvwgt are reweighted.
`pz_ref: LE` (default) | `ME` | `none`; `none` (scale 1.0) reproduces the
literal published binning and is for reference only.

**p_T and SumT_p are NOT scaled.** p_T is set by the Q^2 scale and SumT_p is
hadronic recoil energy; neither tracks E_nu the way the longitudinal boost
does, and both already populate the measured bins with ~0% overflow
(scaling them would push 86% / 41% of in-range events past the last edge).

Signal (NUISANCE `isCC0pi_MINERvAPTPZ`): numu CC; no mesons; no photon above
10 MeV; theta(mu, nu) < 20 deg applied on the **scaled** kinematics, i.e. in
the same frame as the bin lookup (it is nearly redundant with the (p_z, p_T)
binning there -- 51 of 10009 in-range ICARUS events). `SumT_p = sum(E - m_p)`
over the stored protons; sBruce keeps only the leading two, so events with
`true_np > 2` (19% in region) are under-counted, and the heavy-baryon/charm
veto cannot be applied (both in MISSING_INFO.md).

**Two branches are produced.** `fdwgt_minerva_3dqelike_bnb` is the 3D lookup
above. `fdwgt_minerva_3dqelike_bnb_pzmarg` **marginalizes the measurement over
p_z** and applies the result to every signal event in a (p_T, SumT_p) cell
*regardless of its p_z*, and **also drops the theta(mu, nu) < 20 deg cut**:
for each cell the five p_z bins are averaged with the cvwgt-weighted p_z
spectrum **of the input file itself**,

    w_marg(j,k) = sum_i N_ijk * w_ijk / sum_i N_ijk

with `N_ijk` the cvwgt sum of that file's signal events in 3D bin (i,j,k).
Both the spectrum and the events the weight is applied to use the no-theta
signal, so the two branches have *different* signal populations. Every
in-p_z-range bin contributes, including the 11 `excluded` bins at their
conventional 1.0, so the marginalized weight reproduces the 3D lookup's
total yield in each cell *exactly* over its own population (verified to
1e-12 in the tests). Cells with no in-p_z-range events in a given file fall
back to 1.0 -- worth watching on small files, where a third of the 90 cells
can be empty (the driver prints the count).

The theta cut is dropped only here, and the asymmetry is deliberate: for the
3D weight it is nearly redundant with the p_z window and costs ~0.2% of
cvwgt, so it stays; once the weight is applied at any p_z that redundancy
disappears and theta becomes the binding acceptance constraint. Note this
lets backward-going muons (p_z < 0) into the marginalized signal, since only
p_T and SumT_p are then required to be in range.

The marginalized branch exists because the p_z window is what limits the 3D
branch's reach: it alone costs ~12% of cvwgt, and 63% (ICARUS) / 77% (SBND)
of the QE-like sample sits below its 0.323 GeV/c floor. Marginalizing buys
that reach at the price of a stronger assumption -- that the data/AR23
discrepancy within a (p_T, SumT_p) cell is p_z-independent (which is the
p_z analogue of the paper's headline energy-independence, but not something
it measures). Being spectrum-weighted per file, it is **not** a fixed table:
files with different p_z spectra get slightly different marginalized
weights. Use one branch or the other, never both at once.

Nominal weight only -- no W-tercile branches. Note that **82 of the 450 bins
carry weight 0** (their raw extrapolation went negative and was clipped), so
this fake data kills events outright in those cells; the overall
cvwgt-weighted mean weight is ~0.90 (ICARUS) / ~0.93 (SBND). The
extrapolation runs from [3.25, 5.85] GeV down to 0.7 GeV, far outside the
lever arm: it is a linear trend estimate, not a measurement. The measurement
is on CH, so applying it to argon assumes the discrepancy transfers.

### `minerva_3dqelike_le`, `minerva_3dqelike_me` -> branches `fdwgt_minerva_3dqelike_{le,me}` (+ `_pzmarg`)
The same measurement and machinery as `minerva_3dqelike` (same signal
definition, the same two branches -- 3D lookup and p_z-marginalized), but
applying **one beam's measured ratio directly, with no extrapolation in
neutrino energy**:

    w = w_LE = sigma_data_LE / sigma_AR23_LE     (minerva_3dqelike_le)
    w = w_ME = sigma_data_ME / sigma_AR23_ME     (minerva_3dqelike_me)

These bracket how much of the `minerva_3dqelike` effect is the
extrapolation itself. Differences from the BNB-extrapolated weight:

- **p_z frame follows the beam.** `pz_ref` defaults to the calculator's own
  beam, so ME events are mapped with `pz_scale = E_BNB / E_ME = 0.1197`. The
  measured window then is 0.180 - 0.539 GeV/c of detector p_z, against
  0.323 - 0.969 for LE and BNB. Override with `pz_ref` as for `minerva_3dqelike`.
- **Per-beam exclusion.** Only the bins unmeasured or without MC in *that*
  beam are excluded (data/ columns `excluded_LE`, 10 bins, and `excluded_ME`,
  11 bins). The extrapolated weight needs both beams and excludes the union.
  The one bin with LE MC but no ME MC therefore carries its measured
  w_LE = 0.153 here.
- **No table clipping.** w_LE / w_ME are never negative (min 9e-5); one LE
  bin (21.3, a low-AR23-rate corner) is capped by the global `WEIGHT_CLIP`.

On the sbn-rewgted-25 CV MC (GUMP; cvwgt, clipped), the change in numu CC
yield is:

| branch | SBND | ICARUS |
|---|---|---|
| `fdwgt_minerva_3dqelike_bnb` | -7.8% | -10.8% |
| `fdwgt_minerva_3dqelike_le` | -2.0% | -2.7% |
| `fdwgt_minerva_3dqelike_me` | +5.8% | +5.9% |
| `fdwgt_minerva_3dqelike_bnb_pzmarg` | -35.5% | -32.4% |
| `fdwgt_minerva_3dqelike_le_pzmarg` | -14.0% | -12.6% |
| `fdwgt_minerva_3dqelike_me_pzmarg` | +11.9% | +11.2% |

The mean weight on reweighted events is 0.90 (LE) and 1.20 (ME), against 0.61
(BNB) for the 3D branches in SBND. On average w_LE < w_ME, so the linear
trend continued down to 0.7 GeV falls below both.

[arXiv:2606.00745]: https://arxiv.org/abs/2606.00745

### Flux calculators: `flux_hadron_production`, `flux_horn_current`, `flux_horn_nightmare`

| calc | branch | variation |
|---|---|---|
| `flux_hadron_production` | `fdwgt_flux_hadprod_sw_piplus_u387` | Sanford-Wang pi+ production, universe 387 |
| `flux_horn_current` | `fdwgt_flux_horn_171p5kA` | BNB horn current 174 kA (CV) -> 171.5 kA |
| `flux_horn_nightmare` | `fdwgt_flux_horn_nightmare` | BNB horn 174 -> 175.5 kA **plus 1% of the current along the Be target** |

All three are BNB flux variations looked up in maps binned in the neutrino's
**flux ancestry**. A flux variation changes the population of decaying
parents, so the weight depends on the parent (its PDG code, and |p| and
theta = atan2(p_T, p_z) of its momentum at the decay point), not on the
detector. The same maps therefore serve SBND and ICARUS. Parents with a
map: pi+-, K+-, K0L, mu+- (pi+- and K+- only for `flux_horn_nightmare`).
Any other parent, a slice with no truth neutrino, and a flavour with no
map all get weight 1. The three map files
are committed unchanged in `data/` (provenance in `data/README.md`) and
are read with uproot by `fakedata/fluxmap.py`.

**`flux_hadron_production`**: `w = <flavor>/<parent>/weight3(E_nu, |p|, theta)`.
`map: weight` drops theta and `map: weight_E` keeps E_nu only; the map
authors recommend `weight3`. This is one throw of the pi+ production
uncertainty, not a +1 sigma shift. The nu_mu / pi+ map averages about 0.8,
so it is a large normalization change as well as a shape change.

**`flux_horn_current`**: `w = <parent>/weight2(|p|, theta)`. The maps have
no flavour axis, but they are **validated for nu_mu only**:
- nu_mu closure is 0.1% per bin on SBND and ICARUS;
- nu_mu-bar has about 1% per-bin rms;
- nu_e and nu_e-bar fail on statistics, because their parents are ~0.3% of
  the decays in the flux files.

It is therefore applied to `flavors: [14, -14]` by default. The raw maps
reach about 100 in low-statistics mu+- cells, and the driver's weight clip
bounds those. The map file stores zero under/overflow bins, so the lookup
clamps into the edge bins. The hadron-production maps store the edge values
in their flow bins, so the same clamp reproduces them. Both lookups agree
exactly with the map authors' C++ (`horn_caf_weight.h`, `sw_caf_weight.h`)
on 20k random and edge-case points.

**`flux_horn_nightmare`**: the same `w = <parent>/weight2(|p|, theta)`
lookup (`HornCurrentMaps`), on a map set from the FocusingAdHoc explorer.
The varied horn carries 175.5 kA, and 1% of the current flows along the
beryllium target, spread uniformly over its 0.476 cm radius (field ∝ r
inside, ∝ 1/r outside) over the full horn length. Everything else is the
G4BNB CV (EXPI skin depth 1.4 mm, no water, horn aligned). The target
current defocuses forward pi-, and focuses forward pi+:

| flux ratio varied/CV (map) | 0-0.5 GeV | 0.5-1 | 1-1.5 | 1.5-2 | 2-3 | total |
|---|---|---|---|---|---|---|
| SBND nu_mu | 1.005 | 1.038 | 1.088 | 1.091 | 1.053 | 1.039 |
| SBND nu_mu-bar | 0.940 | 0.788 | 0.750 | 0.793 | 0.816 | 0.883 |
| ICARUS nu_mu | 1.003 | 1.020 | 1.058 | 1.193 | 1.248 | 1.038 |
| ICARUS nu_mu-bar | 0.946 | 0.806 | 0.759 | 0.688 | 0.661 | 0.878 |

The map reproduces the re-tracked model to within ~1% or the model MC
statistics, except -0.6% (SBND nu_mu, 0.5-1 GeV) and -2.4% (ICARUS nu_mu,
2-3 GeV, on a +28% change). Its author validated it for nu_mu / nu_mu-bar
only (nu_e muon parents are held at the CV, and their K+- parents are thin),
so it also defaults to `flavors: [14, -14]`. The per-event weights carry
the parent-sample MC statistics: cells are merged along |p| until each
holds >= 10 effective CV parents, and the mean `error2` is ~0.08. This
full-length, 1% target current is an idealised case; a realistic short of
the target sleeve has about seven times less effect. The lookup agrees
exactly with the source `horn_caf_weight.h` (compiled with ROOT 6.36) and
`apply_horn_weight.py` on 20k random and edge-case points.

**Variables needed for a meaningful weight.** Each variable is taken per
matched true neutrino. The sBruce branch names are the defaults of
constructor options, so another schema can be mapped in the config:

| CAF field | sBruce branch (option) | used by |
|---|---|---|
| `rec.mc.nu.parent_pdg` | `true_parent_pdg` (`parent_pdg_branch`) | all three |
| `rec.mc.nu.parent_dcy_mom.{x,y,z}` [GeV/c] | `true_parent_dcy_mom_{x,y,z}` (`parent_p{x,y,z}_branch`) | all three |
| `rec.mc.nu.initpdg` (or `.pdg`) | `true_pdg` (`pdg_branch`) | all three |
| `rec.mc.nu.E` [GeV] | `true_E` (`energy_branch`) | hadron production |

**sBruce schema 20 has none of the four parent branches** (see
MISSING_INFO.md). On those files the flux calculators are blocked by the
preflight, and run only under `--test-shim`.

### `flux_waking_nightmare` -> branch `fdwgt_flux_waking_nightmare`

The far/near flux change from the BNB **beam position and spill width** in
the **June** period (G4BNB nu_mu; R = flux for the actual beam, from the
multiwire position and the spill width, over a centered beam with the
anchor-week width; 48.7M protons, jackknife stat errors). SBND is left
unchanged (weight 1). ICARUS nu_mu and nu_mu-bar are scaled up by the
measured `R_SBND/R_ICARUS - 1` (r, in %), so `w = 1 + r/100` by true E_nu:

| E_nu (GeV) | 0.2-0.4 | 0.4-0.6 | 0.6-0.8 | 0.8-1.0 | 1.0-1.25 | 1.25-1.5 |
|---|---|---|---|---|---|---|
| r (%) | -0.09 +- 0.06 | -0.07 +- 0.10 | -0.00 +- 0.14 | +0.91 +- 0.18 | +1.45 +- 0.21 | +1.14 +- 0.22 |

The 0.2-3 GeV integrated value is +0.22 +- 0.03 %. Below 0.2 GeV the
0.2-0.4 bin is used, and above 1.5 GeV the 1.25-1.5 bin. nu_e and nu_e-bar
get 1 by default (`flavors`), because the table is for nu_mu. The table is
`data/flux_waking_nightmare_june.csv`.

The detector is read from the per-event `baseline` branch (metres): an
event is ICARUS if `baseline > icarus_min_baseline_m` (300 m). On the
sbn-rewgted-20 CV files SBND spans 77-132 m and ICARUS 537-604 m. An
unfilled `baseline` or `true_E` gets 1. It reads only `true_pdg`, `true_E`
and `baseline` (all options: `pdg_branch`, `energy_branch`,
`baseline_branch`), so unlike the map-based flux calculators it runs on
sBruce schema 20 without `--test-shim`.

### `osc_sterile_ic2024` -> branches `fdwgt_osc_ic2024_{dm2lo,bestfit,dm2hi}`

A 3+1 sterile-neutrino **nu_mu disappearance** at three points IceCube allows.
The weight is the two-flavour survival probability

    w = 1 - sin^2(2 theta_24) * sin^2(1.267 * dm2_41[eV^2] * L[km] / E[GeV])

**Inputs:**
- `L` is **fixed at the SBND baseline, 110 m**, for SBND and ICARUS files
  alike. The per-event `baseline` branch is not read.
- `E` is the true neutrino energy `true_E`.

**Scope:** every nu_mu and nu_mu-bar event (`|true_pdg| == 14`), **CC and NC**.
IceCube assumes theta_14 = theta_34 = 0. Then sin^2(2 theta_mumu) =
sin^2(2 theta_24), and every nu_mu that disappears becomes nu_s, so NC events
are depleted by the same factor. nu_e / nu_e-bar, slices without a truth
neutrino, and unfilled `true_E` get weight 1.

**Source:** IceCube, [PRL 133, 201804 (2024)][ic2024], arXiv:2405.08070. This
is the latest IceCube high-energy nu_mu result:
- 10.7 years of data;
- best fit sin^2(2 theta_24) = 0.16, dm2_41 = 3.5 eV^2 (p = 3.1% against no
  sterile neutrino);
- a closed 95% CL contour.

**How the contour was read:** no data release exists, so the 95% contour was
digitized from the vector paths of the paper's Fig. 1. The axes were
calibrated on the tick marks, and the best-fit marker reproduces the quoted
best fit. The closed region spans dm2 = 2.07-12.1 eV^2 and sin^2(2 theta_24) =
0.052-0.348. At each dm2 the point takes the largest allowed mixing; at the two
dm2 extremes that is the contour's tip. Details are in the module docstring
(`fakedata/calculators/osc_sterile.py`).

| branch suffix | dm2_41 [eV^2] | sin^2(2 theta_24) | from |
|---|---|---|---|
| `_dm2lo` | 2.07 | 0.116 | 95% CL contour, minimum dm2 |
| `_bestfit` | 3.5 | 0.16 | IceCube best fit |
| `_dm2hi` | 12.1 | 0.187 | 95% CL contour, maximum dm2 |

Every weight lies in `[1 - sin^2(2 theta_24), 1]`, so the clip never engages.
On `sbn-rewgted-20` the cvwgt-weighted mean weights are:

| detector | `_dm2lo` | `_bestfit` | `_dm2hi` |
|---|---|---|---|
| SBND | 0.980 | 0.935 | 0.902 |
| ICARUS | 0.984 | 0.945 | 0.880 |

**Options:**
- `points` takes a list of the labels above, or an explicit
  `{label: [dm2, s22]}` map;
- `baseline_km`;
- `flavors` (default `[14, -14]`);
- `pdg_branch` / `energy_branch`.

### `osc_sterile_ic2024_unfolded` -> branches `fdwgt_osc_ic2024_unf_{dm2lo,bestfit,dm2hi}`

The same three IceCube points, but expressed as a **true-energy-only** weight:
the distortion a fit would infer in true E from the oscillation's SBND
reco-energy signature.

**How the table is built** (offline, `scripts/build_osc_ic2024_unfolded.py`,
over all 13 `SBNDMCCV_*` files of `sbn-rewgted-20`):
1. The SBND nu_mu + nu_mu-bar (CC and NC) spectrum in reco energy `nu_E_calo`
   (the GUMP binning plus open under/overflow), null and oscillated. The
   oscillation uses each event's **own `baseline`** (metres, 93-132 m) and
   `true_E`, so there is no single-baseline assumption.
2. The `cvwgt`-weighted 2D migration matrix `nu_E_calo` x `true_E` of the same
   events. True binning: GUMP edges, then 2, 3 GeV and open overflow.
3. D'Agostini unfolding of the oscillated reco spectrum (`fakedata/unfold.py`;
   prior = the MC truth; 50 iterations). The weight in each true-E bin is
   unfolded / null truth. With no oscillation the prior is a fixed point, so
   the weight is exactly 1.

**Why the table is hard-coded:** `reweight.py` sees one file at a time, and
the spectra need the whole SBND production. The table therefore lives in
`fakedata/calculators/osc_sterile.py` between the `BEGIN/END UNFOLD TABLE`
markers. `--write` regenerates it and `--check` verifies it against a fresh
build.

**Run time:** only `true_pdg` and `true_E` are read. The weight is piecewise
constant in true E (the last bin is open) and applies to nu_mu / nu_mu-bar in
**SBND and ICARUS files alike**. Everything else gets 1.

**Closure:** applying the dials to the SBND CV set reproduces the
per-event-baseline oscillated `nu_E_calo` spectrum to < 1e-4 in every GUMP bin
below 1.25 GeV, and to 0.2-0.7% in the sparse 1.25-1.5 GeV bin. The fixed-110 m
`osc_sterile_ic2024` misses it by up to 1.8% (`_dm2hi`).

**Convergence caveat:** the true bins above 1.25 GeV are weakly constrained,
because `nu_E_calo` rarely lands there. At `_bestfit` they sit about 3-5% below
the direct true-E ratio and still drift slowly with more iterations. The
build script prints the per-iteration closure and the direct ratio for
comparison.

On `sbn-rewgted-20` the cvwgt-weighted mean weights are:

| detector | `_unf_dm2lo` | `_unf_bestfit` | `_unf_dm2hi` |
|---|---|---|---|
| SBND | 0.981 | 0.938 | 0.893 |
| ICARUS | 0.984 | 0.948 | 0.875 |

**Options:**
- `points`, a list of labels;
- `flavors` (default `[14, -14]`);
- `pdg_branch` / `energy_branch`.

[ic2024]: https://doi.org/10.1103/PhysRevLett.133.201804

### `osc_sterile_ic2024_sb3bin` -> branches `fdwgt_osc_ic2024_sb3_{dm2lo,bestfit,dm2hi}`

The same three IceCube points, expressed as a weight on **true signal-box
categories**: the true-variable reweighting that reproduces the oscillation's
effect on the ICARUS GUMPLE **three-bin signal box**, {1p δp < 0.3,
1p 0.3 ≤ δp < 0.6, Mp δp < 0.6} at `PID 1p+Mp lt06dp` (cafpyana
`mcdata_comparison_gumple.sb3bin` / `mcdata_constraint_gumple.SB3_CUT`).

**True categories** (`osc_sterile.sb3_true_category`, shared by the build and
the calculator). The proton identification threshold is 50 MeV KE.

| category | definition |
|---|---|
| `1p_lodp` | ν_μ / ν̄_μ CC, exactly one proton above 50 MeV, `true_delp_psum50` < 0.3 GeV/c |
| `1p_hidp` | ν_μ / ν̄_μ CC, exactly one proton above 50 MeV, 0.3 ≤ `true_delp_psum50` < 0.6 |
| `Mp` | ν_μ / ν̄_μ CC, two or more protons above 50 MeV, `true_delp_psum50` < 0.6 |
| `other` | everything else: NC, ν_e, 0p, δp ≥ 0.6, no truth neutrino, unfilled δp |

`true_delp_psum50` is the TKI δp of the true muon and the summed system of
*every* true proton above 50 MeV. The proton count needs only the leading and
subleading true protons (`true_p_p`, `true_p2_p`, momentum-ordered).

**How the table is built** (offline, `scripts/build_osc_ic2024_sb3bin.py`):
1. The ICARUS Run 2 + Run 4 CV MC and dirt of `sbn-rewgted-29` are loaded
   with the cafpyana GUMPLE loader. The stage cuts are built exactly as
   `mdc.prepare_detector` builds them. **No data is loaded.** Each sample is
   weighted `cvwgt × 1e20 / its POT`.
2. At `SB3_CUT`: the reco three-bin spectrum, null and oscillated. The
   oscillation is evaluated at each event's own `baseline` and `true_E`, for
   ν_μ / ν̄_μ CC and NC.
3. D'Agostini unfolding (`fakedata/unfold.py`; prior = MC truth; 50
   iterations) through the 3 × 4 migration matrix N[reco bin, true category].
   The weight per category is unfolded / null truth. It is **absolute**: it
   carries the rate change, not only the shape. The refold closure is
   < 1e-9 at 50 iterations, and the weights are stable from about 20.

```bash
PY=/Users/gputnam-local/Work/fitter/env/bin/python    # any python that imports the cafpyana gump code
$PY scripts/build_osc_ic2024_sb3bin.py --load         # MC-only load -> output/sb3bin_build/*.npz
$PY scripts/build_osc_ic2024_sb3bin.py --write        # unfold, write the table, draw the plots
./venv/bin/python scripts/build_osc_ic2024_sb3bin.py --check   # numpy + matplotlib only
```

The build also draws **MC-only** plots of the reco three-bin spectrum for
SBND, ICARUS Run 2 and ICARUS Run 4 (`validation/plots/osc_sterile_sb3bin_build/`):
null vs the exact oscillation vs the fake-data weight, area-normalized, with
the absolute and the shape ratio to null. No ICARUS POT or data appears.

Table (columns `1p_lodp`, `1p_hidp`, `Mp`, `other`):

| point | `1p_lodp` | `1p_hidp` | `Mp` | `other` |
|---|---|---|---|---|
| `dm2lo` | 0.9276 | 0.9156 | 0.8967 | 0.9139 |
| `bestfit` | 0.9339 | 0.9241 | 0.9254 | 0.9255 |
| `dm2hi` | 0.9057 | 0.9102 | 0.9082 | 0.9094 |

At ICARUS the three-bin box is mostly a 7-10% rate change. Its shape moves by
about 2% at `dm2lo` (Mp relative to 1p δp < 0.3) and by less than 1% at
`bestfit` and `dm2hi`.

**Run time:** reads `true_pdg`, `true_isnc`, `true_p_p`, `true_p2_p` and
`true_delp_psum50`. **Every event of every file** (SBND and ICARUS alike, any
flavour) gets the weight of its true category, so `other` events are
reweighted too. sBruce schema 20 lacks `true_delp_psum50`: the preflight
blocks the calculator there, and `--skip-incomplete` drops it.

**Options:** `points` (a list of labels); `ke_threshold_gev` (must be 0.05,
the value the table was built at); and the five branch names.

## Weight clip

Every produced weight branch is clipped to the module-level configuration
`fakedata.calculator.WEIGHT_CLIP`, default `(0, 10)`. The driver applies it
after each calculator runs (and reports how many events were clipped); the
W-tercile machinery applies the same range internally. In practice the cap
mainly tames rare out-of-distribution MEC BDT weights and extreme W-tercile
enhancements. Clipping happens after any calculator-internal normalization,
so clipped events slightly break that calculator's closure. To change the
range, edit the constant or set it before running:

```python
import fakedata.calculator
fakedata.calculator.WEIGHT_CLIP = (0.0, 50.0)
```

## Writing a new calculator

1. Create `fakedata/calculators/my_calc.py`:

```python
import numpy as np
from ..calculator import Calculator, register

@register("my_calc")                       # the config `type:` name
class MyCalculator(Calculator):
    def __init__(self, branch="fdwgt_my_calc", **options):
        self.branch = branch               # config keys arrive as kwargs

    def branches_needed(self):             # every branch compute() reads
        return ["genie_mode", "cvwgt"]

    def compute(self, sbruce):             # sbruce: fakedata.sbruce.SBruceFile
        a = sbruce.arrays(self.branches_needed())    # numpy arrays
        w = self.ones(sbruce.n_entries)              # start from 1.0
        mask = a["genie_mode"] == 0                  # your domain
        w[mask] = ...                                # your weights
        return {self.branch: w}                      # 1+ named branches
```

2. Import it in `fakedata/calculators/__init__.py`.
3. Rules: weights must be finite, exactly 1.0 outside the calculator's
   domain, and one array entry per `SelectedEvents` entry. Treat any float
   branch value <= -900 as unfilled (`fakedata.sbruce.valid` helps).
   A calculator returns flat per-event weights; `fakedata/output.py` wraps
   each one into its cv/ps1 dial and prefixes the name, so `fdwgt_my_calc`
   reaches the file as `multisigma_fdwgt_my_calc` (+ `_sigma`).
   Declare every branch you read in `branches_needed()` and load them with
   `sbruce.arrays(self.branches_needed())`, so the declaration cannot drift
   from what is read -- `--check-branches` relies on it. Add the physics
   annotation for any new branch to the `reweight.py` header too.
4. Add unit tests to `tests/test_units.py`: weights are 1 outside the
   domain, known inputs give the expected weights, and unfilled (-999)
   branches are handled. If the calculator adds branches, update the
   expected counts in `tests/ACCEPTANCE.md` and the preflight tests. Run
   `./venv/bin/python -m pytest tests/`.
5. Add validation plots in `validation/my_calc/validate_my_calc.py`, using
   `validation/common.py`. It should run the real calculator on the CV MC
   sBruce files, per detector, and write the domain matrix
   (`fig_domain`), the weight summary, and PASS / WARN / FAIL checks
   comparing the weights with an independent calculation (closure against
   the source table or paper, the stored GENIE knobs where one targets the
   same physics, and so on). Check every sBruce input against what it
   actually means (see `validation/inputs/`). `validation/run_all.py`
   picks the script up automatically. Add a row to `validation/README.md`.

## Repository layout

```
reweight.py            driver (--check-branches preflight; the header
                       annotates all assumed TBranches)
fakedata/              package: sbruce I/O, output writer, physics modules
fakedata/calculators/  the weight calculators
data/                  BDT model, measurement weight tables, flux and CCQE
                       weight maps
                       (provenance in data/README.md)
configs/               example configs
scripts/               offline builders of the data/ tables and the
                       hard-coded osc_sterile_ic2024_unfolded and
                       osc_sterile_ic2024_sb3bin tables
AR23_AR25_pmiss/       GENIE AR23/AR25 samples behind ar23_to_ar25_pmiss
                       (job scripts, provenance, histograms, plot)
tests/                 pytest unit tests
validation/            per-calculator validation plots and checks
                       (validation/README.md; plots are gitignored)
MISSING_INFO.md        sBruce information gaps and the placeholders used
```

## Known approximations

The tool targets sBruce schema 20 (schema 19 lacked pre-FSI neutrons,
post-FSI pion kinematics, and full pre-FSI-block coverage on SBND). See
MISSING_INFO.md for the remaining gaps with regeneration recommendations:
missing hit-nucleon radius (marginalized; matters only for rare
antineutrino high-Q2 events), missing pion charge, signal-definition
thresholds assumed equal to the `true_n*` count definitions, and
CV-normalized stored multisigma weights.
