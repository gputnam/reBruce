# AR23_AR25_pmiss: GENIE AR23 → AR25 CC QE missing-momentum weight

Inputs and provenance for the `ar23_to_ar25_pmiss` calculator
(`fakedata/calculators/ar23_to_ar25_pmiss.py`, table
`data/ar23_to_ar25_pmiss.csv`).

The weight reweights the CC QE struck-nucleon momentum (pmiss) distribution
from GENIE **AR23_20i_00_000** to **AR25_20i_00_000**. Only the bulk below
300 MeV/c is weighted:

- **AR23_20i:** a local Fermi gas with a "spectral-function-like" removal
  energy. pmiss stops at the LFG Fermi momentum, roughly 260–290 MeV/c on
  40Ar; the proton edge (ν̄, hit proton) is lower than the neutron edge (ν,
  hit neutron).
- **AR25_20i:** the 40Ar spectral function based on the JLab (e,e′p) data,
  with RPA off. It moves the bulk to lower pmiss and adds an SRC-like tail.
  That tail (4.3% of AR25 ν QE and 4.2% of ν̄ QE above 300 MeV/c) is **neglected**.

The weight is **shape only**:

    w(pmiss) = h_AR25(pmiss) / h_AR23(pmiss),

with both histograms unit-normalised on [0, 300) MeV/c. So
Σ h_AR23 · w = 1, and the CC QE yield below 300 MeV/c is unchanged. Events at
pmiss ≥ 300 MeV/c get weight 1; in AR23 that is 0.15% of ν QE and none of ν̄ QE. The ν (hit
neutron) and ν̄ (hit proton) weights are separate: their AR25/AR23 ratios
differ: χ²/ndf = 1787/20 on common bins.

νμ (hit neutron):

![AR23 / AR25 / AR23-weighted pmiss, numu](ar23_ar25_pmiss_numu.png)

ν̄μ (hit proton):

![AR23 / AR25 / AR23-weighted pmiss, numubar](ar23_ar25_pmiss_numubar.png)

`ar23_ar25_pmiss_{numu,numubar}.png` (and `.pdf`) are made by the table
builder.
- **Top:** pmiss for AR23 (LFG), AR25 (SF) and AR23 weighted to AR25. AR23
  is normalised to unit area. AR25 is scaled to AR23's yield below
  300 MeV/c, the normalisation the weight preserves.
- **Bottom:** the weight, which is 1 above 300 MeV/c.

## GENIE

- **Release.** There is no `release/sbn` branch on `SBNSoftware/Generator`.
  The newest SBN branch there is `feature/afropapp13-new-sbn2-configurations`.
  The tag **`v3_06_02_sbn4`** contains every commit on it (GitHub compare:
  0 ahead / 21 behind) and has both `config/AR23_20i` and `config/AR25_20i`.
  It is built on cvmfs as the UPS product `genie v3_06_02_sbn4 -q e26:prof`,
  and was run in the `fnal-dev-sl7` apptainer container on icarusgpvm03.
- **Splines** (`gxspl-NUsmall.xml`):
  - AR23: `genie_xsec v3_06_00/NULL/AR2320i00000-k250-e1000`
  - AR25: `genie_xsec v3_06_02_sbn2/NULL/AR2520i00000-k250-e1000`

  They only set the Eν weighting of the QE events inside the flux.
- **Flux:** the BNB νμ (`h103`) and ν̄μ (`h104`) CV flux at MiniBooNE,
  `may06_10kpot_ntrd1000_flux.root` from `sbndata v01_00/beamData/UnisimHists`,
  copied to `flux_bnb.root` by `genie/mkflux.C`. Eν is in [0.1, 6] GeV. The
  pmiss shape depends only weakly on Eν.
- **Command** (`genie/genie_job.sh`, driven by `genie/production.sh`, with
  `genie/resume.sh` re-running the 7 AR25 chunks that the first pass's xargs
  dropped):

      gevgen -p {14,-14} -t 1000180400 -e 0.1,6 -f flux_bnb.root,{numu,numubar}
             --tune {AR23_20i_00_000,AR25_20i_00_000} --event-generator-list CCQE
             --cross-sections <splines> --seed ... -r <run>
      gntpc -f gst

- **Events:** per tune, 200k νμ (8 × 25k) and 100k ν̄μ (4 × 25k), all CC
  nucleon QE on 40Ar (`gst` `qel && cc`, hit n for ν, hit p for ν̄).
- **Outputs:** gst files in
  `/exp/icarus/data/users/gputnam/AR23-AR25-pmiss/out/<tune>_<numu|numubar>/`.
- **Check:** a smoke test confirmed that AR25 really loads the spectral
  function for Ar. On 5k νμ events, 4.6% of AR25 are above 300 MeV/c
  against 0.2% of AR23.

## Table

    ./venv/bin/python scripts/build_ar23_to_ar25_pmiss_table.py <gst dir>

- **pmiss** = |(pxn, pyn, pzn)| from gst, the same quantity as the sBruce
  branch `genie_pmiss`.
- **Binning:** a 10 MeV/c grid on [0, 300) MeV/c. Bins are merged left to
  right, per probe, until both tunes have ≥ 2000 events, so the statistical
  error is ≤ ~3% per merged bin. Merged bins appear in the CSV as runs of
  equal weight.
- **Outputs:**
  - `data/ar23_to_ar25_pmiss.csv`
  - `results/pmiss_hists.csv`: raw 10 MeV/c counts on 0–1 GeV/c per sample,
    used by the validation and unit tests.
  - `results/build_meta.json`: event counts, tail fractions, merged edges and
    the ν / ν̄ χ².
  - the plot.

## Result

The weight is in `data/ar23_to_ar25_pmiss.csv`.

- **ν (hit neutron):** AR25 moves the bulk down. The weight rises from 1.0
  at 0–40 MeV/c to a plateau of about 1.35 at 100–150 MeV/c, crosses 1 at
  about 195 MeV/c and falls to 0.44 at 260–270 MeV/c. The 270–300 MeV/c
  bin, beyond AR23's neutron Fermi edge, has w = 1.13.
- **ν̄ (hit proton):** the same pattern, weaker. The weight peaks around 1.12
  at 110–160 MeV/c and falls to 0.66 at 240–250 MeV/c. AR23's proton LFG
  edge is near 255 MeV/c. AR25 has about 5% of its window yield between
  250 and 300 MeV/c, where AR23 has almost nothing, so that yield goes into
  the last merged bin (250–300 MeV/c, w = 1.93). That bin is the spike in
  the weighted ν̄ curve. It conserves the yield but cannot reproduce AR25's
  shape past the AR23 edge.

## Caveats

- **AR23 has no support past its LFG edge.** Neither the tail above
  300 MeV/c nor AR25's ν̄ yield between about 255 and 300 MeV/c can be
  reproduced by weighting AR23. The first is neglected; the second is put
  into the last bin.
- **The AR25 tail above 300 MeV/c is not added.** The fake data has AR25's
  bulk shape but AR23's (absent) tail.
- **No target-nucleus branch.** In the sBruce files every CC QE event is
  weighted as if on 40Ar.
- **Shape only.** AR25's rate differences, for example RPA off, are not part
  of this weight.
