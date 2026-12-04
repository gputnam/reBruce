// BNB numu / numubar flux at MiniBooNE (may06 CV, sbndata v01_00) -> flux_bnb.root
void mkflux(){
  TFile f("/cvmfs/sbn.opensciencegrid.org/products/sbn/sbndata/v01_00/beamData/UnisimHists/may06_10kpot_ntrd1000_flux.root");
  TFile o("flux_bnb.root","RECREATE");
  auto a=(TH1*)f.Get("h103")->Clone("numu"); a->SetDirectory(&o);
  auto b=(TH1*)f.Get("h104")->Clone("numubar"); b->SetDirectory(&o);
  o.Write(); o.Close(); }
