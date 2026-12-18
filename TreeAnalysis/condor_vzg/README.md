# VZγ (2ℓ2j) background-model and BDT studies

Scripts for the VZγ datacard versions v0–v7. The datacards and shape files are
CMS internal and are not in this repository. They are kept on CERN AFS in
`/afs/cern.ch/user/a/avagneri/private/VZG_cards_v0_v7/<version>/`.

## Card versions

| Version | Photon ID | ΔR(ℓ,γ) | DY/Zγ weights | BDT |
|---|---|---|---|---|
| v0 | MVA wp90 | none | published (AN) | deployed TMVA |
| v1 | MVA wp80 | none | published (AN) | deployed TMVA |
| v2 | MVA wp80 | none | 6-region p_T(Z) × n_jets fit | deployed TMVA |
| v3 | MVA wp80 | > 0.05 | 6-region fit | deployed TMVA |
| v4 | MVA wp80 | > 0.05 | 4-region fit, DY grouping C | deployed TMVA |
| v5 | MVA wp80 | > 0.05 | 4-region fit | XGBoost without H_T, AN training sample (`bdtModels/v5_noHT_xgb.txt`) |
| v6 | MVA wp80 | > 0.05 | 4-region fit | XGBoost without H_T, trained on the SR selection, 30 trees (`bdtModels/v6_noHT_srsel_xgb.txt`) |
| v7 | MVA wp80 | > 0.05 | 4-region fit | as v6, plus UL jet veto maps (incl. HEM15/16 in 2018) |

The JES split uncertainties stored in the ntuples are already the UL regrouped
sources (checked against the jsonpog-integration tables for all four eras).

## Steps

1. **Analyzer round** (`VZGAnalyzer`, built in a separate worktree per version):
   `condor_submit split_<tag>.sub`. Each input file is split over several jobs
   with `VZG_NPIECES`/`VZG_PIECE` (`run_vzg_split.sh`). For v5–v7 the BDT is
   chosen with `VZG_XGB_MODEL` (`run_vzg_v5.sh`, `run_vzg_v6.sh`).
2. **Card chain**: `bash chain_v5.sh <tag> dr005_sbmerge_dyC` merges the pieces,
   builds the systematics templates and the datacard, re-derives the DY/Zγ
   weights (`rw6_inputs.py`, `rw6cut.py`), makes the ΔR > 0.05 card
   (`../combine_fit/vvg_combo/vzg_dRcut/make_cut_card.py`) and runs the fits.
3. **Fits and impacts** (in `../combine_fit/`, run inside the Combine container
   through `incombine.sh`):
   - `vvg_combo/versions_fit.sh`: expected/observed significance, μ and pulls for v0–v7;
   - `vvg_combo/vzg_dRcut/impacts/run_impacts.sh <card>`: Asimov and observed impacts.
4. **BDT retraining** (`bdt_retrain/`): `train_xgb.py`, `train_cv.py`, `ablation.sh`,
   then `export_xgb.py` (analyzer format) and `export_tmva_xml.py` (TMVA XML).
5. **Validation plots**:
   - `rwv4_plots.py`, `rwv5_bdt_closure.py`, `rwv6_bdt_closure.py`: control/validation-region
     closure of the weights and BDT scores;
   - `rwvers_plots.py`: p_T(Z), n_jets and H_T for the weight versions;
   - `srsel_bdt_plots.py`: BDTs trained on the SR selection.
