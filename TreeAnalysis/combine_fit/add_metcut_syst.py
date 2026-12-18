#!/usr/bin/env python3
"""Add the systematic uncertainty of the MET < 100 GeV cut to the per-era datacards of a combine_fit/<name> setup.

Per-era effect of the cut on the yield, from condor_metdump/metsyst_peryear.py (JSON output):
JER direct per era; JES Total direct where the ntuples have a valid JES uncertainty (all of 2017, ZH in all eras),
otherwise per-event shift template from the same era's ZH; unclustered energy from the UL NanoAOD shift convolved with
the era's triboson-region events. lnN values are kappa_down/kappa_up (Combine convention); same-sign up/down shifts are
symmetrised with the larger shift (sign of the up variation); effects below 0.005 % are not written.
Names follow the CMS systematics naming conventions (gitlab.cern.ch/cms-analysis/general/systematics,
systematics_master.yml), all uncorrelated between years: CMS_scale_j_<year>, CMS_res_j_<year>,
CMS_scale_met_unclustered_energy_<year>, with <year> = 2016 for both 2016preVFP and 2016postVFP (each card keeps its
own era's values). This matches the WZgamma (SMP-22-018) datacards (jesTotal_16/17/18, jer_16/17/18, one 2016).
Simulated processes only; the data-driven fake_leptons gets '-'.

usage: python3 combine_fit/add_metcut_syst.py combine_fit/<name> [metsyst_peryear json]   (edits <name>/cards/*_SR4P_*.txt)
"""
import glob
import json
import os
import re
import sys

SIGNAL = ("signal-prompt", "signal-nonpro")   # ZZG + ZH, in and out of the triboson definition
DATA_DRIVEN = ("fake_leptons",)
DEFAULT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "condor_metdump",
                            "metsyst_peryear_met100.json")
# card nuisance name -> source key in the JSON
SYST = {
    "CMS_scale_j_{year}": "jes",
    "CMS_res_j_{year}": "jer",
    "CMS_scale_met_unclustered_energy_{year}": "uncl",
}
MIN_EFFECT = 5e-5


def kappas(res, src):
    """(kappa_down, kappa_up) from the relative yield changes; None if negligible"""
    up, dn = res[src + "Up"], res[src + "Dn"]
    if max(abs(up), abs(dn)) < MIN_EFFECT:
        return None
    if up * dn > 0:   # same sign: symmetrise with the larger shift, sign of the up variation
        d = max(abs(up), abs(dn)) * (1 if up > 0 else -1)
        return (1 - d, 1 + d)
    return (1 + dn, 1 + up)


def kappa(k):
    return "-" if k is None else "%.4f/%.4f" % k


def add(card, effects):
    era = os.path.basename(card).split("_")[0]
    year = era.replace("preVFP", "").replace("postVFP", "")
    lines = open(card).read().splitlines()
    # drop MET-cut lines from a previous run of this script (any naming scheme), restoring kmax
    old = [l for l in lines if l.split()[:1] and re.match(r"CMS_(scale|res)_(j|met_unclustered_energy)(_\w+)?$", l.split()[0])
           and l.split()[1:2] == ["lnN"]]
    if old:
        lines = [l for l in lines if l not in old]
        lines = [l.replace(l.split()[1], str(int(l.split()[1]) - len(old)), 1) if l.split()[:1] == ["kmax"] else l
                 for l in lines]
        print("%s: replaced %d old MET-cut lines" % (card, len(old)))
    procs = next(l for l in lines if l.startswith("process") and not l.split()[1].lstrip("-").isdigit()).split()[1:]
    new = []
    for name, src in SYST.items():
        k = {"signal": kappas(effects[era]["signal"], src), "bkg": kappas(effects[era]["bkg"], src)}
        if k["signal"] is None and k["bkg"] is None:
            continue
        vals = ["-" if p in DATA_DRIVEN else kappa(k["signal"] if p in SIGNAL else k["bkg"]) for p in procs]
        new.append("%-40s lnN  %s" % (name.format(year=year), "  ".join(vals)))
    out = []
    inserted = False
    for l in lines:
        t = l.split()
        if t and t[0] == "kmax" and t[1] != "*":
            l = l.replace(t[1], str(int(t[1]) + len(new)), 1)
        # insert after the last lnN/shape line, before rateParam/autoMCStats/group lines
        if not inserted and t and len(t) > 1 and t[1] in ("autoMCStats", "group", "rateParam"):
            out.extend(new)
            inserted = True
        out.append(l)
    if not inserted:
        out.extend(new)
    open(card, "w").write("\n".join(out) + "\n")
    print("%s: added %s" % (os.path.basename(card), "; ".join(
        "%s %s" % (l.split()[0], " ".join(sorted(set(l.split()[2:]) - {"-"}))) for l in new)))


if __name__ == "__main__":
    effects = json.load(open(sys.argv[2] if len(sys.argv) > 2 else DEFAULT_JSON))["results"]
    for c in sorted(glob.glob(os.path.join(sys.argv[1], "cards", "*_SR4P_*.txt"))):
        add(c, effects)
