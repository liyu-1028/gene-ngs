"""Public entry points for the benchmark and archived-result checks."""
import argparse
import csv
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "evaluation/nargab_rev2/review"
ACTIONS = {
    "unit": "test_physical_truth_audit_cli",
    "features": "run_mc1_fault_benchmark",
    "simulate": "run_rev6_e2e_126_benchmark",
    "external": "run_rev6_probe_and_external_cli",
    "exposure": "review_probe_exposure",
    "controls": "review_full_pon",
    "reconcile": "review_evidence",
    "copy-number": "run_mc4_addons_and_analyze",
    "scoring": "run_mc6_mc9_analyze",
}


def attribution():
    from src.nargab_rev2 import run_rev6_e2e_126_benchmark as b
    from src.nargab_rev2.review_evidence import compare
    arms = {
        "VCF": lambda x: b.blinded_auditor_predict(x, "T1_VCF_Only"),
        "VCF + BAM": lambda x: b.blinded_auditor_predict(x, "T2_VCF_BAM"),
        "VCF + FASTQ": lambda x: b.blinded_auditor_predict(x, "T3_VCF_FASTQ"),
        "Scripted review": b.expert_vcf_bam_triage_predict,
        "Flat single": b.flat_same_evidence_predict,
        "Flat union": b.flat_multilabel_no_hierarchy_predict,
        "Flat clean": b.flat_multilabel_clean_tp_predict,
        "Without L2": lambda x: b.ablated_auditor_predict(x,"L2"),
        "Without L3a": lambda x: b.ablated_auditor_predict(x,"L3a"),
        "Without L3b": lambda x: b.ablated_auditor_predict(x,"L3b"),
        "Five-layer": lambda x: b.blinded_auditor_predict(x,"T4_Full_5Layer"),
    }
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    summary = json.loads((OUT/"paired_and_support.json").read_text())
    rows = []
    for n in (54,126):
        folder = (OUT.parent if n == 54 else OUT) / f"mc1_realpipeline_{n}_artifacts"
        obs = json.loads(next(folder.glob("*opaque*")).read_text())
        truth = {k:set(v) for k,v in json.loads(next(folder.glob("*gt_[il]*")).read_text()).items()}
        assert len(obs) == len(truth) == n
        for name,fn in arms.items():
            s = b.score_predictions(obs,truth,fn)
            k = sum(fn(o)==truth[o["event_id"]] for o in obs)
            rows.append([n,name,k,round(100*k/n,1),s["macro_f1"],round(100*round(n*s["misattribution_rate"])/n,1),round(100*round(n*s["unattributable_unknown_rate"])/n,1)])
        test = compare(n)["scheduled"]["union"]
        original = summary[str(n)]["scheduled"]["union"]
        for key in ("discordant_a_only","discordant_b_only","scenario_sign_flip_p"):
            assert test[key]==original[key]
        print(n, test["discordant_a_only"],test["discordant_b_only"],test["mcnemar_exact_two_sided_p"],test["scenario_sign_flip_p"])
    with (results/"attribution.tsv").open("w") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(["n","method","correct","accuracy_pct","set_f1","misattributed_pct","unknown_pct"])
        w.writerows(rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=[*ACTIONS,"attribution","figures"])
    action=parser.parse_args().action
    if action=="attribution":
        attribution()
    elif action=="figures":
        from src.nargab_rev2 import render_signature_figs_1_5_6 as f, render_nargab_rev2_figures as g
        f.apply_nargab_style()
        f.render_sig_fig1()
        g.render_graphical_abstract(g.load_all())
    else:
        if action in ("simulate","external"):
            OUT.mkdir(exist_ok=True)
            os.environ.setdefault("GENE_NGS_OUT_DIR",str(OUT))
        sys.argv=[sys.argv[0]]+(["--unit-only"] if action=="unit" else [])
        if action=="features":
            sys.argv.extend(["--out-dir",str(ROOT/"results/features"),"--work-dir",str(ROOT/"results/features")])
        runpy.run_module("src.nargab_rev2."+ACTIONS[action],run_name="__main__")
