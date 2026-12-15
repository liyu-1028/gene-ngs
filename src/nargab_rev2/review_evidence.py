"""Reconcile baseline support and compare paired predictions by scheduled class."""
import csv
from itertools import product
from scipy.stats import binomtest
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from src.nargab_rev2.run_rev6_e2e_126_benchmark import (
    blinded_auditor_predict, derive_manifested_truth, expert_vcf_bam_triage_predict,
    flat_multilabel_clean_tp_predict, flat_multilabel_no_hierarchy_predict,
    paired_mcnemar_and_boot, holm_adjust,
)

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "evaluation/nargab_rev2"
OUT = BASE / "review"
OUT.mkdir(exist_ok=True)


def support():
    bam = defaultdict(list)
    for path in (ROOT / "data/nargab_rev2_work/ckpt_mc9_bam600").glob("*.json"):
        sample = json.loads(path.read_text())
        for e in sample["events"]:
            if e["modality"] == "short_var":
                bam[sample["sample_id"], e["chrom"], int(e["pos"])].append(e["bam_ao"])
    audit = json.loads((BASE / "mc9_full_5layer_audit_report.json").read_text())
    probe = audit["layer3a_fuzzy_probe_validation"]
    rescued = {(e["sample_id"], e["chrom"], int(e["pos"])) for e in probe["rescued_examples"]}
    assert len(rescued) == probe["n_rescued_by_fuzzy2_to_ge2"]
    counts, funnel = Counter(), Counter()
    with gzip.open(ROOT / "evaluation/v3_release/p0_03_event_level_physical_audit.tsv.gz", "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["modality"] not in ("SNV","DEL_1_5bp","DEL_gt5bp","INS_1_5bp","INS_gt5bp","MNV"):
                continue
            if r["cohort"] not in ("V3_Main_120x","RealPaired_Direct"):
                continue
            low = int(r["fastq_support_reads"]) < 2
            call = "TP" if r["called_exact"] == "True" else "FN"
            if r["cohort"] == "V3_Main_120x" and call == "FN":
                funnel[(r["modality"].split("_")[0], low, r["fn_root_cause"])] += 1
            if low:
                key = r["sequencing_sample_id"], r["chrom"], int(r["pos"])
                ao, = bam[key]
                counts[(r["cohort"], call, key in rescued, ao >= 2)] += 1
    return dict(low_support={str(k): v for k,v in counts.items()}, funnel={str(k):v for k,v in funnel.items()})


def compare(n):
    d = (OUT if n == 126 else BASE) / f"mc1_realpipeline_{n}_artifacts"
    obs = json.loads(next(d.glob("*opaque*")).read_text())
    gt = json.loads(next(d.glob("*gt_[il]*")).read_text())
    scheduled = {k:set(v) for k,v in gt.items()}
    manifest = {o["event_id"]:derive_manifested_truth(scheduled[o["event_id"]],o)[0] for o in obs}
    assert len(obs) == len(scheduled) == len(manifest) == n
    result = {}
    for label,truth in (("scheduled",scheduled),("signature",manifest)):
        full = {o["event_id"]:blinded_auditor_predict(o,"T4_Full_5Layer") for o in obs}
        res = {"errors":[k for k in truth if full[k]!=truth[k]]}
        for name,fn in (("union",flat_multilabel_no_hierarchy_predict),("clean",flat_multilabel_clean_tp_predict),("triage",expert_vcf_bam_triage_predict)):
            base = {o["event_id"]:fn(o) for o in obs}
            delta = {k:int(full[k]==truth[k])-int(base[k]==truth[k]) for k in truth}
            by_class = Counter()
            for k,v in delta.items():
                if v:
                    by_class[("+".join(sorted(scheduled[k])),v)] += 1
            stats = paired_mcnemar_and_boot(full,base,truth)
            stats["discordances"] = {str(k):v for k,v in by_class.items()}
            if label == "scheduled":
                blocks = Counter()
                for k,v in delta.items():
                    blocks[tuple(sorted(scheduled[k]))] += v
                assert len(blocks) == 9
                # Treat all repeats of a class as a unit, swapping both procedures together.
                flipped = [sum(a*b for a,b in zip(signs,blocks.values()))
                           for signs in product([-1,1],repeat=len(blocks))]
                stats["scenario_sign_flip_p"] = sum(abs(x)>=abs(sum(delta.values())) for x in flipped)/len(flipped)
                kept = {k:truth[k] for k in truth if "template_injection_failure" not in scheduled[k]}
                stats["excluding_injection"] = paired_mcnemar_and_boot(full,base,kept)
            res[name] = stats
        result[label] = res
    return result


if __name__ == "__main__":
    report = {"support":support(),"54":compare(54),"126":compare(126)}
    # Preserve full precision until after adjustment, including for older rerun reports.
    original = json.loads((OUT/"rev6_e2e_126_report.json").read_text())
    for target in ("against_injected_truth","against_manifested_truth"):
        rows = original[target]["paired_contrasts"]
        ps = []
        for row in rows.values():
            a,b = row["discordant_a_only"],row["discordant_b_only"]
            ps.append(binomtest(a,a+b).pvalue if a+b else 1.)
        report[target] = {key:dict(p=p,holm=h) for key,p,h in zip(rows,ps,holm_adjust(ps))}
    (OUT/"paired_and_support.json").write_text(json.dumps(report,indent=2)+"\n")
