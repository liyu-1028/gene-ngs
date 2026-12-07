#!/usr/bin/env python3
"""Finalize existing Stage 1c artifacts without simulation or alignment.
Only isolated_dev supplies clinical/truth data. All caller commands are checked.
"""
from __future__ import annotations
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import pysam
from scipy.stats import pearsonr, spearmanr, t as student_t

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'data/v3_pilot'
DEV = BASE / 'isolated_dev'
ENV_BIN = Path('/home/lyl/.micromamba/envs/v3-bio/bin')
REF_DIR = BASE / 'ref'
BED_DIR = BASE / 'beds'
PILOT_READS_DIR = BASE / 'pilot_ngs'
EVAL_DIR = ROOT / 'evaluation/v3_pilot'
RUN = PILOT_READS_DIR / 'mission1_finalize'
OP = {'A': {'qual': 20, 'ao': 3, 'vaf': 0.04},
      'B': {'qual': 15, 'ao': 2, 'vaf': 0.02}}
ENV = dict(os.environ, PATH=str(ENV_BIN) + os.pathsep + os.environ.get('PATH', ''),
           MPLCONFIGDIR='/tmp/mission1_mpl', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')

def digest(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def run(cmd, log, env=None):
    # pipefail applies even when a future invocation introduces a pipeline.
    with Path(log).open('w') as out:
        subprocess.run(['bash', '-o', 'pipefail', '-c', shlex.join([str(x) for x in cmd])],
                       check=True, stdout=out, stderr=subprocess.STDOUT, env=env or ENV)

def build_tasks():
    lifted_mut = pd.read_csv(DEV / 'lifted_mutations_dev.tsv', sep='\t')
    lifted_sv = pd.read_csv(DEV / 'lifted_svs_dev.tsv', sep='\t')
    im5_bed_path = BED_DIR / 'IM5_compact_grch38.bed'
    im5_rows = []
    for line in im5_bed_path.read_text().splitlines():
        c, a, b, gene = line.split('\t')[:4]
        im5_rows.append((c, int(a), int(b), gene))
    tr_mut = lifted_mut[lifted_mut["split"] == "train"].reset_index(drop=True)
    tr_sv = lifted_sv[lifted_sv["split"] == "train"].reset_index(drop=True)
    rng = np.random.default_rng(np.random.PCG64(202612))

    snv_pool = tr_mut[tr_mut["fine_class"] == "SNV"].reset_index(drop=True)
    mnv_pool = tr_mut[tr_mut["fine_class"] == "MNV"].reset_index(drop=True)
    del_short_pool = tr_mut[tr_mut["fine_class"] == "DEL_1_5bp"].reset_index(drop=True)
    del_long_pool = tr_mut[tr_mut["fine_class"] == "DEL_gt5bp"].reset_index(drop=True)
    ins_short_pool = tr_mut[tr_mut["fine_class"] == "INS_1_5bp"].reset_index(drop=True)
    ins_long_pool = tr_mut[tr_mut["fine_class"] == "INS_gt5bp"].reset_index(drop=True)

    def make_mut_entry(row: pd.Series, purity: float, ccf: float, cn_tum: int = 2, mult: int = 1) -> dict:
        exp_vaf = (purity * ccf * mult) / (purity * cn_tum + 2.0 * (1.0 - purity))
        return {
            "source_sample_id": str(row["SAMPLE_ID"]),
            "chrom": str(row["chrom_hg38"]),
            "pos": int(row["pos_hg38"]),
            "ref": str(row["ref_hg38"]),
            "alt": str(row["alt_hg38"]),
            "gene": str(row["Hugo_Symbol"]),
            "fine_class": str(row["fine_class"]),
            "repeat_ctx": bool(row["repeat_or_homopolymer"]),
            "ccf": round(ccf, 4),
            "expected_vaf": round(exp_vaf, 5),
        }

    # Build 26 pilot simulation tasks (all using IM5_compact so CNVkit shares one clean PoN in pilot!)
    tasks = []

    # A. 4 Diploid Normal PoN samples (zero somatic mutations, 120x)
    for i in range(4):
        tasks.append({
            "sample_id": f"PoN_Normal_{i+1:02d}",
            "group": "Normal_PoN",
            "is_normal_pon": True,
            "out_dir": str(PILOT_READS_DIR / f"PoN_Normal_{i+1:02d}"),
            "bed_rows": im5_rows,
            "bed_path": str(im5_bed_path),
            "purity": 0.0,
            "target_depth": 120.0,
            "seed": 1000 + i,
            "mutations": [],
            "cnas": {},
            "svs": [],
        })

    # B. 8 V3 Synthetic Main Pilot Samples (120x, purity 0.30 - 0.60) covering ALL variant subclasses!
    conn_types = ["3to5", "5to3", "5to5", "3to3"]
    cna_candidate_genes = ["ERBB2", "MYC", "EGFR", "CCND1", "PIK3CA", "CDK4", "MDM2", "KRAS",
                           "PTEN", "CDKN2A", "RB1", "BRCA2", "SMAD4", "APC", "STK11", "BAP1"]
    for i in range(8):
        pur = round(0.30 + 0.04 * i, 2)  # 0.30 .. 0.58
        used_loci = set()
        muts_i = []
        # Draw 8 SNVs, 2 MNVs, 2 short DEL, 2 long DEL, 2 short INS, 1 long INS = 17 short/medium variants per sample (136 total!)
        quotas = [
            (snv_pool, 8), (mnv_pool, 2), (del_short_pool, 2),
            (del_long_pool, 2), (ins_short_pool, 2), (ins_long_pool, 1),
        ]
        # Assign 3 CNA genes per sample (1 AMP CN=6, 1 HOMDEL CN=0, 1 HEMDEL CN=1) on non-mutated genes
        cna_genes_i = cna_candidate_genes[(2 * i) % 12 : (2 * i) % 12 + 3]
        if len(cna_genes_i) < 3:
            cna_genes_i = ["ERBB2", "PTEN", "RB1"]
        cnas_i = {cna_genes_i[0]: 6, cna_genes_i[1]: 0, cna_genes_i[2]: 1}

        for pool_df, q_n in quotas:
            picks = rng.choice(len(pool_df), size=min(len(pool_df), q_n * 5), replace=False)
            added = 0
            for pk in picks:
                r_m = pool_df.iloc[int(pk)]
                if r_m["Hugo_Symbol"] in cnas_i:
                    continue
                loc_key = (r_m["chrom_hg38"], int(r_m["pos_hg38"]) // 500)
                if loc_key in used_loci:
                    continue
                used_loci.add(loc_key)
                ccf_val = float(rng.uniform(0.55, 1.0))
                muts_i.append(make_mut_entry(r_m, pur, ccf_val))
                added += 1
                if added >= q_n:
                    break

        # Draw 2 SVs covering all 4 connection orientations across the 8 samples
        svs_i = []
        for s_slot in range(2):
            target_conn = conn_types[(2 * i + s_slot) % 4]
            sub_sv = tr_sv[tr_sv["Connection_Type"] == target_conn].reset_index(drop=True)
            sr = sub_sv.iloc[int(rng.integers(0, len(sub_sv)))]
            svs_i.append({
                "source_sample_id": str(sr["SAMPLE_ID"]),
                "chrom1": str(sr["chrom1_hg38"]),
                "pos1": int(sr["pos1_hg38"]),
                "chrom2": str(sr["chrom2_hg38"]),
                "pos2": int(sr["pos2_hg38"]),
                "conn_type": target_conn,
                "gene1": str(sr["Site1_Hugo_Symbol"]),
                "gene2": str(sr["Site2_Hugo_Symbol"]),
                "sv_class": str(sr["SV_Class"]),
                "junction_af": round(pur * 0.45, 4),
            })

        tasks.append({
            "sample_id": f"V3_Pilot_{i+1:02d}",
            "group": "V3_Main_120x",
            "out_dir": str(PILOT_READS_DIR / f"V3_Pilot_{i+1:02d}"),
            "bed_rows": im5_rows,
            "bed_path": str(im5_bed_path),
            "purity": pur,
            "target_depth": 120.0,
            "seed": 2000 + i,
            "mutations": muts_i,
            "cnas": cnas_i,
            "svs": svs_i,
        })

    # C. Paired Real-Call Validation (2 Val IM5 samples x 2 routes = 4 runs, testing Critique #6 paired exactness!)
    val_im5_mut = lifted_mut[(lifted_mut["split"] == "val") & (lifted_mut["PANEL_ID"] == "IM5")]
    rich_val_sids = list(val_im5_mut["SAMPLE_ID"].value_counts().iloc[5:7].index)
    sam_df = pd.read_csv(DEV / "clinical_dev.tsv", sep="\t").set_index("SAMPLE_ID")

    for r_i, r_sid in enumerate(rich_val_sids):
        sub_m = val_im5_mut[val_im5_mut["SAMPLE_ID"] == r_sid]
        pur_r = pd.to_numeric(sam_df.at[r_sid, "TUMOR_PURITY"], errors="coerce")
        pur_r = float(pur_r / 100.0) if pd.notna(pur_r) and pur_r >= 15 else 0.40

        # Route 1: Direct Source Lifted Coordinates -> Simulator
        direct_muts = []
        used_l = set()
        for _, mr in sub_m.iterrows():
            lk = (mr["chrom_hg38"], int(mr["pos_hg38"]) // 300)
            if lk in used_l:
                continue
            used_l.add(lk)
            svaf = float(mr["source_vaf"]) if pd.notna(mr["source_vaf"]) and mr["source_vaf"] > 0 else 0.20
            svaf = min(0.85, max(0.04, svaf))
            direct_muts.append({
                "source_sample_id": str(mr["SAMPLE_ID"]),
                "chrom": str(mr["chrom_hg38"]),
                "pos": int(mr["pos_hg38"]),
                "ref": str(mr["ref_hg38"]),
                "alt": str(mr["alt_hg38"]),
                "gene": str(mr["Hugo_Symbol"]),
                "fine_class": str(mr["fine_class"]),
                "repeat_ctx": bool(mr["repeat_or_homopolymer"]),
                "ccf": 1.0,
                "expected_vaf": round(svaf, 5),
            })

        # Route 2: Serialize through V3 JSON/TSV Table Schema and parse back (verifying zero loss!)
        serialized = json.dumps(direct_muts)
        schema_roundtrip_muts = json.loads(serialized)

        for route_tag, mut_payload, seed_off in [("Direct", direct_muts, 0), ("V3Schema", schema_roundtrip_muts, 50)]:
            tasks.append({
                "sample_id": f"RealPaired_{r_i+1:02d}_{route_tag}",
                "group": f"RealPaired_{route_tag}",
                "pair_id": r_sid,
                "out_dir": str(PILOT_READS_DIR / f"RealPaired_{r_i+1:02d}_{route_tag}"),
                "bed_rows": im5_rows,
                "bed_path": str(im5_bed_path),
                "purity": pur_r,
                "target_depth": 120.0,
                "seed": 3000 + r_i + seed_off,
                "mutations": mut_payload,
                "cnas": {},
                "svs": [],
            })

    # D. 12-Sample Mini Stress-Test Grid: 2 rich mutation templates x purity {0.10, 0.25} x depth {30x, 80x, 180x}
    # Each template carries 25 clonal mutations (20 SNV + 5 Indel, CCF=0.90) -> 50 variants per (purity, depth) cell!
    base_templates = []
    for t_i in range(2):
        used_t = set()
        t_muts = []
        for pool_df, q_n in [(snv_pool, 20), (del_short_pool, 3), (ins_short_pool, 2)]:
            picks = rng.choice(len(pool_df), size=q_n * 4, replace=False)
            cnt = 0
            for pk in picks:
                rm = pool_df.iloc[int(pk)]
                lk = (rm["chrom_hg38"], int(rm["pos_hg38"]) // 500)
                if lk in used_t:
                    continue
                used_t.add(lk)
                t_muts.append(rm)
                cnt += 1
                if cnt >= q_n:
                    break
        base_templates.append(t_muts)

    grid_idx = 0
    for pur_g in (0.10, 0.25):
        for dep_g in (30.0, 80.0, 180.0):
            for t_i in range(2):
                grid_idx += 1
                g_muts = [make_mut_entry(rm, pur_g, ccf=0.90) for rm in base_templates[t_i]]
                sid_g = f"Grid_p{int(pur_g*100):02d}_d{int(dep_g):03d}_t{t_i+1}"
                tasks.append({
                    "sample_id": sid_g,
                    "group": f"StressGrid_p{pur_g:.2f}_d{int(dep_g)}x",
                    "out_dir": str(PILOT_READS_DIR / sid_g),
                    "bed_rows": im5_rows,
                    "bed_path": str(im5_bed_path),
                    "purity": pur_g,
                    "target_depth": dep_g,
                    "seed": 4000 + grid_idx,
                    "mutations": g_muts,
                    "cnas": {},
                    "svs": [],
                })

    return tasks

def wilson(k, n):
    if not n: return None
    z = 1.959963984540054
    p = k/n; d = 1+z*z/n
    c = (p+z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0., c-h), min(1., c+h)]

def read_calls(path, op):
    calls = {}
    with pysam.VariantFile(str(path)) as vf:
        for rec in vf:
            dp = rec.info.get('DP', 0)
            ao = rec.info.get('AO', (0,))
            if not isinstance(ao, tuple): ao = (ao,)
            for i, alt in enumerate(rec.alts or ()):
                a = float(ao[min(i, len(ao)-1)] or 0)
                v = a/max(1, dp or 0)
                if (rec.qual or 0) >= op['qual'] and a >= op['ao'] and v >= op['vaf']:
                    calls[(rec.chrom, rec.pos, rec.ref.upper(), alt.upper())] = v
    return calls

def score(task, calls):
    used = set(); rows = []
    for m in task['mutations']:
        key = (m['chrom'], m['pos'], m['ref'].upper(), m['alt'].upper())
        keys = [key]
        if key not in calls and m['fine_class'] == 'MNV':
            keys = [(key[0], key[1]+i, r, a) for i,(r,a) in enumerate(zip(key[2],key[3])) if r != a]
        hit = bool(keys) and all(k in calls for k in keys)
        if hit: used.update(keys)
        rows.append(dict(m, sample_id=task['sample_id'], detected=hit,
                         observed_vaf=float(np.mean([calls[k] for k in keys])) if hit else 0.))
    return rows, len(set(calls)-used)

def aggregate(rows, fp):
    n=len(rows); tp=sum(r['detected'] for r in rows)
    det=[r for r in rows if r['detected']]
    x=np.array([r['expected_vaf'] for r in det]); y=np.array([r['observed_vaf'] for r in det])
    return {'n_truth':n,'tp':tp,'fp':fp,'recall':tp/n if n else None,
            'precision':tp/(tp+fp) if tp+fp else None,
            'vaf_pearson_r':float(pearsonr(x,y).statistic) if len(x)>2 and np.std(x)>0 and np.std(y)>0 else None,
            'vaf_spearman_rho':float(spearmanr(x,y).statistic) if len(x)>2 and np.std(x)>0 and np.std(y)>0 else None,
            'vaf_mae_detected':float(np.mean(abs(x-y))) if len(x) else None}

def uncertainty(rows):
    out={}; rng=np.random.default_rng(20261205)
    for cls in ('SNV','Indel'):
        sub=[r for r in rows if (r['fine_class']=='SNV' if cls=='SNV' else r['fine_class'].startswith(('INS','DEL')))]
        ids=sorted({r['sample_id'] for r in sub})
        counts=np.array([[sum(r['detected'] for r in sub if r['sample_id']==sid),sum(r['sample_id']==sid for r in sub)] for sid in ids])
        n=len(sub); k=sum(r['detected'] for r in sub)
        if not n: continue
        draw=rng.integers(len(ids),size=(10000,len(ids)))
        sums=counts[draw].sum(axis=1); boot=sums[:,0]/sums[:,1]
        p=k/n; projected_n=round(n/len(ids)*60)
        ci=wilson(round(p*projected_n), projected_n)
        out[cls]={'n':n,'detected':k,'recall':p,'wilson_95ci':wilson(k,n),
                  'sample_cluster_bootstrap_95ci':np.quantile(boot,[.025,.975]).tolist(),
                  'n_clusters':len(ids),'projection_60_samples_per_cell':{'n_variants':projected_n,'wilson_95ci_at_pilot_rate':ci,'width':ci[1]-ci[0]},
                  'projection_10_samples_per_cell_60_total':{'n_variants':round(n/len(ids)*10),'wilson_95ci_at_pilot_rate':wilson(round(p*n/len(ids)*10),round(n/len(ids)*10))}}
    return out

def equivalence(rows):
    d={}; s={}
    for r in rows:
        key=(r['sample_id'].split('_')[1],r['chrom'],r['pos'],r['ref'],r['alt'])
        (d if r['sample_id'].endswith('_Direct') else s)[key]=r
    assert d.keys()==s.keys()
    keys=sorted(d); delta=np.array([abs(d[k]['observed_vaf']-d[k]['expected_vaf'])-abs(s[k]['observed_vaf']-s[k]['expected_vaf']) for k in keys])
    n=len(delta); mean=float(delta.mean()); se=float(delta.std(ddof=1)/math.sqrt(n))
    if se:
        pl=float(student_t.sf((mean+.01)/se,n-1)); pu=float(student_t.cdf((mean-.01)/se,n-1))
        h=float(student_t.ppf(.95,n-1)*se)
    else: pl=pu=0. if abs(mean)<.01 else 1.; h=0.
    return {'n_paired_variants':n,'mean_absolute_vaf_error_difference':mean,'tost_margin':.01,
            'tost_p_lower':pl,'tost_p_upper':pu,'tost_p':max(pl,pu),'equivalent_at_alpha_0_05':max(pl,pu)<.05,
            'difference_90ci':[mean-h,mean+h],
            'detection_discordance_count':sum(d[k]['detected']!=s[k]['detected'] for k in keys),
            'exact_observed_vaf_discordance_count':sum(d[k]['observed_vaf']!=s[k]['observed_vaf'] for k in keys),
            'caveat':'Only two biological pairs; variant-level TOST assumes independent differences. Missed calls use VAF=0. Routes used different sequencing seeds; equivalence is not schema-only evidence.'}

def main():
    RUN.mkdir(exist_ok=True)
    tasks=build_tasks(); assert len(tasks)==28
    dev=pd.read_csv(DEV/'clinical_dev.tsv',sep='\t'); allowed=set(dev.SAMPLE_ID)
    assert set(dev.split)<= {'train','val'}
    for t in tasks:
        for m in t['mutations']+t['svs']: assert m['source_sample_id'] in allowed
        if 'pair_id' in t: assert t['pair_id'] in allowed
        bam=Path(t['out_dir'])/(t['sample_id']+'.bam')
        assert bam.stat().st_size and Path(str(bam)+'.bai').stat().st_size
        t['bam_path']=str(bam)
        with pysam.AlignmentFile(bam,'rb') as af: af.check_index()
    before={t['sample_id']:digest(t['bam_path']) for t in tasks}
    hashes={d:{p.name:digest(p,'md5') for p in sorted((PILOT_READS_DIR/d).glob('*.fastq.gz'))} for d in ('DetCheck_A','DetCheck_B')}
    assert len(hashes['DetCheck_A'])==2 and hashes['DetCheck_A']==hashes['DetCheck_B']
    (RUN/'task_manifest.json').write_text(json.dumps(tasks,indent=2)+'\n')
    print('Verified 28 indexed BAMs, dev-only provenance and FASTQ MD5 equality',flush=True)
    # Normal VCFs were originally generated at a stricter operating point. Re-call
    # only normals at B so both thresholds can be applied to identical candidates.
    def normal_call(t):
        out=RUN/(t['sample_id']+'.sensitive.vcf')
        if not out.exists():
            raw=RUN/(t['sample_id']+'.raw.vcf')
            run([ENV_BIN/'freebayes','-f',REF_DIR/'hg38.fa','-t',t['bed_path'],'--pooled-continuous','-F','.02','-C','2','--min-base-quality','20','--min-mapping-quality','20',t['bam_path']],raw)
            run([ENV_BIN/'bcftools','norm','-m','-any','-f',REF_DIR/'hg38.fa','-o',out,'-O','v',raw],RUN/(t['sample_id']+'.norm.log'))
        return out
    normals=[t for t in tasks if t.get('is_normal_pon')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        normal_paths=dict(zip([t['sample_id'] for t in normals],pool.map(normal_call,normals)))
    print('Normal calls finalized at sensitive candidate threshold',flush=True)
    cnv=RUN/'cnvkit'; cnv.mkdir(exist_ok=True)
    main_tasks=[t for t in tasks if t['group']=='V3_Main_120x']
    # Original PoN and CNRs already exist. PATH repair makes CBS/Rscript work;
    # reusing PoN avoids repeating reference construction.
    if not all((cnv/(t['sample_id']+'.cns')).exists() for t in main_tasks):
        run([ENV_BIN/'cnvkit.py','batch',*[t['bam_path'] for t in main_tasks],'-r',PILOT_READS_DIR/'cnvkit_run/pon_reference.cnn','-m','amplicon','-d',cnv,'-p','4'],RUN/'cnvkit_batch.log')
    cna_rows=[]; bg=[]
    for task in main_tasks:
        f=pd.read_csv(cnv/(task['sample_id']+'.cnr'),sep='\t')
        genes=f.groupby('gene').log2.median().to_dict()
        for gene,cn in task['cnas'].items():
            assert gene in genes, f'Missing truth gene {gene}'
            val=float(genes[gene]); cls='AMP_CN6' if cn==6 else 'HOMDEL_CN0' if cn==0 else 'HEMDEL_CN1_CHALLENGE'
            hit=val>=.4 if cn==6 else val<=(-.4 if cn==0 else -.22)
            cna_rows.append({'sample_id':task['sample_id'],'gene':gene,'class':cls,'log2':val,'expected_log2':math.log2((task['purity']*cn+2*(1-task['purity']))/2),'detected':hit})
        bg.extend(float(v) for g,v in genes.items() if g not in task['cnas'])
    cna_summary={}
    for cls in sorted({r['class'] for r in cna_rows}):
        rr=[r for r in cna_rows if r['class']==cls]
        cna_summary[cls]={'n':len(rr),'detected':sum(r['detected'] for r in rr),'recall':np.mean([r['detected'] for r in rr]).item(),'log2_mae':np.mean([abs(r['log2']-r['expected_log2']) for r in rr]).item()}
    print('CNVkit checked batch completed',flush=True)
    delly_status=[]; sv_rows=[]
    # The installed Delly is invoked strictly; a missing library is a caller
    # failure, never a negative detection. Preserve its full stderr.
    for task in main_tasks:
        sid=task['sample_id']; bcf=RUN/(sid+'.delly.bcf'); log=RUN/(sid+'.delly.log')
        try:
            run([ENV_BIN/'delly','call','-g',REF_DIR/'hg38.fa','-o',bcf,task['bam_path']],log)
            status={'sample_id':sid,'exit_code':0}
        except subprocess.CalledProcessError as e:
            status={'sample_id':sid,'exit_code':e.returncode,'error':log.read_text()[-2000:]}
        delly_status.append(status)
        calls=[]
        if status['exit_code']==0:
            with pysam.VariantFile(bcf) as vf:
                for r in vf:
                    c2=r.info.get('CHR2',r.chrom); p2=r.info.get('POS2',r.stop)
                    calls.append((r.chrom,r.pos,c2,p2))
        with pysam.AlignmentFile(task['bam_path'],'rb') as bam:
            for sv in task['svs']:
                support=set(); supplementary=set()
                for c,p,c2,p2 in [(sv['chrom1'],sv['pos1'],sv['chrom2'],sv['pos2']),(sv['chrom2'],sv['pos2'],sv['chrom1'],sv['pos1'])]:
                    for read in bam.fetch(c,max(0,p-350),p+350):
                        if read.is_supplementary: supplementary.add(read.query_name)
                        if read.has_tag('SA'):
                            for sa in read.get_tag('SA').split(';'):
                                parts=sa.split(',')
                                if len(parts)>=6 and parts[0]==c2 and abs(int(parts[1])-p2)<=500:
                                    support.add(read.query_name)
                hit=any((a==sv['chrom1'] and abs(b-sv['pos1'])<=50 and c==sv['chrom2'] and abs(d-sv['pos2'])<=50) or (a==sv['chrom2'] and abs(b-sv['pos2'])<=50 and c==sv['chrom1'] and abs(d-sv['pos1'])<=50) for a,b,c,d in calls)
                sv_rows.append(dict(sv,sample_id=sid,delly_detected=hit if status['exit_code']==0 else None,sa_junction_support_fragments=len(support),supplementary_fragments_near_breakpoints=len(supplementary)))
    operating={}
    for name,op in OP.items():
        groups={}; allrows=[]
        for task in tasks:
            sid=task['sample_id']; path=normal_paths[sid] if task.get('is_normal_pon') else Path(task['out_dir'])/(sid+'.freebayes.norm.vcf')
            calls=read_calls(path,op); rows,fp=score(task,calls)
            tgroup=task['group']; g=groups.setdefault(tgroup,{'rows':[],'fp':0,'n_samples':0,'bp':0})
            g['rows'].extend(rows);g['fp']+=fp;g['n_samples']+=1;g['bp']+=sum(e-s for _,s,e,_ in task['bed_rows'])
            allrows.extend(rows)
        summary={}
        for group,g in groups.items():
            summary[group]=dict(aggregate(g['rows'],g['fp']),n_samples=g['n_samples'])
            if group=='Normal_PoN': summary[group]['fpr_per_mb']=g['fp']/(g['bp']/1e6)
            if group.startswith('StressGrid'): summary[group]['uncertainty']=uncertainty(g['rows'])
            if group=='V3_Main_120x':
                summary[group]['by_subclass']={c:aggregate([r for r in g['rows'] if r['fine_class']==c],0) for c in sorted({r['fine_class'] for r in g['rows']})}
        operating[name]={'thresholds':op,'groups':summary,'paired_equivalence':equivalence([r for r in allrows if r['sample_id'].startswith('RealPaired')])}
    assert before=={t['sample_id']:digest(t['bam_path']) for t in tasks}, 'BAM changed'
    isolation=json.loads((EVAL_DIR/'mission1_isolation_report.json').read_text())
    report={'stage':'Mission1_Stage1c_Finalization','isolation':isolation,'pilot_source_ids_verified_against_dev':True,
            'bam_count':28,'bam_sha256_before_after_identical':True,'bam_sha256':before,
            'fastq_determinism_md5':hashes,'fastq_bitwise_identical':True,
            'cnvkit':{'diagnosis':'Original PATH omitted env/bin; Rscript not found during CBS. Corrected PATH includes v3-bio/bin; DNAcopy verified. Checked batch reused existing 4-normal reference.',
                      'by_class':cna_summary,'diploid_background':{'n':len(bg),'false_amp_rate':float(np.mean(np.array(bg)>=.4)),'false_homdel_rate':float(np.mean(np.array(bg)<=-.4)),'false_hemdel_rate':float(np.mean(np.array(bg)<=-.22))},'per_event':cna_rows},
            'delly':{'status':delly_status,'complete':all(s['exit_code']==0 for s in delly_status),'per_event':sv_rows,
                     'support_caveat':'SA partner alignments within 500bp support junction proximity, not exact breakpoint or orientation correctness. Failed caller yields null detection.'},
            'operating_points':operating,
            'method_notes':['Precision uses truth-event TP and unmatched call-record FP; MNV components are matched only if all differing bases are called. VAF metrics are conditional on detection.',
                            'Wilson intervals use the exact Wilson score formula, not exact-coverage Clopper-Pearson intervals. Bootstrap has 10000 sample-cluster replicates; only two pilot samples per grid cell.',
                            'Projection explicitly gives 60 samples per cell and 60 total over six measured cells. 540 FASTQs implies 270 paired-end libraries; its mapping to 60 samples was not specified, so no unique 540-FASTQ design is inferred.']}
    def clean(x):
        if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
        if isinstance(x,list): return [clean(v) for v in x]
        if isinstance(x,np.generic): return clean(x.item())
        if isinstance(x,float) and not math.isfinite(x): return None
        return x
    out=EVAL_DIR/'stage1c_final_pilot_report.json'; temp=out.with_suffix('.json.tmp')
    temp.write_text(json.dumps(clean(report),indent=2,allow_nan=False)+'\n');temp.replace(out)
    print(json.dumps({'report':str(out),'cnvkit':cna_summary,'delly_exit_codes':[s['exit_code'] for s in delly_status],
                      'main':{k:v['groups']['V3_Main_120x'] for k,v in operating.items()},'pon':{k:v['groups']['Normal_PoN'] for k,v in operating.items()},'paired':{k:v['paired_equivalence'] for k,v in operating.items()}},default=str),flush=True)

if __name__=='__main__':
    main()
