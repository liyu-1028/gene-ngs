#!/usr/bin/env python3
"""Post-hoc frozen-output audit. Never fits or updates the generator/utility models.
Only diagnostic discriminators are fitted, with fixed settings and held-out folds.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import sys,json,time,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import norm,chi2,beta
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.v3.stage1b_v3_clean_pilot import load_train_val_data,ConditionalLogisticLatentGenerator,decoupled,bootstrap,x4,PANEL_CODING_MB
from src.v3.full_02_single_shot_blind_tabular_and_liftover import load_blind_matrix_aligned

def stats(rows,key='detected',mae=False):
 n=len(rows);tp=sum(bool(r[key]) for r in rows); p=tp/n if n else None
 if n:
  z=norm.ppf(.975);den=1+z*z/n;c=(p+z*z/(2*n))/den;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;ci=[float(c-h),float(c+h)]
 else:ci=None
 d=dict(tp=tp,n=n,recall=p,ci95=ci)
 if mae:
  errors=[abs(r['obs_log2']-r['expected_log2']) for r in rows if r['obs_log2'] is not None]
  d['log2_mae']=float(np.mean(errors)) if errors else None
  d['log2_mae_n']=len(errors)
 return d

def strata(e):
 return {'overall':e,'exons_lt3':[r for r in e if r['exons']<3],'exons_ge3':[r for r in e if r['exons']>=3],'purity_lt025':[r for r in e if r['purity']<.25],'purity_ge025':[r for r in e if r['purity']>=.25],'exons_ge3_purity_ge025':[r for r in e if r['exons']>=3 and r['purity']>=.25]}

def main():
 t=time.monotonic();base=ROOT/'data/v3_release';out=ROOT/'evaluation/v3_release/p0_audit_report.json'
 report=json.loads((out.parent/'single_shot_blind_tabular_report.json').read_text())
 ngs=json.loads((out.parent/'full_ngs_and_u4_report.json').read_text())
 checks=[json.loads(p.read_text()) for p in sorted((base/'checkpoints').glob('*.json'))]
 ex={p:Counter(line.split()[3] for line in (base/f'beds/{p}_compact_grch38.bed').read_text().splitlines() if line and not line.startswith('#')) for p in ('IM3','IM5')}
 result={'methodology':{'post_hoc':True,'generator_retraining':False,'utility_retraining':False,'diagnostic_classifier_fitting_only':True,'reference_discrepancies':['U3 TRTR gap and Blind self float KS taken exactly from frozen report, not requested rounded assertions.'],'checkpoint_count':len(checks),'exon_definition':'Number of compact BED intervals per gene; no transcript exon annotation inferred.','panel_gene_exon_counts':ex}}
 cohorts={g:[s for s in checks if s['group']==g] for g in ('V3_Main_120x','RealPaired_Direct')};assert [len(v) for v in cohorts.values()]==[500,100]
 cna={}
 for name,samples in cohorts.items():
  events=[];pairs=[];dip=0
  for s in samples:
   cn=s['cnvkit'];ev=cn['events'];truth={r['gene']:r['cna_class'] for r in ev};dip+=cn['n_diploid_genes']
   for r in ev:events.append(dict(r,exons=ex[s['panel_id']][r['gene']],purity=s['purity']))
   for g in ex[s['panel_id']]:
    pairs.append(dict(gene=g,truth=truth.get(g,'DIPLOID'),amp=g in cn['called_amp_genes'],delcall=g in cn['called_del_genes'],exons=ex[s['panel_id']][g],purity=s['purity']))
  d={'n_samples':len(samples),'diploid_genes_total':dip,'denominator_definition':'Sum of checkpoint n_diploid_genes: diploid gene-sample pairs, never bins.','recall':{},'precision':{}}
  for cls in ('AMP_CN6','HOMDEL_CN0','HEMDEL_CN1_LOH'):
   d['recall'][cls]={k:stats(v,mae=True) for k,v in strata([r for r in events if r['cna_class']==cls]).items()}
   p=d['recall'][cls]['overall']['recall'];d['recall'][cls]['verdict']='EXPLORATORY/UNDERPOWERED' if cls.startswith('HEM') else ('PASS' if p is not None and p>=.9 else 'FAIL/PARTIAL');d['recall'][cls]['gate']=.9
  for cls,key,valid in [('AMP_CN6','amp',{'AMP_CN6'}),('HOMDEL_CN0','delcall',{'HOMDEL_CN0','HEMDEL_CN1_LOH'})]:
   z={}
   for label,rr in strata(pairs).items():
    tp=sum(r[key] and r['truth']==cls for r in rr);fp=sum(r[key] and r['truth'] not in valid for r in rr);nd=sum(r['truth']=='DIPLOID' for r in rr);fd=sum(r[key] and r['truth']=='DIPLOID' for r in rr)
    z[label]={'TP':tp,'FP':fp,'PPV':tp/(tp+fp) if tp+fp else None,'diploid_genes_total':nd,'diploid_FP':fd,'false_rate_per_gene_sample':fd/nd if nd else None,'specificity':1-fd/nd if nd else None,'other_deletion_truth_calls_excluded_from_TP_FP':sum(r[key] and r['truth']=='HEMDEL_CN1_LOH' for r in rr) if key=='delcall' else 0}
   d['precision'][cls]=z
  d['denominator_reconciliation']={'bed_gene_sample_pairs':len(pairs),'bed_diploid_pairs':sum(r['truth']=='DIPLOID' for r in pairs),'checkpoint_diploid_pairs':dip};cna[name]=d
 result['P0-1']=cna
 short={};mnv={}
 for op in ('OP_A','OP_B'):
  rows=[r for s in cohorts['V3_Main_120x'] for r in s['lofreq'][op]['rows']];short[op]={}
  for cls in ('SNV','de_novo_SNV','DEL_1_5bp','DEL_gt5bp','INS_1_5bp','INS_gt5bp','MNV'):
   rr=[r for r in rows if (r['fine_class']=='SNV' and r['is_de_novo'])] if cls=='de_novo_SNV' else [r for r in rows if r['fine_class']==cls]
   groups={'overall':rr,'vaf_lt005':[r for r in rr if r['expected_vaf']<.05],'vaf_005_010':[r for r in rr if .05<=r['expected_vaf']<.1],'vaf_ge010':[r for r in rr if r['expected_vaf']>=.1],'repeat_true':[r for r in rr if r['repeat_ctx']],'repeat_false':[r for r in rr if not r['repeat_ctx']]}
   for vl,vf in [('lt005',lambda r:r['expected_vaf']<.05),('005_010',lambda r:.05<=r['expected_vaf']<.1),('ge010',lambda r:r['expected_vaf']>=.1)]:
    for rep in (True,False):groups[f'vaf_{vl}_repeat_{rep}']=[r for r in rr if vf(r) and r['repeat_ctx']==rep]
   gate=None if cls=='MNV' else (.90 if 'SNV' in cls else .85);d={k:stats(v,'exact') for k,v in groups.items()};p=d['overall']['recall'];d.update(gate=gate,status='NOT_APPLICABLE' if gate is None else ('PASS' if p is not None and p>=gate else 'FAIL'),gate_scope='Indel 0.85 gate applies to 1–20 bp; gt5 class checkpoint lacks lengths to isolate >20 bp') ;short[op][cls]=d
  for name,ss in cohorts.items():
   rr=[r for s in ss for r in s['lofreq'][op]['rows'] if r['fine_class']=='MNV'];mnv.setdefault(name,{})[op]={'Exact MNV (LoFreq 2.1.5)':dict(stats(rr,'exact'),status='FAIL for exact MNV calling'),'Constituent-inclusive SNV recovery (LoFreq)':stats(rr,'recovered'),'Physical BAM read-level cis-phasing verification':stats(rr,'mnv_cis_verified')}
 result['P0-2']=short;result['P0-4']=mnv
 util=report['utility_blind']
 for task,d in util.items():
  d['gap_V3_minus_TRTR']=d['arms']['V3_Full_Latent']['auroc']-d['arms']['TRTR_RealTrain']['auroc']
  d['verdict']={'U1':'PARTIAL/FAIL: gap exceeds 0.05; W0 comparison non-significant','U2':'PASS vs V2; NOT SIGNIFICANT vs W0','U3':'PASS AUROC and vs W0; gap to TRTR is 0.0050779543, outside strict 0.005'}[task]
 result['P0-3']=util
 zero=[s for s in checks if s['group']!='RealPaired_V3Schema' and len(s['lofreq']['OP_A']['rows'])==0];bounds={}
 assert len(zero)==129
 for s in zero:
  for op in ('OP_A','OP_B'):
   assert not s['lofreq'][op]['rows']
   assert s['lofreq'][op]['fp']==s['lofreq'][op]['n_calls']
 for label,ss in [('overall',zero)]+[(g,[s for s in zero if (s['group'].startswith('StressGrid') if g=='StressGrid' else s['group']==g)]) for g in ('Normal_PoN_IM3','Normal_PoN_IM5','V3_Main_120x','RealPaired_Direct','StressGrid')]:
  bp=sum(s['core_bp'] for s in ss);mb=bp/1e6;dd={'n':len(ss),'core_bp':bp,'total_mb':mb}
  for op in ('OP_A','OP_B'):
   k=sum(s['lofreq'][op]['n_calls'] for s in ss);dd[op]={'fp':k,'poisson_one_sided95_upper_per_mb':float(chi2.ppf(.95,2*(k+1))/2/mb),'garwood_two_sided95_upper_per_mb':float(chi2.ppf(.975,2*(k+1))/2/mb),'clopper_pearson_one_sided95_upper_per_mb':float(beta.ppf(.95,k+1,bp-k)*1e6),'clopper_pearson_two_sided95_upper_per_mb':float(beta.ppf(.975,k+1,bp-k)*1e6)}
  bounds[label]=dd
 normals=[s for s in checks if s['group'].startswith('Normal_PoN')];bounds['delly_normals']={'n':len(normals),'recorded_delly_outputs':[s['delly'] for s in normals],'one_sided95_upper':1-.05**(1/len(normals)),'two_sided95_CP_upper':1-.025**(1/len(normals))};result['P0-6']=bounds
 mapping={'primary_same_formula_mech_tmb_ks':'tmb_same_formula_mech_ks','discrete_mutation_count_ks':'tmb_discrete_count_ks','published_4dec_ks':'tmb_published_4dec_ks','published_raw_unrounded_ks':'tmb_published_raw_ks','wasserstein_w1_mech':'tmb_wasserstein_w1_mech'}
 result['P0-7']={'arms':{a:{k:d[v] for k,v in mapping.items()} for a,d in report['fidelity_blind'].items()},'blind_real_self_float_artifact':report['blind_real_self_tmb_artifact'],'interpretation':'V2 published TMB was copied/permuted independently of mutations; its 0.0306 published KS does not validate mechanistic TMB (0.3832). Frozen Blind self raw KS is 0.09845735, not 0.0975.'}
 print('Checkpoint audits complete; fitting fixed diagnostic CV classifiers.',flush=True)
 dev=load_train_val_data();genpath=base/'model/v3_gamma_logistic_configB_frozen.npz';sha=hashlib.sha256(genpath.read_bytes()).hexdigest();assert sha==report['frozen_model_sha256'];gen=ConditionalLogisticLatentGenerator.load_npz(genpath);n=len(dev['train_idx']);assert n==6556
 arms={'V2_Decoupled':decoupled(dev,n,seed=42),'W0_Pure_CondIndep':gen.sample(n,seed=202603,pure_indep_w0=True),'Burden_Only_NoPathway':gen.sample(n,seed=202603,use_pathway_factors=False),'Stratified_Bootstrap':bootstrap(dev,n,seed=99),'V3_Full_Latent':gen.sample(n,seed=202603)}
 blind=load_blind_matrix_aligned(dev,pd.read_csv(ROOT/'data/v3_pilot/locked_vault/clinical_blind.tsv',sep='\t',low_memory=False));train=dev['df'].iloc[dev['train_idx']];cats=['SEX','PANEL_ID','SAMPLE_TYPE_COMBINED','CANCER_TYPE','CANCER_TYPE_DETAILED'];vocab={k:sorted(train[k].fillna('Unknown').astype(str).unique()) for k in cats};median=float(train['PURITY'].median())
 def matrix(a,view):
  df=a['df'];pur=df['PURITY'].to_numpy(float);counts=np.column_stack([a[k].sum(1) for k in ('mut_counts','cna_amp','cna_del','sv_mat')]);mb=np.where(df['PANEL_ID']=='IM3',PANEL_CODING_MB['IM3'],PANEL_CODING_MB['IM5']);parts=[x4(a),*[df[k].fillna('Unknown').astype(str).eq(v).to_numpy() for k in cats for v in vocab[k]]]
  if view=='full_all_raw_features':parts.extend([np.nan_to_num(pur,nan=median),np.isnan(pur)])
  elif view=='full_purity_decile_harmonized':parts.append(np.round(np.nan_to_num(pur,nan=median)*10)/10)
  parts.extend([counts[:,0]/mb,np.log1p(counts)])
  return np.column_stack(parts).astype(np.float32)
 views={'full_all_raw_features':('HGB','RF','LR'),'full_no_purity':('HGB','RF','LR'),'full_purity_decile_harmonized':('HGB',)};xb={v:matrix(blind,v) for v in views};nb=len(blind['df']);y=np.r_[np.ones(nb),np.zeros(nb)];folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y));disc={}
 # Compact fixed diagnostic estimators keep this audit runnable; no tuning or selection.
 from concurrent.futures import ThreadPoolExecutor
 from threadpoolctl import threadpool_limits
 def evaluate(job):
  name,view,x,kind=job;oof=np.zeros(len(y));fa=[]
  for tr,te in folds:
   clf={'HGB':lambda:HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,random_state=42),'RF':lambda:RandomForestClassifier(n_estimators=80,max_depth=12,n_jobs=1,random_state=42),'LR':lambda:make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=300,solver='lbfgs',random_state=42))}[kind]()
   clf.fit(x[tr],y[tr]);oof[te]=clf.predict_proba(x[te])[:,1];fa.append(float(roc_auc_score(y[te],oof[te])))
  rng=np.random.default_rng(42);bs=[]
  for _ in range(200):
   ii=rng.integers(0,len(y),len(y));bs.append(roc_auc_score(y[ii],oof[ii]))
  return name,view,kind,{'oof_auroc':float(roc_auc_score(y,oof)),'ci95':np.quantile(bs,[.025,.975]).tolist(),'fold_aurocs':fa,'bootstrap_unit':'OOF sample, conditional on fitted folds','bootstrap_draws':200}
 jobs=[]
 for name,a in arms.items():
  ii=np.random.default_rng(42).choice(n,nb,replace=False);disc[name]={'earlier_1dec_TMB_HGB_holdout_auroc':report['fidelity_blind'][name]['disc_1dec_auroc'],'raw_purity_missingness':{'blind_rate':float(blind['df']['PURITY'].isna().mean()),'synthetic_rate':float(a['df']['PURITY'].isna().mean())},**{view:{} for view in views}}
  for view,kinds in views.items():
   xx=np.vstack([xb[view],matrix(a,view)[ii]])
   for kind in kinds:jobs.append((name,view,xx,kind))
 with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=8) as pool:
  for name,view,kind,d in pool.map(evaluate,jobs):disc[name][view][kind]=d
 result['P0-5']={'n_synthetic':n,'n_blind':nb,'n_matched_synthetic':nb,'seed_generator':202603,'seed_subsample':42,'feature_count':{v:x.shape[1] for v,x in xb.items()},'somatic_feature_count':1640,'train_vocabulary':vocab,'train_purity_median':median,'cv':'5-fold stratified, shuffled seed 42','settings':{'HGB':'max_iter=60, max_leaf_nodes=15, random_state=42','RF':'n_estimators=80, max_depth=12, n_jobs=1, random_state=42','LR':'standardized within fold, C=1.0, max_iter=300, lbfgs, random_state=42','max_workers':8},'purity_handling':'Raw: Train-median imputed plus missing indicator. No purity: both removed. Harmonized: Train-median imputed then nearest 0.1 for real and synthetic, no indicator.','arms':disc}
 assert hashlib.sha256(genpath.read_bytes()).hexdigest()==sha
 result['elapsed_seconds']=time.monotonic()-t;out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'report':str(out),'elapsed_seconds':result['elapsed_seconds'],'P0-1':{g:{c:d['overall'] for c,d in z['recall'].items()} for g,z in cna.items()},'P0-2':{op:{c:{'recall':d['overall']['recall'],'status':d['status']} for c,d in z.items()} for op,z in short.items()},'P0-3':{k:{'gap':d['gap_V3_minus_TRTR'],'verdict':d['verdict']} for k,d in util.items()},'P0-4':mnv,'P0-5':{a:{view:d[view] for view in views} for a,d in disc.items()},'P0-6':bounds['overall'],'P0-7':result['P0-7']},indent=2))
if __name__=='__main__':main()
