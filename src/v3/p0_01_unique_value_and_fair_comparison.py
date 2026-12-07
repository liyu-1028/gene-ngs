#!/usr/bin/env python3
"""Post-hoc P0-01 audit; no fitting, FASTQs, or checkpoint modification.
Run with v3-bio Python. Deterministic seed-0 nested subsets and 50 seed draws.
"""
from pathlib import Path
import json, time, itertools, math
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'evaluation/v3_release'

def read(p, **kw):
    return pd.read_csv(ROOT/p,sep='\t',comment='#',low_memory=False,**kw)

def stats(tp,n):
    if not n:return dict(tp=0,n=0,recall=None,ci95_wilson=[None,None])
    p=tp/n; z=1.959963984540054; d=1+z*z/n
    m=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return dict(tp=int(tp),n=int(n),recall=p,ci95_wilson=[m-h,m+h])

def quant(x):
    x=pd.to_numeric(x,errors='coerce').dropna()
    return dict(n=len(x),q25=float(x.quantile(.25)),median=float(x.median()),q75=float(x.quantile(.75)),iqr=float(x.quantile(.75)-x.quantile(.25)))

def keys(d,cols):return set(d[cols].dropna().itertuples(index=False,name=None))
def profiles(d,idcol,gene):return d.dropna(subset=[gene]).groupby(idcol)[gene].agg(lambda x:frozenset(x)).to_dict()
def counts(x):return {str(k):dict(n=int(v),share=float(v/len(x))) for k,v in x.value_counts(dropna=False).items()}
def main():
    started=time.monotonic(); OUT.mkdir(parents=True,exist_ok=True)
    r={'methodology':{'post_hoc':True,'new_fastqs':0,'seed':0,'draw_seeds':list(range(50)), 'subset_rule':'Seed-0 random permutation of V3 sample IDs, nested N=500,2204,10000; sample-budget matching to Blind n=2204, not covariate matching.', 'novelty_definition':'Literal GRCh38 chromosome/position and ref/alt as stored; no additional left normalization. Gene sets ignore order and multiplicity; mutation-CNA pairs are directed by modality.', 'uncertainty':'Wilson intervals are descriptive variant-level binomial intervals; correlated variants within samples are not independent. Standardization is observational, not causal attribution.'}}
    trainpath='data/v3_pilot/lifted/train_val_lifted_mutations.tsv'
    dev=read(trainpath); blind=read('data/v3_release/manifests/blind_lifted_mutations.tsv')
    lifted=pd.concat([dev,blind],ignore_index=True)
    train=dev[dev['split']=='train']
    cohort=pd.read_csv(ROOT/'data/v3_release/tabular/v3_synthetic_cohort.csv')
    v=read('data/v3_release/tabular/v3_truth_variants_grch38.tsv'); c=read('data/v3_release/tabular/v3_truth_cna_grch38.tsv'); sv=read('data/v3_release/tabular/v3_truth_sv_grch38.tsv')
    clinical=pd.concat([read('data/v3_pilot/isolated_dev/clinical_dev.tsv'),read('data/v3_pilot/locked_vault/clinical_blind.tsv')],ignore_index=True).drop_duplicates('SAMPLE_ID')
    raw=read('data/msk_impact_2017/data_mutations.txt')
    rawc=read('data/msk_impact_2017/data_cna.txt').set_index('Hugo_Symbol')
    rawsv=read('data/msk_impact_2017/data_sv.txt')
    rawclinical=read('data/msk_impact_2017/data_clinical_sample.txt')
    realids=rawclinical['SAMPLE_ID'].astype(str).tolist()
    assert len(realids)==10945 and len(set(realids))==10945
    assert len(cohort)==10000 and len(v)==69958
    assert (clinical['split']=='train').sum()==6556
    assert (clinical['split']=='locked_blind_test').sum()==2204
    dn=v[v['is_de_novo'].astype(str).str.lower().eq('true') & v.fine_class.eq('SNV')]
    assert len(dn)==3569
    r['source_audit']={'exact_train_val_lifted_file':trainpath,'train_samples':6556,'blind_samples':2204,'public_samples':len(realids),'clinical_split_counts':clinical['split'].value_counts().to_dict(),'public_mutation_rows':len(raw),'lifted_mutation_rows':len(lifted),'lifted_unique_samples':lifted.SAMPLE_ID.nunique(),'v3_rows':len(v),'de_novo_snv_rows':len(dn),'inspected_directories':{p:{f.name: f.stat().st_size for f in (ROOT/p).iterdir() if f.is_file()} for p in ['data/v3_pilot/isolated_dev','data/v3_pilot/locked_vault']}}
    r['source_audit']['coordinate_scope']='Full-source comparison uses union of train+val lifted and release blind lifted files. Failed/unrepresented GRCh37 records cannot establish GRCh38 absence; counts below are absence from successfully lifted source catalogue, not proof of biological novelty.'
    r['source_audit']['unlifted_or_filtered_row_difference']=len(raw)-len(lifted)
    rng=np.random.default_rng(0); ordered=rng.permutation(cohort.SAMPLE_ID.to_numpy()); subsets={n:set(ordered[:n]) for n in [500,2204,10000]}
    novelty={}
    for n,ids in subsets.items():
        block={}
        for label,frame in [('all_variants',v),('de_novo_snv',dn)]:
            q=frame[frame.SAMPLE_ID.isin(ids)]; z={'rows':len(q)}
            for k,cols in [('loci',['chrom_hg38','pos_hg38']),('alleles',['chrom_hg38','pos_hg38','ref_hg38','alt_hg38'])]:
                s=keys(q,cols); z[k]={'unique':len(s),'unseen_training':len(s-keys(train,cols)),'unseen_full_lifted_source':len(s-keys(lifted,cols))}
            block[label]=z
        novelty[str(n)]=block
    r['coordinate_novelty']=novelty
    # Full public source, including records omitted by coordinate liftover, for gene combinations.
    rg=profiles(raw,'Tumor_Sample_Barcode','Hugo_Symbol'); vg=profiles(v,'SAMPLE_ID','Hugo_Symbol')
    rc={sid:frozenset(rawc.index[pd.to_numeric(rawc[sid],errors='coerce').abs().eq(2)]) if sid in rawc else frozenset() for sid in realids}
    vc=profiles(c,'SAMPLE_ID','Hugo_Symbol')
    cancers=clinical.set_index('SAMPLE_ID').CANCER_TYPE.to_dict(); cancers.update(rawclinical.set_index('SAMPLE_ID').CANCER_TYPE.to_dict() if 'CANCER_TYPE' in rawclinical else {})
    vcan=cohort.set_index('SAMPLE_ID').CANCER_TYPE.to_dict()
    def pairs(ids,g,cn,can):
        a=set();b=set()
        for sid in ids:
            gs=sorted(g.get(sid,()))
            a.update((str(can.get(sid,'MISSING')),x,y) for x,y in itertools.combinations(gs,2))
            b.update(itertools.product(gs,cn.get(sid,())))
        return a,b
    realprof={rg.get(sid,frozenset()) for sid in realids}; rp,rm=pairs(realids,rg,rc,cancers)
    comb={}
    for n,ids in subsets.items():
        vp,vm=pairs(ids,vg,vc,vcan); ps=[vg.get(sid,frozenset()) for sid in ids]
        comb[str(n)]={'unique_gene_sets':len(set(ps)),'unique_gene_sets_unseen_full_public':len(set(ps)-realprof),'samples_gene_set_unseen_full_public':sum(p not in realprof for p in ps),'samples_multigene_set_unseen_full_public':sum(len(p)>=2 and p not in realprof for p in ps),'unique_multigene_sets_unseen_full_public':len({p for p in ps if len(p)>=2}-realprof),'unique_cancer_gene_pairs':len(vp),'novel_cancer_gene_pairs':len(vp-rp),'unique_mutation_cna_pairs':len(vm),'novel_mutation_cna_pairs':len(vm-rm)}
    r['combination_novelty']=comb
    r['definitions']={'CNA':'Public discrete calls abs(value)==2 (high amplification/homozygous deletion), matching V3 CN6/CN0; lower-level calls excluded.','Fusion':'Distinct nonmissing partner genes in SV table, an operational intergenic SV proxy; functional fusion not established. Also reports any-SV alternative.','source_gene_profiles':'All raw public mutation records including those failing coordinate lift; includes empty mutation profiles.'}
    r['source_audit']['missing_cancer_labels']=sum(s not in cancers or pd.isna(cancers[s]) for s in realids)
    def modalities(frame,idcol,clscol,cn,svframe,sidcol,g1,g2):
        mod={}
        for sid,g in frame.groupby(idcol):
            cl=set(g[clscol].astype(str)); mod[sid]={'SNV':bool('SNV' in cl),'Indel':any(x.startswith(('INS','DEL')) for x in cl),'MNV':'MNV' in cl,'CNA':bool(cn.get(sid)),'Fusion':False,'SV':False}
        for sid,g in svframe.groupby(sidcol):
            m=mod.setdefault(sid,dict(SNV=False,Indel=False,MNV=False,CNA=bool(cn.get(sid)),Fusion=False,SV=False)); m['SV']=True
            m['Fusion']=bool((g[g1].notna() & g[g2].notna() & g[g1].ne(g[g2])).any())
        return mod
    # Match the pipeline's public fine-class definition using allele length/type.
    ref=raw.Reference_Allele.fillna('').astype(str).str.replace('-','',regex=False); alt=raw.Tumor_Seq_Allele2.fillna('').astype(str).str.replace('-','',regex=False)
    raw['modclass']=np.where(ref.str.len()<alt.str.len(),'INS',np.where(ref.str.len()>alt.str.len(),'DEL',np.where(ref.str.len()==1,'SNV','MNV')))
    realmod=modalities(raw,'Tumor_Sample_Barcode','modclass',rc,rawsv,'Sample_Id','Site1_Hugo_Symbol','Site2_Hugo_Symbol')
    vmod=modalities(v,'SAMPLE_ID','fine_class',vc,sv,'SAMPLE_ID','gene1','gene2')
    multim={}
    for n,ids in subsets.items():
        multim[str(n)]={}
        for label in ['SNV+Indel+CNA','SNV+Indel+MNV+CNA','SNV+Indel+CNA+Fusion','SNV+Indel+CNA+SV']:
            terms=label.split('+'); va=np.array([all(vmod.get(s,{}).get(t,False) for t in terms) for s in cohort.SAMPLE_ID]); ra=np.array([all(realmod.get(s,{}).get(t,False) for t in terms) for s in realids])
            vd=[];rd=[]
            for seed in range(50):
                rr=np.random.default_rng(seed);vd.append(int(va[rr.choice(len(va),n,replace=False)].sum()));rd.append(int(ra[rr.choice(len(ra),n,replace=False)].sum()))
            multim[str(n)][label]={'v3_fixed_subset_count':sum(all(vmod.get(s,{}).get(t,False) for t in terms) for s in ids),'v3_50_draw_counts':vd,'real_50_draw_counts':rd,'v3_mean':float(np.mean(vd)),'real_mean':float(np.mean(rd)),'mean_difference':float(np.mean(np.array(vd)-rd)),'v3_draw_range':[min(vd),max(vd)],'real_draw_range':[min(rd),max(rd)]}
    r['equal_budget_multimodality']=multim
    npz=ROOT/'data/v3_release/model/v3_gamma_logistic_configB_frozen.npz'
    with np.load(npz,allow_pickle=True) as model:
        r['scalability']={'frozen_npz':str(npz.relative_to(ROOT)),'npz_array_count':len(model.files),'public_record_ceiling_without_replacement':10945,'observed_public_unique_mutation_gene_profiles':len(realprof),'v3_observed_unique_gene_profiles_10000':len({vg.get(s,frozenset()) for s in cohort.SAMPLE_ID}),'N_20000_generation_executed':False,'conclusion':'Optional 20000 draw omitted; frozen parameters exist but no unmeasured growth or >10945 unique-profile claim is made. Resampling real records with replacement increases rows, not unique public records; 10945 is a record ceiling, not necessarily unique gene profiles.'}
    checks=[]
    for p in sorted((ROOT/'data/v3_release/checkpoints').glob('*.json')):
        d=json.loads(p.read_text())
        if d.get('group') in ['V3_Main_120x','RealPaired_Direct']:checks.append(d)
    assert sum(d['group']=='V3_Main_120x' for d in checks)==500
    assert sum(d['group']=='RealPaired_Direct' for d in checks)==100
    assert all(d['status']=='complete' for d in checks)
    records=[]
    for d in checks:
        for op in ['OP_A','OP_B']:
            for row in d['lofreq'][op]['rows']:
                records.append(dict(row,group=d['group'],sample_id=d['sample_id'],panel_id=d['panel_id'],purity=d['purity'],op=op))
    df=pd.DataFrame(records)
    df['VAF_bin']=pd.cut(df.expected_vaf,[-np.inf,.05,.10,.20,np.inf],right=False,labels=['<0.05','0.05-0.10','0.10-0.20','>=0.20']).astype(str)
    df['purity_bin']=pd.cut(df.purity,[-np.inf,.20,.35,np.inf],right=False,labels=['<0.20','0.20-0.35','>=0.35']).astype(str)
    conf={}
    for group in ['V3_Main_120x','RealPaired_Direct']:
        s=pd.DataFrame([dict(sample_id=d['sample_id'],purity=d['purity'],panel_id=d['panel_id']) for d in checks if d['group']==group]); f=df[(df.group==group)&(df.op=='OP_A')]
        conf[group]={'samples':len(s),'truth_rows':len(f),'purity_sample_weighted':dict(quant(s.purity),share_lt_020=float((s.purity<.2).mean())),'purity_variant_weighted':dict(quant(f.purity),share_lt_020=float((f.purity<.2).mean())),'expected_vaf_variant_weighted':quant(f.expected_vaf),'VAF_bin':counts(f.VAF_bin),'panel_sample_weighted':counts(s.panel_id),'panel_variant_weighted':counts(f.panel_id),'fine_class':counts(f.fine_class),'repeat_ctx':counts(f.repeat_ctx)}
    r['checkpoint_confounders']=conf
    breakdown=[]; rawrec={}; standardized={}
    dimensions=[[],['VAF_bin'],['purity_bin'],['fine_class'],['repeat_ctx'],['panel_id'],['fine_class','VAF_bin'],['repeat_ctx','VAF_bin'],['fine_class','VAF_bin','repeat_ctx'],['fine_class','VAF_bin','repeat_ctx','purity_bin']]
    for (group,op),f in df.groupby(['group','op']):
        for metric in ['recovered','exact']:
            rawrec.setdefault(op,{}).setdefault(metric,{})[group]=stats(int(f[metric].sum()),len(f))
            for dim in dimensions:
                chunks=[((),f)] if not dim else f.groupby(dim,observed=True,dropna=False)
                for k,g in chunks:
                    if not isinstance(k,tuple):k=(k,)
                    breakdown.append(dict(group=group,op=op,metric=metric,stratification=' x '.join(dim) or 'overall',stratum=json.dumps(dict(zip(dim,k)),default=str),**{a:g.iloc[0][a] if a in dim else '' for a in ['VAF_bin','purity_bin','fine_class','repeat_ctx','panel_id']},**stats(int(g[metric].sum()),len(g))))
    for op in ['OP_A','OP_B']:
        standardized[op]={}
        for metric in ['recovered','exact']:
            standardized[op][metric]={}
            for dims in [['fine_class','VAF_bin','repeat_ctx'],['fine_class','VAF_bin','repeat_ctx','purity_bin']]:
                results={}
                a=df[(df.op==op)&(df.group=='V3_Main_120x')]; b=df[(df.op==op)&(df.group=='RealPaired_Direct')]
                for name,source,target in [('V3_to_Real',a,b),('Real_to_V3',b,a)]:
                    rates=source.groupby(dims,observed=True)[metric].mean(); targettab=target.groupby(dims,observed=True)[metric].agg(['sum','count']); joined=targettab.join(rates.rename('source_rate')); present=joined.source_rate.notna(); n=len(target); covered=int(joined.loc[present,'count'].sum()); weighted=float((joined.loc[present,'count']*joined.loc[present,'source_rate']).sum()); target_supported=float(joined.loc[present,'sum'].sum()/covered) if covered else None; source_supported=weighted/covered if covered else None
                    results[name]={'target_n':n,'supported_target_n':covered,'target_support_share':covered/n,'unsupported_target_strata':int((~present).sum()),'standardized_recall_full_target':weighted/n if covered==n else None,'standardized_recall_supported_target':source_supported,'target_raw_recall':float(target[metric].mean()),'target_recall_supported':target_supported,'full_target_identification_bounds':[weighted/n,(weighted+n-covered)/n], 'strata':[{**dict(zip(dims,k if isinstance(k,tuple) else (k,))),'target_n':int(z['count']),'source_recall':None if pd.isna(z.source_rate) else float(z.source_rate)} for k,z in joined.iterrows()]}
                    rawgap=float(a[metric].mean()-b[metric].mean())
                    residual=(source_supported-target_supported) if name=='V3_to_Real' else (target_supported-source_supported)
                    results[name].update(raw_gap_v3_minus_real=rawgap,residual_gap_supported=residual,composition_component_on_supported_comparison=rawgap-residual,attribution_note='Arithmetic descriptive decomposition; if support incomplete, component also reflects support restriction. No causal explanation or unobserved-cell imputation.')
                standardized[op][metric][' x '.join(dims)]=results
    r['raw_recall']=rawrec;r['direct_standardization']=standardized
    r['fig5c_claim_check']={'requested_gap':.9515-.8764,'note':'Recomputed from all checkpoints; recovered means constituent-inclusive recovery, exact means exact allele recovery. Requested rounded gap is not imposed. Class/VAF/repeat and added purity standardization are separate observational comparisons.'}
    r['limitations']=['Absence from lifted source does not prove absence from unlifted records.','Novel gene combinations do not establish clinical plausibility or simulator superiority.','Cohorts differ in sample selection; equal sample counts do not equal matched case mix.','No new sequencing, independent validation, or generator retraining performed.']
    r['elapsed_seconds']=time.monotonic()-started
    r['status']='POST_HOC_ANALYSES_COMPLETE_WITH_EXPLICIT_LIMITATIONS'
    pd.DataFrame(breakdown).to_csv(OUT/'p0_01_fig5c_stratified_breakdown.tsv',sep='\t',index=False)
    def default(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    (OUT/'p0_01_unique_value_and_fair_comparison.json').write_text(json.dumps(r,indent=2,default=default,allow_nan=False)+'\n')
    print('Finding                                      V3                   Real / reference')
    print(f'Samples                                      10000                {len(realids)}')
    print(f'Unique gene sets                             {comb["10000"]["unique_gene_sets"]}                 {len(realprof)}')
    print(f'Gene sets unseen in full source               {comb["10000"]["unique_gene_sets_unseen_full_public"]}')
    for k in ['loci','alleles']:
        z=novelty['10000']['all_variants'][k];print(f'Unique unseen lifted-source {k:8s}         {z["unseen_full_lifted_source"]} (training unseen {z["unseen_training"]})')
    for op in rawrec:
        for metric in rawrec[op]:
            a=rawrec[op][metric]['V3_Main_120x'];b=rawrec[op][metric]['RealPaired_Direct'];print(f'{op} {metric:10s} recall                    {a["tp"]}/{a["n"]} ({a["recall"]:.4%})  {b["tp"]}/{b["n"]} ({b["recall"]:.4%})')
            for dims,z in standardized[op][metric].items():
                for name,item in z.items():print(f'  {name}, {dims}: residual {item["residual_gap_supported"]:+.4%}; target support {item["target_support_share"]:.2%}')
    for n,z in multim.items():
        for label,m in z.items():print(f'N={n} {label}: 50-draw mean V3={m["v3_mean"]:.2f}, real={m["real_mean"]:.2f}')
    print(f'Elapsed {r["elapsed_seconds"]:.2f}s; source row difference {len(raw)-len(lifted)}; N=20000 optional check not executed.')
    print('Saved:',OUT/'p0_01_unique_value_and_fair_comparison.json',OUT/'p0_01_fig5c_stratified_breakdown.tsv')
if __name__=='__main__':main()
