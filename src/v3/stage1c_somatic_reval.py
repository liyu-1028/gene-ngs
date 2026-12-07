#!/usr/bin/env python3
"""Re-evaluate existing BAMs; truth comes exclusively from build_tasks()."""
import argparse
import concurrent.futures as cf
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time
import stage1c_finalize_pilot as base

OUT = base.EVAL_DIR / 'stage1c_somatic_caller_pilot_report.json'
RUN = base.PILOT_READS_DIR / 'somatic_reval'
CALLER_BIN = Path('/home/lyl/.micromamba/envs/v3-callers/bin')
OPS = {'OP_A': (20, .04), 'OP_B': (15, .02)}
ENV = dict(base.ENV, PATH=str(CALLER_BIN) + os.pathsep + base.ENV['PATH'], OMP_NUM_THREADS='1')

def command(args, log):
    # Active samples finish cleanly; the scheduler controls new launches.
    with log.open('w') as f:
        subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,env=ENV,check=True)

def norm(source, target, log):
    if str(source).endswith('.raw.vcf'):
        fixed=Path(str(source)+'.header.vcf')
        command([CALLER_BIN/'bcftools','reheader','-f',str(base.REF_DIR/'hg38.fa')+'.fai','-o',fixed,source],Path(str(log)+'.header.log'))
        source=fixed
    command([CALLER_BIN/'bcftools', 'norm', '-m', '-any', '-f', base.REF_DIR/'hg38.fa', '-Ov', '-o', target, source], log)

CLASSES = ('SNV', 'MNV', 'DEL_1_5bp', 'DEL_gt5bp', 'INS_1_5bp', 'INS_gt5bp')

def metrics(rows, fp, exact_fp):
    n=len(rows); exact=sum(r['exact'] for r in rows); recovered=sum(r['recovered'] for r in rows)
    matched=[r for r in rows if r['exact']]
    x=base.np.array([r['expected_vaf'] for r in matched]); y=base.np.array([r['observed_vaf'] for r in matched])
    result=dict(n_truth=n, exact_tp=exact, exact_recall=exact/n if n else None,
                constituent_inclusive_tp=recovered, constituent_inclusive_recall=recovered/n if n else None,
                fp=exact_fp, fp_after_constituent_attribution=fp,
                precision=exact/(exact+exact_fp) if exact+exact_fp else None,
                constituent_inclusive_precision=recovered/(recovered+fp) if recovered+fp else None,
                mnv_constituent_recovered=sum(r['recovered'] and not r['exact'] for r in rows),
                vaf_n=len(matched), vaf_pearson_r=float(base.pearsonr(x,y).statistic) if len(x)>2 and base.np.std(x)>0 and base.np.std(y)>0 else None,
                vaf_mae=float(base.np.mean(abs(x-y))) if len(x) else None)
    result['mnv_cis_read_verified']=sum(r['fine_class']=='MNV' and r['recovered'] and r.get('cis_read_verified',False) for r in rows)
    result['by_fine_class']={}
    for cls in CLASSES:
        rr=[r for r in rows if r['fine_class']==cls]; nn=len(rr)
        e=sum(r['exact'] for r in rr); c=sum(r['recovered'] for r in rr)
        result['by_fine_class'][cls]=dict(n_truth=nn,exact_tp=e,exact_recall=e/nn if nn else None,constituent_inclusive_tp=c,constituent_inclusive_recall=c/nn if nn else None)
    return result

def cleanup(prefix, patterns):
    for pattern in patterns:
        for path in RUN.glob(prefix.name+pattern): path.unlink()

def mnv_phase(task):
    evidence={}
    with base.pysam.AlignmentFile(task['bam_path'],'rb') as bam:
        for i,m in enumerate(task['mutations']):
            if not (len(m['ref'])==len(m['alt'])>1): continue
            begin=m['pos']-1; end=begin+len(m['ref']); ref_reads=alt_reads=spanning=0
            for read in bam.fetch(m['chrom'],begin,end):
                if read.is_unmapped or read.is_secondary or read.is_supplementary or read.is_duplicate or read.mapping_quality<20: continue
                mapping={r:q for q,r in read.get_aligned_pairs(matches_only=True) if begin<=r<end}
                if any(r not in mapping for r in range(begin,end)): continue
                qpos=[mapping[r] for r in range(begin,end)]
                if any(b-a!=1 for a,b in zip(qpos,qpos[1:])): continue
                if read.query_qualities is None or any(read.query_qualities[q]<20 for q in qpos): continue
                allele=''.join(read.query_sequence[q] for q in qpos).upper(); spanning+=1
                ref_reads+=allele==m['ref'].upper(); alt_reads+=allele==m['alt'].upper()
            evidence[i]=dict(chrom=m['chrom'],pos=m['pos'],ref=m['ref'],alt=m['alt'],spanning_reads=spanning,ref_reads=ref_reads,cis_mnv_alt_reads=alt_reads,cis_vaf=alt_reads/spanning if spanning else None)
    return evidence

def small(task):
    sid=task['sample_id']; prefix=RUN/sid
    try:
        raw=Path(str(prefix)+'.raw.vcf'); normalized=Path(str(prefix)+'.norm.vcf')
        cleanup(prefix, ['.raw.vcf', '.norm.vcf', '.indelqual.bam*'])
        temp=Path(str(prefix)+'.indelqual.bam')
        command([CALLER_BIN/'lofreq','indelqual','--uniform','35','-o',temp,task['bam_path']],Path(str(prefix)+'.indelqual.log'))
        command([CALLER_BIN/'samtools','index',temp],Path(str(prefix)+'.index.log'))
        command([CALLER_BIN/'lofreq','call-parallel','--pp-threads','5','-B','-f',base.REF_DIR/'hg38.fa','-l',task['bed_path'],'--call-indels','-o',raw,temp],Path(str(prefix)+'.lofreq.log'))
        norm(raw,normalized,Path(str(prefix)+'.norm.log'))
        records=[]
        with base.pysam.VariantFile(normalized) as vf:
            for r in vf:
                af=r.info.get('AF'); af=af[0] if isinstance(af,tuple) else af
                dp4=r.info.get('DP4'); inferred=(sum(dp4[2:])/sum(dp4)) if dp4 and sum(dp4) else None
                records.append(dict(key=(r.chrom,r.pos,r.ref,r.alts[0]),qual=r.qual or 0,
                                    AF=af,DP4=list(dp4) if dp4 else None,DP4_AF=inferred))
        # Normalize truth using the same reference and representation as calls.
        truth=Path(str(prefix)+'.truth.vcf'); tn=Path(str(prefix)+'.truth.norm.vcf')
        with truth.open('w') as f:
            f.write('##fileformat=VCFv4.2\n')
            with base.pysam.FastaFile(str(base.REF_DIR/'hg38.fa')) as fa:
                for c,l in zip(fa.references,fa.lengths): f.write(f'##contig=<ID={c},length={l}>\n')
            f.write('#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n')
            for i,m in enumerate(task['mutations']):
                f.write(f'{m["chrom"]}\t{m["pos"]}\t{i}\t{m["ref"]}\t{m["alt"]}\t.\t.\t.\n')
        norm(truth,tn,Path(str(prefix)+'.truth.norm.log'))
        truths=[]
        with base.pysam.VariantFile(tn) as vf:
            for r in vf: truths.append((int(r.id),(r.chrom,r.pos,r.ref,r.alts[0])))
        phase=mnv_phase(task)
        results={}
        for op,(qual,af) in OPS.items():
            calls={tuple(r['key']):r for r in records if r['qual']>=qual and r['AF'] is not None and r['AF']>=af}
            used=set(); exact_used=set(); rows=[]
            for i,k in truths:
                exact=k in calls
                components=[(k[0],k[1]+j,a,b) for j,(a,b) in enumerate(zip(k[2],k[3])) if a!=b] if len(k[2])==len(k[3]) and len(k[2])>1 else []
                constituent=bool(components) and all(c in calls for c in components)
                recovered=exact or constituent
                if exact: used.add(k); exact_used.add(k)
                elif constituent: used.update(components)
                rows.append(dict(truth_index=i, fine_class=task['mutations'][i]['fine_class'],exact=exact,recovered=recovered,cis_read_verified=phase.get(i,{}).get('cis_mnv_alt_reads',0)>0,expected_vaf=task['mutations'][i]['expected_vaf'],observed_vaf=calls[k]['AF'] if exact else None))
            results[op]=dict(rows=rows,fp=len(set(calls)-used),exact_fp=len(set(calls)-exact_used),n_calls=len(calls))
        return dict(sample_id=sid,group=task['group'],status='complete',operating_points=results,call_evidence=records,mnv_cis_evidence=phase)
    except Exception as e:
        return dict(sample_id=sid,group=task['group'],status='failed',error=str(e))
    finally:
        cleanup(prefix, ['.indelqual.bam*'])

def sv(task):
    sid=task['sample_id']; bcf=RUN/(sid+'.delly.bcf')
    try:
        cleanup(RUN/sid, ['.delly.bcf*'])
        command([CALLER_BIN/'delly','sr','-g',base.REF_DIR/'hg38.fa','-o',bcf,task['bam_path']],RUN/(sid+'.delly.log'))
        calls=[]
        with base.pysam.VariantFile(bcf) as vf:
            for r in vf:
                calls.append(dict(chrom1=r.chrom,pos1=r.pos,chrom2=r.info.get('CHR2',r.chrom),pos2=r.info.get('POS2',r.stop),ct=r.info.get('CT'),filters=list(r.filter)))
        events=[]
        for t in task['svs']:
            ct=t['conn_type'].replace('to','to')
            hit=False; pass_hit=False
            for c in calls:
                forward=c['chrom1']==t['chrom1'] and c['chrom2']==t['chrom2'] and abs(c['pos1']-t['pos1'])<=50 and abs(c['pos2']-t['pos2'])<=50 and c['ct']==ct
                reverse=c['chrom1']==t['chrom2'] and c['chrom2']==t['chrom1'] and abs(c['pos1']-t['pos2'])<=50 and abs(c['pos2']-t['pos1'])<=50 and c['ct']=='to'.join(ct.split('to')[::-1])
                hit |= forward or reverse
                pass_hit |= (forward or reverse) and (not c['filters'] or c['filters']==['PASS'])
            events.append(dict(truth=t,detected=hit,pass_detected=pass_hit))
        return dict(sample_id=sid,status='complete',events=events,is_normal=task['is_normal'],n_calls=len(calls),n_pass_calls=sum(not c['filters'] or c['filters']==['PASS'] for c in calls),normal_false_positive_calls=len(calls) if task['is_normal'] else None,calls=calls)
    except Exception as e: return dict(sample_id=sid,is_normal=task['is_normal'],status='failed',normal_false_positive_calls=None,error=str(e))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--max-samples',type=int)
    parser.add_argument('--budget-seconds',type=float,default=105)
    args=parser.parse_args()
    if args.budget_seconds<0 or (args.max_samples is not None and args.max_samples<0): parser.error('limits must be nonnegative')
    started=time.monotonic(); RUN.mkdir(parents=True,exist_ok=True)
    tasks=base.build_tasks(); assert len(tasks)==28
    for t in tasks:
        t['bam_path']=str(Path(t['out_dir'])/(t['sample_id']+'.bam'))
        assert Path(t['bam_path']).is_file(),t['bam_path']
    results={}; todo=[]
    for t in tasks:
        checkpoint=RUN/(t['sample_id']+'.lofreq_result.json')
        try: cached=json.loads(checkpoint.read_text()) if args.resume else {}
        except (OSError,ValueError): cached={}
        if cached.get('status')=='complete' and cached.get('sample_id')==t['sample_id']: results[t['sample_id']]=cached
        else: todo.append(t)
    launched=0
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        active={}; iterator=iter(todo); exhausted=False
        while True:
            while len(active)<2 and not exhausted and time.monotonic()-started<args.budget_seconds and (args.max_samples is None or launched<args.max_samples):
                task=next(iterator,None)
                if task is None: exhausted=True; break
                active[pool.submit(small,task)]=task; launched+=1
            if not active: break
            done,_=cf.wait(active,return_when=cf.FIRST_COMPLETED)
            for future in done:
                task=active.pop(future); result=future.result(); sid=task['sample_id']
                result['runner_config']=dict(indelqual='uniform35',BAQ=False,pp_threads=5)
                checkpoint=RUN/(sid+'.lofreq_result.json'); temporary=checkpoint.with_suffix('.json.tmp')
                temporary.write_text(json.dumps(result,indent=2)+'\n'); temporary.replace(checkpoint)
                results[sid]=result
                print(json.dumps(dict(sample=sid,status=result['status'],elapsed=round(time.monotonic()-started,2),error=result.get('error'))),flush=True)
    intervals={}
    for c,a,b,*_ in tasks[0]['bed_rows']: intervals.setdefault(c,[]).append((a,b))
    bases=0
    for spans in intervals.values():
        end=-1
        for a,b in sorted(spans): bases+=max(0,b-max(a,end)); end=max(end,b)
    summaries={}; interim={}
    for op in OPS:
        groups={}; partial={}
        for group in sorted({t['group'] for t in tasks}|{'RealPaired'}):
            tt=[t for t in tasks if t['group']==group or (group=='RealPaired' and t['group'].startswith('RealPaired'))]
            good=[results[t['sample_id']] for t in tt if results.get(t['sample_id'],{}).get('status')=='complete']
            rows=[row for r in good for row in r['operating_points'][op]['rows']]
            m=metrics(rows,sum(r['operating_points'][op]['fp'] for r in good),sum(r['operating_points'][op]['exact_fp'] for r in good))
            m.update(n_samples=len(tt),completed=len(good),complete=len(good)==len(tt))
            if group=='Normal_PoN':m['FPR_per_Mb']=sum(r['operating_points'][op]['n_calls'] for r in good)/(len(good)*bases/1e6) if good else None
            if not m['complete']:
                partial[group]=dict(m)
                for key in list(m):
                    if key not in ('n_samples','completed','complete','n_truth','by_fine_class'):m[key]=None
                m['n_truth']=sum(len(t['mutations']) for t in tt)
                m['by_fine_class']={cls:dict(n_truth=sum(x['fine_class']==cls for t in tt for x in t['mutations']),exact_tp=None,exact_recall=None,constituent_inclusive_tp=None,constituent_inclusive_recall=None) for cls in CLASSES}
            groups[group]=m
        summaries[op]=groups; interim[op]=partial
    delly_path=base.EVAL_DIR/'stage1c_delly_pilot_report.json'
    delly=json.loads(delly_path.read_text()) if delly_path.exists() else dict(complete=False,error='Delly report missing')
    completed=sum(r['status']=='complete' for r in results.values())
    report=dict(complete=completed==28 and delly.get('complete',False),bam_count=28,completed=completed,launched_this_batch=launched,elapsed_seconds=time.monotonic()-started,workers=2,pp_threads_per_sample=5,truth_source=str(base.DEV),truth_builder='stage1c_finalize_pilot.build_tasks',target_union_bases=bases,operating_points={k:dict(QUAL=v[0],AF=v[1]) for k,v in OPS.items()},summary=summaries,interim_completed_subset=interim,lofreq=list(results.values()),delly=delly,limitations=['Default call-parallel significance filtering occurs before OP_A/OP_B thresholds.','MNV cis evidence uses primary nonduplicate MAPQ>=20 reads with contiguous MNV alignment and base qualities>=20; cis_vaf denominator is all eligible spanning reads.','Incomplete group metrics are null; completed-subset metrics are separately labeled.'])
    temporary=OUT.with_suffix('.json.tmp');temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(OUT)
    print(json.dumps(dict(report=str(OUT),completed=completed,launched_this_batch=launched,elapsed_seconds=report['elapsed_seconds'],completed_samples=[r['sample_id'] for r in results.values() if r['status']=='complete']),indent=2),flush=True)
if __name__=='__main__': main()
