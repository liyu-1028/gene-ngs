#!/usr/bin/env python3
"""One-time trusted split materializer. Downstream analysis reads isolated_dev only.

This creates copies, not OS access controls. Raw inputs and the vault must be
withheld from development processes by the deployment's filesystem permissions.
"""
from pathlib import Path
import hashlib
import json
import re
import pandas as pd
import pysam

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'data/v3_pilot'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def main():
    split = pd.read_csv(BASE / 'splits/sample_splits_60_20_20.tsv', sep='\t')
    assert set(split.split) == {'train', 'val', 'locked_blind_test'}
    assert split.SAMPLE_ID.is_unique
    assert split.groupby('PATIENT_ID').split.nunique().max() == 1
    src = ROOT / 'data/msk_impact_2017'
    # Each source table is parsed exactly once by this trusted process.
    pat = pd.read_csv(src / 'data_clinical_patient.txt', sep='\t', skiprows=4)
    sam = pd.read_csv(src / 'data_clinical_sample.txt', sep='\t', skiprows=4)
    mut = pd.read_csv(src / 'data_mutations.txt', sep='\t', skiprows=2, low_memory=False)
    sv = pd.read_csv(src / 'data_sv.txt', sep='\t')
    cna = pd.read_csv(src / 'data_cna.txt', sep='\t', index_col=0)
    lm = pd.read_csv(BASE / 'lifted/train_val_lifted_mutations.tsv', sep='\t')
    ls = pd.read_csv(BASE / 'lifted/train_val_lifted_svs.tsv', sep='\t')
    clinical = sam.merge(pat, on='PATIENT_ID', how='left', validate='many_to_one').merge(
        split[['SAMPLE_ID', 'PANEL_ID', 'split']], on='SAMPLE_ID', validate='one_to_one')
    blind = split[split.split == 'locked_blind_test']
    blind_p = set(blind.PATIENT_ID)
    blind_s = set(blind.SAMPLE_ID)
    audit = {'patient_overlap': 0, 'sample_overlap': 0, 'files_scanned': 0,
             'scope': 'Materialized copies; raw source remains accessible to this trusted process.'}
    for folder, tag, subset in [('isolated_dev', 'dev', split[split.split.isin(['train', 'val'])]),
                                 ('locked_vault', 'blind', blind)]:
        out = BASE / folder
        out.mkdir(exist_ok=True)
        ids = set(subset.SAMPLE_ID)
        pts = set(subset.PATIENT_ID)
        frames = {f'clinical_{tag}.tsv': clinical[clinical.SAMPLE_ID.isin(ids)],
                  f'mutations_{tag}.tsv': mut[mut.Tumor_Sample_Barcode.isin(ids)],
                  f'sv_{tag}.tsv': sv[sv.Sample_Id.isin(ids)],
                  f'lifted_mutations_{tag}.tsv': lm[lm.SAMPLE_ID.isin(ids)],
                  f'lifted_svs_{tag}.tsv': ls[ls.SAMPLE_ID.isin(ids)]}
        assert len(frames[f'clinical_{tag}.tsv']) == len(ids)
        for name, frame in frames.items():
            frame.to_csv(out / name, sep='\t', index=False)
        cols = [c for c in cna.columns if c in ids]
        assert set(cols) == ids, 'Missing CNA samples'
        cna[cols].to_csv(out / f'cna_{tag}.tsv', sep='\t')
        if tag == 'dev':
            assert not pts & blind_p and not ids & blind_s
        else:
            manifest = {'files': {p.name: sha(p) for p in sorted(out.glob('*.tsv'))},
                        'patients': len(pts), 'samples': len(ids),
                        'lifted_blind_status': 'Not generated: source lifted files contain train/val only.'}
            (out / 'VAULT_SHA256.json').write_text(json.dumps(manifest, indent=2) + '\n')
    # Inspect every dev artifact, including unexpected preexisting files; detect
    # patient prefixes as well as complete sample IDs, in headers and data alike.
    for path in (BASE / 'isolated_dev').rglob('*'):
        if path.is_file():
            with path.open('rb') as f:
                tail = b''
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    block = tail + chunk
                    found = {x.decode() for x in re.findall(rb'P-\d{7}', block)}
                    assert not found & blind_p, f'Blind identifier in {path}'
                    tail = block[-256:]
            audit['files_scanned'] += 1
    bams = sorted((BASE / 'pilot_ngs').glob('*/*.bam'))
    assert len(bams) == 28
    for bam in bams:
        assert bam.stat().st_size and Path(str(bam) + '.bai').stat().st_size
        with pysam.AlignmentFile(bam, 'rb') as af:
            header = str(af.header)
            assert not set(re.findall(r'P-\d{7}', header)) & blind_p
            for rec in af.fetch(until_eof=True):
                assert not set(re.findall(r'P-\d{7}', rec.query_name)) & blind_p
    audit.update({'bam_samples_scanned': len(bams), 'bam_identifier_overlap': 0,
                  'dev_patients': split[split.split != 'locked_blind_test'].PATIENT_ID.nunique(),
                  'dev_samples': int((split.split != 'locked_blind_test').sum()),
                  'blind_patients': len(blind_p), 'blind_samples': len(blind_s),
                  'pilot_source_provenance': 'Finalizer reconstructs truth from isolated_dev and verifies all source IDs.'})
    report = ROOT / 'evaluation/v3_pilot/mission1_isolation_report.json'
    report.write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2), flush=True)

if __name__ == '__main__':
    main()
