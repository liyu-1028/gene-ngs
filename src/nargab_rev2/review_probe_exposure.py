"""Check exact reference-window exposure in the same control reads as the ALT screen."""
import gzip
from itertools import islice
from collections import Counter
from src.nargab_rev2.run_rev6_probe_and_external_cli import (
    ROOT, REF_FULL, PON_DIR, select_loci, revcomp, pysam, csv,
)


def main():
    seq = bytearray()
    for r1 in sorted(PON_DIR.glob("PoN_IM5_*.R1.fastq.gz")):
        remaining = 250000
        for f in (r1, r1.with_name(r1.name.replace(".R1.", ".R2."))):
            with gzip.open(f,"rb") as fh:
                for line in islice(fh,1,4*remaining,4) if remaining else ():
                    seq.extend(line.upper())
                    remaining -= 1
        assert remaining == 0
    out = ROOT / "evaluation/nargab_rev2/review"
    out.mkdir(exist_ok=True)
    counts = Counter()
    with pysam.FastaFile(str(REF_FULL)) as fa, (out/"probe_exposure.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t",lineterminator="\n")
        writer.writerow(["stratum","gene","chrom","pos","ref","alt","ref_matches","exact_ref_occurrences"])
        for x in select_loci():
            token = x["lf"]+x["ref"]+x["rf"]
            pos = x["pos"]-1
            valid = fa.fetch(x["chrom"],pos,pos+len(x["ref"])).upper()==x["ref"]
            hits = sum(seq.count(t.encode()) for t in {token,revcomp(token)})
            writer.writerow([x[k] for k in ("stratum","gene","chrom","pos","ref","alt")]+[valid,hits])
            counts[x["stratum"],valid,hits>=2]+=1
    print(counts)


if __name__ == "__main__":
    main()
