"""Recheck every read in four IM5 controls, with a reference exposure denominator."""
import subprocess
import tempfile
from pathlib import Path
from src.nargab_rev2.run_rev6_probe_and_external_cli import (
    ROOT,PON_DIR,select_loci,probe_read_core_exact_competitive,csv,Counter
)


def screen(files,name):
    loci = select_loci()
    out = ROOT / "evaluation/nargab_rev2/review"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        (d/"windows").write_text("".join(" ".join(x["lf"]+x[k]+x["rf"] for k in ("ref","alt"))+"\n" for x in loci))
        subprocess.run(["g++","-O3","-std=c++17",str(Path(__file__).with_name("review_windows.cpp")),"-o",d/"scan"],check=True)
        z = subprocess.Popen(["gzip","-dc",*files],stdout=subprocess.PIPE)
        lines = subprocess.Popen(["awk","NR%4==2 {print toupper($0)}"],stdin=z.stdout,stdout=subprocess.PIPE)
        result = subprocess.check_output([d/"scan",d/"windows"],stdin=lines.stdout,text=True)
        assert lines.wait()==z.wait()==0
    exact,fuzzy,counts = Counter(),Counter(),Counter()
    with (out/name).open("w") as f:
        w = csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(["stratum","gene","chrom","pos","ref","alt","reads","exact_ref_reads","exact_alt","fuzzy_alt"])
        for line in result.splitlines():
            i,s,*rest = line.split()
            x = loci[int(i)]
            if not rest:
                for mm,hits in [(0,exact),(2,fuzzy)]:
                    if probe_read_core_exact_competitive(s,x["lf"],x["ref"],x["alt"],x["rf"],mm)=="ALT":
                        hits[i]+=1
            else:
                counts[x["stratum"],int(s)>=2]+=1
                w.writerow([x[k] for k in ("stratum","gene","chrom","pos","ref","alt")]+[rest[0],s,exact[i],fuzzy[i]])
    print(counts,exact,fuzzy)


if __name__=="__main__":
    files = sorted(PON_DIR.glob("PoN_IM5_*.R[12].fastq.gz"))
    assert len(files) == 8
    screen(files, "full_pon.tsv")
    for j in range(0,8,2):
        screen(files[j:j+2], f"control_{1+j//2}.tsv")
